"""Summaries preserve per-patient predictions and separate repetition levels."""
import pandas as pd

from .pipeline import read_json, table


def summarize(args):
    root = args.plan / "results"
    source, shots, predictions, baseline_rows = [], [], [], []
    t1_groups = {}
    for path in sorted(root.glob("T[12]/*/*/target_metrics.json")):
        result = read_json(path)
        val = read_json(path.with_name("source_validation_metrics.json"))
        source.append(dict(**result, source_auprc=val["auprc"], source_auroc=val["auroc"]))
        frame = pd.read_csv(path.with_name("target_predictions.tsv"), sep="\t", dtype={"patient_key": str})
        frame = frame.assign(fold=result["fold"], setting=result["setting"], target=result["target"],
                             endpoint_setting=result["endpoint_setting"],
                             training_seed=result["training_seed"], model=result["model"])
        predictions.append(frame)
        controls = path.with_name("baseline_metrics.tsv")
        if controls.exists():
            baseline_rows.append(pd.read_csv(controls, sep="\t").assign(
                fold=result["fold"], setting=result["setting"], target=result["target"],
                endpoint_setting=result["endpoint_setting"], training_seed=result["training_seed"]))
            controls_p = pd.read_csv(path.with_name("baseline_predictions.tsv"), sep="\t")
            predictions.append(controls_p[controls_p.partition.eq("target")].assign(
                 fold=result["fold"], setting=result["setting"], target=result["target"],
                 endpoint_setting=result["endpoint_setting"], training_seed=result["training_seed"]))
        if result["setting"].startswith("T1"):
            key = (result["target"], result["endpoint_setting"], result["training_seed"])
            t1_groups.setdefault(key, {})[result["setting"]] = (frame, result)

    for path in sorted(root.glob("T3/*/*/*/*/*/*/query_metrics.json")):
        result = read_json(path)
        shots.append(result)
        frame = pd.read_csv(path.with_name("paired_query_predictions.tsv"), sep="\t",
                            dtype={"patient_key": str})
        predictions.append(frame.assign(
            **{name: result[name] for name in ("fold", "setting", "target", "endpoint_setting",
                                               "training_seed", "support_seed", "support_mode",
                                               "shots", "strategy")}))
    if not source and not shots:
        raise ValueError("No completed transfer runs to summarize")
    output = args.output
    output.mkdir(parents=True)
    source = pd.DataFrame(source)
    adaptation = pd.DataFrame(shots)
    table(output / "transfer_summary.tsv", source)
    table(output / "few_shot_summary.tsv", adaptation)
    table(output / "transfer_patient_predictions.tsv", pd.concat(predictions, ignore_index=True))
    if baseline_rows:
        table(output / "baseline_summary.tsv", pd.concat(baseline_rows, ignore_index=True))

    paired = []
    for (target, endpoint, seed), runs in t1_groups.items():
        if set(runs) != {"T1-A", "T1-B"}:
            continue
        a, metrics_a = runs["T1-A"]
        b, metrics_b = runs["T1-B"]
        if set(zip(a.patient_key, a.label)) != set(zip(b.patient_key, b.label)):
            continue
        paired.append(dict(target=target, endpoint_setting=endpoint, training_seed=seed,
                           patients=len(a), **{f"{name}_B_minus_A":
                           metrics_b[name] - metrics_a[name] if metrics_a[name] is not None
                           and metrics_b[name] is not None else None for name in ("auprc", "auroc")}))
    table(output / "t1_paired_differences.tsv", pd.DataFrame(
        paired, columns=["target", "endpoint_setting", "training_seed", "patients",
                         "auprc_B_minus_A", "auroc_B_minus_A"]))

    if not source.empty:
        measures = ["auprc", "auroc", "auprc_minus_prevalence"]
        dimensions = ["setting", "endpoint_setting", "endpoint_status"]
        per_domain = source.groupby([*dimensions, "target"])[measures].mean()
        aggregate = per_domain.groupby(level=dimensions).agg(["count", "mean", "min", "std"])
        aggregate.columns = [f"{metric}_{stat}" for metric, stat in aggregate.columns]
        aggregate.to_csv(output / "domain_aggregate.tsv", sep="\t")
    if not adaptation.empty:
        dimensions = ["fold", "support_mode", "strategy", "shots"]
        measures = [name for name in ("auprc", "auroc", "auprc_minus_zero_shot",
                                      "auprc_minus_target_only") if name in adaptation]
        by_support = adaptation.groupby([*dimensions, "support_seed"])[measures]
        by_model = adaptation.groupby([*dimensions, "training_seed"])[measures]
        support_means = by_support.mean().groupby(level=dimensions)
        model_means = by_model.mean().groupby(level=dimensions)
        summary = support_means.mean().add_suffix("_mean").join(
            support_means.std().add_suffix("_between_support_sd")).join(
            model_means.std().add_suffix("_between_model_seed_sd")).join(
            support_means.size().rename("support_repetitions")).join(
            model_means.size().rename("training_seeds"))
        summary.to_csv(output / "few_shot_aggregate.tsv", sep="\t")
