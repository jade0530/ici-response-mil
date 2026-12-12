"""Summaries preserve per-patient predictions and separate repetition levels."""
import pandas as pd

from .pipeline import read_json, table


def charts(source, adaptation, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def save(fig, stem):
        fig.tight_layout()
        fig.savefig(output / f"{stem}.svg")
        plt.close(fig)

    for family, xlabel in (("T1", "Target cohort"), ("T2", "Target cancer")):
        subset = source[source.setting.str.startswith(family)]
        if subset.empty:
            continue
        fig, ax = plt.subplots(figsize=(max(5, 0.55 * subset.target.nunique()), 3.5))
        for (setting, endpoint), group in subset.groupby(["setting", "endpoint_setting"]):
            means = group.groupby("target").auprc.mean()
            ax.plot(means.index, means, "o", label=f"{setting} / {endpoint}")
        ax.set(xlabel=xlabel, ylabel="Target AUPRC", ylim=(0, 1.05))
        ax.tick_params(axis="x", labelrotation=45)
        ax.legend(fontsize="small")
        save(fig, f"{family.lower()}_performance")

    if not source.empty:
        for x, label, stem in (("source_auprc", "Source validation AUPRC", "source_vs_target"),
                               ("prevalence", "Target responder prevalence", "target_vs_prevalence")):
            fig, ax = plt.subplots(figsize=(4.5, 4))
            for (setting, endpoint), group in source.groupby(["setting", "endpoint_setting"]):
                fold_means = group.groupby("fold")[[x, "auprc"]].mean()
                ax.scatter(fold_means[x], fold_means.auprc, label=f"{setting} / {endpoint}", s=18)
            ax.plot([0, 1], [0, 1], color="0.6", linestyle="--", linewidth=1)
            ax.set(xlabel=label, ylabel="Target AUPRC", xlim=(0, 1.05), ylim=(0, 1.05))
            ax.legend(fontsize="small")
            save(fig, stem)

    if not adaptation.empty:
        for (fold, mode), group in adaptation.groupby(["fold", "support_mode"]):
            fig, ax = plt.subplots(figsize=(5, 3.5))
            for strategy, methods in group.groupby("strategy"):
                means = methods.groupby("shots").auprc.mean()
                ax.plot(means.index, means, "o-", label=strategy)
                if strategy == "T3-0":
                    ax.axhline(means.iloc[0], linestyle=":", color="0.45")
            ax.set(xlabel="Nominal shots per class (balanced) or half the total (natural)",
                   ylabel="Query AUPRC", ylim=(0, 1.05))
            ax.legend(fontsize="small")
            save(fig, f"adaptation_{fold}_{mode}")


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
    charts(source, adaptation, output)
