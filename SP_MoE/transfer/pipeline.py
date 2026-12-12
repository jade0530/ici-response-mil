"""Plan domain experiments and execute isolated, reproducible runs."""
from contextlib import nullcontext
import hashlib
from copy import deepcopy
import errno
import json
import logging
import os
from pathlib import Path
import shutil
import tempfile
import time

import numpy as np
import pandas as pd
import torch
import yaml

from ..__main__ import sha256, write_json
from ..data.dataset import ExpressionSource, Patients, load_manifest
from ..data.feature_selection import select_hvgs
from ..models.s0 import S0
from ..training.trainer import train
from .adaptation import STRATEGIES, adapt
from .domain_audit import audit, counts, identify
from .evaluation import baselines, probes, save_predictions, score
from .splits import SETTINGS, assert_disjoint, few_shot, make_fold

MODEL_FACTORIES = {"S0": S0}


def read_json(path):
    return json.loads(path.read_text())


def table(path, frame):
    frame.to_csv(path, sep="\t", index=False, na_rep="NA")


def read_samples(path):
    frame = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    frame["n_cells"] = frame.n_cells.astype(int)
    return frame


def expression_fingerprint(path, files):
    root = Path(path)
    paths = [root] if root.is_file() else [root / name for name in sorted(set(files))]
    entries = []
    for file in paths:
        state = file.stat()
        entries.append((str(file.resolve()), state.st_size, state.st_mtime_ns, state.st_ctime_ns))
    return hashlib.sha256(json.dumps(entries).encode()).hexdigest()


def plan(args):
    model = yaml.safe_load(args.config.read_text())
    options = yaml.safe_load(args.transfer_config.read_text())
    if not model["seeds"]:
        raise ValueError("Configure at least one training seed")
    if options["feature_mode"] not in {"hvg", "all_expressed"}:
        raise ValueError("feature_mode must be hvg or all_expressed")
    if (not 0 < options["query_fraction"] <= 1 or not 0 < options["threshold"] < 1
            or options["min_query_per_class"] < 1 or options["adaptation_epochs"] < 1
            or options["min_target_per_class"] < 0 or options["min_source_per_class"] < 2
            or any(k < 0 for k in options["shots"]) or not options["support_seeds"]
            or not options["support_modes"] or not set(options["support_modes"]) <= {"balanced", "natural"}):
        raise ValueError("Invalid query, support, eligibility, or decision threshold configuration")
    if not args.input and not args.manifest:
        raise ValueError("Supply --input or a metadata-only --manifest")
    context = ExpressionSource(args.input.resolve()) if args.input else nullcontext(None)
    with context as expression:
        samples = identify(expression.samples(args.manifest) if expression
                           else load_manifest(args.manifest))
    input_signature = expression_fingerprint(args.input, samples.file) if args.input else None
    if args.input and not args.provenance:
        raise ValueError("Provide the expression source and scale with --provenance for executable plans")
    root = args.output
    root.mkdir(parents=True)
    if args.input and args.input.is_dir():
        table(root / "expression_files.tsv", samples[["file"]].drop_duplicates())
    domains = audit(samples, root / "domain_audit", options)
    folds, excluded, shots = [], [], []
    for setting, axis in SETTINGS.items():
        for domain in (x for x in domains if x["axis"] == axis):
            for endpoint in args.endpoint:
                target = domain["target"]
                try:
                    partition, info = make_fold(samples, setting, target, endpoint, model, options)
                except ValueError as error:
                    excluded.append(dict(setting=setting, target=target, endpoint_setting=endpoint,
                                         reason=str(error)))
                    continue
                directory = root / "folds" / info["fold"]
                directory.mkdir(parents=True)
                table(directory / "split_manifest.tsv", partition)
                info["split_sha256"] = sha256(directory / "split_manifest.tsv")
                write_json(directory / "fold.json", info)
                folds.append(info)
                if setting.startswith("T2"):
                    held = partition[partition.partition.eq("target_test")]
                    for mode in options["support_modes"]:
                        for seed in options["support_seeds"]:
                            for k, support, query, reason in few_shot(held, options, seed, mode):
                                shots.append(dict(fold=info["fold"], setting=setting, target=target,
                                                  endpoint_setting=endpoint, support_mode=mode,
                                                  support_seed=seed, shots=k, feasible=not reason,
                                                  reason=reason, query_patients=query.patient_key.nunique(),
                                                  query_R=counts(query)["R"], query_NR=counts(query)["NR"],
                                                  support_patients=support.patient_key.nunique()
                                                  if support is not None else None))
    seed_count = len(set(model["seeds"]))
    executable_shots = [x for x in shots if x["feasible"]]
    episodes = {(x["fold"], x["support_mode"], x["support_seed"]) for x in executable_shots}
    expected_adapted = sum(x["shots"] > 0 for x in executable_shots) * len(STRATEGIES)
    table(root / "experiment_manifest.tsv", pd.DataFrame(
        folds, columns=None if folds else ["fold", "setting", "target", "endpoint_setting"]))
    table(root / "excluded_domains.tsv", pd.DataFrame(
        excluded, columns=["setting", "target", "endpoint_setting", "reason"]))
    table(root / "few_shot_eligibility.tsv", pd.DataFrame(
        shots, columns=None if shots else ["fold", "support_mode", "support_seed", "shots", "feasible"]))
    schedules = {name: sha256(root / name)
                 for name in ("experiment_manifest.tsv", "few_shot_eligibility.tsv")}
    write_json(root / "plan.json", dict(model=model, transfer=options, architecture=args.architecture,
               input=str(args.input.resolve()) if args.input else None,
               input_signature=input_signature,
               manifest_sha256=sha256(args.manifest) if args.manifest else None,
               provenance=args.provenance, globally_fitted_preprocessing=args.globally_fitted,
               endpoint_settings=sorted(set(args.endpoint)), schedule_hashes=schedules,
               source_training_runs=len(folds) * seed_count,
               few_shot_runs=(expected_adapted + len(episodes)) * seed_count))
    print(f"Planned {len(folds)} outer folds, {len(folds) * seed_count} source runs and "
          f"{(expected_adapted + len(episodes)) * seed_count} T3 evaluations.")


def fold_inputs(root, fold):
    config = read_json(root / "plan.json")
    if config["input"] is None:
        raise ValueError("This is a metadata-only plan. Create an executable plan with --input.")
    if config["globally_fitted_preprocessing"] == "yes":
        raise ValueError("Strict transfer requires inputs without globally fitted preprocessing")
    expression_path = Path(config["input"])
    files = ([] if expression_path.is_file() else
             pd.read_csv(root / "expression_files.tsv", sep="\t", dtype=str).file)
    if expression_fingerprint(expression_path, files) != config["input_signature"]:
        raise ValueError("Expression input changed after planning")
    directory = root / "folds" / fold
    info = read_json(directory / "fold.json")
    if sha256(directory / "split_manifest.tsv") != info["split_sha256"]:
        raise ValueError("Fold manifest differs from the audited plan")
    frame = read_samples(directory / "split_manifest.tsv")
    partitions = [frame[frame.partition.eq(name)] for name in
                  ("source_train", "source_validation", "target_test")]
    assert_disjoint(*partitions)
    axis = SETTINGS[info["setting"]]
    if any(part[axis].eq(info["target"]).any() for part in partitions[:2]):
        raise ValueError("Held-out domain appears in source partitions")
    if set(partitions[2][axis]) != {info["target"]}:
        raise ValueError("Unexpected domain in target partition")
    if info["setting"] == "T2-B" and (
        set(partitions[0].cohort) | set(partitions[1].cohort)
    ) & set(partitions[2].cohort):
        raise ValueError("Strict T2 source and target share cohorts")
    return config, info, directory, partitions


def features(directory, training, expression, config, info):
    prepared = directory / "features"
    if not prepared.exists():
        n_hvg = config["model"]["n_hvg"] if config["transfer"]["feature_mode"] == "hvg" else None
        genes, record = select_hvgs(training, expression, n_hvg)
        with tempfile.TemporaryDirectory(prefix=".features-", dir=directory) as scratch:
            staged = Path(scratch) / "panel"
            staged.mkdir()
            table(staged / "selected_hvgs.tsv", genes)
            record.update(split_sha256=info["split_sha256"],
                          hvgs_sha256=sha256(staged / "selected_hvgs.tsv"),
                          preprocessing=config["provenance"],
                          globally_fitted_preprocessing=config["globally_fitted_preprocessing"],
                          expression_scale="stored sparse natural-log1p normalized X",
                          training_patients=training.patient_key.nunique())
            write_json(staged / "feature_selection_metadata.json", record)
            try:
                staged.rename(prepared)
            except OSError as error:
                if error.errno not in {errno.EEXIST, errno.ENOTEMPTY} or not prepared.is_dir():
                    raise
    record = read_json(prepared / "feature_selection_metadata.json")
    if (record["split_sha256"] != info["split_sha256"]
            or record["hvgs_sha256"] != sha256(prepared / "selected_hvgs.tsv")):
        raise ValueError("Prepared HVGs have changed or belong to another fold")
    genes = pd.read_csv(prepared / "selected_hvgs.tsv", sep="\t", dtype={"gene": str}).gene.tolist()
    return prepared, genes, record


def run_directory(root, info, seed):
    return root / "results" / info["setting"][:2] / info["fold"] / str(seed)


def configure_run(output, config, info, directory, prepared):
    output.mkdir(parents=True)
    logging.basicConfig(filename=output / "training.log", level=logging.INFO, force=True)
    write_json(output / "config.json", config)
    write_json(output / "fold.json", info)
    shutil.copyfile(directory / "split_manifest.tsv", output / "split_manifest.tsv")
    for file in ("selected_hvgs.tsv", "feature_selection_metadata.json"):
        shutil.copyfile(prepared / file, output / file)


def load_model(factory, config, path, device, genes, record):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if (checkpoint["genes"] != genes or checkpoint["split_sha256"] != record["split_sha256"]
            or checkpoint["config"] != config):
        raise ValueError("Checkpoint does not match the fold, feature order or model configuration")
    model = factory(config).to(device)
    model.load_state_dict(checkpoint["model"])
    return model, checkpoint


def source_run(args):
    start = time.perf_counter()
    root = args.plan
    setup, info, directory, parts = fold_inputs(root, args.fold)
    if args.seed not in setup["model"]["seeds"]:
        raise ValueError("Training seed is not in the audited plan")
    output = run_directory(root, info, args.seed)
    if output.exists():
        raise FileExistsError(output)
    device = torch.device(args.device)
    options = setup["transfer"]
    factory = MODEL_FACTORIES[setup["architecture"]]
    with ExpressionSource(setup["input"]) as expression:
        prepared, genes, record = features(directory, parts[0], expression, setup, info)
        config = dict(setup["model"], n_hvg=len(genes), threshold=options["threshold"])
        training, validation, target = [Patients(part, expression, genes) for part in parts]
        configure_run(output, dict(setup, model=config, training_seed=args.seed), info, directory, prepared)
        resources = train(training, validation, config, args.seed, device, output, genes,
                          info["split_sha256"], model_factory=factory)
        model, ckpt = load_model(factory, config, output / "best_checkpoint.pt", device, genes, record)
        source, source_x = save_predictions(model, validation, config, options, device, output,
                                            "source_validation")
        held, held_x = save_predictions(model, target, config, options, device, output, "target")
        held["cancer_coverage"] = np.where(held.cancer_type.isin(info["seen_cancers"]), "seen",
                                           np.where(held.cancer_type.isin(info["unseen_cancers"]),
                                                    "unseen", "mixed_or_unknown"))
        table(output / "target_predictions.tsv", held)
        coverage = [dict(coverage=key, **score(group, options))
                    for key, group in held.groupby("cancer_coverage")]
        table(output / "target_cancer_coverage.tsv", pd.DataFrame(coverage))
        source_metrics, target_metrics = score(source, options), score(held, options)
        if options["representation_probes"]:
            probe_train, train_x = save_predictions(model, training, config, options, device, output,
                                                    "source_probe_train")
            probes(probe_train, train_x, source, source_x, held, held_x, output)
        if options["diagnostic_baselines"]:
            table(output / "baseline_metrics.tsv", pd.DataFrame(
                baselines(training, validation, target, options, output)))
        write_json(output / "source_validation_metrics.json", source_metrics)
        gaps = {f"source_minus_target_{key}": source_metrics[key] - target_metrics[key]
                if source_metrics[key] is not None and target_metrics[key] is not None else None
                for key in ("auprc", "auroc")}
        write_json(output / "target_metrics.json",
                   dict(**target_metrics, **gaps, **resources, **info, model=setup["architecture"],
                        best_epoch=ckpt["epoch"], training_seed=args.seed,
                        eval_seed=config["eval_seed"], total_seconds=time.perf_counter() - start))
    print(output)


def adaptation_resources(start, model, device):
    return dict(trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                runtime_seconds=time.perf_counter() - start,
                peak_gpu_bytes=torch.cuda.max_memory_allocated(device)
                if device.type == "cuda" else None)


def episode_metrics(info, args, support, result, resources, strategy, shots):
    tally = counts(support)
    return dict(**result, **info, **resources, strategy=strategy, training_seed=args.seed,
                support_seed=args.support_seed, support_mode=args.support_mode,
                shots=shots, support_R=tally["R"], support_NR=tally["NR"])


def save_episode_files(output, args, setup, config, info, directory, prepared, support, query,
                       checkpoint_info, strategy, shots):
    configure_run(output, dict(setup, model=config, training_seed=args.seed,
                               support_seed=args.support_seed, shots=shots,
                               support_mode=args.support_mode, strategy=strategy),
                  info, directory, prepared)
    table(output / "support_query_manifest.tsv", pd.concat([
        support.assign(partition="support"), query.assign(partition="query")]))
    write_json(output / "source_checkpoint.json", dict(
        checkpoint_info, initialisation="random" if strategy == "T3-4" else "source_checkpoint"))


def zero_shot(output, args, setup, config, info, directory, prepared, query, query_patients,
              model, device, checkpoint_info):
    options = setup["transfer"]
    metrics_file = output / "query_metrics.json"
    if not metrics_file.exists():
        if output.exists() and not metrics_file.exists():
            raise FileExistsError(f"Incomplete zero-shot output: {output}")
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".zero-shot-", dir=output.parent) as scratch:
            start = time.perf_counter()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            staged = Path(scratch) / "run"
            empty_support = query.iloc[:0]
            save_episode_files(staged, args, setup, config, info, directory, prepared,
                               empty_support, query, checkpoint_info, "T3-0", 0)
            table(staged / "adaptation_history.tsv", pd.DataFrame(columns=["epoch", "support_bce"]))
            frame, _ = save_predictions(model, query_patients, config, options, device, staged, "query")
            paired = frame[["patient_key", "label"]].assign(strategy_probability=frame.probability,
                                                             zero_shot_probability=frame.probability)
            table(staged / "paired_query_predictions.tsv", paired)
            resources = dict(adaptation_resources(start, model, device), trainable_parameters=0)
            write_json(staged / "resources.json", resources)
            write_json(staged / "query_metrics.json", episode_metrics(
                info, args, empty_support, score(frame, options), resources, "T3-0", 0))
            try:
                staged.rename(output)
            except OSError as error:
                if error.errno not in {errno.EEXIST, errno.ENOTEMPTY} or not metrics_file.is_file():
                    raise
    frame = pd.read_csv(output / "query_predictions.tsv", sep="\t", dtype={"patient_key": str})
    if (set(frame.patient_key) != set(query.patient_key)
            or read_json(output / "source_checkpoint.json")["sha256"] != checkpoint_info["sha256"]):
        raise ValueError("Cached zero-shot predictions use another query set or source checkpoint")
    return frame, read_json(metrics_file)


def target_run(args):
    root = args.plan
    setup, info, directory, parts = fold_inputs(root, args.fold)
    if args.seed not in setup["model"]["seeds"]:
        raise ValueError("Training seed is not in the audited plan")
    if not info["setting"].startswith("T2"):
        raise ValueError("T3 requires a T2 source fold")
    options = setup["transfer"]
    if args.support_mode not in options["support_modes"]:
        raise ValueError("Support mode is not in the audited plan")
    if args.support_seed not in options["support_seeds"]:
        raise ValueError("Support seed is not in the audited plan")
    episode = {k: (support, query, reason)
               for k, support, query, reason in few_shot(parts[2], options, args.support_seed,
                                                         args.support_mode)}
    if args.shots not in episode or episode[args.shots][2]:
        raise ValueError("Requested shot setting is infeasible or absent from the plan")
    support, query, _ = episode[args.shots]
    source = run_directory(root, info, args.seed)
    source_checkpoint = source / "best_checkpoint.pt"
    if not (source / "target_metrics.json").exists():
        raise ValueError("Complete the corresponding T2 source run before T3")
    checkpoint_info = dict(path=str(source_checkpoint.resolve()), sha256=sha256(source_checkpoint))
    config = read_json(source / "config.json")["model"]
    device = torch.device(args.device)
    factory = MODEL_FACTORIES[setup["architecture"]]
    family = root / "results" / "T3" / args.fold / args.support_mode
    data_root = family / str(args.shots) / str(args.support_seed)
    episode_root = family / "0" / str(args.support_seed) / "T3-0" / str(args.seed)
    destinations = {strategy: data_root / strategy / str(args.seed) for strategy in STRATEGIES}
    if args.shots and any(path.exists() for path in destinations.values()):
        raise FileExistsError("One or more T3 run directories already exist for this episode")

    with ExpressionSource(setup["input"]) as expression:
        prepared, genes, record = features(directory, parts[0], expression, setup, info)
        assert_disjoint(parts[0], parts[1], support, query)
        zero_model, _ = load_model(factory, config, source_checkpoint, device, genes, record)
        query_patients = Patients(query, expression, genes)
        zero = zero_shot(episode_root, args, setup, config, info, directory, prepared, query,
                         query_patients, zero_model, device, checkpoint_info)
        if args.shots == 0:
            print(episode_root)
            return
        results = {"T3-0": zero}
        for strategy, output in destinations.items():
            start = time.perf_counter()
            save_episode_files(output, args, setup, config, info, directory, prepared, support,
                               query, checkpoint_info, strategy, args.shots)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            torch.manual_seed(args.seed)
            model = factory(config).to(device) if strategy == "T3-4" else deepcopy(zero_model)
            history = adapt(model, Patients(support, expression, genes), config, options,
                            args.seed, strategy, device)
            table(output / "adaptation_history.tsv", history)
            torch.save(dict(model=model.state_dict(), config=config, genes=genes,
                            split_sha256=info["split_sha256"], strategy=strategy,
                            training_seed=args.seed, support_seed=args.support_seed),
                       output / "adapted_checkpoint.pt")
            query_frame, _ = save_predictions(model, query_patients, config, options, device,
                                              output, "query")
            results[strategy] = (query_frame, score(query_frame, options))
            write_json(output / "resources.json", adaptation_resources(start, model, device))
            del model

        for strategy, output in destinations.items():
            frame, result = results[strategy]
            paired = frame[["patient_key", "label", "probability"]].rename(
                columns={"probability": "strategy_probability"})
            for reference, column in (("T3-0", "zero_shot_probability"),
                                      ("T3-4", "target_only_probability")):
                baseline, baseline_scores = results[reference]
                paired = paired.merge(baseline[["patient_key", "label", "probability"]].rename(
                    columns={"probability": column}), on=["patient_key", "label"],
                    validate="one_to_one")
                if len(paired) != len(frame):
                    raise ValueError("T3 comparisons require identical query patients")
                for key in ("auprc", "auroc"):
                    result[f"{key}_minus_{column.removesuffix('_probability')}"] = (
                        result[key] - baseline_scores[key] if result[key] is not None
                        and baseline_scores[key] is not None else None)
            table(output / "paired_query_predictions.tsv", paired)
            write_json(output / "query_metrics.json", episode_metrics(
                info, args, support, result, read_json(output / "resources.json"), strategy, args.shots))
    print(data_root)
