"""Run an audited transfer grid in source-before-target order."""
import errno
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import pandas as pd
import yaml

from ..__main__ import sha256, write_json
from .adaptation import STRATEGIES
from .pipeline import expression_fingerprint, plan, read_json, run_directory, source_run, target_run
from .summary import summarize


SOURCE_ARTIFACTS = ("target_metrics.json", "source_validation_metrics.json",
                    "target_predictions.tsv", "best_checkpoint.pt")


def publish(staged, destination):
    try:
        staged.rename(destination)
    except OSError as error:
        if error.errno not in {errno.EEXIST, errno.ENOTEMPTY} or not destination.is_dir():
            raise


def audited_plan(args, root):
    path = root / "plan"
    if not path.exists():
        if args.reviewed:
            raise ValueError("--reviewed requires an existing audit. Run with --audit-only first.")
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".audit-", dir=root) as scratch:
            staged = Path(scratch) / "plan"
            plan(SimpleNamespace(**(vars(args) | {"output": staged})))
            publish(staged, path)
    saved = read_json(path / "plan.json")
    files = ([] if args.input.is_file() else
             pd.read_csv(path / "expression_files.tsv", sep="\t", dtype=str).file)
    expected = {
        "input": str(args.input.resolve()),
        "input_signature": expression_fingerprint(args.input, files),
        "model": yaml.safe_load(args.config.read_text()),
        "transfer": yaml.safe_load(args.transfer_config.read_text()),
        "architecture": args.architecture,
        "manifest_sha256": sha256(args.manifest) if args.manifest else None,
        "endpoint_settings": sorted(set(args.endpoint)),
        "provenance": args.provenance,
        "globally_fitted_preprocessing": args.globally_fitted,
    }
    changed = [key for key, value in expected.items() if saved.get(key) != value]
    if changed:
        raise ValueError(f"Existing audit differs in {', '.join(changed)}. Use the original "
                         "settings or choose a new --output.")
    for name in ("experiment_manifest.tsv", "few_shot_eligibility.tsv"):
        if sha256(path / name) != saved.get("schedule_hashes", {}).get(name):
            raise ValueError(f"Audited schedule changed: {path / name}")
    return path, saved


def is_complete(path, files):
    if all((path / name).is_file() for name in files):
        return True
    if path.exists():
        raise ValueError(f"Incomplete run at {path}. Move the incomplete output aside before "
                         "resuming this benchmark.")
    return False


def run_sources(path, folds, seeds, device):
    for fold in folds:
        manifest = path / "folds" / fold["fold"] / "split_manifest.tsv"
        if sha256(manifest) != fold["split_sha256"]:
            raise ValueError(f"Audited split changed: {manifest}")
        for seed in seeds:
            output = run_directory(path, fold, seed)
            if is_complete(output, SOURCE_ARTIFACTS):
                if read_json(output / "target_metrics.json")["split_sha256"] != fold["split_sha256"]:
                    raise ValueError(f"Completed source run belongs to another split: {output}")
                print(f"Reusing {fold['fold']} seed {seed}", flush=True)
                continue
            source_run(SimpleNamespace(plan=path, fold=fold["fold"], seed=seed, device=device))


def run_adaptations(path, episodes, seeds, device):
    source_hashes = {}
    for row in episodes.itertuples(index=False):
        prefix = (path / "results" / "T3" / row.fold / row.support_mode
                  / str(row.shots) / str(row.support_seed))
        strategies = STRATEGIES if row.shots else ("T3-0",)
        for seed in seeds:
            key = (row.fold, seed)
            if key not in source_hashes:
                checkpoint = path / "results" / "T2" / row.fold / str(seed) / "best_checkpoint.pt"
                source_hashes[key] = sha256(checkpoint)
            completed = []
            for strategy in strategies:
                artifacts = ("query_metrics.json", "paired_query_predictions.tsv",
                             "source_checkpoint.json")
                if row.shots:
                    artifacts = (*artifacts, "adapted_checkpoint.pt")
                output = prefix / strategy / str(seed)
                done = is_complete(output, artifacts)
                if done and read_json(output / "source_checkpoint.json")["sha256"] != source_hashes[key]:
                    raise ValueError(f"Completed adaptation uses another source checkpoint: {output}")
                completed.append(done)
            if all(completed):
                continue
            if any(completed):
                raise ValueError(f"Only some strategies finished in {prefix}, seed {seed}. "
                                 "Move those strategy outputs aside before rerunning the episode.")
            target_run(SimpleNamespace(plan=path, fold=row.fold, seed=seed, device=device,
                                       support_seed=row.support_seed, shots=row.shots,
                                       support_mode=row.support_mode))


def benchmark(args):
    root = args.output
    path, saved = audited_plan(args, root)
    folds = pd.read_csv(path / "experiment_manifest.tsv", sep="\t").to_dict("records")
    episodes = pd.read_csv(path / "few_shot_eligibility.tsv", sep="\t")
    episodes = episodes[episodes.feasible.eq(True)]
    print(f"Audit: {path / 'domain_audit'}\n"
          f"Eligible folds: {path / 'experiment_manifest.tsv'}\n"
          f"Eligible T3 episodes: {path / 'few_shot_eligibility.tsv'}\n"
          f"Grid: {len(folds)} outer folds, {saved['source_training_runs']} source fits, "
          f"{saved['few_shot_runs']} T3 strategy evaluations", flush=True)
    if not folds:
        print("No eligible outer folds. See excluded_domains.tsv in the plan.", flush=True)
        return
    if args.audit_only:
        return
    if saved["globally_fitted_preprocessing"] == "yes":
        raise ValueError("Strict transfer requires inputs without globally fitted preprocessing")
    if not args.reviewed:
        if not sys.stdin.isatty():
            print("Audit saved. After reviewing it and the smoke tests, repeat with --reviewed.",
                  flush=True)
            return
        if input("Have you reviewed the audit and smoke tests and want to run this grid? [y/N] "
                 ).strip().lower() not in {"y", "yes"}:
            return

    report = root / "summary"
    completion = {"plan_sha256": sha256(path / "plan.json")}
    if (report / "benchmark_complete.json").is_file():
        if read_json(report / "benchmark_complete.json") != completion:
            raise ValueError(f"Existing benchmark summary belongs to a different plan: {report}")
    elif report.exists():
        raise FileExistsError(f"Summary directory already exists: {report}")

    seeds = list(dict.fromkeys(saved["model"]["seeds"]))
    # The plan orders all T1 settings before T2. Adaptation only starts once the source runs finish.
    run_sources(path, folds, seeds, args.device)
    run_adaptations(path, episodes, seeds, args.device)
    if not report.exists():
        with tempfile.TemporaryDirectory(prefix=".summary-", dir=root) as scratch:
            staged = Path(scratch) / "summary"
            summarize(SimpleNamespace(plan=path, output=staged))
            write_json(staged / "benchmark_complete.json", completion)
            publish(staged, report)
    if read_json(report / "benchmark_complete.json") != completion:
        raise ValueError(f"Existing benchmark summary belongs to a different plan: {report}")
    print(f"Benchmark complete. Summary: {report}", flush=True)
