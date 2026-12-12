"""Read-only recovery of cached transfer experiments."""
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
import yaml

from ..evaluation.metrics import metrics


STRATEGIES = ("T3-1", "T3-2", "T3-3", "T3-4")
SCORES = ("auprc", "auroc", "macro_f1", "balanced_accuracy", "accuracy", "sensitivity",
          "specificity", "bce", "brier", "prevalence", "auprc_minus_prevalence")
ARTIFACTS = {
    "T0": ("config.yaml", "training_history.tsv", "metrics.json", "patient_predictions.tsv",
           "patient_embeddings.npz", "split_manifest.tsv", "selected_hvgs.tsv",
           "feature_selection_metadata.json", "best_checkpoint.pt", "final_checkpoint.pt", "training.log"),
    "T1": ("config.json", "training_history.tsv", "source_validation_metrics.json",
           "source_validation_predictions.tsv", "target_metrics.json", "target_predictions.tsv",
           "target_embeddings.npz", "split_manifest.tsv", "selected_hvgs.tsv", "baseline_predictions.tsv",
           "best_checkpoint.pt", "final_checkpoint.pt", "training.log"),
    "T3": ("config.json", "adaptation_history.tsv", "query_metrics.json", "query_predictions.tsv",
           "paired_query_predictions.tsv", "query_embeddings.npz", "split_manifest.tsv",
           "support_query_manifest.tsv", "source_checkpoint.json", "selected_hvgs.tsv",
           "adapted_checkpoint.pt", "training.log"),
}
ARTIFACTS["T2"] = ARTIFACTS["T1"]
RUN_FILES = {"target_metrics.json", "target_predictions.tsv", "query_metrics.json",
             "query_predictions.tsv", "paired_query_predictions.tsv", "metrics.json",
             "patient_predictions.tsv", "training_history.tsv", "support_query_manifest.tsv",
             "adaptation_history.tsv", "best_checkpoint.pt", "adapted_checkpoint.pt", "training.log"}
SKIP = {".git", ".venv", "__pycache__", "figures", ".prepared", ".pytest_cache"}
OUTPUT_COLUMNS = {
    "experiment_status": ["experiment_id", "family", "status", "run_dir", "notes"],
    "cache_file_inventory": ["experiment_id", "family", "path", "bytes"],
    "domain_inventory": ["study", "axis", "target", "patients", "R", "NR", "prevalence"],
    "domain_contingency_tables": ["study", "table", "patients", "eligible_patients", "samples"],
    "transfer_summary": ["experiment_id", "family", "target", "auprc", "auroc", "status"],
    "T0_summary": ["experiment_id", "training_seed", "partition", "best_epoch", "auprc", "auroc",
                   "status"],
    "T1_summary": ["experiment_id", "setting", "target", "training_seed", "auprc", "auroc", "status"],
    "T2_summary": ["experiment_id", "setting", "target", "training_seed", "auprc", "auroc", "status"],
    "T3_summary": ["experiment_id", "target", "strategy", "training_seed", "support_seed", "shots",
                   "auprc", "auroc", "status"],
    "T1_aggregated": ["study", "setting", "target", "completed_seeds", "auprc_mean", "auprc_sd"],
    "T2_aggregated": ["study", "setting", "target", "completed_seeds", "auprc_mean", "auprc_sd"],
    "T3_aggregated": ["study", "setting", "target", "strategy", "shots", "completed_seeds",
                      "support_repetitions", "auprc_mean"],
    "baseline_comparison": ["experiment_id", "model", "n", "auprc", "auroc"],
    "transfer_patient_predictions": ["experiment_id", "family", "patient_key", "label", "probability"],
    "transfer_diagnostics": ["experiment_id", "family", "subgroup_field", "subgroup", "n", "brier"],
    "T0_history": ["experiment_id", "training_seed", "epoch", "train_bce", "bce", "auprc", "auroc"],
    "paired_source_comparisons": ["family", "target", "comparison", "training_seed", "delta_auprc"],
    "T3_macro_curves": ["study", "setting", "strategy", "shots", "coverage", "domain_count",
                         "contributing_domains", "auprc_mean", "auroc_mean"],
}


def tsv(path):
    return pd.read_csv(path, sep="\t", dtype={"patient_key": str, "patient_id": str})


def write_table(output, name, records):
    data = pd.DataFrame(records)
    columns = list(dict.fromkeys([*OUTPUT_COLUMNS[name], *data.columns]))
    data = data.reindex(columns=columns)
    data.to_csv(output / f"{name}.tsv", sep="\t", index=False, na_rep="NA")
    return data


def read_file(path, notes, reader=tsv):
    if not path.is_file():
        return None
    try:
        before = path.stat()
        data = reader(path)
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            notes.append(f"{path.name} changed while being read")
            return None
        return data
    except (ValueError, OSError, TypeError, yaml.YAMLError) as error:
        notes.append(f"{path.name} unreadable ({type(error).__name__})")
        return None


def json_dict(path):
    obj = json.loads(path.read_text())
    if not isinstance(obj, dict):
        raise ValueError("Expected a JSON object")
    return obj


def cached_json(directory, name, notes):
    return read_file(directory / name, notes, json_dict) or {}


def integer(value):
    try:
        num = float(value)
        return int(num) if math.isfinite(num) and num.is_integer() else None
    except (ValueError, TypeError, OverflowError):
        return None


def stable_id(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:20]


def discover(roots):
    plans, runs = set(), set()
    for root in roots:
        ancestor = next((p for p in root.parents if (p / "plan.json").is_file()
                         and (p / "experiment_manifest.tsv").is_file()), None)
        if ancestor is not None:
            plans.add(ancestor)
        for base, dirs, files in os.walk(root):
            dirs[:] = [d for d in dirs if d not in SKIP and not d.startswith(".")]
            here = Path(base)
            names = set(files)
            if "plan.json" in names and "experiment_manifest.tsv" in names:
                plans.add(here)
            if names & RUN_FILES:
                runs.add(here)
            if names & {"benchmark_complete.json", "recovery_manifest.json"}:
                dirs.clear()
    return sorted(plans), sorted(runs)


def signature(frame, label="label"):
    unique = frame[["patient_key", label]].drop_duplicates()
    if unique.patient_key.duplicated().any() or unique.patient_key.isna().any():
        raise ValueError("Inconsistent patient membership")
    return stable_id(sorted(zip(unique.patient_key.astype(str), unique[label].astype(int))))


def partition(frame, name, notes):
    if frame is None:
        return None
    columns = {"patient_key", "response", "partition"}
    if not columns <= set(frame):
        notes.append(f"{name} manifest lacks patient, response or partition columns")
        return None
    selected = frame.loc[frame.partition.eq(name)].copy()
    selected["label"] = selected.response.map({"R": 1, "NR": 0})
    if selected.empty or selected.label.isna().any():
        notes.append(f"{name} manifest is empty or has unexpected labels")
        return None
    if selected.patient_key.isna().any() or selected.groupby("patient_key").label.nunique().gt(1).any():
        notes.append(f"{name} manifest contains inconsistent identities or labels")
        return None
    return selected


def prediction_frame(path, notes, expected=None, count=None, probability="probability"):
    frame = read_file(path, notes)
    if frame is None:
        return None
    try:
        frame = validated_predictions(frame, probability)
        if ((expected is not None and signature(frame) != signature(expected))
                or (count is not None and len(frame) != count)):
            raise ValueError("patient coverage differs from the manifest or saved count")
        if expected is None and count is None:
            raise ValueError("no manifest or saved count confirms completeness")
        return frame
    except (KeyError, ValueError, TypeError, OverflowError) as error:
        notes.append(f"{path.name}: {error}")
        return None


def validated_predictions(frame, probability):
    frame = frame.copy()
    frame["label"] = pd.to_numeric(frame.label, errors="raise")
    frame["probability"] = pd.to_numeric(frame[probability], errors="raise")
    key = frame.patient_key
    if (frame.empty or key.isna().any() or key.str.strip().eq("").any() or key.duplicated().any()
            or not frame.label.isin([0, 1]).all() or not frame.probability.between(0, 1).all()):
        raise ValueError("invalid or duplicate patient predictions")
    return frame


def score(frame, threshold):
    result = metrics(frame.label, frame.probability, threshold)
    result["brier"] = float(np.mean((frame.probability - frame.label) ** 2))
    result["auprc_minus_prevalence"] = (result["auprc"] - result["prevalence"]
                                       if result["auprc"] is not None else None)
    return result


def valid_metric_cache(saved, expected):
    n, r, nr = (integer(saved.get(k)) for k in ("n", "R", "NR"))
    if n is None or n < 1 or r is None or nr is None or min(r, nr) < 0 or r + nr != n:
        return False
    if expected is not None:
        y = expected.drop_duplicates("patient_key").label
        if len(y) != n or int(y.sum()) != r:
            return False
    for field, defined in (("auprc", bool(r)), ("auroc", bool(r and nr))):
        value = saved.get(field)
        if defined and (not isinstance(value, (float, int)) or not 0 <= value <= 1):
            return False
    return True


def select_metrics(saved, frame, expected, threshold, notes, filename):
    if valid_metric_cache(saved, expected):
        result = {key: saved[key] for key in (*SCORES, "n", "R", "NR", "tn", "fp", "fn", "tp")
                  if key in saved}
        if frame is not None:
            derived = score(frame, threshold)
            compare = (key for key in ("auprc", "auroc", "bce", "accuracy")
                       if derived[key] is not None and saved.get(key) is not None)
            mismatch = any(not np.isclose(derived[key], saved[key], atol=1e-7, rtol=1e-6)
                           for key in compare if isinstance(saved[key], (int, float)))
            if mismatch or int(frame.label.sum()) != int(saved["R"]):
                notes.append(f"{filename} disagrees with cached patient predictions")
                if expected is None:
                    return {}, "unresolved_metric_conflict"
                # The independently checked patient manifest is the reference.
                return derived, "predictions_manifest_verified_metrics_conflict"
            result = derived | result
            result["brier"] = derived["brier"]
        result["prevalence"] = float(result["R"] / result["n"])
        if result["NR"] == 0 or result["R"] == 0:
            result["auroc"] = None
        if result["R"] == 0:
            result["auprc"] = None
        result["auprc_minus_prevalence"] = (result["auprc"] - result["prevalence"]
                                           if result.get("auprc") is not None else None)
        return result, "cached_metrics"
    if saved:
        notes.append(f"{filename} does not contain a complete valid metric record")
    if frame is not None:
        return score(frame, threshold), "recomputed_cached_predictions"
    return {}, ""


def history_summary(path, notes):
    frame = read_file(path, notes)
    if frame is None or not {"epoch", "train_bce", "auprc", "auroc", "bce"} <= set(frame):
        return None, {}
    frame = frame.sort_values("epoch")
    epoch = pd.to_numeric(frame.epoch, errors="coerce")
    if frame.empty or epoch.tolist() != list(range(1, len(frame) + 1)):
        notes.append("history has missing or duplicate epoch indices")
        return None, {}
    numeric = frame[["train_bce", "bce", "auprc", "auroc"]].apply(pd.to_numeric, errors="coerce")
    if numeric[["train_bce", "bce"]].isna().any().any() or numeric.auprc.dropna().empty:
        notes.append("history has invalid loss or lacks validation AP")
        return None, {}
    frame[numeric.columns] = numeric
    best = frame.loc[frame.auprc.idxmax()]
    fields = [key for key in (*SCORES, "n", "R", "NR", "tn", "fp", "fn", "tp") if key in frame]
    return frame, {"best_epoch": int(best.epoch), "observed_epochs": len(frame),
                   **best[fields].to_dict()}


def classify(run, fold, saved, config, explicit_t0):
    setting = saved.get("setting") or fold.get("setting") or config.get("setting")
    family = next((p for p in reversed(run.parts) if p in {"T1", "T2", "T3"}), None)
    if ((run / "support_query_manifest.tsv").exists() or (run / "query_metrics.json").exists()
            or (run / "query_predictions.tsv").exists() or (run / "paired_query_predictions.tsv").exists()
            or config.get("strategy")):
        family = "T3"
    if not family and str(setting).startswith(("T1", "T2")):
        family = setting[:2]
    if not family and (explicit_t0 or saved.get("partition") == "development_validation"
                       or (run / "patient_predictions.tsv").exists()):
        family = "T0"
    return family


def path_coordinates(run, family):
    if family not in {"T1", "T2", "T3"} or family not in run.parts:
        return {}
    idx = len(run.parts) - 1 - run.parts[::-1].index(family)
    tail = run.parts[idx + 1:]
    if family in {"T1", "T2"} and len(tail) == 2:
        return dict(fold=tail[0], training_seed=integer(tail[1]))
    if family == "T3" and len(tail) == 6:
        return dict(fold=tail[0], support_mode=tail[1], shots=integer(tail[2]),
                    support_seed=integer(tail[3]), strategy=tail[4], training_seed=integer(tail[5]))
    return {}


def list_column(frame, key):
    return " | ".join(sorted(frame[key].dropna().astype(str).unique())) if frame is not None and key in frame else None


def log_status(run):
    signals = []
    for path in sorted(run.iterdir()):
        if path.suffix not in {".log", ".out", ".err"} or not path.is_file():
            continue
        try:
            with path.open("rb") as handle:
                handle.seek(max(0, path.stat().st_size - 65536))
                tail = handle.read().decode(errors="replace").lower()
        except OSError:
            continue
        if "traceback" in tail and ("no module named 'matplotlib" in tail
                                    or "importerror" in tail and "matplotlib" in tail):
            signals.append("plotting_error_logged")
        elif "traceback" in tail or "out of memory" in tail or "cancelled at" in tail:
            signals.append("failure_logged")
    return signals


def identity_row(run, family, plan_dir, coords, cached_info, manifest, cutoff):
    fields = {key: coords.get(key) for key in ("setting", "fold", "target", "endpoint_setting",
              "endpoint_status", "training_seed", "support_seed", "support_mode", "strategy", "shots",
              "support_R", "support_NR", "trainable_parameters", "best_epoch", "shared_cohorts",
              "source_endpoints", "target_endpoints")}
    hierarchy = next((p.parent for p in run.parents if p.name == family), run.parent)
    fields.update(experiment_id=stable_id(str(run)), run_dir=str(run), family=family,
                  study=str(plan_dir or hierarchy), threshold=cutoff,
                  architecture=cached_info.get("model") if isinstance(cached_info.get("model"), str)
                  else coords.get("architecture", "S0"))
    fields["partition"] = {"T0": "development_validation", "T1": "target_test",
                           "T2": "target_test", "T3": "query"}[family]
    if manifest is not None and {"partition", "patient_key"} <= set(manifest):
        for label, prefix in (("source_train", "source_train"), ("source_validation", "source_validation"),
                              ("target_test", "target")):
            selection = manifest[manifest.partition.eq(label)]
            if not selection.empty:
                fields[f"{prefix}_patients"] = selection.patient_key.nunique()
                if label == "source_train":
                    fields["source_cohorts"] = list_column(selection, "cohort")
                    fields["source_cancer_types"] = list_column(selection, "cancer_type")
                if label == "target_test":
                    fields["target_cohort"] = list_column(selection, "cohort")
                    fields["target_cancer_type"] = list_column(selection, "cancer_type")
    return fields


def recovered_run(run, plan_dir, plan_folds, plan_shots, explicit_t0, infer_history=False):
    notes = []
    candidates = {name: cached_json(run, name, notes) for name in
                  ("target_metrics.json", "query_metrics.json", "metrics.json", "fold.json",
                   "config.json", "resources.json", "source_checkpoint.json")}
    config = candidates["config.json"] or (read_file(
        run / "config.yaml", notes, lambda p: yaml.safe_load(p.read_text())) or {})
    if not isinstance(config, dict):
        config = {}
    saved = next((candidates[file] for file in ("query_metrics.json", "target_metrics.json", "metrics.json")
                  if candidates[file]), {})
    family = classify(run, candidates["fold.json"], saved, config, explicit_t0)
    hist, historical = None, {}
    transfer_files = ("fold.json", "target_metrics.json", "target_predictions.tsv",
                      "source_validation_metrics.json", "source_validation_predictions.tsv")
    if family is None and infer_history and not any((run / name).exists() for name in transfer_files):
        # Recognize the S0 history schema without assigning a seed, split, or checkpoint.
        # Transfer folders are identified from their own artifacts first.
        hist, historical = history_summary(run / "training_history.tsv", notes)
        if hist is not None and {"n", "R", "NR", "no_skill_ap"} <= set(hist):
            family = "T0"
            notes.append("Standalone history matches the S0 validation schema. Model identity is unverified.")
    if family is None:
        return None

    coords = path_coordinates(run, family)
    fold_name = saved.get("fold") or candidates["fold.json"].get("fold") or coords.get("fold")
    planned = {key: val for key, val in plan_folds.get(fold_name, {}).items() if pd.notna(val)}
    info = planned | coords | candidates["fold.json"] | config | candidates["resources.json"] | saved
    if family == "T0":
        info["training_seed"] = saved.get("seed") or config.get("training_seed") or config.get("seed")
    model = config.get("model", {})
    settings = config.get("transfer", {})
    threshold = settings.get("threshold", model.get("threshold", 0.5) if isinstance(model, dict) else 0.5
                             ) if isinstance(settings, dict) else 0.5
    if not isinstance(threshold, (int, float)) or not 0 <= threshold <= 1:
        notes.append("Invalid saved decision threshold")
        threshold = 0.5
    split_path = run / "split_manifest.tsv"
    plan_split = plan_dir / "folds" / str(fold_name) / "split_manifest.tsv" if plan_dir else None
    if not split_path.is_file() and plan_split is not None:
        split_path = plan_split
    manifest = read_file(split_path, notes)
    row = identity_row(run, family, plan_dir, info, saved, manifest, threshold)
    support_manifest = read_file(run / "support_query_manifest.tsv", notes) if family == "T3" else None
    expected = partition(support_manifest if family == "T3" else manifest,
                         {"T0": "validation", "T1": "target_test", "T2": "target_test",
                          "T3": "query"}[family], notes)
    if manifest is not None and family in {"T0", "T1", "T2", "T3"} and {
        "patient_key", "partition"} <= set(manifest):
        if manifest.groupby("patient_key").partition.nunique().gt(1).any():
            raise ValueError("Patients overlap the saved source and evaluation partitions")
    if support_manifest is not None and {"patient_key", "partition"} <= set(support_manifest):
        if support_manifest.groupby("patient_key").partition.nunique().gt(1).any():
            raise ValueError("Patients overlap support and query partitions")
    pred_name = {"T0": "patient_predictions.tsv", "T1": "target_predictions.tsv",
                 "T2": "target_predictions.tsv", "T3": "query_predictions.tsv"}[family]
    metric_name = {"T0": "metrics.json", "T1": "target_metrics.json",
                   "T2": "target_metrics.json", "T3": "query_metrics.json"}[family]
    count = integer(saved.get("n")) if valid_metric_cache(saved, expected) else None
    if count is None and family in {"T1", "T2"}:
        count = integer(info.get("target_patients"))
    if count is None and family == "T3":
        schedule = plan_shots.get((row["fold"], row["support_mode"],
                                   integer(row["support_seed"]), integer(row["shots"])), {})
        count = integer(schedule.get("query_patients"))
    predictions = prediction_frame(run / pred_name, notes, expected, count)
    paired = (prediction_frame(run / "paired_query_predictions.tsv", notes, expected, count,
                               probability="strategy_probability") if family == "T3" else None)
    if predictions is None and paired is not None:
        predictions = paired
    result, origin = select_metrics(saved, predictions, expected, threshold, notes, metric_name)
    if hist is None:
        hist, historical = history_summary(run / "training_history.tsv", notes)
    if not result and family == "T0" and historical:
        result, origin = historical, "history_only_candidate"
        if not config and not saved:
            row["architecture"] = None
        notes.append("Best recorded validation AP. Checkpoint, seed and split not presumed from history.")
    if hist is not None:
        hist = hist.assign(experiment_id=row["experiment_id"], training_seed=row["training_seed"],
                           selected_epoch=result.get("best_epoch", info.get("best_epoch")))
    if family in {"T1", "T2"}:
        val_cache = cached_json(run, "source_validation_metrics.json", notes)
        val_expected = partition(manifest, "source_validation", notes)
        validation = prediction_frame(run / "source_validation_predictions.tsv", notes, val_expected,
                                      integer(val_cache.get("n")) or integer(info.get("validation_patients")))
        val, _ = select_metrics(val_cache, validation, val_expected, threshold, notes,
                                "source_validation_metrics.json")
        if not val and historical and integer(saved.get("best_epoch")) == historical["best_epoch"]:
            val = historical
        row["source_training_patients"] = row.get("source_train_patients") or info.get("train_patients")
        row["source_validation_patients"] = row.get("source_validation_patients") or info.get("validation_patients")
        for key in ("auprc", "auroc"):
            row[f"source_{key}"] = val.get(key)
            if val.get(key) is not None and result.get(key) is not None:
                row[f"source_minus_target_{key}"] = val[key] - result[key]
    if family == "T3":
        support = partition(support_manifest, "support", notes) if row["shots"] != 0 else None
        if support is not None:
            unique = support.drop_duplicates("patient_key")
            row["support_R"] = int(unique.label.sum())
            row["support_NR"] = len(unique) - row["support_R"]
        if row["support_R"] is not None and row["support_NR"] is not None:
            r, nr = integer(row["support_R"]), integer(row["support_NR"])
            row["support_patients"] = r + nr if r is not None and nr is not None else None
        ckpt = candidates["source_checkpoint.json"]
        row["source_checkpoint_id"] = ckpt.get("sha256") or ckpt.get("path")

    if expected is not None and {"cohort", "cancer_type"} <= set(expected):
        row["target_cohort"] = list_column(expected, "cohort")
        row["target_cancer_type"] = list_column(expected, "cancer_type")
    if family == "T1":
        row["target_cohort"] = row.get("target_cohort") or row["target"]
    if family in {"T2", "T3"}:
        row["target_cancer_type"] = row.get("target_cancer_type") or row["target"]
    known_population = predictions if predictions is not None else expected
    row["population_id"] = signature(known_population) if known_population is not None else None
    row.update(result)
    row["metric_origin"] = origin
    row["small_domain"] = (min(result["R"], result["NR"]) < 5 if "R" in result and "NR" in result else None)
    signals = log_status(run)
    actual = sorted(file.name for file in run.iterdir() if file.is_file())
    expected_files = ARTIFACTS[family]
    if family == "T3" and row["strategy"] == "T3-0":
        expected_files = tuple(x for x in expected_files if x != "adapted_checkpoint.pt")
    row["status"] = (
        "complete_plotting_error" if result and origin != "history_only_candidate" and
        "plotting_error_logged" in signals else "complete" if origin == "cached_metrics" and result else
        "complete_metrics_recovered" if result and origin != "history_only_candidate" else
        "failed_logged" if "failure_logged" in signals else "partial")
    status = {**{k: row[k] for k in ("experiment_id", "family", "status", "run_dir", "study",
                                     "fold", "setting", "target", "training_seed", "strategy",
                                     "support_seed", "support_mode", "shots", "metric_origin")},
              "present_files": " | ".join(actual),
              "missing_expected_files": " | ".join(sorted(set(expected_files) - set(actual))),
              "notes": " | ".join(notes + signals)}
    return row, status, predictions, paired, hist


def run_key(row):
    return tuple(row.get(key) for key in ("fold", "training_seed", "support_mode", "support_seed",
                                          "shots", "strategy"))


def schedule_for(plan_path, notes):
    setup = cached_json(plan_path, "plan.json", notes)
    folds = read_file(plan_path / "experiment_manifest.tsv", notes)
    shots = read_file(plan_path / "few_shot_eligibility.tsv", notes)
    fold_map = {row["fold"]: row for row in folds.to_dict("records")} if folds is not None and "fold" in folds else {}
    shot_map = {(row["fold"], row["support_mode"], integer(row["support_seed"]), integer(row["shots"])): row
                for row in shots.to_dict("records")} if shots is not None and {
                    "fold", "support_mode", "support_seed", "shots", "feasible"} <= set(shots) else {}
    return setup, fold_map, shot_map


def planned_status(plan_path, setup, folds, shots, completed_keys, notes):
    rows = []
    plan_only = "input" in setup and setup["input"] is None
    for seed in setup.get("model", {}).get("seeds", []):
        expected = [dict(fold=key, setting=fold.get("setting"), target=fold.get("target"),
                         family=str(fold.get("setting"))[:2], training_seed=seed) for key, fold in folds.items()]
        for (key, mode, support_seed, k), shot in shots.items():
            for strategy in STRATEGIES if k else ("T3-0",):
                expected.append(dict(fold=key, setting=shot.get("setting"), target=shot.get("target"),
                                     family="T3", support_mode=mode, support_seed=support_seed,
                                     shots=k, strategy=strategy, training_seed=seed,
                                     infeasible=str(shot["feasible"]).lower() != "true", reason=shot.get("reason")))
        for row in expected:
            if run_key(row) in completed_keys:
                continue
            infeasible = row.pop("infeasible", False)
            status = "ineligible" if infeasible else "metadata_plan_only" if plan_only else "planned_no_cache"
            rows.append(dict(**row, study=str(plan_path), status=status,
                             experiment_id=stable_id([str(plan_path), list(run_key(row))]),
                             notes=row.get("reason") if infeasible else "No matching run cache found"))
    excluded = read_file(plan_path / "excluded_domains.tsv", notes)
    if excluded is not None and {"setting", "target", "endpoint_setting", "reason"} <= set(excluded):
        for row in excluded.to_dict("records"):
            rows.append(dict(**row, study=str(plan_path), family=row["setting"][:2], status="ineligible",
                             experiment_id=stable_id([str(plan_path), row["setting"], row["target"],
                                                      row["endpoint_setting"]]), notes=row["reason"]))
    return rows


def paired_diagnostics(row, frame, paired, peers):
    baselines = {}
    members = signature(frame)
    if paired is not None and members == signature(paired):
        a = frame.set_index("patient_key").probability
        b = paired.set_index("patient_key").probability.reindex(a.index)
        if np.allclose(a, b, atol=1e-7, rtol=1e-6):
            for name, column in (("zero", "zero_shot_probability"), ("target_only", "target_only_probability")):
                if column in paired:
                    try:
                        baselines[name] = validated_predictions(paired, column)
                    except (KeyError, ValueError, TypeError):
                        continue
    for name, strategy, k in (("zero", "T3-0", 0), ("target_only", "T3-4", row["shots"])):
        key = (row["study"], row["fold"], row["training_seed"], row["support_mode"],
               row["support_seed"], k, strategy)
        candidate = peers.get(key)
        if name not in baselines and candidate is not None and signature(candidate) == members:
            baselines[name] = candidate
    result = {}
    for name, baseline in baselines.items():
        control = score(baseline, row["threshold"])
        result[f"{name}_same_query"] = True
        for key in ("auprc", "auroc", "bce", "brier"):
            result[f"{name}_{key}"] = control[key]
            if control[key] is not None and row.get(key) is not None:
                result[f"delta_{key}_vs_{name}"] = row[key] - control[key]
        if name == "zero":
            ordered = baseline.set_index("patient_key").loc[frame.patient_key]
            was_wrong = (ordered.probability.to_numpy() >= row["threshold"]) != frame.label.to_numpy()
            now_wrong = (frame.probability.to_numpy() >= row["threshold"]) != frame.label.to_numpy()
            result.update(corrected=int((was_wrong & ~now_wrong).sum()),
                          introduced_errors=int((~was_wrong & now_wrong).sum()),
                          net_corrected=int(was_wrong.sum() - now_wrong.sum()))
    return result


def diagnostic_scores(row, frame):
    data = []
    for field in ("all", "cohort", "cancer_type"):
        if field != "all" and field not in frame:
            continue
        groups = [("all", frame)] if field == "all" else frame.groupby(field, dropna=False)
        for label, group in groups:
            valid = (group.probability.ge(row["threshold"]).astype(int) != group.label)
            high = (group.probability.ge(.9) | group.probability.le(.1)) & valid
            bins = np.minimum((group.probability.to_numpy() * 10).astype(int), 9)
            calibration = group.assign(bin=bins).groupby("bin").agg(
                n=("label", "size"), observed=("label", "mean"), predicted=("probability", "mean"))
            ece = (calibration.n * (calibration.observed - calibration.predicted).abs()).sum() / len(group)
            scores = score(group, row["threshold"])
            common = {key: row.get(key) for key in ("experiment_id", "family", "study", "target",
                       "setting", "strategy", "training_seed", "support_seed", "shots", "threshold")}
            summary = dict(**common, subgroup_field=field, subgroup=label, **scores,
                           high_confidence_false_positive=int((high & group.label.eq(0)).sum()),
                           high_confidence_false_negative=int((high & group.label.eq(1)).sum()),
                           mean_bag_probability_sd=group.bag_probability_sd.mean()
                           if "bag_probability_sd" in group else None, ece_10=float(ece))
            for key in ("corrected", "introduced_errors", "net_corrected"):
                if field == "all":
                    summary[key] = row.get(key)
            data.append(summary)
    return data


def tag_predictions(row, frame, model):
    metadata = {k: row.get(k) for k in ("experiment_id", "family", "study", "target", "partition",
                "setting", "endpoint_setting", "threshold", "training_seed", "support_seed",
                "support_mode", "strategy", "shots", "population_id")}
    return frame.assign(**metadata, model=model)


def comparable_baselines(row, frame, path, notes):
    cached = read_file(path / "baseline_predictions.tsv", notes)
    if cached is None or not {"model", "partition"} <= set(cached):
        return [], []
    target = cached[cached.partition.eq("target")]
    population = signature(frame)
    scores, predictions = [], []
    for name, group in target.groupby("model"):
        try:
            baseline = validated_predictions(group, "probability")
            if signature(baseline) != population:
                notes.append(f"{name} baseline evaluated on different patients or labels")
                continue
            predictions.append(tag_predictions(row, baseline, name))
            scores.append(dict(experiment_id=row["experiment_id"], family=row["family"],
                               study=row["study"], fold=row["fold"], target=row["target"],
                               setting=row["setting"], endpoint_setting=row["endpoint_setting"],
                               training_seed=row["training_seed"], population_id=population,
                               model=name, **score(baseline, row["threshold"])))
        except (ValueError, KeyError, TypeError):
            notes.append(f"{name} baseline patient predictions are invalid")
    if not scores:
        return [], []
    comparison = scores[0]
    common = {key: comparison[key] for key in ("experiment_id", "family", "study", "fold",
              "target", "setting", "endpoint_setting", "training_seed", "population_id")}
    scores.insert(0, dict(**common, model=row["architecture"], **score(frame, row["threshold"])))
    return scores, predictions


def gather(results_dirs, t0_dirs, *, infer_history=False):
    plans, found = discover([*results_dirs, *t0_dirs])
    cached, status, inventory, tables = [], [], [], {}
    messages = []
    schedules = {path: schedule_for(path, messages) for path in plans}
    seen = {path: set() for path in plans}
    for run in found:
        parent_plan = next((p for p in run.parents if p in schedules), None)
        _, folds, shots = schedules.get(parent_plan, ({}, {}, {}))
        inventory_start = len(inventory)
        try:
            observed = sorted(run.iterdir())
        except OSError:
            messages.append(f"{run} became unavailable during the snapshot")
            continue
        for item in observed:
            if not item.is_file():
                continue
            try:
                inventory.append(dict(experiment_id=stable_id(str(run)), path=str(item),
                                      bytes=item.stat().st_size))
            except OSError:
                continue
        try:
            payload = recovered_run(run, parent_plan, folds, shots, run in t0_dirs, infer_history)
        except (ValueError, OSError, KeyError, TypeError, OverflowError) as error:
            status.append(dict(experiment_id=stable_id(str(run)), run_dir=str(run),
                               status="partial", notes=f"Cache could not be validated: {error}"))
            continue
        if payload is None:
            if (run / "training_history.tsv").is_file():
                status.append(dict(experiment_id=stable_id(str(run)), run_dir=str(run),
                                   status="unidentified_cache",
                                   notes="History lacks task identity. Supply --t0-dir if it is S0."))
            continue
        row, audit, frame, paired, history = payload
        for entry in inventory[inventory_start:]:
            entry["family"] = row["family"]
        if parent_plan:
            seen[parent_plan].add(run_key(row))
        status.append(audit)
        cached.append(payload)
    domain_rows, contingency_rows = [], []
    for path, (setup, folds, shots) in schedules.items():
        status.extend(planned_status(path, setup, folds, shots, seen[path], messages))
        for name, tables_out in (("domain_eligibility.tsv", domain_rows),
                                 ("domain_contingency_tables.tsv", contingency_rows)):
            table = read_file(path / "domain_audit" / name, messages)
            if table is not None:
                tables_out.append(table.assign(study=str(path)))
    tables["domain_inventory"] = pd.concat(domain_rows, ignore_index=True) if domain_rows else []
    tables["domain_contingency_tables"] = pd.concat(contingency_rows, ignore_index=True) if contingency_rows else []

    peers = {}
    for row, _, frame, _, _ in cached:
        if row["family"] == "T3" and frame is not None:
            key = (row["study"], row["fold"], row["training_seed"], row["support_mode"],
                   row["support_seed"], row["shots"], row["strategy"])
            if key not in peers:
                peers[key] = frame
            else:
                peers[key] = None

    rows, predictions, diagnostics, baselines, histories = [], [], [], [], []
    for row, audit, frame, paired, hist in cached:
        if row["family"] == "T0" and hist is not None:
            histories.append(hist)
        if frame is not None:
            if row["family"] == "T3":
                row.update(paired_diagnostics(row, frame, paired, peers))
                if row["strategy"] != "T3-0" and not row.get("zero_same_query"):
                    audit["notes"] += " | No verified paired zero-shot patient predictions."
            predictions.append(tag_predictions(row, frame, row["strategy"] or row["architecture"]))
            diagnostics.extend(diagnostic_scores(row, frame))
            extra = []
            comparable, control_predictions = comparable_baselines(row, frame, Path(row["run_dir"]), extra)
            baselines.extend(comparable)
            predictions.extend(control_predictions)
            if extra:
                audit["notes"] += " | " + " | ".join(extra)
        rows.append(row)
    results = pd.DataFrame(rows)
    tables.update(experiment_status=status, domain_inventory=tables["domain_inventory"],
                  cache_file_inventory=inventory,
                  transfer_summary=results,
                  baseline_comparison=baselines, transfer_diagnostics=diagnostics,
                  transfer_patient_predictions=pd.concat(predictions, ignore_index=True) if predictions else [],
                  T0_history=pd.concat(histories, ignore_index=True) if histories else [])
    for family in ("T0", "T1", "T2", "T3"):
        tables[family + "_summary"] = results[results.family.eq(family)] if "family" in results else []
    return tables, messages


def complete_rows(frame):
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        return pd.DataFrame()
    return frame[frame.status.str.startswith("complete")].copy()


def seed_aggregate(frame):
    frame = complete_rows(frame)
    groups = ["study", "fold", "setting", "target", "endpoint_setting", "endpoint_status",
              "architecture", "population_id", "threshold"]
    rows = []
    if not frame.empty:
        frame["population_id"] = frame.population_id.fillna(frame.experiment_id)
        for key, group in frame.groupby(groups, dropna=False, sort=False):
            # Multiple copies of one seed and population cannot count as independent fits.
            group = group[~group.training_seed.duplicated(keep=False) | group.training_seed.isna()]
            row = dict(zip(groups, key))
            known_seeds = group.training_seed.dropna()
            row.update(completed_seeds=known_seeds.nunique(), recovered_runs=len(group),
                       seeds=",".join(map(str, sorted(known_seeds.unique()))),
                       patients=group.n.iloc[0] if len(group) else None)
            for name in (*SCORES, "source_auprc", "source_auroc", "source_minus_target_auprc",
                         "source_minus_target_auroc"):
                if name in group:
                    values = pd.to_numeric(group[name], errors="coerce")
                    row[f"{name}_mean"] = values.mean()
                    row[f"{name}_sd"] = values.std()
                    row[f"{name}_n"] = int(values.count())
            if len(group):
                rows.append(row)
    return rows


def adaptation_aggregate(frame):
    frame = complete_rows(frame)
    groups = ["study", "fold", "setting", "target", "endpoint_setting", "endpoint_status",
              "architecture", "support_mode", "strategy", "shots", "threshold"]
    rows = []
    if frame.empty:
        return rows
    frame = frame.dropna(subset=["training_seed", "support_seed", "population_id", "shots"])
    for key, group in frame.groupby(groups, dropna=False, sort=False):
        group = group[~group.duplicated(["training_seed", "support_seed"], keep=False)]
        if group.empty:
            continue
        row = dict(zip(groups, key))
        row.update(completed_seeds=group.training_seed.nunique(),
                   support_repetitions=group.support_seed.nunique(),
                   recovered_runs=len(group), query_populations=group.population_id.nunique(),
                   mean_query_patients=group.n.mean())
        cols = [name for name in (*SCORES, "delta_auprc_vs_zero", "delta_auroc_vs_zero",
                "delta_auprc_vs_target_only", "delta_auroc_vs_target_only",
                "delta_bce_vs_zero", "delta_brier_vs_zero", "net_corrected") if name in group]
        for name in cols:
            values = group.assign(metric=pd.to_numeric(group[name], errors="coerce"))
            reps = values.groupby("support_seed").metric.mean()
            seeds = values.groupby("training_seed").metric.mean()
            row[f"{name}_mean"] = reps.mean()
            row[f"{name}_sd_between_support"] = reps.std()
            row[f"{name}_sd_between_training"] = seeds.std()
            row[f"{name}_paired_or_scored_runs"] = int(values.metric.count())
        rows.append(row)
    return rows


def paired_source_rows(frame):
    frame = complete_rows(frame)
    if frame.empty:
        return []
    frame = frame[frame.family.isin(["T1", "T2"])].dropna(subset=["population_id", "training_seed"])
    comparisons = []
    groups = ["study", "target", "architecture", "population_id", "training_seed", "threshold"]
    for _, group in frame.groupby(groups, dropna=False):
        matched = []
        for _, variants in group.groupby("endpoint_setting", dropna=False):
            for a, b in (("T1-A", "T1-B"), ("T2-A", "T2-B")):
                left, right = variants[variants.setting.eq(a)], variants[variants.setting.eq(b)]
                if len(left) == len(right) == 1:
                    matched.append((left.iloc[0], right.iloc[0], f"{b} − {a}"))
        for _, variants in group.groupby("setting", dropna=False):
            left = variants[variants.endpoint_setting.eq("unrestricted") &
                            variants.endpoint_status.eq("heterogeneous_or_mismatched")]
            right = variants[variants.endpoint_setting.eq("matched") & variants.endpoint_status.eq("matched")]
            if len(left) == len(right) == 1:
                matched.append((left.iloc[0], right.iloc[0], "Matched − heterogeneous/mismatched"))
        for a, b, contrast in matched:
            row = dict(**{key: a[key] for key in groups}, family=a.family, comparison=contrast,
                       setting_left=a.setting, setting_right=b.setting,
                       endpoint_left=a.endpoint_setting, endpoint_right=b.endpoint_setting,
                       n=a.n, left_experiment=a.experiment_id, right_experiment=b.experiment_id)
            for key in ("auprc", "auroc"):
                if key in a and pd.notna(a[key]) and pd.notna(b[key]):
                    row[f"delta_{key}"] = b[key] - a[key]
            comparisons.append(row)
    return comparisons


def macro_curves(frame):
    frame = complete_rows(frame)
    if frame.empty:
        return []
    groups = ["study", "setting", "endpoint_setting", "architecture", "support_mode", "threshold"]
    rows = []
    frame = frame.dropna(subset=["training_seed", "support_seed", "population_id", "shots"])
    for keys, group in frame.groupby(groups, dropna=False):
        # Every strategy at a nonzero shot must share the same recorded query and repeat.
        case = ["target", "shots", "training_seed", "support_seed", "population_id"]
        covered = []
        for _, records in group.groupby(case, dropna=False):
            wanted = set(STRATEGIES if records.shots.iloc[0] else ("T3-0",))
            if len(records) == len(wanted) and set(records.strategy) == wanted:
                covered.append(records)
        if not covered:
            continue
        scored = pd.concat(covered)
        scores = [name for name in ("auprc", "auroc") if name in scored]
        per_repetition = scored.groupby(["target", "shots", "strategy", "support_seed"])[scores].mean()
        per_target = per_repetition.groupby(level=[0, 1, 2]).mean().reset_index()
        domain_sets = per_target.groupby("shots").target.apply(set)
        fixed = set.intersection(*domain_sets) if len(domain_sets) > 1 else set()
        for coverage, subset in (("available_domains", per_target),
                                 ("fixed_domains", per_target[per_target.target.isin(fixed)])):
            for (k, strategy), records in subset.groupby(["shots", "strategy"]):
                row = dict(**dict(zip(groups, keys)), coverage=coverage, shots=k, strategy=strategy,
                           domain_count=records.target.nunique(),
                           contributing_domains=" | ".join(sorted(records.target.unique())))
                for name in scores:
                    valid = records.dropna(subset=[name])
                    row[f"{name}_mean"] = valid[name].mean()
                    row[f"{name}_domain_count"] = valid.target.nunique()
                    row[f"{name}_domains"] = " | ".join(sorted(valid.target.unique()))
                rows.append(row)
    return rows


def fmt(value):
    return f"{value:.3f}" if isinstance(value, (int, float)) and math.isfinite(value) else "NA"


def diagnostic_report(tables, messages):
    status = Counter(row["status"] for row in tables["experiment_status"])
    lines = ["# Cached transfer diagnostic report", "", "## Recovery coverage", "",
             "| Cache status | Records |", "| --- | ---: |"]
    lines.extend(f"| {key} | {value:,} |" for key, value in sorted(status.items()))
    if not status:
        lines.append("| No cache or plan records discovered | 0 |")
    lines += ["", "The status table separates evaluation completion from optional plotting. "
              "Absent caches in a plan establish neither job failure nor completion. "
              "Live remote job status requires scheduler evidence.", "", "## T0 development validation", ""]
    t0 = tables["T0_summary"]
    if isinstance(t0, pd.DataFrame) and not t0.empty:
        for row in t0.to_dict("records"):
            if pd.notna(row.get("auprc")):
                label = "History-only candidate" if row["metric_origin"] == "history_only_candidate" else "Cached validation"
                lines.append(f"- {label}, seed {row.get('training_seed') or 'unavailable'}, epoch "
                             f"{row.get('best_epoch') or 'unavailable'}. AP {fmt(row.get('auprc'))}, AUROC "
                             f"{fmt(row.get('auroc'))}, prevalence {fmt(row.get('prevalence'))}. "
                             f"Cache `{row['run_dir']}`.")
    else:
        lines.append("No T0 validation metrics were recovered.")

    for family, label in (("T1", "cohort"), ("T2", "cancer")):
        lines += ["", f"## {family} target {label} performance", ""]
        records = pd.DataFrame(tables[f"{family}_aggregated"])
        if records.empty or "auprc_mean" not in records:
            lines.append("No target evaluation metrics were recovered.")
            continue
        for keys, group in records.dropna(subset=["auprc_mean"]).groupby(
                ["study", "setting", "endpoint_setting", "endpoint_status"], dropna=False):
            extremes = group.sort_values("auprc_mean")
            for descriptor, row in (("lowest", extremes.iloc[0]), ("highest", extremes.iloc[-1])):
                lines.append(f"- {keys[1]} / {keys[2]} / {keys[3]} ({keys[0]}), {descriptor} observed AP "
                             f"{fmt(row.auprc_mean)} for {row.target} (prevalence "
                             f"{fmt(row.get('prevalence_mean'))}, {row.completed_seeds} known seeds).")
    contrast = pd.DataFrame(tables["paired_source_comparisons"])
    lines += ["", "Cross-cohort and cross-cancer scores describe different held-out populations. "
              "A raw difference between their aggregate scores does not establish that one transfer "
              "task is easier.", "", "### Paired endpoint comparison", ""]
    if not contrast.empty and "delta_auprc" in contrast:
        matched = contrast[contrast.comparison.eq("Matched − heterogeneous/mismatched")]
    else:
        matched = pd.DataFrame()
    if matched.empty:
        lines.append("No endpoint comparison had verified identical target patients and labels.")
    else:
        for keys, group in matched.groupby(["study", "setting"], dropna=False):
            lines.append(f"- {keys[1]} ({keys[0]}) had {len(group)} paired model runs across "
                         f"{group.target.nunique()} target domains. Mean observed AP change "
                         f"{fmt(group.delta_auprc.mean())}. The comparison is descriptive.")

    lines += ["", "## T3 adaptation", ""]
    shots = pd.DataFrame(tables["T3_aggregated"])
    if shots.empty:
        lines.append("No verified paired query results support a comparison of classifier-only, "
                     "encoder fine-tuning, or source pretraining against target-only learning.")
    else:
        for row in shots.to_dict("records"):
            if not row["shots"] or row["strategy"] == "T3-4":
                continue
            lines.append(f"- {row['setting']} / {row['endpoint_setting']} / {row['target']} / "
                         f"{row['support_mode']} / {row['shots']} shots / {row['strategy']}. "
                         f"Paired AP change vs zero-shot {fmt(row.get('delta_auprc_vs_zero_mean'))} "
                         f"and vs target-only {fmt(row.get('delta_auprc_vs_target_only_mean'))}.")
        lines.append("Negative paired changes are descriptive evidence of possible negative transfer. "
                     "Compare strategies within the same fold, endpoint, shot count and query patients.")

    lines += ["", "## Error and calibration diagnostics", ""]
    diagnostics = pd.DataFrame(tables["transfer_diagnostics"])
    if diagnostics.empty:
        lines.append("Patient probabilities were unavailable or could not be confirmed complete. "
                     "ROC, PR, calibration, Brier score, high-confidence error and bag-variability "
                     "analyses remain unavailable for those runs.")
    else:
        diagnostic = diagnostics[diagnostics.subgroup_field.isin(["cohort", "cancer_type"])].copy()
        diagnostic["high_confidence_errors"] = (diagnostic.high_confidence_false_positive
                                                 + diagnostic.high_confidence_false_negative)
        diagnostic = diagnostic[diagnostic.high_confidence_errors.gt(0)]
        if diagnostic.empty:
            lines.append("No high-confidence subgroup errors were recorded in the recovered predictions.")
        else:
            for key, group in diagnostic.groupby(["subgroup_field", "subgroup"], dropna=False):
                lines.append(f"- {key[0]} {key[1]} had high-confidence errors in "
                             f"{group.experiment_id.nunique()} cached runs. Counts are per run and "
                             "can involve the same patient across seeds.")
        lines.append("The diagnostics table reports per-run calibration and bag variability. "
                     "Calibration estimates for small target domains are unstable.")

    lines += ["", "## Interpretation", "",
              "These records can motivate paired experiments on recalibration, class balance, "
              "covariates or representation adaptation. Attention MIL, MoE or shared/private models "
              "require direct comparisons before prioritising them on performance. Differences in "
              "endpoint, case mix and measurement preclude causal conclusions."]
    if messages:
        lines += ["", "## Read warnings", "", *[f"- {message}" for message in messages]]
    return "\n".join(lines) + "\n"


def aggregate_tables(tables):
    for family in ("T1", "T2"):
        tables[f"{family}_aggregated"] = seed_aggregate(tables[f"{family}_summary"])
    tables["T3_aggregated"] = adaptation_aggregate(tables["T3_summary"])
    tables["T3_macro_curves"] = macro_curves(tables["T3_summary"])
    tables["paired_source_comparisons"] = paired_source_rows(tables["transfer_summary"])
    return tables


def recover(results_dirs, output, t0_dirs=(), scheduler_status=None):
    roots = [Path(p).resolve() for p in results_dirs]
    t0 = {Path(p).resolve() for p in t0_dirs}
    if any(not path.is_dir() for path in [*roots, *t0]):
        raise ValueError("Each cache location must be an existing directory")
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Choose a new summary directory: {output}")
    tables, messages = gather(roots, t0)
    if scheduler_status is not None:
        evidence = tsv(scheduler_status)
        for item in evidence.to_dict("records"):
            path = str(Path(item["run_dir"]).resolve())
            state = str(item["state"]).strip().lower()
            if state not in {"running", "failed"}:
                continue
            row = next((row for row in tables["experiment_status"] if row.get("run_dir") == path), None)
            if row is None:
                tables["experiment_status"].append(dict(experiment_id=stable_id(path), run_dir=path,
                    status=state if state == "running" else "failed_logged", notes="Supplied scheduler status"))
            elif not row["status"].startswith("complete"):
                row["status"] = state if state == "running" else "failed_logged"
                row["notes"] += " | Supplied scheduler status."
    aggregate_tables(tables)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".recovery-", dir=output.parent) as scratch:
        staged = Path(scratch) / "summary"
        staged.mkdir()
        for name, records in tables.items():
            write_table(staged, name, records)
        (staged / "transfer_diagnostic_report.md").write_text(diagnostic_report(tables, messages))
        (staged / "README.md").write_text(
            "# Cached result recovery\n\n"
            "This snapshot reads cached metrics, histories, predictions and manifests. Patient scores "
            "use average precision, fixed saved thresholds (default 0.5), and undefined values as NA. "
            "The Brier score is the mean squared error of saved probabilities. Seed SD uses sample SD. "
            "In T3, support repetitions and training seeds are reported separately. A baseline comparison "
            "requires a validated identical patient and label set. Macro curves show contributing domains.\n\n"
            "Use experiment_status.tsv for observed caches, planned slots and exclusions. A candidate "
            "history has per-epoch development validation metrics and may lack seed or checkpoint provenance. "
            "Use a new destination for another snapshot while experiments are running.\n")
        (staged / "recovery_manifest.json").write_text(json.dumps(
            dict(results_dirs=list(map(str, roots)), t0_dirs=sorted(map(str, t0)),
                 scheduler_status=str(scheduler_status) if scheduler_status else None,
                 files=sorted(p.name for p in staged.iterdir())), indent=2) + "\n")
        staged.rename(output)
    return Counter(row["status"] for row in tables["experiment_status"])
