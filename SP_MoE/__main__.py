import argparse
import errno
import hashlib
from importlib.metadata import version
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

from .data.dataset import ExpressionSource, Patients, audit
from .data.feature_selection import select_hvgs
from .data.splits import assign
from .evaluation.metrics import metrics
from .evaluation.predict import predict, subgroup_metrics
from .models.s0 import S0
from .training.trainer import train


PREPARATION_VERSION = 1
UNSPECIFIED_PROVENANCE = "Source normalization provenance was not supplied."


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def preparation_inputs(args):
    expression = args.input.resolve()
    stat = expression.stat()
    return {
        "version": PREPARATION_VERSION,
        "expression": {
            "path": str(expression), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns,
            "ctime_ns": stat.st_ctime_ns, "device": stat.st_dev, "inode": stat.st_ino,
        },
        "config_sha256": sha256(args.config),
        "manifest": [str(args.manifest.resolve()), sha256(args.manifest)] if args.manifest else None,
        "split": [str(args.split.resolve()), sha256(args.split)] if args.split else None,
        "provenance": args.provenance,
    }


def prepare(args):
    inputs = preparation_inputs(args) if args.input.is_file() else None
    with ExpressionSource(args.input.resolve()) as source:
        prepare_from_source(args, source, args.output, inputs)


def prepare_from_source(args, source, output, inputs):
    start = time.perf_counter()
    config = yaml.safe_load(args.config.read_text())
    positive = ("n_hvg", "epochs", "cells_per_bag", "eval_cells_per_bag",
                "eval_bags", "patients_per_batch", "hidden_dim", "embedding_dim",
                "subgroup_min_per_class")
    for key in positive:
        if type(config[key]) is not int or config[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if config["sampling"] not in {"uniform", "sample_balanced"}:
        raise ValueError("sampling must be uniform or sample_balanced")
    samples = source.samples(args.manifest)
    report = audit(samples)
    samples, split = assign(samples, report["inconsistent_response_patients"],
                            config["split_seed"], config["validation_fraction"], args.split)
    report.update(split=split, sample_manifest=str(args.manifest.resolve()) if args.manifest else None,
                  sample_manifest_sha256=sha256(args.manifest) if args.manifest else None,
                  source_split=str(args.split.resolve()) if args.split else None,
                  source_split_sha256=sha256(args.split) if args.split else None,
                  expression_root=str(source.path),
                  expression_mode="combined_h5ad" if source.combined else "sample_folder",
                  provenance=args.provenance)
    report["partitions"] = {part: dict(samples=len(group), cells=int(group.n_cells.sum()),
                                        patients=group.patient_key.nunique(),
                                        sample_response=group.response.value_counts().to_dict(),
                                        patient_response=(group.drop_duplicates("patient_key")
                                                          .response.value_counts().to_dict()
                                                          if part != "excluded" else {}))
                            for part, group in samples.groupby("partition")}
    training = samples[samples.partition == "train"]
    genes, metadata = select_hvgs(training, source, config["n_hvg"])
    if inputs is not None and preparation_inputs(args) != inputs:
        raise ValueError("Preparation inputs changed while fitting HVGs")
    metadata.update(provenance=args.provenance, expression_scale="natural-log1p normalized X",
                    expression_scale_verified_by_s0=False,
                    elapsed_seconds=time.perf_counter() - start,
                    training_patients=training.patient_key.nunique())
    report["genes"] = metadata["n_input_genes"]
    if inputs is not None:
        report["preparation_inputs"] = inputs
    output.mkdir(parents=True)
    samples.to_csv(output / "split_manifest.tsv", sep="\t", index=False)
    genes.to_csv(output / "selected_hvgs.tsv", sep="\t", index=False)
    metadata["split_sha256"] = sha256(output / "split_manifest.tsv")
    metadata["hvgs_sha256"] = sha256(output / "selected_hvgs.tsv")
    write_json(output / "feature_selection_metadata.json", metadata)
    write_json(output / "data_audit.json", report)
    shutil.copyfile(args.config, output / "config.yaml")


def verify_preparation(path, inputs):
    try:
        report = json.loads((path / "data_audit.json").read_text())
        config_hash = sha256(path / "config.yaml")
    except FileNotFoundError as error:
        raise ValueError(f"Incomplete preparation at {path}. Choose a new --prepared directory.") from error
    if (report.get("preparation_inputs") != inputs or config_hash != inputs["config_sha256"]):
        raise ValueError(f"Preparation at {path} does not match the current inputs. "
                         "Choose a new --prepared directory or use the original input options.")


def train_direct(args):
    inputs = preparation_inputs(args)
    cache_key = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
    path = (args.prepared or args.output.parent / ".prepared" / cache_key).resolve()
    output = args.output.resolve()
    if path == output or path.is_relative_to(output) or output.is_relative_to(path):
        raise ValueError("The preparation and run output directories must be separate")
    if output.exists():
        raise FileExistsError(f"Run output already exists: {output}")

    with ExpressionSource(args.input.resolve()) as expression:
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            print(f"Preparing patient split and training-only HVGs in {path}", flush=True)
            with tempfile.TemporaryDirectory(prefix=".preparing-", dir=path.parent) as scratch:
                staged = Path(scratch) / "prepared"
                prepare_from_source(args, expression, staged, inputs)
                try:
                    staged.rename(path)
                except OSError as error:
                    # Another process may have published the same preparation.
                    if error.errno not in {errno.EEXIST, errno.ENOTEMPTY} or not path.is_dir():
                        raise
        else:
            print(f"Reusing prepared patient split and HVGs from {path}", flush=True)
        verify_preparation(path, inputs)
        config = yaml.safe_load((path / "config.yaml").read_text())
        run_from_source(args, path, config, expression)


def save_evaluation(model, validation, config, device, output):
    predictions, embeddings, bag_probs = predict(model, validation, config, device)
    predictions.to_csv(output / "patient_predictions.tsv", sep="\t", index=False)
    np.savez_compressed(output / "patient_embeddings.npz", embeddings=embeddings,
                        patient_keys=predictions.patient_key.to_numpy(dtype=str),
                        bag_probabilities=bag_probs)
    subgroup_metrics(predictions, config["subgroup_min_per_class"]).to_csv(
        output / "subgroup_metrics.tsv", sep="\t", index=False)
    return metrics(predictions.label, predictions.probability)


def run(args):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if args.command == "train" and args.input is not None:
        train_direct(args)
        return
    source = args.prepared
    config = yaml.safe_load((source / "config.yaml").read_text())
    report = json.loads((source / "data_audit.json").read_text())
    with ExpressionSource(report["expression_root"]) as expression:
        run_from_source(args, source, config, expression)


def run_from_source(args, source, config, expression):
    hvg_meta = json.loads((source / "feature_selection_metadata.json").read_text())
    for name, key in (("split_manifest.tsv", "split_sha256"),
                      ("selected_hvgs.tsv", "hvgs_sha256")):
        if sha256(source / name) != hvg_meta[key]:
            raise ValueError(f"Prepared input has changed: {name}")
    partitions = pd.read_csv(source / "split_manifest.tsv", sep="\t", dtype=str,
                             keep_default_na=False)
    partitions["n_cells"] = partitions.n_cells.astype(int)
    genes = pd.read_csv(source / "selected_hvgs.tsv", sep="\t", dtype={"gene": str}).gene.tolist()
    if len(genes) != config["n_hvg"]:
        raise ValueError("Prepared HVG count differs from the model configuration")
    validation = Patients(partitions[partitions.partition == "validation"], expression, genes)
    split_hash = hvg_meta["split_sha256"]
    device = torch.device(args.device)
    args.output.mkdir(parents=True)
    if args.command == "evaluate":
        checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
        if (checkpoint["config"] != config or checkpoint["genes"] != genes
                or checkpoint["split_sha256"] != split_hash):
            raise ValueError("Checkpoint configuration, split, or gene order differs from prepared data")
        model = S0(config).to(device)
        model.load_state_dict(checkpoint["model"])
        scores = save_evaluation(model, validation, config, device, args.output)
        write_json(args.output / "metrics.json", dict(partition="development_validation", **scores))
        return

    training = Patients(partitions[partitions.partition == "train"], expression, genes)
    output = args.output
    logging.basicConfig(filename=output / "training.log", level=logging.INFO,
                        format="%(asctime)s %(message)s")
    for name in ("config.yaml", "data_audit.json", "split_manifest.tsv",
                 "selected_hvgs.tsv", "feature_selection_metadata.json"):
        shutil.copyfile(source / name, output / name)
    resources = train(training, validation, config, args.seed, device, output, genes, split_hash)
    checkpoint = torch.load(output / "best_checkpoint.pt", map_location=device, weights_only=True)
    model = S0(config).to(device)
    model.load_state_dict(checkpoint["model"])
    scores = save_evaluation(model, validation, config, device, output)
    write_json(output / "metrics.json", dict(partition="development_validation", seed=args.seed,
                                            best_epoch=checkpoint["epoch"],
                                            environment={name: version(name) for name in
                                                         ("anndata", "scipy", "torch", "numpy",
                                                          "pandas", "scikit-learn")},
                                            **scores, **resources))


def summarize(args):
    rows = [json.loads((path / "metrics.json").read_text()) for path in args.runs]
    frame = pd.DataFrame(rows).set_index("seed").sort_index()
    if not frame.index.is_unique:
        raise ValueError("Summary requires distinct training seeds")
    for name in ("split_manifest.tsv", "selected_hvgs.tsv"):
        if len({sha256(path / name) for path in args.runs}) != 1:
            raise ValueError(f"Runs differ in {name}")
    frame = frame.select_dtypes(include="number")
    frame.loc["mean"] = frame.mean()
    frame.loc["sd"] = frame.drop(index="mean").std(ddof=1)
    frame.to_csv(args.output, sep="\t")


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    cmd = commands.add_parser("prepare")
    for name in ("config", "output"):
        cmd.add_argument(f"--{name}", type=Path, required=True)
    cmd.add_argument("--input", "--root", dest="input", type=Path, required=True,
                     help="Combined H5AD file or directory of one H5AD per sample")
    cmd.add_argument("--manifest", type=Path,
                     help="Optional sample TSV. Required for folder inputs lacking .obs metadata")
    cmd.add_argument("--split", type=Path)
    cmd.add_argument("--provenance", required=True,
                     help="Source and evidence that sparse X is natural-log1p normalized")
    for name in ("train", "evaluate"):
        cmd = commands.add_parser(name)
        cmd.add_argument("--prepared", type=Path, required=name == "evaluate",
                         help="Prepared input directory, or a cache location with train --input")
        cmd.add_argument("--output", type=Path, required=True)
        cmd.add_argument("--device", default="cpu")
        if name == "train":
            cmd.add_argument("--seed", type=int, required=True)
            cmd.add_argument("--input", type=Path, help="Combined H5AD to prepare and train on")
            cmd.add_argument("--config", type=Path, help="Training YAML for --input (default: s0.yaml)")
            cmd.add_argument("--manifest", type=Path, help="Optional sample subset TSV for --input")
            cmd.add_argument("--split", type=Path, help="Optional historical split TSV for --input")
            cmd.add_argument("--provenance", help="Expression preprocessing history for --input")
        else:
            cmd.add_argument("--checkpoint", type=Path, required=True)
    cmd = commands.add_parser("summarize")
    cmd.add_argument("runs", type=Path, nargs="+")
    cmd.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "train":
        if args.input is not None:
            if not args.input.is_file() or args.input.suffix.lower() != ".h5ad":
                parser.error("train --input requires a combined .h5ad file")
            args.config = args.config or Path("s0.yaml")
            args.provenance = args.provenance or UNSPECIFIED_PROVENANCE
        elif args.prepared is None:
            parser.error("train requires --input or --prepared")
        elif any((args.config, args.manifest, args.split, args.provenance)):
            parser.error("--config, --manifest, --split and --provenance require train --input")
    {"prepare": prepare, "train": run, "evaluate": run, "summarize": summarize}[args.command](args)


if __name__ == "__main__":
    main()
