import argparse
import hashlib
from importlib.metadata import version
import json
import logging
import os
from pathlib import Path
import shutil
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


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def prepare(args):
    with ExpressionSource(args.input.resolve()) as source:
        prepare_from_source(args, source)


def prepare_from_source(args, source):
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
    metadata.update(provenance=args.provenance, expression_scale="natural-log1p normalized X",
                    elapsed_seconds=time.perf_counter() - start,
                    training_patients=training.patient_key.nunique())
    report["genes"] = metadata["n_input_genes"]
    args.output.mkdir(parents=True)
    samples.to_csv(args.output / "split_manifest.tsv", sep="\t", index=False)
    genes.to_csv(args.output / "selected_hvgs.tsv", sep="\t", index=False)
    metadata["split_sha256"] = sha256(args.output / "split_manifest.tsv")
    metadata["hvgs_sha256"] = sha256(args.output / "selected_hvgs.tsv")
    write_json(args.output / "feature_selection_metadata.json", metadata)
    write_json(args.output / "data_audit.json", report)
    shutil.copyfile(args.config, args.output / "config.yaml")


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
        cmd.add_argument("--prepared", type=Path, required=True)
        cmd.add_argument("--output", type=Path, required=True)
        cmd.add_argument("--device", default="cpu")
        if name == "train":
            cmd.add_argument("--seed", type=int, required=True)
        else:
            cmd.add_argument("--checkpoint", type=Path, required=True)
    cmd = commands.add_parser("summarize")
    cmd.add_argument("runs", type=Path, nargs="+")
    cmd.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    {"prepare": prepare, "train": run, "evaluate": run, "summarize": summarize}[args.command](args)


if __name__ == "__main__":
    main()
