"""Adapt the Tumor_pre export and optional cohort-qualified historical split."""
import argparse
import json
from pathlib import Path

import pandas as pd


def read_split(path, table, allow_subset):
    old = json.loads(path.read_text())
    mapping = {"train": "train", "val": "validation", "test": "test"}
    rows = pd.DataFrame([dict(row, partition=mapping[key]) for key in mapping
                         for row in old.get(key, [])])
    if not table.sample_id.is_unique or not rows.sample_id.is_unique:
        raise ValueError("Historical sample IDs must map one-to-one")
    matched = table.merge(rows, on="sample_id", how="inner", validate="one_to_one")
    if len(matched) != len(rows):
        raise ValueError("Historical split contains samples outside this export")
    if len(matched) != len(table) and not allow_subset:
        raise ValueError("Split covers a subset. Review coverage before enabling --allow-subset")
    if not (matched.patient_key == matched.cohort + "::" + matched.patient_id).all():
        raise ValueError("Historical patient keys must use cohort::patient_id")
    if not matched.label.eq(matched.response).all():
        raise ValueError("Response labels differ between historical split and current export")
    return matched


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample_table", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--historical-split", type=Path)
    parser.add_argument("--split-output", type=Path)
    parser.add_argument("--allow-subset", action="store_true")
    args = parser.parse_args()
    if bool(args.historical_split) != bool(args.split_output):
        parser.error("--historical-split and --split-output must be used together")
    paths = [args.output, args.split_output] if args.split_output else [args.output]
    if any(path.exists() for path in paths) or len(set(p.resolve() for p in paths)) != len(paths):
        parser.error("Output paths must be distinct and new")
    table = pd.read_csv(args.sample_table, dtype=str, keep_default_na=False)
    if not (table.Tissue.eq("Tumor") & table.ICI_phase.eq("pre")).all():
        raise ValueError("Expected an exclusively pretreatment tumour sample table")
    keys = {"dataset_id": "cohort", "Cancer type": "cancer_type",
            "ICI treatment type": "drug_type", "Response definition": "response_definition",
            "Response": "response", "Tissue": "tissue", "Technology": "platform"}
    table = table.rename(columns=keys)
    suffix = ".metadata.csv"
    if not table._metadata_file.str.endswith(suffix).all():
        raise ValueError("Expected per-sample metadata paths")
    table["file"] = table._metadata_file.str.removesuffix(suffix) + ".h5ad"
    columns = ["cohort", "patient_id", "sample_id", "response", "file", "n_cells",
               "cancer_type", "drug_type", "response_definition", "tissue"]
    if "platform" in table:
        columns.append("platform")
    if args.historical_split:
        table = read_split(args.historical_split, table, args.allow_subset)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as handle:
        table[columns].to_csv(handle, sep="\t", index=False)
    if args.split_output:
        args.split_output.parent.mkdir(parents=True, exist_ok=True)
        with args.split_output.open("x") as handle:
            table[["cohort", "sample_id", "partition"]].to_csv(handle, sep="\t", index=False)


if __name__ == "__main__":
    main()
