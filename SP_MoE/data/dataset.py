from contextlib import contextmanager
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

AUDIT_COLUMNS = ["cancer_type", "cohort", "drug_type", "tissue", "platform",
                 "response_definition"]
REQUIRED = {"cohort", "patient_id", "sample_id", "response", "file", "n_cells"}


def load_manifest(path):
    samples = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    if not REQUIRED.issubset(samples) or samples[list(REQUIRED)].eq("").any().any():
        raise ValueError(f"Manifest requires populated columns {sorted(REQUIRED)}")
    if not samples.response.isin(["R", "NR"]).all():
        raise ValueError("Expected response labels R or NR")
    if samples.duplicated(["cohort", "sample_id"]).any() or samples.file.duplicated().any():
        raise ValueError("Sample keys and expression paths must be unique")
    samples["n_cells"] = samples.n_cells.astype(int)
    if (samples.n_cells <= 0).any():
        raise ValueError("Each sample needs at least one cell")
    samples["patient_key"] = [f"{len(c)}:{c}{p}" for c, p in
                              zip(samples.cohort, samples.patient_id)]
    for name in AUDIT_COLUMNS:
        if name not in samples:
            samples[name] = "unknown"
        samples[name] = samples[name].replace("", "unknown")
    return samples.sort_values(["patient_key", "sample_id"]).reset_index(drop=True)


def audit(samples):
    groups = samples.groupby("patient_key")
    counts = groups.size()
    conflicting = groups.response.nunique().loc[lambda x: x > 1].index
    clean = samples.loc[~samples.patient_key.isin(conflicting)]
    return dict(cells=int(samples.n_cells.sum()), samples=len(samples),
                patients=len(counts), cohorts=samples.cohort.nunique(),
                cancer_types=samples.cancer_type.nunique(),
                sample_response=samples.response.value_counts().to_dict(),
                patient_response=clean.drop_duplicates("patient_key").response.value_counts().to_dict(),
                multiple_sample_patients=counts[counts > 1].to_dict(),
                inconsistent_response_patients=list(conflicting))


@contextmanager
def open_sample(root, row):
    path = Path(root) / row.file
    data = ad.read_h5ad(path, backed="r")
    try:
        if data.n_obs != row.n_cells or not data.var_names.is_unique:
            raise ValueError(f"Cell count or gene vocabulary mismatch in {path}")
        if getattr(data.X, "format", None) not in {"csr", "csc"}:
            raise ValueError(f"Expected sparse X in {path}")
        yield data
    finally:
        data.file.close()


class Patients:
    def __init__(self, samples, root, genes):
        self.groups = {key: list(group.itertuples(index=False))
                       for key, group in samples.groupby("patient_key")}
        self.root = root
        self.genes = pd.Index(genes)

    def bag(self, key, rng, budget, policy):
        from .sampling import select_cells

        rows = self.groups[key]
        selected = select_cells([row.n_cells for row in rows], rng, budget, policy)
        chunks = []
        for row, indices in zip(rows, selected):
            if not len(indices):
                continue
            with open_sample(self.root, row) as data:
                columns = data.var_names.get_indexer(self.genes)
                if (columns < 0).any():
                    raise ValueError(f"Missing selected genes in {row.file}")
                matrix = data.X[indices, :][:, columns]
                chunks.append(matrix.toarray().astype(np.float32, copy=False))
        return np.concatenate(chunks), float(rows[0].response == "R")
