from contextlib import contextmanager
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

AUDIT_COLUMNS = ["cancer_type", "cohort", "drug_type", "tissue", "platform",
                 "response_definition"]
REQUIRED = {"cohort", "patient_id", "sample_id", "response", "file", "n_cells"}


def load_manifest(path):
    samples = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    return validate_samples(samples)


def validate_samples(samples, combined=False):
    if samples.empty or not REQUIRED.issubset(samples) or samples[list(REQUIRED)].eq("").any().any():
        raise ValueError(f"Manifest requires populated columns {sorted(REQUIRED)}")
    if not samples.response.isin(["R", "NR"]).all():
        raise ValueError("Expected response labels R or NR")
    if samples.duplicated(["cohort", "sample_id"]).any() or (not combined and samples.file.duplicated().any()):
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


OBS_FIELDS = {
    "cohort": ("dataset_id", "cohort"),
    "patient_id": ("patient_id",),
    "sample_id": ("sample_id",),
    "response": ("Response", "response"),
    "cancer_type": ("Cancer type", "cancer_type"),
    "drug_type": ("ICI treatment type", "drug_type"),
    "tissue": ("Tissue", "tissue"),
    "platform": ("Technology", "platform", "technology"),
    "response_definition": ("Response definition", "response_definition"),
    "phase": ("ICI_phase", "ici_phase"),
    "global_patient_id": ("global_patient_id",),
}


def obs_metadata(obs):
    fields = {}
    for name, aliases in OBS_FIELDS.items():
        column = next((alias for alias in aliases if alias in obs), None)
        if column:
            fields[name] = obs[column].astype("string").fillna("").str.strip()
        elif name in {"cohort", "sample_id", "patient_id", "response", "cancer_type"}:
            raise ValueError(f"H5AD .obs needs {name}. Accepted columns: {aliases}")
    frame = pd.DataFrame(fields).reset_index(drop=True)
    frame["response"] = frame.response.str.upper().replace(
        {"RESPONSE": "R", "NON-RESPONSE": "NR", "NONRESPONSE": "NR"})
    # Apply the existing Tumor/pre eligibility rules when these annotations exist.
    eligible = pd.Series(True, index=frame.index)
    if "tissue" in frame:
        eligible &= frame.tissue.str.lower().isin(["tumor", "tumour"])
    if "phase" in frame:
        eligible &= frame.phase.str.lower().eq("pre")
    return frame.loc[eligible].drop(columns="phase", errors="ignore")


def sample_records(frame, file):
    result = []
    indices = {}
    for key, cells in frame.groupby(["cohort", "sample_id"], sort=False):
        metadata = cells.drop_duplicates()
        if len(metadata) != 1:
            raise ValueError(f"Inconsistent cell metadata for sample {key} in {file}")
        result.append(dict(metadata.iloc[0], file=file, n_cells=len(cells)))
        indices[key] = cells.index.to_numpy()
    return result, indices


class SampleMatrix:
    def __init__(self, data, rows=None):
        self.var_names = data.var_names
        self.matrix = data.X
        if not self.var_names.is_unique or getattr(self.matrix, "format", None) not in {"csr", "csc"}:
            raise ValueError("Expected sparse X with unique gene names")
        self.rows = rows
        self.n_obs = data.n_obs if rows is None else len(rows)

    def read(self, indices, columns):
        if self.rows is not None:
            indices = self.rows[indices]
        return self.matrix[indices, :][:, columns]


class ExpressionSource:
    def __init__(self, path):
        self.path = Path(path)
        self.combined = self.path.is_file()
        self.data = None
        if not self.combined and not self.path.is_dir():
            raise ValueError(f"Expression input does not exist: {self.path}")

    def __enter__(self):
        if self.combined:
            self.data = ad.read_h5ad(self.path, backed="r")
            try:
                self.records, self.indices = sample_records(obs_metadata(self.data.obs),
                                                             self.path.name)
            except BaseException:
                self.data.file.close()
                raise
        return self

    def __exit__(self, *_):
        if self.data is not None:
            self.data.file.close()

    def samples(self, manifest=None):
        if manifest:
            samples = validate_samples(pd.read_csv(manifest, sep="\t", dtype=str,
                                                   keep_default_na=False), self.combined)
            if not self.combined:
                return samples
            discovered = validate_samples(pd.DataFrame(self.records), combined=True)
            fields = ["cohort", "sample_id", "patient_id", "response", "n_cells"]
            joined = samples[fields].merge(discovered[fields], on=fields, how="inner")
            if len(joined) != len(samples):
                raise ValueError("Manifest identities, labels, or eligible cell counts differ from H5AD")
            return discovered.merge(samples[["cohort", "sample_id"]],
                                    on=["cohort", "sample_id"], validate="one_to_one")
        if self.combined:
            return validate_samples(pd.DataFrame(self.records), combined=True)
        records = []
        for path in sorted(self.path.rglob("*.h5ad")):
            data = ad.read_h5ad(path, backed="r")
            try:
                file = str(path.relative_to(self.path))
                sidecar = path.with_suffix(".metadata.csv")
                if sidecar.is_file():
                    metadata = pd.read_csv(sidecar, dtype=str, keep_default_na=False)
                    if len(metadata) != 1:
                        raise ValueError(f"Expected one sample row in {sidecar}")
                    if "n_cells" in metadata and int(metadata.n_cells.iloc[0]) != data.n_obs:
                        raise ValueError(f"Cell count mismatch in {sidecar}")
                    records.extend(dict(row, file=file, n_cells=data.n_obs)
                                   for row in obs_metadata(metadata).to_dict("records"))
                else:
                    frame = obs_metadata(data.obs)
                    if frame.empty:
                        continue
                    rows, _ = sample_records(frame, file)
                    if len(rows) != 1 or len(frame) != data.n_obs:
                        raise ValueError(f"Expected one eligible sample per folder-mode file: {path}")
                    records.extend(rows)
            finally:
                data.file.close()
        return validate_samples(pd.DataFrame(records))

    @contextmanager
    def sample(self, row):
        if self.combined:
            key = (row.cohort, row.sample_id)
            if key not in self.indices:
                raise ValueError(f"Sample missing from combined H5AD: {key}")
            data = SampleMatrix(self.data, self.indices[key])
            if data.n_obs != row.n_cells:
                raise ValueError(f"Cell count mismatch for {key}")
            yield data
            return
        path = self.path / row.file
        data = ad.read_h5ad(path, backed="r")
        try:
            matrix = SampleMatrix(data)
            if matrix.n_obs != row.n_cells:
                raise ValueError(f"Cell count mismatch in {path}")
            yield matrix
        finally:
            data.file.close()


class Patients:
    def __init__(self, samples, root, genes):
        self.groups = {key: list(group.itertuples(index=False))
                       for key, group in samples.groupby("patient_key")}
        self.source = root if isinstance(root, ExpressionSource) else ExpressionSource(root)
        self.genes = pd.Index(genes)

    def bag(self, key, rng, budget, policy):
        from .sampling import select_cells

        rows = self.groups[key]
        selected = select_cells([row.n_cells for row in rows], rng, budget, policy)
        chunks = []
        for row, indices in zip(rows, selected):
            if not len(indices):
                continue
            with self.source.sample(row) as data:
                columns = data.var_names.get_indexer(self.genes)
                if (columns < 0).any():
                    raise ValueError(f"Missing selected genes in {row.file}")
                matrix = data.read(indices, columns)
                chunks.append(matrix.toarray().astype(np.float32, copy=False))
        return np.concatenate(chunks), float(rows[0].response == "R")
