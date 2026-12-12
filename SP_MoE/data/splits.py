import numpy as np
import pandas as pd


def cancer_proportional_validation(samples, seed, fraction):
    if not 0 < fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")
    patients = samples.groupby("patient_key", sort=True).agg(
        cancer=("cancer_type", lambda values: " | ".join(sorted(set(values)))),
        response=("response", "first"),
        cohort=("cohort", "first"), patient_id=("patient_id", "first"))
    patients = patients.sort_values(["cohort", "patient_id"])
    n_validation = min(max(round(len(patients) * fraction), 1), len(patients) - 1)
    if min(n_validation, len(patients) - n_validation) < 2 or (
        patients.response.value_counts().reindex(["R", "NR"], fill_value=0) < 2
    ).any():
        raise ValueError("Both folds need two or more patients and both response classes")

    rng = np.random.default_rng(seed)
    groups = patients.groupby(["cancer", "response"], sort=True)
    sizes = groups.size()
    ideal = sizes * n_validation / len(patients)
    quotas = ideal.astype(int)
    largest = (ideal - quotas).sort_values(ascending=False, kind="stable").index
    quotas.loc[largest[:n_validation - quotas.sum()]] += 1
    validation = set()
    for stratum, group in groups:
        validation.update(rng.permutation(group.index)[:quotas[stratum]])

    # When possible preserve cancer quotas while ensuring both folds have R and NR.
    for validation_fold in (True, False):
        fold = validation if validation_fold else set(patients.index) - validation
        other = set(patients.index) - fold
        present = set(patients.loc[sorted(fold), "response"])
        if len(present) == 2:
            continue
        outgoing = sorted(fold)
        incoming = sorted(key for key in other if patients.at[key, "response"] not in present)
        outgoing = rng.permutation(outgoing)
        incoming = rng.permutation(incoming)
        remove, add = next(((left, right) for left in outgoing for right in incoming
                            if patients.at[left, "cancer"] == patients.at[right, "cancer"]),
                           (outgoing[0], incoming[0]))
        if validation_fold:
            validation.remove(remove)
            validation.add(add)
        else:
            validation.remove(add)
            validation.add(remove)
    return validation


def assign(samples, excluded, seed, fraction, existing=None):
    samples = samples.copy()
    samples["partition"] = ""
    method = "patient_grouped_cancer_proportional"
    overlap = []
    if existing:
        manifest = pd.read_csv(existing, sep="\t", dtype=str, keep_default_na=False)
        keys = ["cohort", "sample_id"]
        if manifest.duplicated(keys).any() or not manifest.partition.isin(
            ["train", "validation", "test"]
        ).all():
            raise ValueError("Invalid existing split manifest")
        if set(map(tuple, manifest[keys].to_numpy())) != set(map(tuple, samples[keys].to_numpy())):
            raise ValueError("Existing split and sample manifest must cover the same sample keys")
        samples = samples.drop(columns="partition").merge(
            manifest[keys + ["partition"]], on=keys, validate="one_to_one")
        overlap = list(samples.groupby("patient_key").partition.nunique().loc[lambda x: x > 1].index)
        test_patients = set(samples.loc[samples.partition == "test", "patient_key"])
        if test_patients.intersection(overlap):
            raise ValueError("Existing test partition overlaps development patients")
        if not overlap:
            method = "reused_existing"
    samples.loc[samples.patient_key.isin(excluded), "partition"] = "excluded"
    if method == "patient_grouped_cancer_proportional":
        development = ~samples.partition.isin(["test", "excluded"])
        validation = cancer_proportional_validation(samples.loc[development], seed, fraction)
        samples.loc[development, "partition"] = "train"
        samples.loc[development & samples.patient_key.isin(validation), "partition"] = "validation"
    development = samples[samples.partition.isin(["train", "validation"])]
    for name in ("train", "validation"):
        if development.loc[development.partition == name, "response"].nunique() != 2:
            raise ValueError(f"{name} requires both response classes")
    if samples.groupby("patient_key").partition.nunique().gt(1).any():
        raise ValueError("A patient appears in more than one partition")
    cancer_counts = {}
    raw = development.groupby(["partition", "patient_key"]).cancer_type.agg(
        lambda values: " | ".join(sorted(set(values))))
    for partition, group in raw.groupby(level="partition"):
        cancer_counts[partition] = group.value_counts().to_dict()
    return samples, {"method": method, "existing_overlap": overlap, "split_seed": seed,
                     "cancer_patient_counts": cancer_counts}
