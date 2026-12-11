import pandas as pd
from sklearn.model_selection import train_test_split


def assign(samples, excluded, seed, fraction, existing=None):
    samples = samples.copy()
    samples["partition"] = ""
    method = "patient_grouped_stratified"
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
    if method == "patient_grouped_stratified":
        development = ~samples.partition.isin(["test", "excluded"])
        patients = samples.loc[development].drop_duplicates("patient_key")
        train, _ = train_test_split(patients.patient_key, test_size=fraction,
                                    random_state=seed, stratify=patients.response)
        samples.loc[development, "partition"] = "validation"
        samples.loc[development & samples.patient_key.isin(train), "partition"] = "train"
    development = samples[samples.partition.isin(["train", "validation"])]
    for name in ("train", "validation"):
        if development.loc[development.partition == name, "response"].nunique() != 2:
            raise ValueError(f"{name} requires both response classes")
    return samples, {"method": method, "existing_overlap": overlap, "split_seed": seed}
