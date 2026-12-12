"""Patient identity reconciliation and metadata-only domain auditing."""
import hashlib

import pandas as pd


DIMENSIONS = [
    ("cohort", "response"), ("cancer_type", "response"),
    ("cancer_type", "cohort", "response"), ("cancer_type", "drug_type", "response"),
    ("cancer_type", "response_definition", "response"),
    ("cohort", "platform", "response_definition"),
]


def identify(samples):
    samples = samples.copy()
    samples["local_patient_key"] = samples.patient_key
    if "global_patient_id" not in samples:
        samples["global_patient_id"] = ""
    keys = samples.global_patient_id.fillna("").str.strip()
    linked = samples.loc[keys.ne(""), ["local_patient_key"]].assign(global_id=keys[keys.ne("")])
    if linked.groupby("local_patient_key").global_id.nunique().gt(1).any():
        raise ValueError("A cohort-qualified patient maps to multiple global_patient_id values")
    ids = samples.local_patient_key.map(linked.drop_duplicates("local_patient_key").set_index(
        "local_patient_key").global_id).fillna("")
    samples["global_patient_id"] = ids
    samples["patient_key"] = ["global:" + g if g else "local:" + k
                              for g, k in zip(ids, samples.local_patient_key)]
    conflicts = samples.groupby("patient_key").response.nunique().loc[lambda x: x > 1].index
    samples["eligible_patient"] = ~samples.patient_key.isin(conflicts)
    return samples.sort_values(["patient_key", "cohort", "sample_id"]).reset_index(drop=True)


def labels(samples):
    return samples.drop_duplicates("patient_key").set_index("patient_key").response


def counts(samples):
    response = labels(samples)
    return {label: int(response.eq(label).sum()) for label in ("R", "NR")}


def values(frame, column):
    return set(frame[column]) - {"", "unknown"}


def audit(samples, output, config):
    output.mkdir(parents=True)
    tables = []
    for columns in DIMENSIONS:
        for keys, group in samples.groupby(list(columns), sort=True):
            tables.append(dict(table=" × ".join(columns), **dict(zip(columns, keys)),
                               samples=len(group), patients=group.patient_key.nunique(),
                               eligible_patients=group.loc[group.eligible_patient].patient_key.nunique(),
                               cells=int(group.n_cells.sum())))
    pd.DataFrame(tables).to_csv(output / "domain_contingency_tables.tsv", sep="\t", index=False)

    rows = []
    for axis in ("cohort", "cancer_type"):
        for domain, group in samples.groupby(axis):
            clean = group[group.eligible_patient]
            tally = counts(clean)
            n = sum(tally.values())
            rows.append(dict(axis=axis, target=domain, patients=n, **tally,
                             prevalence=tally["R"] / n if n else None, samples=len(group),
                             cells=int(group.n_cells.sum()),
                             small=min(tally.values()) < config["small_domain_per_class"],
                             single_class=min(tally.values()) == 0,
                             target_eligible=(n > 0 and min(tally.values()) >= config["min_target_per_class"]
                                              and domain != "unknown"),
                             **{name: " | ".join(sorted(set(group[name])))
                                for name in ("cohort", "cancer_type", "drug_type", "platform",
                                             "response_definition")}))
    pd.DataFrame(rows).to_csv(output / "domain_eligibility.tsv", sep="\t", index=False)

    identity = samples.groupby("patient_key").agg(
        cohort_count=("cohort", "nunique"), cancer_count=("cancer_type", "nunique"),
        labels=("response", lambda x: " | ".join(sorted(set(x)))),
        eligibility=("eligible_patient", "all"))
    identity = identity.loc[(identity.cohort_count > 1) | (identity.cancer_count > 1)
                            | ~identity.eligibility]
    identity.to_csv(output / "linked_or_ambiguous_patients.tsv", sep="\t")
    collisions = samples.groupby("patient_id").cohort.nunique()
    collisions[collisions.gt(1)].to_csv(output / "reused_local_ids.tsv", sep="\t")
    return rows


def fold_id(setting, endpoint, target):
    digest = hashlib.sha256(target.encode()).hexdigest()[:12]
    return f"{setting}-{endpoint}-{digest}"
