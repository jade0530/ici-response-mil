"""Patient-level transfer scoring, diagnostics, and feature controls."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ..evaluation.metrics import metrics
from ..evaluation.predict import predict, subgroup_metrics


METADATA = {
    "B1-clinical": ["cancer_type", "drug_type", "response_definition", "tissue"],
    "B1-technical": ["platform", "cohort"],
}


def score(frame, options):
    y = frame.label.to_numpy()
    p = frame.probability.to_numpy()
    measures = metrics(y, p, options["threshold"])
    measures["auprc_minus_prevalence"] = (measures["auprc"] - measures["prevalence"]
                                         if measures["auprc"] is not None else None)
    measures["mean_bag_probability_sd"] = (float(frame.bag_probability_sd.mean())
                                            if "bag_probability_sd" in frame else None)
    minimum = min(measures["R"], measures["NR"])
    measures["stability"] = ("single_class" if not minimum else
                             "low_class_counts" if minimum < options["small_domain_per_class"]
                             else "descriptive")
    reps = options["bootstrap_reps"]
    if reps and minimum >= options["small_domain_per_class"]:
        rng = np.random.default_rng(options["bootstrap_seed"])
        groups = [np.flatnonzero(y == label) for label in (0, 1)]
        ap, auc = [], []
        for _ in range(reps):
            idx = np.concatenate([rng.choice(g, len(g), replace=True) for g in groups])
            ap.append(average_precision_score(y[idx], p[idx]))
            auc.append(roc_auc_score(y[idx], p[idx]))
        for name, draws in (("auprc", ap), ("auroc", auc)):
            low, high = np.quantile(draws, [0.025, 0.975])
            measures[f"{name}_ci_low"] = float(low)
            measures[f"{name}_ci_high"] = float(high)
    return measures


def save_predictions(model, patients, config, options, device, output, prefix):
    frame, embeddings, bags = predict(model, patients, config, device)
    frame.to_csv(output / f"{prefix}_predictions.tsv", sep="\t", index=False)
    np.savez_compressed(output / f"{prefix}_embeddings.npz", embeddings=embeddings,
                        patient_keys=frame.patient_key.to_numpy(dtype=str), bag_probabilities=bags)
    subgroup_metrics(frame, options["small_domain_per_class"], options["threshold"]).to_csv(
        output / f"{prefix}_subgroup_metrics.tsv", sep="\t", index=False, na_rep="NA")
    return frame, embeddings


def pseudobulk(patients):
    features = []
    for rows in patients.groups.values():
        total = np.zeros(len(patients.genes), dtype=np.float64)
        n_cells = 0
        for row in rows:
            with patients.source.sample(row) as data:
                columns = data.var_names.get_indexer(patients.genes)
                if (columns < 0).any():
                    raise ValueError(f"Selected genes missing in {row.file}")
                for start in range(0, data.n_obs, 512):
                    chunk = data.read(slice(start, start + 512), columns)
                    total += np.asarray(chunk.sum(0, dtype=np.float64)).ravel()
                n_cells += data.n_obs
        features.append(total / n_cells)
    return np.stack(features)


def patient_metadata(patients):
    records = []
    for key, rows in patients.groups.items():
        row = dict(patient_key=key, label=int(rows[0].response == "R"))
        for field in {field for fields in METADATA.values() for field in fields}:
            row[field] = " | ".join(sorted({getattr(s, field) for s in rows}))
        records.append(row)
    return pd.DataFrame(records)


def baselines(training, validation, target, options, output):
    train = patient_metadata(training)
    splits = {"source_validation": patient_metadata(validation), "target": patient_metadata(target)}
    probabilities = {split: {"B0": np.full(len(frame), train.label.mean())}
                     for split, frame in splits.items()}
    unseen = []
    for name, columns in METADATA.items():
        encoder = ColumnTransformer([("categories", OneHotEncoder(handle_unknown="ignore"), columns)])
        estimator = make_pipeline(encoder, LogisticRegression(max_iter=1000))
        estimator.fit(train, train.label)
        for split, frame in splits.items():
            probabilities[split][name] = estimator.predict_proba(frame)[:, 1]
            for field in columns:
                absent = ~frame[field].isin(train[field])
                unseen.append(dict(model=name, partition=split, field=field,
                                   patients_with_unseen_value=int(absent.sum()),
                                   unseen_values=" | ".join(sorted(set(frame.loc[absent, field])))))
    pd.DataFrame(unseen).to_csv(output / "baseline_unseen_categories.tsv", sep="\t", index=False)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(pseudobulk(training), train.label)
    for split, patients in (("source_validation", validation), ("target", target)):
        probabilities[split]["B2"] = model.predict_proba(pseudobulk(patients))[:, 1]

    measures, predictions = [], []
    for split, frame in splits.items():
        for baseline, p in probabilities[split].items():
            records = frame.assign(partition=split, model=baseline, probability=p,
                                   prediction=(p >= options["threshold"]).astype(int))
            predictions.append(records)
            measures.append(dict(partition=split, model=baseline, **score(records, options)))
    pd.concat(predictions).to_csv(output / "baseline_predictions.tsv", sep="\t", index=False)
    return measures


def probes(train_frame, train_x, val_frame, val_x, target_frame, target_x, output):
    results = []
    for field in ("cancer_type", "cohort", "drug_type", "platform", "label"):
        seen = set(train_frame[field]) - {"unknown"}
        if len(seen) < 2:
            continue
        include = train_frame[field].isin(seen)
        estimator = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        estimator.fit(train_x[include], train_frame.loc[include, field])
        for partition, frame, x in (("source_validation", val_frame, val_x),
                                    ("target_seen_labels_only", target_frame, target_x)):
            include = frame[field].isin(seen)
            n = int(include.sum())
            results.append(dict(field=field, partition=partition, evaluated=n,
                                skipped_unseen_or_unknown=len(frame) - n,
                                accuracy=float(estimator.score(x[include], frame.loc[include, field]))
                                if n else None))
    if results:
        pd.DataFrame(results).to_csv(output / "representation_probes.tsv", sep="\t", index=False)
