import json

import numpy as np
import pandas as pd
import torch

from ..data.dataset import AUDIT_COLUMNS
from ..data.sampling import bag_rng, collate
from .metrics import metrics


@torch.inference_mode()
def predict(model, patients, config, device):
    model.eval()
    records, embedding_rows, bag_rows = [], [], []
    for key, rows in patients.groups.items():
        bags = [patients.bag(key, bag_rng(config["eval_seed"], key, i),
                             config["eval_cells_per_bag"], config["sampling"])
                for i in range(config["eval_bags"])]
        cells, mask, labels = collate(bags, device)
        logits, embeddings = model(cells, mask)
        probabilities = logits.sigmoid().cpu().numpy()
        probability = float(probabilities.mean(dtype=np.float64))
        record = dict(patient_key=key, patient_id=rows[0].patient_id,
                      sample_ids=json.dumps([row.sample_id for row in rows]),
                      n_cells=sum(row.n_cells for row in rows), label=int(labels[0]),
                      probability=probability, prediction=int(probability >= config.get("threshold", 0.5)),
                      bag_probability_sd=float(probabilities.std(dtype=np.float64)))
        for col in AUDIT_COLUMNS:
            record[col] = " | ".join(sorted({getattr(row, col) for row in rows}))
        records.append(record)
        embedding_rows.append(embeddings.mean(0).cpu().numpy())
        bag_rows.append(probabilities)
    return pd.DataFrame(records), np.stack(embedding_rows), np.stack(bag_rows)


def subgroup_metrics(predictions, minimum, threshold=0.5):
    rows = []
    for column in ("cancer_type", "cohort", "drug_type", "response_definition"):
        for category, group in predictions.groupby(column):
            measures = metrics(group.label, group.probability, threshold)
            r, nr = measures["R"], measures["NR"]
            flag = "single_class" if not min(r, nr) else (
                "low_class_counts" if min(r, nr) < minimum else "descriptive")
            rows.append(dict(field=column, group=category, flag=flag, **measures))
    return pd.DataFrame(rows)
