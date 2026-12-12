import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, roc_auc_score


def metrics(labels, probabilities, threshold=0.5):
    y, p = np.asarray(labels), np.asarray(probabilities)
    pred = p >= threshold
    tn, fp, fn, tp = (int(x) for x in confusion_matrix(y, pred, labels=[0, 1]).ravel())
    nr, r = tn + fp, tp + fn
    sens, spec = (tp / r if r else None), (tn / nr if nr else None)
    clipped = np.clip(p.astype(float), 1e-15, 1 - 1e-15)
    return dict(n=len(y), R=r, NR=nr, prevalence=float(y.mean()),
                no_skill_ap=float(y.mean()),
                auprc=float(average_precision_score(y, p)) if r else None,
                auroc=float(roc_auc_score(y, p)) if r and nr else None,
                macro_f1=float(f1_score(y, pred, average="macro", labels=[0, 1],
                                        zero_division=0)) if r and nr else None,
                balanced_accuracy=(sens + spec) / 2 if r and nr else None,
                bce=float(-np.mean(y * np.log(clipped) + (1 - y) * np.log1p(-clipped))),
                accuracy=float((pred == y).mean()), sensitivity=sens, specificity=spec,
                tn=tn, fp=fp, fn=fn, tp=tp)
