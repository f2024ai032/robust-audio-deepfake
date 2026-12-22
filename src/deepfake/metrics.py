import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score, roc_curve

from . import config as C


def compute_metrics(y_true, p_fake, threshold: float = C.DECISION_THRESHOLD) -> dict:
    """EER (the standard metric for spoof detection), AUC, and threshold-based scores. 1 = fake."""
    y = np.asarray(y_true).astype(int)
    p = np.asarray(p_fake, dtype=float)
    pred = (p >= threshold).astype(int)
    fpr, tpr, _ = roc_curve(y, p)
    fnr = 1 - tpr
    i = int(np.nanargmin(np.abs(fnr - fpr)))
    return {"accuracy": float(accuracy_score(y, pred)),
            "precision": float(precision_score(y, pred, average="macro", zero_division=0)),
            "recall": float(recall_score(y, pred, average="macro", zero_division=0)),
            "f1": float(f1_score(y, pred, average="macro", zero_division=0)),
            "eer": float((fpr[i] + fnr[i]) / 2), "auc": float(roc_auc_score(y, p))}
