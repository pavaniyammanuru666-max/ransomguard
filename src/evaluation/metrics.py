"""Evaluation metrics used for every model, so comparisons are fair."""
import numpy as np
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score,
                             roc_auc_score, roc_curve)


def compute_metrics(y_true, proba, threshold=0.5):
    """y_true: 0/1 array. proba: predicted probability of ransomware."""
    y_true = np.asarray(y_true)
    proba = np.asarray(proba)
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()

    fpr_curve, tpr_curve, _ = roc_curve(y_true, proba)
    recall_at_1pct = float(tpr_curve[fpr_curve <= 0.01].max())

    return {
        "threshold": threshold,
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "pr_auc": float(average_precision_score(y_true, proba)),
        "false_positive_rate": float(fp / (fp + tn)) if (fp + tn) else 0.0,
        "recall_at_1pct_fpr": recall_at_1pct,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "n_ransomware": int(y_true.sum()),
        "n_benign": int((y_true == 0).sum()),
    }
