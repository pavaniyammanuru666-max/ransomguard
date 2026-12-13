"""Probability calibration and risk levels.

Terms (keep these separate in your report):
  model prediction : ransomware / benign (score above or below a threshold)
  model confidence : calibrated probability produced here
  risk level       : Low / Medium / High / Critical, from validation data
  verified status  : unknown - only a malware analyst or lab can confirm it
"""
import numpy as np
from sklearn.linear_model import LogisticRegression

LEVELS = ["Low", "Medium", "High", "Critical"]
# Share of benign validation files allowed to reach each level (false alarms).
FPR_TARGETS = {"Medium": 0.05, "High": 0.01, "Critical": 0.001}


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fit_calibrator(raw_scores, y_true):
    """Platt scaling: a small logistic regression on the model's logit score."""
    lr = LogisticRegression(C=1e6, max_iter=1000)
    lr.fit(logit(raw_scores).reshape(-1, 1), y_true)
    return {"a": float(lr.coef_[0][0]), "b": float(lr.intercept_[0])}


def apply_calibrator(raw_scores, calibrator):
    z = calibrator["a"] * logit(raw_scores) + calibrator["b"]
    return 1.0 / (1.0 + np.exp(-z))


def risk_thresholds(calibrated_benign_scores):
    """Score that only `fpr` of benign validation files reach or exceed."""
    return {level: float(np.quantile(calibrated_benign_scores, 1 - fpr))
            for level, fpr in FPR_TARGETS.items()}


def risk_levels(scores, thresholds):
    scores = np.asarray(scores)
    return np.select(
        [scores >= thresholds["Critical"], scores >= thresholds["High"],
         scores >= thresholds["Medium"]],
        ["Critical", "High", "Medium"], default="Low")
