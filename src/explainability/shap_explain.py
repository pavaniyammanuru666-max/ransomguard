"""SHAP values for XGBoost using the library's built-in TreeSHAP.

Booster.predict(..., pred_contribs=True) returns exact SHAP values for tree
models. Values are in log-odds units: positive pushes toward ransomware,
negative pushes toward benign. The last column is the model's base value.
"""
import numpy as np
import xgboost as xgb


def shap_values(booster, X, trees_used):
    contributions = booster.predict(xgb.DMatrix(X), pred_contribs=True,
                                    iteration_range=(0, trees_used))
    return contributions[:, :-1], contributions[:, -1]


def top_contributors(values, names, k=10):
    """Top k features pushing toward ransomware and toward benign for one file."""
    order = np.argsort(values)
    toward_benign = [(names[i], float(values[i])) for i in order[:k] if values[i] < 0]
    toward_ransom = [(names[i], float(values[i])) for i in order[::-1][:k] if values[i] > 0]
    return toward_ransom, toward_benign
