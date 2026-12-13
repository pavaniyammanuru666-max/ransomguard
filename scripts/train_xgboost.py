"""Trains the XGBoost model and evaluates it on the VALIDATION weeks.

The test weeks are deliberately NOT used here; they are kept for one final
evaluation after the model is chosen.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluation.metrics import compute_metrics

data = np.load(ROOT / "data" / "processed" / "win64_features.npz")
X, y, split = data["X"], data["y_class"], data["split"]

use = y != 2                      # benign (0) vs ransomware (1) only
fit = use & (split == "fit")
val = use & (split == "val")
n_ransom, n_benign = int(y[fit].sum()), int((y[fit] == 0).sum())
print(f"Fit rows: {int(fit.sum()):,} (ransomware: {n_ransom:,})")
print(f"Val rows: {int(val.sum()):,} (ransomware: {int(y[val].sum()):,})")

model = XGBClassifier(
    n_estimators=1000,            # upper limit; early stopping picks the real number
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.5,
    scale_pos_weight=n_benign / n_ransom,   # ransomware is rare, so weight it up
    tree_method="hist",
    eval_metric="aucpr",
    early_stopping_rounds=50,     # stop when validation PR-AUC stops improving
    n_jobs=-1,
    random_state=42,
)

start = time.time()
model.fit(X[fit], y[fit], eval_set=[(X[val], y[val])], verbose=50)
train_seconds = time.time() - start

start = time.time()
proba = model.predict_proba(X[val])[:, 1]
predict_seconds = time.time() - start

result = compute_metrics(y[val], proba)
result["trees_used"] = int(model.best_iteration + 1)
result["train_seconds"] = round(train_seconds, 1)
result["predict_seconds_total"] = round(predict_seconds, 2)

(ROOT / "models").mkdir(exist_ok=True)
(ROOT / "reports").mkdir(exist_ok=True)
model.save_model(str(ROOT / "models" / "xgb_model.json"))   # JSON, not pickle: safer to load
with open(ROOT / "reports" / "xgb_validation.json", "w") as f:
    json.dump(result, f, indent=2)

print("\nXGBoost - validation results")
for key, value in result.items():
    print(f"  {key}: {value}")