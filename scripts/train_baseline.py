"""Trains a Random Forest baseline and evaluates it on the VALIDATION weeks.

The test weeks are deliberately NOT used here; they are kept for the final
comparison of all models.
"""
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluation.metrics import compute_metrics

data = np.load(ROOT / "data" / "processed" / "win64_features.npz")
X, y, split = data["X"], data["y_class"], data["split"]

use = y != 2                                   # train/validate on benign vs ransomware only
fit = use & (split == "fit")
val = use & (split == "val")
print("Fit rows:", int(fit.sum()), "(ransomware:", int(y[fit].sum()), ")")
print("Val rows:", int(val.sum()), "(ransomware:", int(y[val].sum()), ")")

model = RandomForestClassifier(
    n_estimators=300,
    class_weight="balanced_subsample",   # ransomware is rare, so weight it up
    n_jobs=-1,
    random_state=42,
)

start = time.time()
model.fit(X[fit], y[fit])
train_seconds = time.time() - start

start = time.time()
proba = model.predict_proba(X[val])[:, 1]
predict_seconds = time.time() - start

result = compute_metrics(y[val], proba)
result["train_seconds"] = round(train_seconds, 1)
result["predict_seconds_total"] = round(predict_seconds, 2)

(ROOT / "models").mkdir(exist_ok=True)
(ROOT / "reports").mkdir(exist_ok=True)
joblib.dump(model, ROOT / "models" / "rf_baseline.joblib")
with open(ROOT / "reports" / "rf_baseline_validation.json", "w") as f:
    json.dump(result, f, indent=2)

print("\nRandom Forest - validation results")
for key, value in result.items():
    print(f"  {key}: {value}")
