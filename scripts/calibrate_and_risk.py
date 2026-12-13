"""Calibrates XGBoost scores and sets risk levels from VALIDATION data.

Reads : data/processed/win64_features.npz, models/xgb_model.json
Writes: models/risk_config.json, reports/risk_levels.json
The test weeks are used here only to REPORT how reliable the scores are;
nothing is tuned on them.
"""
import hashlib
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import xgboost as xgb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.risk.risk import (LEVELS, apply_calibrator, fit_calibrator,
                           risk_levels, risk_thresholds)

data = np.load(ROOT / "data" / "processed" / "win64_features.npz")
X, y, split = data["X"], data["y_class"], data["split"]
model_path = ROOT / "models" / "xgb_model.json"
trees = json.loads((ROOT / "reports" / "xgb_validation.json").read_text())["trees_used"]

booster = xgb.Booster()
booster.load_model(str(model_path))


def raw_scores(rows):
    return booster.predict(xgb.DMatrix(X[rows]), iteration_range=(0, trees))


val = (split == "val") & (y != 2)
test = (split == "test") & (y != 2)
other = (split == "test") & (y == 2)

raw_val = raw_scores(val)
calibrator = fit_calibrator(raw_val, y[val])
cal_val = apply_calibrator(raw_val, calibrator)
thresholds = risk_thresholds(cal_val[y[val] == 0])
print("Calibration: a = %.3f, b = %.3f" % (calibrator["a"], calibrator["b"]))
print("Risk thresholds (calibrated score):")
for level, t in thresholds.items():
    print(f"  {level:9s} >= {t:.4f}")

cal_test = apply_calibrator(raw_scores(test), calibrator)
cal_other = apply_calibrator(raw_scores(other), calibrator)

print("\nRisk levels: how many files of each kind land in each level")
table = {}
for title, scores, labels in (("VALIDATION", cal_val, y[val]), ("TEST", cal_test, y[test])):
    lv = risk_levels(scores, thresholds)
    print(f"\n{title}")
    print("%-10s %10s %12s %22s" % ("level", "benign", "ransomware", "ransomware share"))
    table[title] = {}
    for level in LEVELS:
        b = int(((lv == level) & (labels == 0)).sum())
        r = int(((lv == level) & (labels == 1)).sum())
        share = r / (b + r) if (b + r) else 0.0
        table[title][level] = {"benign": b, "ransomware": r}
        print("%-10s %10d %12d %21.1f%%" % (level, b, r, 100 * share))
lv_other = risk_levels(cal_other, thresholds)
table["TEST_other_malware"] = {l: int((lv_other == l).sum()) for l in LEVELS}
print("\nTEST other malware by level:", table["TEST_other_malware"])

print("\nReliability on TEST (reporting only): predicted vs observed ransomware rate")
edges = [0, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0001]
print("%-14s %8s %14s %14s" % ("score bin", "files", "mean predicted", "observed rate"))
for lo, hi in zip(edges[:-1], edges[1:]):
    m = (cal_test >= lo) & (cal_test < hi)
    if m.sum():
        print("%-14s %8d %14.3f %14.3f" % (f"{lo:.2f}-{min(hi, 1):.2f}", m.sum(),
                                          cal_test[m].mean(), y[test][m].mean()))
brier = float(np.mean((cal_test - y[test]) ** 2))
print("Brier score on test (lower is better): %.5f" % brier)

version = hashlib.sha256(model_path.read_bytes()).hexdigest()[:12]
config = {"model_version": f"xgb-{version}", "trained_trees": trees,
          "created": str(date.today()), "calibrator": calibrator,
          "risk_thresholds": thresholds, "fpr_targets": {"Medium": 0.05,
          "High": 0.01, "Critical": 0.001}}
(ROOT / "models" / "risk_config.json").write_text(json.dumps(config, indent=2))
(ROOT / "reports" / "risk_levels.json").write_text(json.dumps(table, indent=2))
print("\nSaved models/risk_config.json and reports/risk_levels.json")
