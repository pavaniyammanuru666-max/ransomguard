"""Prints Random Forest and XGBoost validation results side by side."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
files = {"Random Forest": "rf_baseline_validation.json",
         "XGBoost": "xgb_validation.json"}
results = {}
for name, filename in files.items():
    path = ROOT / "reports" / filename
    if path.exists():
        results[name] = json.loads(path.read_text())
    else:
        print(f"Missing {filename} - train {name} first.")

rows = ["pr_auc", "roc_auc", "precision", "recall", "f1",
        "false_positive_rate", "recall_at_1pct_fpr", "tp", "fp", "fn", "tn",
        "train_seconds", "predict_seconds_total"]
print("\n%-24s" % "Metric (validation)" + "".join("%-16s" % n for n in results))
for key in rows:
    line = "%-24s" % key
    for result in results.values():
        value = result.get(key)
        line += "%-16s" % (round(value, 4) if isinstance(value, float) else value)
    print(line)