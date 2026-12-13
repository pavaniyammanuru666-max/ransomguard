"""FINAL evaluation on the test weeks (run this ONCE).

1. Thresholds are chosen on the VALIDATION weeks only.
2. Both models are then scored on the TEST weeks with those thresholds.
3. Extra checks: other-malware false alarms and recall per ransomware family.
"""
import json
import sys
from pathlib import Path

import joblib
import matplotlib
import numpy as np
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import xgboost as xgb
from sklearn.metrics import precision_recall_curve, roc_curve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluation.metrics import compute_metrics

OUT = ROOT / "reports" / "test_results.json"
if OUT.exists() and "--force" not in sys.argv:
    sys.exit("The test weeks were already used (reports/test_results.json exists).\n"
             "Re-running them to tweak results is not allowed in a fair evaluation.\n"
             "Add --force only if you are repeating the run for a technical reason.")

data = np.load(ROOT / "data" / "processed" / "win64_features.npz")
X, y, split, sha = data["X"], data["y_class"], data["split"], data["sha256"]
val = (split == "val") & (y != 2)
test = (split == "test") & (y != 2)
other = (split == "test") & (y == 2)


def rf_proba(rows):
    model = joblib.load(ROOT / "models" / "rf_baseline.joblib")
    return model.predict_proba(X[rows])[:, 1]


def xgb_proba(rows):
    trees = json.loads((ROOT / "reports" / "xgb_validation.json").read_text())["trees_used"]
    booster = xgb.Booster()
    booster.load_model(str(ROOT / "models" / "xgb_model.json"))
    return booster.predict(xgb.DMatrix(X[rows]), iteration_range=(0, trees))


def pick_thresholds(y_val, p_val):
    precision, recall, thr = precision_recall_curve(y_val, p_val)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    best_f1 = float(thr[int(np.argmax(f1))])
    fpr, _, roc_thr = roc_curve(y_val, p_val)
    ok = np.where(fpr <= 0.01)[0]
    fpr1 = float(roc_thr[ok[-1]])
    return {"max_f1": best_f1, "fpr_1pct": min(fpr1, 1.0)}


# Which ransomware families exist in the training weeks? (stream the raw files)
from src.data.labels import assign_class, assign_split
family_of, seen_fit_families = {}, set()
for path in sorted((ROOT / "data" / "raw").rglob("*.jsonl")):
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if '"ransom"' not in line:
                continue
            row = json.loads(line)
            if assign_class(row) != 1:
                continue
            family = row.get("family") or "unknown"
            family_of[row["sha256"]] = family
            if assign_split(row.get("week_id")) in ("fit", "val"):
                seen_fit_families.add(family)

results, curves = {}, {}
for name, getter in (("Random Forest", rf_proba), ("XGBoost", xgb_proba)):
    thresholds = pick_thresholds(y[val], getter(val))
    p_test, p_other = getter(test), getter(other)
    entry = {"thresholds_from_validation": thresholds}
    for label, t in thresholds.items():
        metrics = compute_metrics(y[test], p_test, threshold=t)
        metrics["other_malware_flagged_as_ransomware"] = float((p_other >= t).mean())
        entry[label] = metrics
    # recall per family at the max-F1 threshold
    t = thresholds["max_f1"]
    per_family = {}
    for s, p in zip(sha[test][y[test] == 1], p_test[y[test] == 1]):
        fam = family_of.get(str(s), "unknown")
        d = per_family.setdefault(fam, {"n": 0, "detected": 0,
                                        "seen_in_training": fam in seen_fit_families})
        d["n"] += 1
        d["detected"] += int(p >= t)
    entry["per_family"] = per_family
    results[name] = entry
    curves[name] = precision_recall_curve(y[test], p_test)

OUT.write_text(json.dumps(results, indent=2))

plt.figure(figsize=(6, 4.5))
for name, (precision, recall, _) in curves.items():
    plt.plot(recall, precision, label=name)
plt.xlabel("Recall"); plt.ylabel("Precision"); plt.ylim(0, 1.02)
plt.title("Precision-recall curve on TEST weeks"); plt.legend(); plt.tight_layout()
plt.savefig(ROOT / "reports" / "pr_curve_test.png", dpi=150)

keys = ["pr_auc", "roc_auc", "precision", "recall", "f1", "false_positive_rate",
        "tp", "fp", "fn", "tn", "other_malware_flagged_as_ransomware"]
for label in ("max_f1", "fpr_1pct"):
    print(f"\n=== TEST results, threshold rule: {label} (threshold chosen on validation) ===")
    print("%-38s" % "metric" + "".join("%-16s" % n for n in results))
    print("%-38s" % "threshold" + "".join(
        "%-16s" % round(r["thresholds_from_validation"][label], 4) for r in results.values()))
    for k in keys:
        line = "%-38s" % k
        for r in results.values():
            v = r[label][k]
            line += "%-16s" % (round(v, 4) if isinstance(v, float) else v)
        print(line)

print("\n=== Recall per ransomware family (max_f1 threshold) ===")
for name, r in results.items():
    print(name)
    rows = sorted(r["per_family"].items(), key=lambda kv: -kv[1]["n"])[:10]
    for fam, d in rows:
        print(f"  {fam:18s} detected {d['detected']}/{d['n']}  "
              f"{'seen in training' if d['seen_in_training'] else 'NEW family'}")
print("\nSaved reports/test_results.json and reports/pr_curve_test.png")