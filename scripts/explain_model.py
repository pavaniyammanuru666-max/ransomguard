"""Creates SHAP charts: global importance and two single-file explanations.

Uses the TEST-week files only to illustrate; nothing is tuned here.
Writes PNG charts into reports/.
"""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import xgboost as xgb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.explainability.shap_explain import shap_values, top_contributors
from src.features.names import feature_names

data = np.load(ROOT / "data" / "processed" / "win64_features.npz")
X, y, split = data["X"], data["y_class"], data["split"]
names, groups = feature_names(X.shape[1])
trees = json.loads((ROOT / "reports" / "xgb_validation.json").read_text())["trees_used"]
booster = xgb.Booster()
booster.load_model(str(ROOT / "models" / "xgb_model.json"))

test_idx = np.where((split == "test") & (y != 2))[0]
rng = np.random.default_rng(42)
ransom_idx = test_idx[y[test_idx] == 1]
benign_pool = test_idx[y[test_idx] == 0]
benign_idx = rng.choice(benign_pool, size=min(1000, len(benign_pool)), replace=False)
sample = np.concatenate([ransom_idx, benign_idx])
values, base = shap_values(booster, X[sample], trees)
print("SHAP computed for", len(sample), "files.")

# 1. Global importance: average absolute contribution per feature
mean_abs = np.abs(values).mean(axis=0)
top = np.argsort(mean_abs)[::-1][:15]
plt.figure(figsize=(8, 5))
plt.barh([names[i] for i in top][::-1], mean_abs[top][::-1], color="#4C78A8")
plt.xlabel("Mean |SHAP value| (influence on the model's score)")
plt.title("Top 15 features by influence")
plt.tight_layout()
plt.savefig(ROOT / "reports" / "shap_global_features.png", dpi=150)
plt.close()
print("\nTop 10 features:")
for i in top[:10]:
    print(f"  {names[i]:24s} {mean_abs[i]:.4f}")

# 2. Influence by feature group (header, imports, sections, ...)
group_names = sorted(set(groups))
group_total = {g: float(mean_abs[[k for k, gg in enumerate(groups) if gg == g]].sum())
               for g in group_names}
order = sorted(group_total, key=group_total.get)
plt.figure(figsize=(7, 4))
plt.barh(order, [group_total[g] for g in order], color="#72B7B2")
plt.xlabel("Total mean |SHAP value| of the group")
plt.title("Influence by feature group")
plt.tight_layout()
plt.savefig(ROOT / "reports" / "shap_by_group.png", dpi=150)
plt.close()
print("\nInfluence by group:", {g: round(group_total[g], 3) for g in order[::-1]})


# 3. Single-file explanations
def explain_one(position, title, filename):
    row = values[position]
    toward_ransom, toward_benign = top_contributors(row, names, k=8)
    items = (toward_ransom + toward_benign)
    items.sort(key=lambda kv: kv[1])
    plt.figure(figsize=(8, 5))
    plt.barh([n for n, _ in items], [v for _, v in items],
             color=["#E45756" if v > 0 else "#4C78A8" for _, v in items])
    plt.axvline(0, color="black", linewidth=0.8)
    plt.xlabel("SHAP value (red: toward ransomware, blue: toward benign)")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(ROOT / "reports" / filename, dpi=150)
    plt.close()


explain_one(0, "Example ransomware file in the test weeks", "shap_example_ransomware.png")
explain_one(len(ransom_idx), "Example benign file in the test weeks", "shap_example_benign.png")
print("\nSaved charts to reports/: shap_global_features.png, shap_by_group.png, "
      "shap_example_ransomware.png, shap_example_benign.png")
