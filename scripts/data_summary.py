"""Builds reviewer-friendly dataset evidence from data/raw.

Saves to the reports folder:
  dataset_summary.csv    class counts per period (after removing duplicates)
  dataset_summary.png    bar chart of those counts
  dataset_samples.csv    a few example records (identity, label and tags only)
  feature_groups.csv     the raw feature groups found in one record
"""
import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports"
OUT.mkdir(exist_ok=True)

TRAIN_LAST_WEEK = 51        # weeks 52 and later are the test period
SAMPLES_PER_CLASS = 5
SAMPLE_FIELDS = ["sha256", "label", "family", "behavior", "week_id",
                 "first_submission_date"]

seen, counts = set(), Counter()
samples = {"benign": [], "ransomware": [], "other_malware": []}
feature_groups = None

for path in sorted((ROOT / "data" / "raw").rglob("*.jsonl")):
    print("Reading", path.name)
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            sha = row.get("sha256")
            if sha in seen:
                continue
            seen.add(sha)

            if row.get("label") == 0:
                kind = "benign"
            elif "ransom" in (row.get("behavior") or []):
                kind = "ransomware"
            else:
                kind = "other_malware"
            week = row.get("week_id")
            period = "train" if week is not None and week <= TRAIN_LAST_WEEK else "test"
            counts[(period, kind)] += 1

            if len(samples[kind]) < SAMPLES_PER_CLASS:
                record = {k: row.get(k) for k in SAMPLE_FIELDS}
                record["class"] = kind
                samples[kind].append(record)
            if feature_groups is None:
                feature_groups = {k: v for k, v in row.items()
                                  if k not in SAMPLE_FIELDS}

kinds = ["benign", "other_malware", "ransomware"]
periods = ["train", "test"]

with open(OUT / "dataset_summary.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["period"] + kinds + ["total"])
    for p in periods:
        row = [counts[(p, k)] for k in kinds]
        writer.writerow([p] + row + [sum(row)])

with open(OUT / "dataset_samples.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["class"] + SAMPLE_FIELDS)
    writer.writeheader()
    for kind in kinds:
        writer.writerows(samples[kind])

with open(OUT / "feature_groups.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["field", "python_type", "size_or_value_example"])
    for name, value in (feature_groups or {}).items():
        size = len(value) if hasattr(value, "__len__") else value
        writer.writerow([name, type(value).__name__, str(size)[:60]])

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, p in zip(axes, periods):
    values = [counts[(p, k)] for k in kinds]
    bars = ax.bar(kinds, values, color=["#4C78A8", "#9E9E9E", "#E45756"])
    ax.set_title(f"{p.capitalize()} set (unique files)")
    ax.set_ylabel("Number of files")
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, v, f"{v:,}",
                ha="center", va="bottom", fontsize=8)
fig.suptitle("EMBER2024 Win64 after duplicate removal")
fig.tight_layout()
fig.savefig(OUT / "dataset_summary.png", dpi=150)

print("\nCounts:")
for key in sorted(counts):
    print(key, counts[key])
print("\nSaved files to", OUT)