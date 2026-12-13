"""Counts unique benign / ransomware / other-malware files by period."""
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
seen = set()
counts = Counter()
families = Counter()

for path in sorted((ROOT / "data" / "raw").rglob("*.jsonl")):
    print("Reading", path.name)
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            sha = row.get("sha256")
            if sha in seen:
                continue
            seen.add(sha)
            week = row.get("week_id")
            period = "train" if week is not None and week <= 51 else "test"
            if row.get("label") == 0:
                kind = "benign"
            elif "ransom" in (row.get("behavior") or []):
                kind = "ransomware"
                families[row.get("family")] += 1
            else:
                kind = "other_malware"
            counts[(period, kind)] += 1

for key in sorted(counts):
    print(key, counts[key])
print("Ransomware families:", families.most_common(15))