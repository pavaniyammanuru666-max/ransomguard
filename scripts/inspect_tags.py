"""Shows how behavior tags and families are really stored."""
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
tags, types, families = Counter(), Counter(), Counter()
copies = {}          # sha256 -> list of behavior values
printed = 0

for path in sorted((ROOT / "data" / "raw").rglob("*.jsonl")):
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            behavior = row.get("behavior")
            types[type(behavior).__name__] += 1
            copies.setdefault(row.get("sha256"), []).append(behavior)
            if row.get("label") == 1:
                families[row.get("family")] += 1
                if isinstance(behavior, list):
                    tags.update(behavior)
                if printed < 3 and behavior:
                    print("Example malicious row:", {
                        "family": row.get("family"), "behavior": behavior})
                    printed += 1

differing = sum(1 for v in copies.values() if len(v) > 1 and v[0] != v[1])
print("\nPython type of 'behavior':", dict(types))
print("All behavior tags in malicious files:", tags.most_common())
print("Top 15 families:", families.most_common(15))
print("Files whose two copies have DIFFERENT behavior values:", differing)