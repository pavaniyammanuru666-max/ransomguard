"""Reads the .jsonl files one line at a time and reports what is really inside."""
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def inspect(folder):
    files = sorted(Path(folder).rglob("*.jsonl"))
    if not files:
        print("No .jsonl files found in", folder)
        return None

    seen = set()
    labels, families, weeks, keys = Counter(), Counter(), Counter(), set()
    total = duplicates = ransomware = 0

    for path in files:
        print("Reading", path.name)
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                total += 1
                keys.update(row)
                if row.get("sha256") in seen:   # same file listed twice
                    duplicates += 1
                    continue
                seen.add(row.get("sha256"))
                labels[row.get("label")] += 1
                weeks[row.get("week_id")] += 1
                tags = str(row.get("behavior") or "").lower()
                if row.get("label") == 1 and "ransomware" in tags:
                    ransomware += 1
                    families[row.get("family") or "unknown"] += 1

    print("\nColumns:", sorted(keys))
    print("Total rows:", total)
    print("Duplicate rows (same sha256):", duplicates)
    print("Unique rows per label (0 = benign, 1 = malicious):", dict(labels))
    print("Ransomware-tagged unique rows:", ransomware)
    print("Top 15 ransomware families:", families.most_common(15))
    known = [w for w in weeks if w is not None]
    if known:
        print("week_id range:", min(known), "to", max(known))
    return {"total": total, "duplicates": duplicates, "ransomware": ransomware}


if __name__ == "__main__":
    inspect(ROOT / "data" / "raw")
