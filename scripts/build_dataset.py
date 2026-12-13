"""Builds the numeric dataset used for training (one pass over data/raw).

Rules
- one row per unique sha256 (duplicates removed)
- keep EVERY ransomware file
- keep EVERY benign file in the validation and test weeks
- keep a random ~35,000 benign files from the fit weeks (to save time/memory)
- keep ~5,000 other-malware test files (for a later false-alarm check)
Output: data/processed/win64_features.npz
"""
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from thrember.features import PEFeatureExtractor
from src.data.labels import BENIGN, OTHER_MALWARE, assign_class, assign_split

BENIGN_FIT_KEEP = 0.16        # about 35,000 of ~215,000 fit-week benign files
OTHER_TEST_KEEP = 0.084       # about 5,000 of ~59,800 test other-malware files

rng = random.Random(42)
extractor = PEFeatureExtractor()
seen = set()
vectors, classes, splits, weeks, hashes = [], [], [], [], []
start = time.time()
rows_read = 0

for path in sorted((ROOT / "data" / "raw").rglob("*.jsonl")):
    print("Reading", path.name, flush=True)
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            rows_read += 1
            if rows_read % 50000 == 0:
                print(f"  {rows_read:,} lines read, {len(vectors):,} kept, "
                      f"{time.time() - start:.0f}s", flush=True)
            row = json.loads(line)
            sha = row.get("sha256")
            if sha in seen:
                continue
            seen.add(sha)

            split = assign_split(row.get("week_id"))
            kind = assign_class(row)
            if split is None:
                continue
            if kind == BENIGN and split == "fit" and rng.random() > BENIGN_FIT_KEEP:
                continue
            if kind == OTHER_MALWARE and (split != "test" or rng.random() > OTHER_TEST_KEEP):
                continue

            vectors.append(extractor.process_raw_features(row))
            classes.append(kind)
            splits.append(split)
            weeks.append(row["week_id"])
            hashes.append(sha)

X = np.array(vectors, dtype=np.float32)
np.nan_to_num(X, copy=False)          # safety: replace any NaN/inf with numbers
out = ROOT / "data" / "processed" / "win64_features.npz"
out.parent.mkdir(parents=True, exist_ok=True)
np.savez(out, X=X, y_class=np.array(classes, dtype=np.int8),
         split=np.array(splits), week=np.array(weeks, dtype=np.int16),
         sha256=np.array(hashes))

print("\nSaved", out)
print("Matrix shape:", X.shape)
for s in ("fit", "val", "test"):
    for c, name in ((0, "benign"), (1, "ransomware"), (2, "other_malware")):
        n = sum(1 for a, b in zip(splits, classes) if a == s and b == c)
        if n:
            print(f"{s:5s} {name:14s} {n:,}")
print(f"Total time: {time.time() - start:.0f}s")
