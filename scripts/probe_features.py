"""Tries the EMBER2024 vectorizer on a few real records before the long build."""
import json
import sys
import time
from pathlib import Path

import numpy as np
from thrember.features import PEFeatureExtractor

ROOT = Path(__file__).resolve().parents[1]
extractor = PEFeatureExtractor()
path = sorted((ROOT / "data" / "raw").rglob("*.jsonl"))[0]
print("Using", path.name)

vectors, start = [], time.time()
with open(path, encoding="utf-8") as handle:
    for i, line in enumerate(handle):
        if i >= 200:
            break
        vectors.append(extractor.process_raw_features(json.loads(line)))

seconds = time.time() - start
matrix = np.array(vectors, dtype=np.float32)
print("Vector length per file:", matrix.shape[1])
print("200 files took %.1f s (%.1f ms per file)" % (seconds, seconds * 5))
print("Any NaN values:", bool(np.isnan(matrix).any()))
print("Estimated size of 150,000 files: %.1f GB" % (150000 * matrix.shape[1] * 4 / 1e9))
