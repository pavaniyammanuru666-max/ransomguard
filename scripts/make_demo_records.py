"""Saves 20 random TEST-week records (10 ransomware, 10 benign) for the web demo."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
data = np.load(ROOT / "data" / "processed" / "win64_features.npz")
X, y, split, sha = data["X"], data["y_class"], data["split"], data["sha256"]
rng = np.random.default_rng(7)

test = split == "test"
picks = np.concatenate([rng.choice(np.where(test & (y == 1))[0], 10, replace=False),
                        rng.choice(np.where(test & (y == 0))[0], 10, replace=False)])
rng.shuffle(picks)                       # mixed order: the list does not reveal the label
np.savez(ROOT / "data" / "processed" / "demo_records.npz",
         X=X[picks], label=y[picks].astype(np.int8), sha256=sha[picks])
print("Saved 20 demo records:", int((y[picks] == 1).sum()), "ransomware,",
      int((y[picks] == 0).sum()), "benign")
