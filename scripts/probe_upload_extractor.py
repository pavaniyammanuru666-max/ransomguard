"""Checks that the EMBER2024 extractor can read a real file's bytes.

Usage:  python scripts\probe_upload_extractor.py C:\Windows\System32\notepad.exe
The file is only READ, never run.
"""
import sys
from pathlib import Path

import numpy as np
from thrember.features import PEFeatureExtractor

extractor = PEFeatureExtractor()
print("Has feature_vector():", hasattr(extractor, "feature_vector"))
if len(sys.argv) != 2:
    sys.exit("Give the path of a Windows .exe as an argument.")
data = Path(sys.argv[1]).read_bytes()
vector = np.asarray(extractor.feature_vector(data))
print("Vector shape:", vector.shape, " NaN present:", bool(np.isnan(vector).any()))
