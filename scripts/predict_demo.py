"""Safe demo: scores stored records from the TEST weeks. No file is executed.

Shows one ransomware record and one benign record, then what the model did.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.prediction.predictor import Predictor

data = np.load(ROOT / "data" / "processed" / "win64_features.npz")
X, y, split, sha = data["X"], data["y_class"], data["split"], data["sha256"]
predictor = Predictor()
print("Model version:", predictor.version)

for label, kind in ((1, "ransomware (dataset label)"), (0, "benign (dataset label)")):
    index = int(np.where((split == "test") & (y == label))[0][0])
    result = predictor.predict_vector(X[index])
    print(f"\n--- Record {str(sha[index])[:16]}...  dataset says: {kind}")
    print("Prediction :", result["prediction"])
    print("Confidence : %.3f (approximate)" % result["confidence"])
    print("Risk level :", result["risk_level"])
    print("Toward ransomware:", [(n, round(v, 2)) for n, v in result["toward_ransomware"][:5]])
    print("Toward benign    :", [(n, round(v, 2)) for n, v in result["toward_benign"][:5]])
print("\nNote: 'Benign' means 'not flagged by the model', not 'verified safe'.")
