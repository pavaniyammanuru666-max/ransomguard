"""Scores one Windows file. The file is only READ as bytes, never run.

Usage:  python scripts\predict_file.py C:\path\to\some_file.exe
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.prediction.predictor import Predictor
from src.security.validators import sha256_hex, validate_upload

if len(sys.argv) != 2:
    sys.exit("Usage: python scripts\\predict_file.py <path to .exe/.dll/.sys>")
path = Path(sys.argv[1])
data = path.read_bytes()
ok, reason = validate_upload(path.name, data)
if not ok:
    sys.exit("Rejected: " + reason)

result = Predictor().predict_pe_bytes(data)
print("File       :", path.name)
print("SHA-256    :", sha256_hex(data))
print("Size       :", len(data), "bytes")
print("Prediction :", result["prediction"])
print("Confidence : %.3f (approximate)" % result["confidence"])
print("Risk level :", result["risk_level"])
print("Toward ransomware:", [(n, round(v, 2)) for n, v in result["toward_ransomware"][:5]])
print("Toward benign    :", [(n, round(v, 2)) for n, v in result["toward_benign"][:5]])
print("Model      :", result["model_version"])
print("\nNote: 'Benign' means 'not flagged by the model', not 'verified safe'.")
