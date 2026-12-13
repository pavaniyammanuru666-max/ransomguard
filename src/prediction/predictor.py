"""Turns a file's feature vector into prediction, confidence and risk level.

Four things are kept apart on purpose:
  prediction : "Ransomware" if risk is High or Critical, otherwise "Benign"
               (High is the 1%-false-alarm point chosen on validation data)
  confidence : calibrated probability (approximate in the middle score range)
  risk level : Low / Medium / High / Critical
  verified   : never known here; "Benign" does NOT mean the file is safe
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import xgboost as xgb

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.explainability.shap_explain import shap_values, top_contributors
from src.features.names import feature_names
from src.risk.risk import apply_calibrator, risk_levels

FLAGGED_LEVELS = ("High", "Critical")


class Predictor:
    def __init__(self, root=ROOT):
        root = Path(root)
        config = json.loads((root / "models" / "risk_config.json").read_text())
        model_path = root / "models" / "xgb_model.json"

        # Secure loading: the model is a JSON file (not a pickle, so it cannot run
        # code) and must match the fingerprint recorded when it was trained.
        actual = "xgb-" + hashlib.sha256(model_path.read_bytes()).hexdigest()[:12]
        if actual != config["model_version"]:
            raise RuntimeError("Model file does not match its recorded version; "
                               "refusing to load it.")

        self.booster = xgb.Booster()
        self.booster.load_model(str(model_path))
        self.version = config["model_version"]
        self.trees = config["trained_trees"]
        self.calibrator = config["calibrator"]
        self.thresholds = config["risk_thresholds"]
        self.n_features = (self.booster.num_features()
                           if hasattr(self.booster, "num_features") else None)

    def predict_vector(self, vector, explain=True, top_k=8):
        x = np.asarray(vector, dtype=np.float32).reshape(1, -1)
        if self.n_features is not None and x.shape[1] != self.n_features:
            raise ValueError(f"Expected {self.n_features} features, got {x.shape[1]}.")
        x = np.nan_to_num(x)

        raw = float(self.booster.predict(xgb.DMatrix(x),
                                         iteration_range=(0, self.trees))[0])
        confidence = float(apply_calibrator(np.array([raw]), self.calibrator)[0])
        level = str(risk_levels([confidence], self.thresholds)[0])
        result = {
            "prediction": "Ransomware" if level in FLAGGED_LEVELS else "Benign",
            "confidence": confidence,
            "risk_level": level,
            "raw_score": raw,
            "model_version": self.version,
        }
        if explain:
            values, _ = shap_values(self.booster, x, self.trees)
            names, groups = feature_names(x.shape[1])
            toward_ransom, toward_benign = top_contributors(values[0], names, top_k)
            result["toward_ransomware"] = toward_ransom
            result["toward_benign"] = toward_benign
        return result

    def predict_pe_bytes(self, data, explain=True):
        """Reads the file's bytes only. The file is never executed."""
        from thrember.features import PEFeatureExtractor
        vector = PEFeatureExtractor().feature_vector(data)
        return self.predict_vector(vector, explain=explain)
