import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

READY = (ROOT / "models" / "xgb_model.json").exists() and \
        (ROOT / "models" / "risk_config.json").exists()


@unittest.skipUnless(READY, "train the model and run calibrate_and_risk.py first")
class PredictorTests(unittest.TestCase):
    def setUp(self):
        from src.prediction.predictor import Predictor
        self.Predictor = Predictor
        self.predictor = Predictor()

    def test_output_fields_and_ranges(self):
        n = self.predictor.n_features or 20
        result = self.predictor.predict_vector([0.0] * n)
        self.assertIn(result["prediction"], ("Ransomware", "Benign"))
        self.assertIn(result["risk_level"], ("Low", "Medium", "High", "Critical"))
        self.assertTrue(0.0 <= result["confidence"] <= 1.0)
        self.assertIn("toward_ransomware", result)

    def test_missing_features_rejected(self):
        if self.predictor.n_features is None:
            self.skipTest("feature count unknown")
        with self.assertRaises(ValueError):
            self.predictor.predict_vector([0.0] * 10)

    def test_nan_values_do_not_crash(self):
        n = self.predictor.n_features or 20
        result = self.predictor.predict_vector([float("nan")] * n, explain=False)
        self.assertIn(result["prediction"], ("Ransomware", "Benign"))

    def test_tampered_model_version_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "models").mkdir()
            shutil.copy(ROOT / "models" / "xgb_model.json", Path(folder) / "models")
            config = json.loads((ROOT / "models" / "risk_config.json").read_text())
            config["model_version"] = "xgb-000000000000"
            (Path(folder) / "models" / "risk_config.json").write_text(json.dumps(config))
            with self.assertRaises(RuntimeError):
                self.Predictor(root=folder)


if __name__ == "__main__":
    unittest.main()
