import re
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from app import create_app
from src.database import db
from test_validators import fake_pe


class StubPredictor:
    """Stands in for the real model so the web pages can be tested alone."""
    def predict_pe_bytes(self, data):
        return {"prediction": "Benign", "confidence": 0.001, "risk_level": "Low",
                "raw_score": 0.01, "model_version": "stub-1",
                "toward_ransomware": [("header[1]", 0.3)], "toward_benign": [("strings[2]", -0.5)]}


class AppTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.path = str(Path(self.folder.name) / "t.db")
        self.app = create_app(db_path=self.path, predictor=StubPredictor())
        self.client = self.app.test_client()

    def tearDown(self):
        self.folder.cleanup()

    def token(self, client=None, url="/login"):
        html = (client or self.client).get(url).get_data(as_text=True)
        return re.search(r'name="csrf_token" value="([0-9a-f]+)"', html).group(1)

    def register_login(self, name="alice_1", client=None):
        c = client or self.client
        c.post("/register", data={"username": name, "password": "correct-horse",
                                  "csrf_token": self.token(c, "/register")})
        c.post("/login", data={"username": name, "password": "correct-horse",
                               "csrf_token": self.token(c)})
        return c

    def test_pages_need_login(self):
        for url in ("/dashboard", "/scan", "/history"):
            r = self.client.get(url)
            self.assertEqual(r.status_code, 302)
            self.assertIn("/login", r.headers["Location"])

    def test_post_without_csrf_token_is_rejected(self):
        r = self.client.post("/login", data={"username": "a", "password": "b"})
        self.assertEqual(r.status_code, 400)

    def test_register_login_dashboard(self):
        c = self.register_login()
        self.assertEqual(c.get("/dashboard").status_code, 200)

    def test_wrong_password_rejected(self):
        c = self.client
        c.post("/register", data={"username": "alice_1", "password": "correct-horse",
                                  "csrf_token": self.token(c, "/register")})
        r = c.post("/login", data={"username": "alice_1", "password": "wrong-pass",
                                   "csrf_token": self.token(c)})
        self.assertIn("Wrong username or password", r.get_data(as_text=True))

    def upload(self, c, name, data):
        import io
        return c.post("/scan", data={"csrf_token": self.token(c, "/scan"),
                                     "file": (io.BytesIO(data), name)},
                      content_type="multipart/form-data")

    def test_invalid_upload_rejected(self):
        c = self.register_login()
        r = self.upload(c, "note.exe", b"just text, not a program")
        self.assertIn("not a valid Windows PE", r.get_data(as_text=True))
        self.assertEqual(db.scan_stats(path=self.path)["total"], 0)

    def test_valid_upload_shows_result_and_is_saved(self):
        c = self.register_login()
        r = self.upload(c, "tool.exe", fake_pe())
        text = r.get_data(as_text=True)
        self.assertIn("Prediction:", text)
        self.assertIn("does not mean the file is verified safe", text)
        self.assertEqual(db.scan_stats(path=self.path)["total"], 1)

    def test_history_is_private(self):
        a = self.register_login("alice_1")
        self.upload(a, "tool.exe", fake_pe())
        b = self.register_login("bob_22", client=self.app.test_client())
        self.assertIn("No scans yet", b.get("/history").get_data(as_text=True))
        self.assertNotIn("tool.exe", b.get("/history").get_data(as_text=True))

    def test_security_headers_present(self):
        r = self.client.get("/login")
        self.assertEqual(r.headers["X-Frame-Options"], "DENY")
        self.assertEqual(r.headers["X-Content-Type-Options"], "nosniff")
        self.assertIn("default-src", r.headers["Content-Security-Policy"])


if __name__ == "__main__":
    unittest.main()
