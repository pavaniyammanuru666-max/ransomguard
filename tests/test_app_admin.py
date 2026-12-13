import re
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import create_app
from src.database import db


class Stub:
    def predict_vector(self, v):
        return {"prediction": "Benign", "confidence": 0.0, "risk_level": "Low", "raw_score": 0.0,
                "model_version": "stub", "toward_ransomware": [], "toward_benign": []}


class AdminTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.path = str(Path(self.folder.name) / "t.db")
        self.app = create_app(db_path=self.path, predictor=Stub())
        db.create_user("admin_1", "correct-horse", "admin", path=self.path)
        db.create_user("alice_1", "correct-horse", "user", path=self.path)

    def tearDown(self):
        self.folder.cleanup()

    def login(self, name):
        c = self.app.test_client()
        html = c.get("/login").get_data(as_text=True)
        token = re.search(r'name="csrf_token" value="([0-9a-f]+)"', html).group(1)
        c.post("/login", data={"username": name, "password": "correct-horse", "csrf_token": token})
        return c

    def test_normal_user_is_forbidden_from_admin_pages(self):
        c = self.login("alice_1")
        for url in ("/admin/model", "/admin/logs", "/admin/image/pr_curve_test.png"):
            self.assertEqual(c.get(url).status_code, 403, url)

    def test_logged_out_visitor_is_sent_to_login(self):
        r = self.app.test_client().get("/admin/model")
        self.assertEqual(r.status_code, 302)

    def test_admin_can_open_admin_pages(self):
        c = self.login("admin_1")
        self.assertEqual(c.get("/admin/model").status_code, 200)
        self.assertEqual(c.get("/admin/logs").status_code, 200)

    def test_admin_logs_show_all_users(self):
        uid = db.authenticate("alice_1", "correct-horse", path=self.path)["id"]
        db.add_scan(uid, "x.exe", "ab" * 32, 5, "Benign", 0.0, "Low", "v1", path=self.path)
        text = self.login("admin_1").get("/admin/logs").get_data(as_text=True)
        self.assertIn("alice_1", text)

    def test_only_known_images_are_served(self):
        c = self.login("admin_1")
        self.assertEqual(c.get("/admin/image/..%2Fapp.db").status_code, 404)
        self.assertEqual(c.get("/admin/image/secret.key").status_code, 404)

    def test_demo_page_opens_for_a_user(self):
        self.assertEqual(self.login("alice_1").get("/demo").status_code, 200)


if __name__ == "__main__":
    unittest.main()
