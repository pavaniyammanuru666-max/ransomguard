import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.database import db


class DatabaseTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.folder.name, "test.db")
        db.init_db(self.path)

    def tearDown(self):
        self.folder.cleanup()

    def test_register_and_login(self):
        db.create_user("alice_1", "correct-horse", path=self.path)
        user = db.authenticate("alice_1", "correct-horse", path=self.path)
        self.assertEqual(user["username"], "alice_1")
        self.assertEqual(user["role"], "user")

    def test_wrong_password_and_unknown_user_rejected(self):
        db.create_user("alice_1", "correct-horse", path=self.path)
        self.assertIsNone(db.authenticate("alice_1", "wrong-pass", path=self.path))
        self.assertIsNone(db.authenticate("nobody", "correct-horse", path=self.path))

    def test_password_is_not_stored_in_plain_text(self):
        db.create_user("alice_1", "correct-horse", path=self.path)
        with db.session(self.path) as conn:
            stored = conn.execute("SELECT password_hash FROM users").fetchone()[0]
        self.assertNotIn("correct-horse", stored)

    def test_bad_input_rejected(self):
        with self.assertRaises(ValueError):
            db.create_user("a", "correct-horse", path=self.path)
        with self.assertRaises(ValueError):
            db.create_user("alice_1", "short", path=self.path)
        with self.assertRaises(ValueError):
            db.create_user("x'; DROP TABLE users;--", "correct-horse", path=self.path)

    def test_duplicate_username_rejected(self):
        db.create_user("alice_1", "correct-horse", path=self.path)
        with self.assertRaises(ValueError):
            db.create_user("alice_1", "another-pass1", path=self.path)

    def test_sql_injection_in_login_does_not_work(self):
        db.create_user("alice_1", "correct-horse", path=self.path)
        self.assertIsNone(db.authenticate("' OR '1'='1", "' OR '1'='1", path=self.path))

    def test_scans_are_private_per_user(self):
        a = db.create_user("alice_1", "correct-horse", path=self.path)
        b = db.create_user("bob_22", "correct-horse", path=self.path)
        scan = db.add_scan(a, "a.exe", "ab" * 32, 100, "Benign", 0.01, "Low", "v1",
                           path=self.path)
        self.assertEqual(len(db.list_scans(a, path=self.path)), 1)
        self.assertEqual(len(db.list_scans(b, path=self.path)), 0)
        self.assertIsNone(db.get_scan(scan, user_id=b, path=self.path))
        self.assertIsNotNone(db.get_scan(scan, user_id=a, path=self.path))

    def test_stats(self):
        a = db.create_user("alice_1", "correct-horse", path=self.path)
        db.add_scan(a, "a.exe", "00", 1, "Benign", 0.01, "Low", "v1", path=self.path)
        db.add_scan(a, "b.exe", "11", 1, "Ransomware", 0.9, "Critical", "v1", path=self.path)
        stats = db.scan_stats(a, path=self.path)
        self.assertEqual(stats["total"], 2)
        self.assertEqual(stats["by_prediction"], {"Benign": 1, "Ransomware": 1})


if __name__ == "__main__":
    unittest.main()
