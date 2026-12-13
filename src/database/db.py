"""SQLite database: users and scan history.

Every query uses ? placeholders (parameterised queries), so user input can
never be run as SQL. Passwords are stored only as salted hashes.
"""
import re
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from werkzeug.security import check_password_hash, generate_password_hash

DEFAULT_DB = Path(__file__).resolve().parents[2] / "data" / "app.db"
USERNAME_RULE = re.compile(r"^[A-Za-z0-9_]{3,30}$")
MIN_PASSWORD_LENGTH = 8

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    username      TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    role          TEXT NOT NULL CHECK (role IN ('user', 'admin')),
    created_at    TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS scans (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id       INTEGER NOT NULL REFERENCES users(id),
    filename      TEXT NOT NULL,
    sha256        TEXT NOT NULL,
    file_size     INTEGER NOT NULL,
    prediction    TEXT NOT NULL,
    confidence    REAL NOT NULL,
    risk_level    TEXT NOT NULL,
    model_version TEXT NOT NULL,
    scanned_at    TEXT NOT NULL
);
"""


def _now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def connect(path=DEFAULT_DB):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


@contextmanager
def session(path=DEFAULT_DB):
    """Opens a connection, saves changes on success, ALWAYS closes it.

    (sqlite3's own `with` block does not close the connection, which keeps the
    file locked on Windows.)
    """
    conn = connect(path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(path=DEFAULT_DB):
    with session(path) as conn:
        conn.executescript(SCHEMA)


def create_user(username, password, role="user", path=DEFAULT_DB):
    """Returns the new user id. Raises ValueError for bad input or duplicates."""
    if not USERNAME_RULE.match(username or ""):
        raise ValueError("Username must be 3-30 letters, digits or underscores.")
    if len(password or "") < MIN_PASSWORD_LENGTH:
        raise ValueError(f"Password must be at least {MIN_PASSWORD_LENGTH} characters.")
    if role not in ("user", "admin"):
        raise ValueError("Invalid role.")
    try:
        with session(path) as conn:
            cur = conn.execute(
                "INSERT INTO users (username, password_hash, role, created_at) "
                "VALUES (?, ?, ?, ?)",
                (username, generate_password_hash(password), role, _now()))
            return cur.lastrowid
    except sqlite3.IntegrityError:
        raise ValueError("That username is already taken.")


def authenticate(username, password, path=DEFAULT_DB):
    """Returns the user as a dict, or None. Same result for unknown user / wrong password."""
    with session(path) as conn:
        row = conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()
    if row is not None and check_password_hash(row["password_hash"], password):
        return {"id": row["id"], "username": row["username"], "role": row["role"]}
    return None


def add_scan(user_id, filename, sha256, file_size, prediction, confidence,
             risk_level, model_version, path=DEFAULT_DB):
    with session(path) as conn:
        cur = conn.execute(
            "INSERT INTO scans (user_id, filename, sha256, file_size, prediction, "
            "confidence, risk_level, model_version, scanned_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (user_id, filename, sha256, file_size, prediction, float(confidence),
             risk_level, model_version, _now()))
        return cur.lastrowid


def list_scans(user_id=None, limit=50, path=DEFAULT_DB):
    """A user sees only their own scans; user_id=None (admin) sees all."""
    query, args = "SELECT * FROM scans", []
    if user_id is not None:
        query += " WHERE user_id = ?"
        args.append(user_id)
    query += " ORDER BY id DESC LIMIT ?"
    args.append(int(limit))
    with session(path) as conn:
        return [dict(r) for r in conn.execute(query, args).fetchall()]


def get_scan(scan_id, user_id=None, path=DEFAULT_DB):
    """Returns one scan, or None. Pass user_id so users cannot open others' scans."""
    query, args = "SELECT * FROM scans WHERE id = ?", [scan_id]
    if user_id is not None:
        query += " AND user_id = ?"
        args.append(user_id)
    with session(path) as conn:
        row = conn.execute(query, args).fetchone()
    return dict(row) if row else None


def scan_stats(user_id=None, path=DEFAULT_DB):
    """Counts for the dashboard."""
    where, args = "", []
    if user_id is not None:
        where, args = " WHERE user_id = ?", [user_id]
    with session(path) as conn:
        total = conn.execute("SELECT COUNT(*) FROM scans" + where, args).fetchone()[0]
        by_pred = conn.execute(
            "SELECT prediction, COUNT(*) AS n FROM scans" + where + " GROUP BY prediction",
            args).fetchall()
        by_risk = conn.execute(
            "SELECT risk_level, COUNT(*) AS n FROM scans" + where + " GROUP BY risk_level",
            args).fetchall()
    return {"total": total,
            "by_prediction": {r["prediction"]: r["n"] for r in by_pred},
            "by_risk": {r["risk_level"]: r["n"] for r in by_risk}}


def list_all_scans(limit=200, path=DEFAULT_DB):
    """Admin view: every user's scans, newest first, with the username."""
    with session(path) as conn:
        rows = conn.execute(
            "SELECT scans.*, users.username AS username FROM scans "
            "JOIN users ON users.id = scans.user_id ORDER BY scans.id DESC LIMIT ?",
            (int(limit),)).fetchall()
    return [dict(r) for r in rows]
