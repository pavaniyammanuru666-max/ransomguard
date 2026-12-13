"""Flask application factory: sessions, CSRF protection, security headers, routes."""
import hmac
import json
import os
import secrets
import sys
from datetime import timedelta
from functools import wraps
from pathlib import Path

import numpy as np
from flask import (Flask, abort, flash, redirect, render_template, request,
                   send_from_directory, session, url_for)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.database import db
from src.security.validators import (MAX_UPLOAD_BYTES, clean_filename, sha256_hex,
                                     validate_upload)


def _secret_key():
    """From the environment if set, otherwise a random key saved once on disk."""
    if os.environ.get("FLASK_SECRET_KEY"):
        return os.environ["FLASK_SECRET_KEY"]
    path = ROOT / "data" / "secret.key"
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        path.write_text(secrets.token_hex(32))
    return path.read_text().strip()


def create_app(db_path=None, predictor=None):
    app = Flask(__name__)
    app.config.update(
        SECRET_KEY=_secret_key(),
        MAX_CONTENT_LENGTH=MAX_UPLOAD_BYTES + 1024 * 1024,   # reject huge requests early
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
        PERMANENT_SESSION_LIFETIME=timedelta(minutes=30),
    )
    DB = db_path or db.DEFAULT_DB
    db.init_db(DB)
    state = {"predictor": predictor}

    def get_predictor():
        if state["predictor"] is None:               # load the model once, on first use
            from src.prediction.predictor import Predictor
            state["predictor"] = Predictor()
        return state["predictor"]

    # ---------- security helpers ----------
    @app.context_processor
    def inject_helpers():
        session.setdefault("csrf", secrets.token_hex(16))
        return {"csrf_token": session["csrf"], "current_user": session.get("user")}

    @app.before_request
    def check_csrf():
        if request.method == "POST":
            sent = request.form.get("csrf_token", "")
            expected = session.get("csrf")
            if not expected or not hmac.compare_digest(sent, expected):
                abort(400, "Invalid or missing form token.")

    @app.after_request
    def security_headers(response):
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Content-Security-Policy"] = "default-src 'self'; style-src 'self' 'unsafe-inline'"
        response.headers["Cache-Control"] = "no-store"
        return response

    def login_required(view):
        @wraps(view)
        def wrapped(*args, **kwargs):
            if "user" not in session:
                return redirect(url_for("login"))
            return view(*args, **kwargs)
        return wrapped

    def admin_required(view):
        @wraps(view)
        def wrapped(*args, **kwargs):
            if "user" not in session:
                return redirect(url_for("login"))
            if session["user"].get("role") != "admin":
                abort(403)
            return view(*args, **kwargs)
        return wrapped

    def load_json(*parts):
        path = ROOT.joinpath(*parts)
        return json.loads(path.read_text()) if path.exists() else None

    # ---------- accounts ----------
    @app.route("/")
    def home():
        return redirect(url_for("dashboard" if "user" in session else "login"))

    @app.route("/register", methods=["GET", "POST"])
    def register():
        if request.method == "POST":
            try:
                db.create_user(request.form.get("username", "").strip(),
                               request.form.get("password", ""), "user", path=DB)
                flash("Account created. Please log in.")
                return redirect(url_for("login"))
            except ValueError as error:
                flash(str(error))
        return render_template("register.html")

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if request.method == "POST":
            user = db.authenticate(request.form.get("username", "").strip(),
                                   request.form.get("password", ""), path=DB)
            if user:
                session.clear()                       # new session after login
                session.permanent = True
                session["user"] = user
                return redirect(url_for("dashboard"))
            flash("Wrong username or password.")
        return render_template("login.html")

    @app.route("/logout", methods=["POST"])
    def logout():
        session.clear()
        return redirect(url_for("login"))

    # ---------- user pages ----------
    @app.route("/dashboard")
    @login_required
    def dashboard():
        uid = session["user"]["id"]
        return render_template("dashboard.html", stats=db.scan_stats(uid, path=DB),
                               recent=db.list_scans(uid, limit=5, path=DB))

    @app.route("/scan", methods=["GET", "POST"])
    @login_required
    def scan():
        if request.method == "GET":
            return render_template("scan.html")
        upload = request.files.get("file")
        if upload is None or not upload.filename:
            flash("Choose a file first.")
            return render_template("scan.html")
        data = upload.read(MAX_UPLOAD_BYTES + 1)      # never read more than the limit
        ok, reason = validate_upload(upload.filename, data)
        if not ok:
            flash(reason)
            return render_template("scan.html")
        try:
            result = get_predictor().predict_pe_bytes(data)
        except Exception:
            app.logger.exception("Prediction failed")
            flash("The file could not be analysed.")
            return render_template("scan.html")
        info = {"filename": clean_filename(upload.filename),
                "sha256": sha256_hex(data), "size": len(data)}
        db.add_scan(session["user"]["id"], info["filename"], info["sha256"], info["size"],
                    result["prediction"], result["confidence"], result["risk_level"],
                    result["model_version"], path=DB)
        top = max([abs(v) for _, v in result.get("toward_ransomware", []) +
                   result.get("toward_benign", [])] or [1])
        return render_template("result.html", r=result, f=info, top=top)

    @app.route("/history")
    @login_required
    def history():
        return render_template("history.html",
                               scans=db.list_scans(session["user"]["id"], limit=200, path=DB))

    # ---------- stored-record demo (no file is involved) ----------
    @app.route("/demo", methods=["GET", "POST"])
    @login_required
    def demo():
        path = ROOT / "data" / "processed" / "demo_records.npz"
        if not path.exists():
            flash("Demo records are not created yet (run scripts\\make_demo_records.py).")
            return render_template("demo.html", n=0)
        records = np.load(path)
        n = len(records["label"])
        if request.method == "GET":
            return render_template("demo.html", n=n)
        try:
            i = int(request.form.get("record", ""))
            if not 0 <= i < n:
                raise ValueError
        except ValueError:
            flash("Choose a record from the list.")
            return render_template("demo.html", n=n)
        result = get_predictor().predict_vector(records["X"][i])
        info = {"filename": f"Dataset record {i + 1}", "sha256": str(records["sha256"][i]),
                "size": None}
        top = max([abs(v) for _, v in result["toward_ransomware"] + result["toward_benign"]] or [1])
        is_ransom = int(records["label"][i]) == 1
        demo_info = {"label": "ransomware" if is_ransom else "benign",
                     "agreed": (result["prediction"] == "Ransomware") == is_ransom}
        return render_template("result.html", r=result, f=info, top=top, demo=demo_info)

    # ---------- administrator pages ----------
    @app.route("/admin/model")
    @admin_required
    def admin_model():
        return render_template("admin_model.html",
                               config=load_json("models", "risk_config.json"),
                               tests=load_json("reports", "test_results.json"),
                               risk=load_json("reports", "risk_levels.json"))

    IMAGES = {"pr_curve_test.png", "shap_by_group.png", "shap_global_features.png"}

    @app.route("/admin/image/<name>")
    @admin_required
    def admin_image(name):
        if name not in IMAGES:                      # only known chart files can be served
            abort(404)
        return send_from_directory(ROOT / "reports", name)

    @app.route("/admin/logs")
    @admin_required
    def admin_logs():
        return render_template("admin_logs.html", scans=db.list_all_scans(500, path=DB))

    return app
