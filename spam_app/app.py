"""Spam Email Classifier - web app (Flask + SQLite).
Run: python spam_classifier.py train data.csv && flask --app app run
"""
import json, os, secrets, sqlite3
from functools import wraps
import joblib
from flask import (Flask, abort, flash, g, redirect, render_template,
                   request, session, url_for)
from werkzeug.security import check_password_hash, generate_password_hash
from phishing import analyze
from spam_classifier import MODEL_PATH, combine, explain

app = Flask(__name__)
from dotenv import load_dotenv
    
load_dotenv()
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "dev-only-change-me")
DB = os.environ.get("DB_PATH", "spam_app.db")
MODEL = joblib.load(MODEL_PATH) if os.path.exists(MODEL_PATH) else None

SCHEMA = """
CREATE TABLE IF NOT EXISTS users(
  id INTEGER PRIMARY KEY, email TEXT UNIQUE NOT NULL, pw_hash TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS classifications(
  id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL, subject TEXT, body TEXT,
  risk REAL, label TEXT, signals TEXT, correct_label TEXT,
  created_at TEXT DEFAULT CURRENT_TIMESTAMP);
"""

def db():
    if "db" not in g:
        g.db = sqlite3.connect(DB)
        g.db.row_factory = sqlite3.Row
        g.db.executescript(SCHEMA)
        try:
            g.db.execute("ALTER TABLE classifications ADD COLUMN phishing TEXT")
        except sqlite3.OperationalError:
            pass  # column already exists
    return g.db

app.jinja_env.filters["fromjson"] = lambda s: json.loads(s or "{}")

@app.teardown_appcontext
def close_db(_):
    conn = g.pop("db", None)
    if conn:
        conn.close()

@app.before_request
def csrf_check():
    session.setdefault("csrf", secrets.token_hex(16))
    if request.method == "POST" and request.form.get("csrf") != session["csrf"]:
        abort(400, "Your session expired. Reload the page and try again.")

@app.context_processor
def inject():
    return {"csrf": session.get("csrf", ""), "user": session.get("email")}

def login_required(fn):
    @wraps(fn)
    def wrapper(*a, **kw):
        if "uid" not in session:
            return redirect(url_for("login"))
        return fn(*a, **kw)
    return wrapper

def band(risk):
    return "low" if risk < 35 else "mid" if risk < 65 else "high"

@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        email = request.form["email"].strip().lower()
        pw = request.form["password"]
        if "@" not in email or len(pw) < 8:
            flash("Enter a valid email and a password of at least 8 characters.")
        else:
            try:
                cur = db().execute("INSERT INTO users(email, pw_hash) VALUES(?,?)",
                                   (email, generate_password_hash(pw)))
                db().commit()
                session.update(uid=cur.lastrowid, email=email)
                return redirect(url_for("index"))
            except sqlite3.IntegrityError:
                flash("An account with this email already exists. Log in instead.")
    return render_template("auth.html", mode="register")

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        row = db().execute("SELECT * FROM users WHERE email=?",
                           (request.form["email"].strip().lower(),)).fetchone()
        if row and check_password_hash(row["pw_hash"], request.form["password"]):
            session.update(uid=row["id"], email=row["email"])
            return redirect(url_for("index"))
        flash("Email or password is incorrect.")
    return render_template("auth.html", mode="login")

@app.post("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))

@app.route("/", methods=["GET", "POST"])
@login_required
def index():
    result = None
    if request.method == "POST":
        subject = request.form.get("subject", "").strip()
        body = request.form.get("body", "").strip()
        if MODEL is None:
            flash("No trained model found. Run: python spam_classifier.py train data.csv")
        elif not (subject or body):
            flash("Enter a subject or a body to classify.")
        else:
            text = combine(subject, body)
            ml = float(MODEL.predict_proba([text])[0][1])
            phish = analyze(subject, body)
            # Combine: risk rises if either the text model or the phishing rules are suspicious
            risk = round((1 - (1 - ml) * (1 - phish["score"] / 100)) * 100, 1)
            label = "spam" if risk >= 50 else "legitimate"
            signals = explain(MODEL, text)
            cur = db().execute(
                "INSERT INTO classifications(user_id,subject,body,risk,label,signals,phishing)"
                " VALUES(?,?,?,?,?,?,?)",
                (session["uid"], subject, body, risk, label, json.dumps(signals),
                 json.dumps(phish)))
            db().commit()
            result = dict(id=cur.lastrowid, risk=risk, label=label,
                          band=band(risk), signals=signals,
                          phishing=phish, ml=round(ml * 100, 1))
    return render_template("index.html", result=result)

@app.route("/history")
@login_required
def history():
    rows = db().execute("SELECT * FROM classifications WHERE user_id=?"
                        " ORDER BY id DESC LIMIT 200", (session["uid"],)).fetchall()
    return render_template("history.html", rows=rows, band=band)

@app.post("/feedback/<int:cid>")
@login_required
def feedback(cid):
    row = db().execute("SELECT * FROM classifications WHERE id=? AND user_id=?",
                       (cid, session["uid"])).fetchone()
    if not row:
        abort(404)
    flipped = "legitimate" if row["label"] == "spam" else "spam"
    db().execute("UPDATE classifications SET correct_label=? WHERE id=?", (flipped, cid))
    db().commit()
    flash(f"Thanks. Your correction ({flipped}) will be used when the model is retrained.")
    return redirect(url_for("history"))

@app.route("/dashboard")
@login_required
def dashboard():
    q, uid = db().execute, session["uid"]
    stats = q("SELECT COUNT(*) n, COALESCE(SUM(label='spam'),0) spam,"
              " COALESCE(AVG(risk),0) avg_risk, COUNT(correct_label) corrected"
              " FROM classifications WHERE user_id=?", (uid,)).fetchone()
    daily = q("SELECT date(created_at) d, COUNT(*) n, SUM(label='spam') spam"
              " FROM classifications WHERE user_id=? GROUP BY d ORDER BY d DESC LIMIT 14",
              (uid,)).fetchall()[::-1]
    top = max([r["n"] for r in daily] or [1])
    return render_template("dashboard.html", s=stats, daily=daily, top=top)
