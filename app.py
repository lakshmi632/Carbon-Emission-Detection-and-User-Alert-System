import os
import sqlite3
from functools import wraps

import joblib
import numpy as np
import pandas as pd
from flask import (Flask, flash, jsonify, redirect,
                   render_template, request, session, url_for)
from werkzeug.security import check_password_hash, generate_password_hash
from flask import (Flask, flash, jsonify, make_response, redirect,
                   render_template, request, session, url_for)

# ──────────────────────────────────────────────
#  APP CONFIG
# ──────────────────────────────────────────────

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "change_me_in_production")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH  = os.path.join(BASE_DIR, "emissions.db")

@app.after_request
def prevent_caching(response):
    """Force browsers to never cache authenticated pages."""
    if "user_id" in session:
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        response.headers["Pragma"]        = "no-cache"
        response.headers["Expires"]       = "0"
    return response
# ──────────────────────────────────────────────
#  DATABASE HELPER
# ──────────────────────────────────────────────

def get_db():
    """Return a database connection with Row factory enabled."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

# ──────────────────────────────────────────────
#  DATABASE INITIALISATION
# ──────────────────────────────────────────────

def init_db():
    with get_db() as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS users (
                id       INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT    UNIQUE NOT NULL,
                password TEXT    NOT NULL,
                role     TEXT    NOT NULL DEFAULT 'user'
            );

            CREATE TABLE IF NOT EXISTS vehicles (
                id             INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id        INTEGER NOT NULL,
                vehicle_number TEXT    NOT NULL,
                vehicle_type   TEXT    NOT NULL,
                make           TEXT,
                model          TEXT,
                fuel_type      TEXT,
                engine_size    REAL,
                cylinders      INTEGER,
                UNIQUE(user_id, vehicle_number)
            );

            CREATE TABLE IF NOT EXISTS predictions (
                id               INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id          INTEGER NOT NULL,
                vehicle_id       INTEGER NOT NULL,
                vehicle_type     TEXT,
                make             TEXT,
                model            TEXT,
                fuel_type        TEXT,
                engine_size      REAL,
                cylinders        INTEGER,
                fuel_city        REAL,
                fuel_hwy         REAL,
                fuel_combined    REAL,
                mileage          REAL,
                vehicle_age      INTEGER,
                co2              REAL,
                status           TEXT,
                date             TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS alerts (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id    INTEGER NOT NULL,
                vehicle_id INTEGER,
                message    TEXT,
                date       TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
        """)

init_db()

# ──────────────────────────────────────────────
#  LOAD MODELS & ENCODERS
# ──────────────────────────────────────────────

def _load(filename):
    return joblib.load(os.path.join(BASE_DIR, "models", filename))

car_model         = _load("car_model.pkl")
car_make_encoder  = _load("car_make_encoder.pkl")
car_model_encoder = _load("car_model_encoder.pkl")
car_fuel_encoder  = _load("car_fuel_encoder.pkl")

bike_model         = _load("bike_model.pkl")
bike_make_encoder  = _load("bike_make_encoder.pkl")
bike_model_encoder = _load("bike_model_encoder.pkl")
bike_fuel_encoder  = _load("bike_fuel_encoder.pkl")

heavy_model         = _load("heavy_model.pkl")
heavy_make_encoder  = _load("heavy_make_encoder.pkl")
heavy_model_encoder = _load("heavy_model_encoder.pkl")
heavy_fuel_encoder  = _load("heavy_fuel_encoder.pkl")

# ──────────────────────────────────────────────
#  BUILD DROPDOWN MAPPINGS
# ──────────────────────────────────────────────

def build_dropdown(csv_file, make_enc, model_enc):
    """Return (sorted_makes, make→model_map, sorted_fuels) from a dataset CSV."""
    df = pd.read_csv(os.path.join(BASE_DIR, csv_file))

    makes = sorted(m for m in df["make"].unique() if m in make_enc.classes_)

    make_model_map = {}
    for make in makes:
        models = df[df["make"] == make]["model"].unique()
        valid  = sorted(m for m in models if m in model_enc.classes_)
        if valid:
            make_model_map[make] = valid

    fuels = sorted(df["fuel_type"].unique())
    return makes, make_model_map, fuels


car_makes,   car_make_model_map,   car_fuels   = build_dropdown(
    "Car_Dataset.csv",          car_make_encoder,   car_model_encoder)

bike_makes,  bike_make_model_map,  bike_fuels  = build_dropdown(
    "Bike_Dataset.csv",         bike_make_encoder,  bike_model_encoder)

heavy_makes, heavy_make_model_map, heavy_fuels = build_dropdown(
    "Heavy_Vehicle_Dataset.csv", heavy_make_encoder, heavy_model_encoder)

# Vehicle-type configuration registry
VEHICLE_CONFIG = {
    "car": {
        "ml_model":    car_model,
        "make_enc":    car_make_encoder,
        "model_enc":   car_model_encoder,
        "fuel_enc":    car_fuel_encoder,
        "makes":       car_makes,
        "model_map":   car_make_model_map,
        "fuels":       car_fuels,
        "low_limit":   120,
        "high_limit":  180,
        "fuel_map":    {"D": 0, "X": 1, "Z": 2},
    },
    "bike": {
        "ml_model":    bike_model,
        "make_enc":    bike_make_encoder,
        "model_enc":   bike_model_encoder,
        "fuel_enc":    bike_fuel_encoder,
        "makes":       bike_makes,
        "model_map":   bike_make_model_map,
        "fuels":       bike_fuels,
        "low_limit":   90,
        "high_limit":  150,
        "fuel_map":    None,
    },
    "heavy": {
        "ml_model":    heavy_model,
        "make_enc":    heavy_make_encoder,
        "model_enc":   heavy_model_encoder,
        "fuel_enc":    heavy_fuel_encoder,
        "makes":       heavy_makes,
        "model_map":   heavy_make_model_map,
        "fuels":       heavy_fuels,
        "low_limit":   200,
        "high_limit":  350,
        "fuel_map":    None,
    },
}

# ──────────────────────────────────────────────
#  AUTH DECORATORS
# ──────────────────────────────────────────────

def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if "user_id" not in session:
            flash("Please log in to continue.", "warning")
            return redirect(url_for("login"))
        return f(*args, **kwargs)
    return decorated


def admin_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if "user_id" not in session:
            return redirect(url_for("login"))
        if session.get("role") != "admin":
            flash("Admin access required.", "danger")
            return redirect(url_for("dashboard"))
        return f(*args, **kwargs)
    return decorated

# ──────────────────────────────────────────────
#  AI ANALYSIS ENGINE
# ──────────────────────────────────────────────

def generate_ai_analysis(vehicle_type, co2, status,
                          engine_size, cylinders,
                          fuel_city, fuel_hwy,
                          fuel_combined, mileage,
                          vehicle_age, fuel_type):
    """Return (explanation list, suggestions list, priority str, improvement int)."""
    explanation       = [f"Predicted CO₂ emission is {co2:.2f} g/km — classified as '{status}'."]
    suggestions       = []
    improvement_score = 0

    # ── Vehicle-specific analysis ──
    if vehicle_type == "car":
        if engine_size > 2.0:
            explanation.append("High engine displacement increases emissions in passenger vehicles.")
            improvement_score += 8
        if mileage < 14:
            explanation.append("Low mileage indicates poor fuel efficiency for a car.")
            improvement_score += 12
        if vehicle_age > 8:
            explanation.append("Older cars typically show higher combustion inefficiency.")
            improvement_score += 10
        if fuel_city - fuel_hwy > 3:
            explanation.append("Frequent city driving contributes to increased emissions.")
            improvement_score += 6

    elif vehicle_type == "bike":
        if engine_size > 0.5:
            explanation.append("Higher engine capacity motorcycles emit more CO₂.")
            improvement_score += 6
        if mileage < 35:
            explanation.append("Low mileage for a two-wheeler indicates inefficiency.")
            improvement_score += 10
        if vehicle_age > 6:
            explanation.append("Older bikes tend to produce higher emissions.")
            improvement_score += 8

    elif vehicle_type == "heavy":
        if cylinders >= 6:
            explanation.append("Heavy vehicles with more cylinders increase fuel combustion.")
            improvement_score += 10
        if fuel_combined > 15:
            explanation.append("High combined fuel consumption raises CO₂ output.")
            improvement_score += 12
        if vehicle_age > 10:
            explanation.append("Aging heavy engines reduce combustion efficiency.")
            improvement_score += 12

    # ── Status-based priority & suggestions ──
    if status == "High":
        priority = "CRITICAL"
        suggestions += [
            "Immediate maintenance required.",
            "Inspect combustion and fuel systems.",
            "Adopt emission-reducing driving practices.",
        ]
    elif status == "Moderate":
        priority = "WARNING"
        suggestions += [
            "Engine tuning is recommended.",
            "Improve driving efficiency to reduce emissions.",
        ]
    else:
        priority = "STABLE"
        suggestions += [
            "Emission levels are well controlled.",
            "Maintain your current maintenance schedule.",
        ]

    # ── Common suggestions ──
    if fuel_type == "D":
        suggestions.append("Regular diesel injector cleaning is recommended.")
    if mileage < 10:
        suggestions.append("Check tyre pressure and engine calibration.")

    return explanation, suggestions, priority, min(improvement_score, 40)

# ──────────────────────────────────────────────
#  ROUTES – AUTH
# ──────────────────────────────────────────────

@app.route("/")
def root():
    return redirect(url_for("login"))


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = request.form["username"].strip()
        password = request.form["password"]

        if not username or not password:
            flash("All fields are required.", "danger")
            return render_template("register.html")

        hashed = generate_password_hash(password)
        try:
            with get_db() as conn:
                conn.execute(
                    "INSERT INTO users (username, password, role) VALUES (?, ?, 'user')",
                    (username, hashed)
                )
            flash("Account created! Please log in.", "success")
            return redirect(url_for("login"))
        except sqlite3.IntegrityError:
            flash("Username already exists.", "danger")

    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form["username"].strip()
        password = request.form["password"]

        with get_db() as conn:
            user = conn.execute(
                "SELECT id, username, password, role FROM users WHERE username = ?",
                (username,)
            ).fetchone()

        if user and check_password_hash(user["password"], password):
            session.update({
                "user_id":  user["id"],
                "username": user["username"],
                "role":     user["role"],
            })
            return redirect(url_for("dashboard"))

        flash("Invalid username or password.", "danger")

    return render_template("login.html")


@app.route("/logout")
def logout():
    session.clear()
    flash("You have been logged out.", "info")
    return redirect(url_for("login"))

# ──────────────────────────────────────────────
#  ROUTES – DASHBOARD
# ──────────────────────────────────────────────

@app.route("/dashboard")
@login_required
def dashboard():
    with get_db() as conn:

        # ── System: count DISTINCT vehicles by their LATEST prediction status ──
        sys_rows = conn.execute("""
            SELECT status, COUNT(*) FROM (
                SELECT vehicle_id, status
                FROM predictions p1
                WHERE date = (
                    SELECT MAX(date) FROM predictions p2
                    WHERE p2.vehicle_id = p1.vehicle_id
                )
                GROUP BY vehicle_id
            )
            GROUP BY status
        """).fetchall()

        # ── User: count DISTINCT vehicles by their LATEST prediction status ──
        user_rows = conn.execute("""
            SELECT status, COUNT(*) FROM (
                SELECT vehicle_id, status
                FROM predictions p1
                WHERE user_id = ?
                AND date = (
                    SELECT MAX(date) FROM predictions p2
                    WHERE p2.vehicle_id = p1.vehicle_id
                    AND p2.user_id = p1.user_id
                )
                GROUP BY vehicle_id
            )
            GROUP BY status
        """, (session["user_id"],)).fetchall()

    sys_data  = {r[0]: r[1] for r in sys_rows}
    user_data = {r[0]: r[1] for r in user_rows}

    return render_template("dashboard.html",
        sys_low=      sys_data.get("Low",      0),
        sys_moderate= sys_data.get("Moderate", 0),
        sys_high=     sys_data.get("High",     0),
        user_low=     user_data.get("Low",      0),
        user_moderate=user_data.get("Moderate", 0),
        user_high=    user_data.get("High",     0),
    )

# ──────────────────────────────────────────────
#  ROUTES – VEHICLES
# ──────────────────────────────────────────────

@app.route("/add_vehicle", methods=["GET", "POST"])
@login_required
def add_vehicle():
    if request.method == "POST":
        vehicle_number = request.form.get("vehicle_number", "").strip().upper()
        vehicle_type   = request.form.get("vehicle_type", "")

        if not vehicle_number or vehicle_type not in VEHICLE_CONFIG:
            flash("Please provide a valid vehicle number and type.", "danger")
        else:
            try:
                with get_db() as conn:
                    conn.execute(
                        "INSERT INTO vehicles (user_id, vehicle_number, vehicle_type) VALUES (?, ?, ?)",
                        (session["user_id"], vehicle_number, vehicle_type)
                    )
                flash(f"Vehicle {vehicle_number} added successfully.", "success")
            except sqlite3.IntegrityError:
                flash("This vehicle number already exists in your account.", "warning")

    with get_db() as conn:
        vehicles = conn.execute(
            "SELECT id, vehicle_number, vehicle_type FROM vehicles WHERE user_id=?",
            (session["user_id"],)
        ).fetchall()

    return render_template("add_vehicle.html", vehicles=vehicles)


@app.route("/vehicle")
@login_required
def vehicle_select():
    return render_template("vehicle_select.html")


@app.route("/vehicle/<vehicle_type>")
@login_required
def vehicle_form(vehicle_type):
    cfg = VEHICLE_CONFIG.get(vehicle_type)
    if not cfg:
        flash("Invalid vehicle type.", "danger")
        return redirect(url_for("vehicle_select"))

    with get_db() as conn:
        vehicles = conn.execute(
            "SELECT id, vehicle_number FROM vehicles WHERE user_id=? AND vehicle_type=?",
            (session["user_id"], vehicle_type)
        ).fetchall()

    return render_template(
        "vehicle_form.html",
        vehicle_type=   vehicle_type,
        makes=          cfg["makes"],
        make_model_map= cfg["model_map"],
        fuels=          cfg["fuels"],
        vehicles=       vehicles,
    )

# ──────────────────────────────────────────────
#  ROUTES – PREDICTION
# ──────────────────────────────────────────────

@app.route("/predict/<vehicle_type>", methods=["POST"])
@login_required
def predict(vehicle_type):
    cfg = VEHICLE_CONFIG.get(vehicle_type)
    if not cfg:
        flash("Invalid vehicle type.", "danger")
        return redirect(url_for("vehicle_select"))

    vehicle_id = request.form.get("vehicle_id")

    # Verify ownership
    with get_db() as conn:
        vehicle_row = conn.execute(
            "SELECT id FROM vehicles WHERE id=? AND user_id=? AND vehicle_type=?",
            (vehicle_id, session["user_id"], vehicle_type)
        ).fetchone()

    if not vehicle_row:
        flash("Invalid vehicle selection.", "danger")
        return redirect(url_for("vehicle_form", vehicle_type=vehicle_type))

    # ── Parse form ──
    make       = request.form["make"]
    model_name = request.form["model"]
    fuel       = request.form["fuel_type"]

    engine_size    = float(request.form["engine_size"])
    cylinders      = int(request.form["cylinders"])
    fuel_city      = float(request.form["fuel_consumption_city"])
    fuel_hwy       = float(request.form["fuel_consumption_hwy"])
    fuel_combined  = float(request.form["fuel_consumption_combined"])
    mileage        = float(request.form["mileage"])
    vehicle_age    = int(request.form["vehicle_age"])

    # ── Encode features ──
    make_enc  = cfg["make_enc"].transform([make])[0]
    model_enc = cfg["model_enc"].transform([model_name])[0]

    if cfg["fuel_map"]:                                  # car has numeric fuel map
        fuel_enc = cfg["fuel_enc"].transform([cfg["fuel_map"][fuel]])[0]
    else:
        fuel_enc = cfg["fuel_enc"].transform([fuel])[0]

    features = np.array([[
        make_enc, model_enc, fuel_enc,
        engine_size, cylinders,
        fuel_city, fuel_hwy, fuel_combined,
        mileage, vehicle_age,
    ]])

    co2 = float(cfg["ml_model"].predict(features)[0])

    # ── Classify ──
    if co2 < cfg["low_limit"]:
        status = "Low"
    elif co2 < cfg["high_limit"]:
        status = "Moderate"
    else:
        status = "High"

    # ── AI Analysis ──
    explanation, suggestions, priority, improvement = generate_ai_analysis(
        vehicle_type, co2, status,
        engine_size, cylinders,
        fuel_city, fuel_hwy, fuel_combined,
        mileage, vehicle_age, fuel,
    )

    # ── Persist results ──
    full_report = (
        f"AI EMISSION REPORT\n"
        f"{'─'*40}\n"
        f"Vehicle Type : {vehicle_type.upper()}\n"
        f"CO₂ Level    : {co2:.2f} g/km\n"
        f"Status       : {status}\n"
        f"Priority     : {priority}\n"
        f"Improvement  : {improvement}%\n\n"
        f"Explanation:\n{' '.join(explanation)}\n\n"
        f"Suggestions:\n{' | '.join(suggestions)}"
    )

    with get_db() as conn:
        # Save AI report alert
        conn.execute(
            "INSERT INTO alerts (user_id, vehicle_id, message) VALUES (?, ?, ?)",
            (session["user_id"], vehicle_id, full_report)
        )

        # Update vehicle master data (first prediction only)
        existing = conn.execute(
            "SELECT make FROM vehicles WHERE id=? AND user_id=?",
            (vehicle_id, session["user_id"])
        ).fetchone()

        if existing and existing["make"] is None:
            conn.execute(
                """UPDATE vehicles
                   SET make=?, model=?, fuel_type=?, engine_size=?, cylinders=?
                   WHERE id=? AND user_id=?""",
                (make, model_name, fuel, engine_size, cylinders,
                 vehicle_id, session["user_id"])
            )

        # Save prediction record
        conn.execute(
            """INSERT INTO predictions
               (user_id, vehicle_id, vehicle_type, make, model, fuel_type,
                engine_size, cylinders, fuel_city, fuel_hwy,
                fuel_combined, mileage, vehicle_age, co2, status)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (session["user_id"], vehicle_id, vehicle_type,
             make, model_name, fuel,
             engine_size, cylinders,
             fuel_city, fuel_hwy, fuel_combined,
             mileage, vehicle_age, co2, status)
        )

    return render_template(
        "result.html",
        co2=          round(co2, 2),
        status=       status,
        priority=     priority,
        improvement=  improvement,
        vehicle_type= vehicle_type,
        make=         make,
        model=        model_name,
        explanation=  explanation,
        suggestions=  suggestions,
    )

# ──────────────────────────────────────────────
#  ROUTES – HISTORY
# ──────────────────────────────────────────────

@app.route("/history")
@login_required
def history():
    with get_db() as conn:
        records = conn.execute(
            """SELECT v.vehicle_number, p.vehicle_type,
                      p.make, p.model, p.co2, p.status, p.date
               FROM predictions p
               JOIN vehicles v ON p.vehicle_id = v.id
               WHERE p.user_id=?
               ORDER BY p.id DESC""",
            (session["user_id"],)
        ).fetchall()

    return render_template("history.html", records=records)

# ──────────────────────────────────────────────
#  ROUTES – ALERTS
# ──────────────────────────────────────────────

@app.route("/alerts")
@login_required
def alerts():
    with get_db() as conn:
        reports = conn.execute(
            "SELECT message, date FROM alerts WHERE user_id=? ORDER BY id DESC",
            (session["user_id"],)
        ).fetchall()

    last_report       = reports[0]    if reports         else None
    previous_reports  = reports[1:]   if len(reports) > 1 else []

    return render_template("alerts.html",
        last_report=      last_report,
        previous_reports= previous_reports,
    )

# ──────────────────────────────────────────────
#  ROUTES – ANALYTICS
# ──────────────────────────────────────────────

# ════════════════════════════════════════════════════════════
#  ADD these at the TOP of app.py (module level, outside any function)
# ════════════════════════════════════════════════════════════

from collections import defaultdict

THRESHOLDS = {
    "car":   {"low": 120, "high": 180},
    "bike":  {"low": 90,  "high": 150},
    "heavy": {"low": 200, "high": 350},
}

def classify_emission(co2, vehicle_type):
    t = THRESHOLDS.get(str(vehicle_type).lower(), THRESHOLDS["car"])
    if co2 < t["low"]:   return "Low"
    if co2 < t["high"]:  return "Moderate"
    return "High"


# ════════════════════════════════════════════════════════════
#  REPLACE your /analytics route with this
# ════════════════════════════════════════════════════════════

@app.route("/analytics")
@login_required
def analytics():
    period = request.args.get("period", "all")

    period_filter = ""
    if period == "week":
        period_filter = "AND p.date >= datetime('now', '-7 days')"
    elif period == "month":
        period_filter = "AND p.date >= datetime('now', '-30 days')"
    elif period == "year":
        period_filter = "AND p.date >= datetime('now', '-1 year')"

    with get_db() as conn:

        # ── All predictions with vehicle type ──
        rows = conn.execute(
            f"""SELECT p.date, p.co2, v.vehicle_type
                FROM predictions p
                JOIN vehicles v ON p.vehicle_id = v.id
                WHERE p.user_id = ? {period_filter}
                ORDER BY p.date ASC""",
            (session["user_id"],)
        ).fetchall()

        # ── Per-type trend lists (flat, no nested dicts) ──
        car_dates    = []
        car_co2      = []
        car_statuses = []

        bike_dates    = []
        bike_co2      = []
        bike_statuses = []

        heavy_dates    = []
        heavy_co2      = []
        heavy_statuses = []

        low = moderate = high = 0

        for r in rows:
            vtype  = str(r["vehicle_type"]).lower()
            co2val = float(r["co2"])
            status = classify_emission(co2val, vtype)
            date   = str(r["date"])

            if vtype == "car":
                car_dates.append(date)
                car_co2.append(co2val)
                car_statuses.append(status)
            elif vtype == "bike":
                bike_dates.append(date)
                bike_co2.append(co2val)
                bike_statuses.append(status)
            elif vtype == "heavy":
                heavy_dates.append(date)
                heavy_co2.append(co2val)
                heavy_statuses.append(status)
            else:
                # unknown type — fallback to car bucket
                car_dates.append(date)
                car_co2.append(co2val)
                car_statuses.append(status)

            if status == "Low":        low      += 1
            elif status == "Moderate": moderate += 1
            else:                      high     += 1

        all_co2 = [float(r["co2"]) for r in rows]
        avg_co2 = round(sum(all_co2) / len(all_co2), 2) if all_co2 else 0
        total_preds = low + moderate + high

        # ── Per-vehicle aggregates ──
        vehicle_rows = conn.execute(
            f"""SELECT
                    v.vehicle_number,
                    v.vehicle_type,
                    p.vehicle_id   AS vehicle_id,
                    COUNT(p.id)    AS total,
                    AVG(p.co2)     AS avg_co2,
                    MIN(p.co2)     AS min_co2,
                    MAX(p.co2)     AS max_co2
                FROM predictions p
                JOIN vehicles v ON p.vehicle_id = v.id
                WHERE p.user_id = ? {period_filter}
                GROUP BY p.vehicle_id
                ORDER BY avg_co2 ASC""",
            (session["user_id"],)
        ).fetchall()

        # ── Per-vehicle status counts ──
        all_preds = conn.execute(
            f"""SELECT p.vehicle_id, p.co2, v.vehicle_type
                FROM predictions p
                JOIN vehicles v ON p.vehicle_id = v.id
                WHERE p.user_id = ? {period_filter}""",
            (session["user_id"],)
        ).fetchall()

        vid_counts = defaultdict(lambda: {"Low": 0, "Moderate": 0, "High": 0})
        for pr in all_preds:
            s = classify_emission(float(pr["co2"]), pr["vehicle_type"])
            vid_counts[pr["vehicle_id"]][s] += 1

        # ── Last status per vehicle ──
        last_preds = conn.execute(
            f"""SELECT p.vehicle_id, p.co2, v.vehicle_type
                FROM predictions p
                JOIN vehicles v ON p.vehicle_id = v.id
                WHERE p.user_id = ? {period_filter}
                  AND p.id = (
                      SELECT MAX(p2.id) FROM predictions p2
                      WHERE p2.vehicle_id = p.vehicle_id
                        AND p2.user_id    = p.user_id
                  )""",
            (session["user_id"],)
        ).fetchall()

        last_status_map = {
            r["vehicle_id"]: classify_emission(float(r["co2"]), r["vehicle_type"])
            for r in last_preds
        }

    # ── Build chart lists (all plain Python lists of str/float) ──
    vehicle_summary         = []
    vehicle_labels          = []
    vehicle_avg_co2         = []
    vehicle_avg_statuses    = []
    vehicle_low_counts      = []
    vehicle_moderate_counts = []
    vehicle_high_counts     = []

    for r in vehicle_rows:
        vid      = r["vehicle_id"]
        vtype    = str(r["vehicle_type"])
        avg      = round(float(r["avg_co2"]), 1)
        avg_stat = classify_emission(avg, vtype)
        cnts     = vid_counts[vid]

        vehicle_summary.append({
            "vehicle_number": str(r["vehicle_number"]),
            "vehicle_type":   vtype,
            "total":          int(r["total"]),
            "avg_co2":        avg,
            "avg_status":     avg_stat,
            "best_status":    classify_emission(float(r["min_co2"]), vtype),
            "worst_status":   classify_emission(float(r["max_co2"]), vtype),
            "last_status":    last_status_map.get(vid, "—"),
        })

        vehicle_labels.append(str(r["vehicle_number"]))
        vehicle_avg_co2.append(avg)
        vehicle_avg_statuses.append(avg_stat)
        vehicle_low_counts.append(int(cnts["Low"]))
        vehicle_moderate_counts.append(int(cnts["Moderate"]))
        vehicle_high_counts.append(int(cnts["High"]))

    return render_template(
        "analytics.html",
        # KPI
        avg_co2=avg_co2,
        low=low,
        moderate=moderate,
        high=high,
        period=period,
        total_preds=total_preds,
        # Car trend — flat lists
        car_dates=car_dates,
        car_co2=car_co2,
        car_statuses=car_statuses,
        # Bike trend — flat lists
        bike_dates=bike_dates,
        bike_co2=bike_co2,
        bike_statuses=bike_statuses,
        # Heavy trend — flat lists
        heavy_dates=heavy_dates,
        heavy_co2=heavy_co2,
        heavy_statuses=heavy_statuses,
        # Per-vehicle chart arrays
        vehicle_labels=vehicle_labels,
        vehicle_avg_co2=vehicle_avg_co2,
        vehicle_avg_statuses=vehicle_avg_statuses,
        vehicle_low_counts=vehicle_low_counts,
        vehicle_moderate_counts=vehicle_moderate_counts,
        vehicle_high_counts=vehicle_high_counts,
        # Per-vehicle table
        vehicle_summary=vehicle_summary,
    )

# ──────────────────────────────────────────────
#  ROUTES – OVERVIEW
# ──────────────────────────────────────────────

@app.route("/overview")
def overview():
    return render_template("overview.html")

# ──────────────────────────────────────────────
#  ROUTES – ADMIN
# ──────────────────────────────────────────────

@app.route("/admin")
@admin_required
def admin_dashboard():
    with get_db() as conn:
        total_users       = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
        total_predictions = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]

        status_rows = conn.execute(
            "SELECT status, COUNT(*) as cnt FROM predictions GROUP BY status"
        ).fetchall()
        status_counts = {r["status"]: r["cnt"] for r in status_rows}

        users = conn.execute("SELECT id, username, role FROM users").fetchall()

        recent_predictions = conn.execute(
            """SELECT u.username, p.vehicle_type, p.make, p.model,
                      p.co2, p.status, p.date
               FROM predictions p
               JOIN users u ON p.user_id = u.id
               ORDER BY p.id DESC LIMIT 10"""
        ).fetchall()

    return render_template(
        "admin_dashboard.html",
        total_users=        total_users,
        total_predictions=  total_predictions,
        low_count=          status_counts.get("Low",      0),
        moderate_count=     status_counts.get("Moderate", 0),
        high_count=         status_counts.get("High",     0),
        users=              users,
        recent_predictions= recent_predictions,
    )

# ──────────────────────────────────────────────
#  ROUTES – API (Auto-fill)
# ──────────────────────────────────────────────

@app.route("/api/vehicle/<int:vehicle_id>")
@login_required
def get_vehicle_details(vehicle_id):
    with get_db() as conn:
        vehicle = conn.execute(
            """SELECT make, model, fuel_type, engine_size, cylinders
               FROM vehicles WHERE id=? AND user_id=?""",
            (vehicle_id, session["user_id"])
        ).fetchone()

    if vehicle:
        return jsonify({
            "make":        vehicle["make"],
            "model":       vehicle["model"],
            "fuel_type":   vehicle["fuel_type"],
            "engine_size": vehicle["engine_size"],
            "cylinders":   vehicle["cylinders"],
        })

    return jsonify({"error": "Vehicle not found"}), 404


@app.route("/api/models/<vehicle_type>/<make>")
@login_required
def get_models_for_make(vehicle_type, make):
    """Return models list for a given vehicle type + make (used by dynamic dropdowns)."""
    cfg = VEHICLE_CONFIG.get(vehicle_type)
    if not cfg:
        return jsonify([])
    models = cfg["model_map"].get(make, [])
    return jsonify(models)

# ──────────────────────────────────────────────
#  RUN
# ──────────────────────────────────────────────

if __name__ == "__main__":
    debug_mode = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    app.run(debug=debug_mode)