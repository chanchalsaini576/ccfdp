"""
app.py
------
Flask REST API + dashboard for the project:
"Explainable AI-Driven Credit Card Fraud Detection System with
Real-Time Risk Monitoring"

Routes
------
GET  /                     -> main analyst dashboard (live feed + stats)
GET  /about                -> project info / literature review page
GET  /api/new_transaction  -> simulates ONE incoming transaction, scores it,
                               returns risk score + SHAP explanation (JSON)
GET  /api/stats            -> running session stats for the dashboard header
POST /api/feedback         -> analyst marks an alert as confirmed fraud / false positive
"""

import json
import random
import uuid
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"

app = Flask(__name__,
            template_folder=str(ROOT / "templates"),
            static_folder=str(ROOT / "static"))

# ---------------------------------------------------------------- load artifacts
model = joblib.load(MODELS_DIR / "best_model.pkl")
scaler = joblib.load(MODELS_DIR / "scaler.pkl")
explainer = joblib.load(MODELS_DIR / "explainer.pkl")
with open(MODELS_DIR / "metadata.json") as f:
    META = json.load(f)

FEATURE_COLS = META["feature_cols"]
MERCHANT_CATEGORIES = META["merchant_categories"]
THRESHOLD = META["decision_threshold"]

FEATURE_LABELS = {
    "amount": "Transaction amount",
    "hour_of_day": "Hour of day",
    "day_of_week": "Day of week",
    "distance_from_home_km": "Distance from home",
    "distance_from_last_txn_km": "Distance from last transaction",
    "txn_per_hour": "Transactions this hour",
    "velocity_last_hour": "Card velocity (last hour)",
    "merchant_category_enc": "Merchant category",
    "is_online": "Online / card-not-present",
    "is_foreign_country": "Foreign country transaction",
    "card_present": "Card physically present",
    "avg_amount_30d": "30-day average spend",
    "amount_to_avg_ratio": "Amount vs. usual spend ratio",
    "account_age_days": "Account age",
    "is_new_merchant": "First time at this merchant",
}

RNG = random.Random()

# session-level in-memory stats (reset when the server restarts -- fine for a demo)
STATS = {"total": 0, "flagged": 0, "confirmed_fraud": 0, "false_positive": 0}
FEED = []  # keeps last N transactions for the "/api/stats recent" view


# ---------------------------------------------------------------- transaction simulator
def _simulate_transaction(force_fraud=None):
    """Mirrors data/generate_data.py's distributions so demo traffic looks
    exactly like the data the model was trained/tested on."""
    is_fraud_pattern = force_fraud if force_fraud is not None else (RNG.random() < 0.06)
    # NOTE: 6% here (not the true-world 0.45%) purely so a classroom demo
    # actually shows alerts without the examiner waiting a long time.
    # The MODEL ITSELF was trained on the realistic <0.5% distribution.

    hour_weights = [0.5,0.3,0.2,0.2,0.3,0.5,1,2,3,3.5,3.5,3.5,
                    4,4,3.5,3.5,3.5,4,4.5,4,3,2,1.5,1]
    hour_weights = np.array(hour_weights) / sum(hour_weights)

    if not is_fraud_pattern:
        txn = {
            "amount": round(abs(RNG.gauss(1800, 1200)) + 50, 2),
            "hour_of_day": int(np.random.choice(range(24), p=hour_weights)),
            "day_of_week": RNG.randint(0, 6),
            "distance_from_home_km": round(abs(RNG.gauss(5, 8)), 2),
            "distance_from_last_txn_km": round(abs(RNG.gauss(3, 6)), 2),
            "txn_per_hour": RNG.randint(1, 2),
            "velocity_last_hour": RNG.randint(0, 1),
            "merchant_category": RNG.choice(MERCHANT_CATEGORIES),
            "is_online": RNG.choices([0, 1], weights=[0.7, 0.3])[0],
            "is_foreign_country": RNG.choices([0, 1], weights=[0.97, 0.03])[0],
            "card_present": RNG.choices([0, 1], weights=[0.35, 0.65])[0],
            "avg_amount_30d": round(abs(RNG.gauss(1800, 700)), 2),
            "account_age_days": RNG.randint(30, 3650),
            "is_new_merchant": RNG.choices([0, 1], weights=[0.85, 0.15])[0],
        }
        label = "legit"
    else:
        pattern = RNG.choice(["odd_far_highvalue", "cnp_foreign_new", "velocity_burst"])
        if pattern == "odd_far_highvalue":
            txn = {
                "amount": round(abs(RNG.gauss(9500, 4000)) + 3000, 2),
                "hour_of_day": RNG.choice([1, 2, 3, 4, 23]),
                "day_of_week": RNG.randint(0, 6),
                "distance_from_home_km": round(abs(RNG.gauss(650, 300)) + 100, 2),
                "distance_from_last_txn_km": round(abs(RNG.gauss(500, 250)) + 80, 2),
                "txn_per_hour": RNG.randint(1, 2),
                "velocity_last_hour": RNG.randint(0, 1),
                "merchant_category": RNG.choice(["electronics", "jewellery", "travel"]),
                "is_online": 0,
                "is_foreign_country": RNG.choices([0, 1], weights=[0.6, 0.4])[0],
                "card_present": 0,
                "avg_amount_30d": round(abs(RNG.gauss(1800, 700)), 2),
                "account_age_days": RNG.randint(30, 3650),
                "is_new_merchant": RNG.choices([0, 1], weights=[0.6, 0.4])[0],
            }
        elif pattern == "cnp_foreign_new":
            txn = {
                "amount": round(abs(RNG.gauss(6000, 3000)) + 1500, 2),
                "hour_of_day": RNG.randint(0, 23),
                "day_of_week": RNG.randint(0, 6),
                "distance_from_home_km": round(abs(RNG.gauss(400, 200)) + 50, 2),
                "distance_from_last_txn_km": round(abs(RNG.gauss(250, 150)) + 30, 2),
                "txn_per_hour": RNG.randint(1, 3),
                "velocity_last_hour": RNG.randint(0, 2),
                "merchant_category": RNG.choice(["electronics", "jewellery", "entertainment"]),
                "is_online": 1,
                "is_foreign_country": 1,
                "card_present": 0,
                "avg_amount_30d": round(abs(RNG.gauss(1800, 700)), 2),
                "account_age_days": RNG.randint(30, 400),
                "is_new_merchant": 1,
            }
        else:
            txn = {
                "amount": round(abs(RNG.gauss(2500, 1500)) + 300, 2),
                "hour_of_day": RNG.randint(0, 23),
                "day_of_week": RNG.randint(0, 6),
                "distance_from_home_km": round(abs(RNG.gauss(50, 40)), 2),
                "distance_from_last_txn_km": round(abs(RNG.gauss(200, 150)) + 20, 2),
                "txn_per_hour": RNG.randint(5, 12),
                "velocity_last_hour": RNG.randint(4, 10),
                "merchant_category": RNG.choice(MERCHANT_CATEGORIES),
                "is_online": 1,
                "is_foreign_country": RNG.choices([0, 1], weights=[0.7, 0.3])[0],
                "card_present": 0,
                "avg_amount_30d": round(abs(RNG.gauss(1800, 700)), 2),
                "account_age_days": RNG.randint(30, 3650),
                "is_new_merchant": RNG.choices([0, 1], weights=[0.6, 0.4])[0],
            }
        label = "fraud_pattern"

    txn["amount_to_avg_ratio"] = round(txn["amount"] / max(txn["avg_amount_30d"], 1), 2)
    txn["transaction_id"] = "TXN" + uuid.uuid4().hex[:8].upper()
    txn["timestamp"] = datetime.now().strftime("%H:%M:%S")
    txn["_ground_truth_pattern"] = label
    return txn


def _score_transaction(txn):
    cat_map = {c: i for i, c in enumerate(MERCHANT_CATEGORIES)}
    row = {**txn, "merchant_category_enc": cat_map[txn["merchant_category"]]}
    X = pd.DataFrame([[row[c] for c in FEATURE_COLS]], columns=FEATURE_COLS)
    X_scaled = pd.DataFrame(scaler.transform(X), columns=FEATURE_COLS)

    proba = float(model.predict_proba(X_scaled)[0, 1])
    is_alert = proba >= THRESHOLD

    shap_values = explainer.shap_values(X_scaled)
    if isinstance(shap_values, list):  # some explainers return per-class list
        sv = shap_values[1][0]
    else:
        sv = shap_values[0]
        if hasattr(sv, "ndim") and np.ndim(sv) > 1:
            sv = sv[:, 1]

    contributions = []
    for feat, val, contrib in zip(FEATURE_COLS, X.iloc[0].values, sv):
        contributions.append({
            "feature": FEATURE_LABELS.get(feat, feat),
            "value": _human_value(feat, val, txn),
            "contribution": round(float(contrib), 4),
        })
    contributions.sort(key=lambda c: abs(c["contribution"]), reverse=True)
    top_contributions = contributions[:6]

    return proba, is_alert, top_contributions


def _human_value(feat, raw_val, txn):
    if feat == "merchant_category_enc":
        return txn["merchant_category"]
    if feat in ("is_online", "is_foreign_country", "card_present", "is_new_merchant"):
        return "Yes" if raw_val else "No"
    if feat == "amount" or feat == "avg_amount_30d":
        return f"Rs. {raw_val:,.2f}"
    if feat in ("distance_from_home_km", "distance_from_last_txn_km"):
        return f"{raw_val:.1f} km"
    if feat == "amount_to_avg_ratio":
        return f"{raw_val:.2f}x"
    return str(raw_val)


# ---------------------------------------------------------------------- routes
@app.route("/")
def dashboard():
    return render_template("index.html", best_model=META["best_model"],
                            results=META["results"])


@app.route("/about")
def about():
    return render_template("about.html", results=META["results"],
                            best_model=META["best_model"])


@app.route("/api/new_transaction")
def api_new_transaction():
    force = request.args.get("force")  # "fraud" | "legit" | None
    force_fraud = True if force == "fraud" else (False if force == "legit" else None)

    txn = _simulate_transaction(force_fraud=force_fraud)
    proba, is_alert, contributions = _score_transaction(txn)

    STATS["total"] += 1
    if is_alert:
        STATS["flagged"] += 1

    result = {
        "transaction_id": txn["transaction_id"],
        "timestamp": txn["timestamp"],
        "amount": txn["amount"],
        "merchant_category": txn["merchant_category"],
        "is_online": bool(txn["is_online"]),
        "is_foreign_country": bool(txn["is_foreign_country"]),
        "card_present": bool(txn["card_present"]),
        "distance_from_home_km": txn["distance_from_home_km"],
        "risk_score": round(proba * 100, 1),
        "is_alert": bool(is_alert),
        "contributions": contributions,
        "threshold": round(THRESHOLD * 100, 1),
    }
    FEED.insert(0, result)
    del FEED[200:]
    return jsonify(result)


@app.route("/api/stats")
def api_stats():
    return jsonify(STATS)


@app.route("/api/feedback", methods=["POST"])
def api_feedback():
    data = request.get_json(force=True)
    verdict = data.get("verdict")
    if verdict == "confirmed_fraud":
        STATS["confirmed_fraud"] += 1
    elif verdict == "false_positive":
        STATS["false_positive"] += 1
    return jsonify(STATS)


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
