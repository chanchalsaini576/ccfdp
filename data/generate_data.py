"""
generate_data.py
-----------------
Generates a realistic, severely imbalanced credit-card transaction dataset
(<0.5% fraud) for the project:

    "Explainable AI-Driven Credit Card Fraud Detection System
     with Real-Time Risk Monitoring"

We do NOT use the public Kaggle "creditcard.csv" (PCA-anonymised V1..V28)
because it hides real feature meaning and makes SHAP explanations useless
for a viva demo (nobody can explain what "V14" means to an examiner).
Instead we simulate human-readable, domain-realistic features so that the
SHAP explanations you show in the dashboard actually make sense:

    amount, hour_of_day, day_of_week, distance_from_home_km,
    distance_from_last_txn_km, txn_per_hour, merchant_category,
    is_online, is_foreign_country, card_present, avg_amount_30d,
    account_age_days, is_new_merchant, velocity_last_hour

Fraud patterns injected (based on well known fraud behaviour patterns
described in the literature, e.g. Dal Pozzolo et al. 2015, Bhattacharyya
et al. 2011):
    - Sudden high-value purchase far from home
    - Card-not-present + foreign country + new merchant combo
    - Burst of transactions in a short time window (velocity attack)
    - Late-night / odd-hour activity
"""

import numpy as np
import pandas as pd
from pathlib import Path

RNG = np.random.default_rng(42)
N_SAMPLES = 50_000
FRAUD_RATE = 0.0045  # ~0.45% -> matches "<0.5%" stated in the synopsis

MERCHANT_CATEGORIES = [
    "grocery", "restaurant", "fuel", "electronics", "clothing",
    "travel", "pharmacy", "entertainment", "utility_bill", "jewellery",
]


def _base_legit_row():
    hour = RNG.choice(range(24), p=_hour_weights())
    return {
        "amount": round(np.abs(RNG.normal(1800, 1200)) + 50, 2),
        "hour_of_day": hour,
        "day_of_week": RNG.integers(0, 7),
        "distance_from_home_km": round(np.abs(RNG.normal(5, 8)), 2),
        "distance_from_last_txn_km": round(np.abs(RNG.normal(3, 6)), 2),
        "txn_per_hour": RNG.integers(1, 3),
        "merchant_category": RNG.choice(MERCHANT_CATEGORIES,
                                         p=_merchant_weights()),
        "is_online": RNG.choice([0, 1], p=[0.7, 0.3]),
        "is_foreign_country": RNG.choice([0, 1], p=[0.97, 0.03]),
        "card_present": RNG.choice([0, 1], p=[0.35, 0.65]),
        "avg_amount_30d": round(np.abs(RNG.normal(1800, 700)), 2),
        "account_age_days": RNG.integers(30, 3650),
        "is_new_merchant": RNG.choice([0, 1], p=[0.85, 0.15]),
        "velocity_last_hour": RNG.integers(0, 2),
        "is_fraud": 0,
    }


def _hour_weights():
    # legit spending peaks daytime/evening, low at 2-5 AM
    w = np.array([0.5,0.3,0.2,0.2,0.3,0.5,1,2,3,3.5,3.5,3.5,
                  4,4,3.5,3.5,3.5,4,4.5,4,3,2,1.5,1])
    return w / w.sum()


def _merchant_weights():
    w = np.array([3, 2.5, 2, 1.2, 1.5, 0.8, 1.5, 1.2, 1.5, 0.4])
    return w / w.sum()


def _fraud_row():
    """Injects one of three realistic fraud patterns."""
    pattern = RNG.choice(["odd_far_highvalue", "cnp_foreign_new", "velocity_burst"],
                         p=[0.4, 0.35, 0.25])
    row = _base_legit_row()
    row["is_fraud"] = 1

    if pattern == "odd_far_highvalue":
        row["hour_of_day"] = int(RNG.choice([1, 2, 3, 4, 23]))
        row["amount"] = round(np.abs(RNG.normal(9500, 4000)) + 3000, 2)
        row["distance_from_home_km"] = round(np.abs(RNG.normal(650, 300)) + 100, 2)
        row["distance_from_last_txn_km"] = round(np.abs(RNG.normal(500, 250)) + 80, 2)
        row["card_present"] = 0
        row["merchant_category"] = RNG.choice(["electronics", "jewellery", "travel"])

    elif pattern == "cnp_foreign_new":
        row["is_online"] = 1
        row["is_foreign_country"] = 1
        row["is_new_merchant"] = 1
        row["card_present"] = 0
        row["amount"] = round(np.abs(RNG.normal(6000, 3000)) + 1500, 2)
        row["merchant_category"] = RNG.choice(["electronics", "jewellery", "entertainment"])
        row["account_age_days"] = int(RNG.integers(30, 400))

    else:  # velocity_burst
        row["txn_per_hour"] = int(RNG.integers(5, 12))
        row["velocity_last_hour"] = int(RNG.integers(4, 10))
        row["amount"] = round(np.abs(RNG.normal(2500, 1500)) + 300, 2)
        row["distance_from_last_txn_km"] = round(np.abs(RNG.normal(200, 150)) + 20, 2)
        row["card_present"] = 0

    # ratio vs personal average spend -> strong, human-explainable signal
    row["amount_to_avg_ratio"] = round(row["amount"] / max(row["avg_amount_30d"], 1), 2)
    return row


def generate():
    n_fraud = int(N_SAMPLES * FRAUD_RATE)
    n_legit = N_SAMPLES - n_fraud

    legit_rows = [_base_legit_row() for _ in range(n_legit)]
    fraud_rows = [_fraud_row() for _ in range(n_fraud)]

    df = pd.DataFrame(legit_rows + fraud_rows)
    df["amount_to_avg_ratio"] = df.get(
        "amount_to_avg_ratio",
        (df["amount"] / df["avg_amount_30d"].clip(lower=1)).round(2)
    )
    # recompute for legit rows too (they were created before the column existed)
    mask = df["amount_to_avg_ratio"].isna()
    df.loc[mask, "amount_to_avg_ratio"] = (
        df.loc[mask, "amount"] / df.loc[mask, "avg_amount_30d"].clip(lower=1)
    ).round(2)

    df["transaction_id"] = ["TXN" + str(100000 + i) for i in range(len(df))]
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)  # shuffle

    cols = ["transaction_id", "amount", "hour_of_day", "day_of_week",
            "distance_from_home_km", "distance_from_last_txn_km",
            "txn_per_hour", "velocity_last_hour", "merchant_category",
            "is_online", "is_foreign_country", "card_present",
            "avg_amount_30d", "amount_to_avg_ratio", "account_age_days",
            "is_new_merchant", "is_fraud"]
    df = df[cols]
    return df


if __name__ == "__main__":
    out_dir = Path(__file__).resolve().parent
    df = generate()
    out_path = out_dir / "transactions.csv"
    df.to_csv(out_path, index=False)
    print(f"Generated {len(df)} transactions -> {out_path}")
    print(f"Fraud count: {df['is_fraud'].sum()} ({df['is_fraud'].mean()*100:.3f}%)")
