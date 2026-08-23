"""
train_model.py
---------------
Implements the methodology exactly as stated in the project synopsis:

    "Apply standard scaling and train-test splitting -> balance training
     set via SMOTE -> train ML models -> generate SHAP feature
     attributions -> display real-time transaction alerts via Flask
     REST API dashboard."

Steps:
  1. Load data/transactions.csv
  2. Encode categorical column (merchant_category) + scale numeric features
  3. Train/test split (stratified, so the tiny fraud class is represented
     in both sets)
  4. Apply SMOTE to the TRAINING split only (never to the test split --
     this is the "without data leakage" requirement from the synopsis)
  5. Train Logistic Regression, Random Forest, XGBoost
  6. Evaluate all three with PR-AUC and ROC-AUC (right metrics for a
     severely imbalanced problem -- plain accuracy is meaningless here)
  7. Pick the best model by PR-AUC, save it + scaler + encoder + a SHAP
     TreeExplainer/LinearExplainer background so the Flask app can
     produce instant per-transaction explanations.
"""

import json
import joblib
import numpy as np
import pandas as pd
import shap
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score, roc_auc_score, classification_report,
    precision_recall_curve
)
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "transactions.csv"
MODELS_DIR = ROOT / "models"
MODELS_DIR.mkdir(exist_ok=True)

FEATURE_COLS = [
    "amount", "hour_of_day", "day_of_week", "distance_from_home_km",
    "distance_from_last_txn_km", "txn_per_hour", "velocity_last_hour",
    "merchant_category_enc", "is_online", "is_foreign_country",
    "card_present", "avg_amount_30d", "amount_to_avg_ratio",
    "account_age_days", "is_new_merchant",
]

MERCHANT_CATEGORIES = [
    "grocery", "restaurant", "fuel", "electronics", "clothing",
    "travel", "pharmacy", "entertainment", "utility_bill", "jewellery",
]


def load_and_prepare():
    df = pd.read_csv(DATA_PATH)
    cat_map = {c: i for i, c in enumerate(MERCHANT_CATEGORIES)}
    df["merchant_category_enc"] = df["merchant_category"].map(cat_map)
    X = df[FEATURE_COLS].copy()
    y = df["is_fraud"].copy()
    return df, X, y, cat_map


def main():
    print("Loading data ...")
    df, X, y, cat_map = load_and_prepare()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )
    print(f"Train size: {len(X_train)}  Test size: {len(X_test)}")
    print(f"Fraud in train: {y_train.sum()}  Fraud in test: {y_test.sum()}")

    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train), columns=FEATURE_COLS, index=X_train.index
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test), columns=FEATURE_COLS, index=X_test.index
    )

    print("Applying SMOTE on TRAIN split only (no leakage into test) ...")
    smote = SMOTE(random_state=42, k_neighbors=5)
    X_train_bal, y_train_bal = smote.fit_resample(X_train_scaled, y_train)
    print(f"After SMOTE -> train size: {len(X_train_bal)}, "
          f"fraud ratio: {y_train_bal.mean():.3f}")

    models = {
        "logistic_regression": LogisticRegression(max_iter=1000, random_state=42),
        "random_forest": RandomForestClassifier(
            n_estimators=300, max_depth=10, random_state=42, n_jobs=-1
        ),
        "xgboost": XGBClassifier(
            n_estimators=300, max_depth=5, learning_rate=0.08,
            eval_metric="aucpr", random_state=42, n_jobs=-1
        ),
    }

    results = {}
    fitted = {}
    for name, model in models.items():
        print(f"\nTraining {name} ...")
        model.fit(X_train_bal, y_train_bal)
        proba = model.predict_proba(X_test_scaled)[:, 1]
        pr_auc = average_precision_score(y_test, proba)
        roc_auc = roc_auc_score(y_test, proba)
        results[name] = {"pr_auc": round(pr_auc, 4), "roc_auc": round(roc_auc, 4)}
        fitted[name] = model
        print(f"{name}: PR-AUC={pr_auc:.4f}  ROC-AUC={roc_auc:.4f}")
        print(classification_report(y_test, (proba > 0.5).astype(int), digits=3))

    best_name = max(results, key=lambda k: results[k]["pr_auc"])
    best_model = fitted[best_name]
    print(f"\nBest model by PR-AUC: {best_name} -> {results[best_name]}")

    # Threshold chosen from precision-recall curve of the best model
    proba_best = best_model.predict_proba(X_test_scaled)[:, 1]
    precisions, recalls, thresholds = precision_recall_curve(y_test, proba_best)
    f1s = 2 * precisions * recalls / (precisions + recalls + 1e-9)
    best_idx = np.nanargmax(f1s[:-1]) if len(thresholds) else 0
    best_threshold = float(thresholds[best_idx]) if len(thresholds) else 0.5

    print("Building SHAP explainer ...")
    if best_name == "logistic_regression":
        background = shap.sample(X_train_bal, 200, random_state=42)
        explainer = shap.LinearExplainer(best_model, background)
    else:
        explainer = shap.TreeExplainer(best_model)

    joblib.dump(best_model, MODELS_DIR / "best_model.pkl")
    joblib.dump(scaler, MODELS_DIR / "scaler.pkl")
    joblib.dump(explainer, MODELS_DIR / "explainer.pkl")

    with open(MODELS_DIR / "metadata.json", "w") as f:
        json.dump({
            "feature_cols": FEATURE_COLS,
            "merchant_categories": MERCHANT_CATEGORIES,
            "best_model": best_name,
            "results": results,
            "decision_threshold": round(best_threshold, 4),
        }, f, indent=2)

    print(f"\nSaved model artifacts to {MODELS_DIR}")
    print(f"Decision threshold: {best_threshold:.4f}")


if __name__ == "__main__":
    main()
