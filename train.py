"""
Customer Churn Prediction — Training Pipeline
----------------------------------------------
Usage:
    python train.py                          # uses built-in sample data
    python train.py --data your_data.csv    # use your own CSV

Outputs:
    models/model.pkl      — trained ensemble model
    models/metadata.json  — feature list + thresholds
"""

import argparse
import json
import os
import pickle
import warnings

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from ensemble import EnsembleModel


warnings.filterwarnings("ignore")

# ── Optional heavy imports (graceful fallback) ────────────────────────────────
try:
    import xgboost as xgb
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False

try:
    import lightgbm as lgb
    LGB_AVAILABLE = True
except ImportError:
    LGB_AVAILABLE = False

try:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    OPTUNA_AVAILABLE = True
except ImportError:
    OPTUNA_AVAILABLE = False

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False

from sklearn.ensemble import GradientBoostingClassifier, StackingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, classification_report, precision_score, recall_score, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline


# ── Sample data generator (Telco-style churn) ────────────────────────────────
def generate_sample_data(n=2000, seed=42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "customer_id": [f"cust_{i:05d}" for i in range(n)],
        "tenure_months": rng.integers(1, 72, n),
        "monthly_charges": rng.uniform(20, 120, n).round(2),
        "total_charges": rng.uniform(50, 8000, n).round(2),
        "num_products": rng.integers(1, 5, n),
        "support_tickets_90d": rng.integers(0, 10, n),
        "days_since_last_login": rng.integers(0, 180, n),
        "monthly_usage_minutes": rng.uniform(0, 5000, n).round(1),
        "payment_failures_12m": rng.integers(0, 6, n),
        "plan_tier": rng.choice(["basic", "standard", "premium"], n, p=[0.4, 0.35, 0.25]),
        "contract_type": rng.choice(["month-to-month", "one_year", "two_year"], n, p=[0.5, 0.3, 0.2]),
        "has_tech_support": rng.choice([0, 1], n, p=[0.45, 0.55]),
        "international_plan": rng.choice([0, 1], n, p=[0.8, 0.2]),
    })

    # Simulate realistic churn logic
    churn_score = (
        0.3 * (df["days_since_last_login"] / 180)
        + 0.25 * (df["support_tickets_90d"] / 10)
        + 0.2 * (df["payment_failures_12m"] / 6)
        + 0.15 * (1 - df["tenure_months"] / 72)
        + 0.1 * (df["plan_tier"] == "basic").astype(float)
        - 0.1 * (df["contract_type"] == "two_year").astype(float)
        + rng.uniform(-0.15, 0.15, n)
    ).clip(0, 1)

    df["churn"] = (churn_score > 0.5).astype(int)
    return df


# ── Feature engineering ───────────────────────────────────────────────────────
CAT_COLS = ["plan_tier", "contract_type"]
DROP_COLS = ["customer_id", "churn"]

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Encode categoricals
    for col in CAT_COLS:
        if col in df.columns:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))

    # Derived features
    if "monthly_charges" in df.columns and "tenure_months" in df.columns:
        df["lifetime_value"] = df["monthly_charges"] * df["tenure_months"]
    if "monthly_usage_minutes" in df.columns and "tenure_months" in df.columns:
        df["usage_per_month"] = df["monthly_usage_minutes"] / (df["tenure_months"] + 1)
    if "support_tickets_90d" in df.columns and "tenure_months" in df.columns:
        df["ticket_rate"] = df["support_tickets_90d"] / (df["tenure_months"] + 1)
    if "days_since_last_login" in df.columns:
        df["is_inactive"] = (df["days_since_last_login"] > 60).astype(int)

    return df


def get_feature_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in DROP_COLS and c not in ["customer_id"]]


# ── Model training ────────────────────────────────────────────────────────────
def build_model(X_train, y_train, X_val, y_val):
    """Build and return the best available model."""

    # Try XGBoost with Optuna
    if XGB_AVAILABLE and OPTUNA_AVAILABLE:
        print("  Tuning XGBoost with Optuna...")

        def objective(trial):
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 100, 400),
                "max_depth": trial.suggest_int("max_depth", 3, 8),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
                "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
                "use_label_encoder": False,
                "eval_metric": "logloss",
                "random_state": 42,
                "n_jobs": -1,
            }
            model = xgb.XGBClassifier(**params)
            model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
            preds = model.predict_proba(X_val)[:, 1]
            return roc_auc_score(y_val, preds)

        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=20, show_progress_bar=False)
        best = study.best_params
        best.update({"use_label_encoder": False, "eval_metric": "logloss", "random_state": 42, "n_jobs": -1})
        xgb_model = xgb.XGBClassifier(**best)
        xgb_model.fit(X_train, y_train)
        print(f"  XGBoost best AUC: {study.best_value:.4f}")

    elif XGB_AVAILABLE:
        print("  Training XGBoost (no Optuna)...")
        xgb_model = xgb.XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.05,
                                       use_label_encoder=False, eval_metric="logloss",
                                       random_state=42, n_jobs=-1)
        xgb_model.fit(X_train, y_train)
    else:
        xgb_model = None

    # Try LightGBM
    if LGB_AVAILABLE:
        print("  Training LightGBM...")
        lgb_model = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05,
                                        num_leaves=31, random_state=42, n_jobs=-1, verbose=-1)
        lgb_model.fit(X_train, y_train)
    else:
        lgb_model = None

    # Ensemble or fallback
    if xgb_model and lgb_model:
        print("  Building stacking ensemble...")

        # class EnsembleModel:
        #     def __init__(self, m1, m2, w1=0.55, w2=0.45):
        #         self.m1, self.m2, self.w1, self.w2 = m1, m2, w1, w2
        #         self.feature_names_in_ = None

        #     def predict_proba(self, X):
        #         p1 = self.m1.predict_proba(X)[:, 1]
        #         p2 = self.m2.predict_proba(X)[:, 1]
        #         blended = self.w1 * p1 + self.w2 * p2
        #         return np.column_stack([1 - blended, blended])

        #     def predict(self, X):
        #         return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

        model = EnsembleModel(xgb_model, lgb_model)

    elif xgb_model:
        model = xgb_model
    elif lgb_model:
        model = lgb_model
    else:
        print("  Falling back to GradientBoosting (sklearn)...")
        model = GradientBoostingClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, random_state=42)
        model.fit(X_train, y_train)

    return model


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default=None, help="Path to CSV with 'churn' column")
    parser.add_argument("--output", type=str, default="models", help="Output directory")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    # Load data
    if args.data:
        print(f"Loading data from {args.data}...")
        df = pd.read_csv(args.data)
        if "churn" not in df.columns:
            raise ValueError("CSV must have a 'churn' column (0/1)")
    else:
        print("No data file provided — generating sample Telco-style data (n=2000)...")
        df = generate_sample_data(n=2000)

    print(f"Dataset: {len(df)} rows, churn rate: {df['churn'].mean():.2%}")

    # Feature engineering
    df_eng = engineer_features(df)
    feature_cols = get_feature_cols(df_eng)
    X = df_eng[feature_cols].fillna(0)
    y = df["churn"]

    # Train/val/test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    X_tr, X_val, y_tr, y_val = train_test_split(X_train, y_train, test_size=0.2, stratify=y_train, random_state=42)

    print(f"\nTrain: {len(X_tr)} | Val: {len(X_val)} | Test: {len(X_test)}")
    print("Training model...")

    model = build_model(X_tr.values, y_tr.values, X_val.values, y_val.values)

    # Evaluation
    test_preds_proba = model.predict_proba(X_test.values)[:, 1]
    test_preds = (test_preds_proba >= 0.5).astype(int)
    auc = roc_auc_score(y_test, test_preds_proba)
    f1 = f1_score(y_test, test_preds)
    prec = precision_score(y_test, test_preds)
    rec = recall_score(y_test, test_preds)

    print(f"\n{'='*40}")
    print(f"  Test ROC-AUC : {auc:.4f}")
    print(f"  F1 Score     : {f1:.4f}")
    print(f"  Precision    : {prec:.4f}")
    print(f"  Recall       : {rec:.4f}")
    print(f"{'='*40}\n")

    # SHAP explainer (if available and model supports it)
    explainer = None
    if SHAP_AVAILABLE:
        try:
            print("Building SHAP explainer...")
            inner = getattr(model, "m1", model)  # unwrap ensemble
            explainer = shap.TreeExplainer(inner)
            print("SHAP explainer ready.")
        except Exception as e:
            print(f"SHAP not available for this model type: {e}")

    # Save artifacts
    model_path = os.path.join(args.output, "model.pkl")
    with open(model_path, "wb") as f:
        pickle.dump({"model": model, "explainer": explainer, "feature_cols": feature_cols}, f)

    metadata = {
        "feature_cols": feature_cols,
        "cat_cols": CAT_COLS,
        "metrics": {"roc_auc": round(auc, 4), "f1": round(f1, 4), "precision": round(prec, 4), "recall": round(rec, 4)},
        "threshold": 0.5,
        "model_type": type(model).__name__,
        "shap_available": explainer is not None,
    }
    with open(os.path.join(args.output, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"Model saved → {model_path}")
    print("Training complete.")


if __name__ == "__main__":
    main()
