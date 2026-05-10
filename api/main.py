"""
Churn Prediction API
---------------------
Run: uvicorn api.main:app --reload
"""

import json
import os
import pickle
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from ensemble import EnsembleModel

from fastapi.responses import FileResponse


# ── Load model ────────────────────────────────────────────────────────────────
MODEL_DIR = Path(__file__).parent.parent / "models"
_model_bundle = None
_metadata = None

def load_model():
    global _model_bundle, _metadata
    model_path = MODEL_DIR / "model.pkl"
    meta_path = MODEL_DIR / "metadata.json"

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found at {model_path}. Run: python train.py"
        )

    with open(model_path, "rb") as f:
        _model_bundle = pickle.load(f)

    with open(meta_path, "r") as f:
        _metadata = json.load(f)

try:
    load_model()
    print("✓ Model loaded successfully")
except FileNotFoundError as e:
    print(f"⚠ {e}")

# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Customer Churn Prediction API",
    description="Predicts customer churn probability with SHAP-based explanations.",
    version="1.0.0",
)

app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# ── Schemas ───────────────────────────────────────────────────────────────────
class CustomerInput(BaseModel):
    customer_id: str = Field(..., example="cust_001")
    tenure_months: int = Field(..., ge=0, example=8)
    monthly_charges: float = Field(..., ge=0, example=65.5)
    total_charges: float = Field(..., ge=0, example=524.0)
    num_products: int = Field(1, ge=1, le=10, example=2)
    support_tickets_90d: int = Field(0, ge=0, example=3)
    days_since_last_login: int = Field(0, ge=0, example=45)
    monthly_usage_minutes: float = Field(0.0, ge=0, example=120.0)
    payment_failures_12m: int = Field(0, ge=0, example=1)
    plan_tier: str = Field("basic", example="basic")
    contract_type: str = Field("month-to-month", example="month-to-month")
    has_tech_support: int = Field(0, ge=0, le=1, example=0)
    international_plan: int = Field(0, ge=0, le=1, example=0)

class BatchInput(BaseModel):
    customers: list[CustomerInput]

class RiskFactor(BaseModel):
    feature: str
    impact: str
    direction: str

class PredictionResponse(BaseModel):
    customer_id: str
    churn_probability: float
    risk_tier: str
    top_factors: list[RiskFactor]
    recommended_action: str

# ── Feature engineering (must match train.py) ─────────────────────────────────
PLAN_MAP = {"basic": 0, "standard": 1, "premium": 2}
CONTRACT_MAP = {"month-to-month": 0, "one_year": 1, "two_year": 2}

def prepare_input(customer: CustomerInput) -> np.ndarray:
    d = customer.model_dump()

    # Encode categoricals
    d["plan_tier"] = PLAN_MAP.get(d["plan_tier"].lower(), 0)
    d["contract_type"] = CONTRACT_MAP.get(d["contract_type"].lower(), 0)

    # Derived features (mirror train.py)
    d["lifetime_value"] = d["monthly_charges"] * d["tenure_months"]
    d["usage_per_month"] = d["monthly_usage_minutes"] / (d["tenure_months"] + 1)
    d["ticket_rate"] = d["support_tickets_90d"] / (d["tenure_months"] + 1)
    d["is_inactive"] = int(d["days_since_last_login"] > 60)

    feature_cols = _metadata["feature_cols"]
    row = [d.get(col, 0) for col in feature_cols]
    return np.array([row], dtype=float)

def tier(prob: float) -> str:
    if prob >= 0.75: return "CRITICAL"
    if prob >= 0.55: return "HIGH"
    if prob >= 0.35: return "MEDIUM"
    return "LOW"

def action(prob: float, customer: CustomerInput) -> str:
    if prob >= 0.75:
        return "Immediate outreach required — escalate to senior CSM and offer retention incentive."
    if prob >= 0.55:
        return "Schedule proactive check-in call and review plan fit within 7 days."
    if prob >= 0.35:
        return "Add to nurture campaign and monitor usage metrics over next 30 days."
    return "No immediate action needed — continue standard engagement."

def get_shap_factors(X: np.ndarray) -> list[RiskFactor]:
    bundle = _model_bundle
    explainer = bundle.get("explainer")
    feature_cols = bundle["feature_cols"]

    if explainer is None:
        return []

    try:
        shap_vals = explainer.shap_values(X)
        # For binary classifiers shap_values may return list of 2 arrays
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[1]
        vals = shap_vals[0]

        factors = []
        sorted_idx = np.argsort(np.abs(vals))[::-1][:5]
        for i in sorted_idx:
            impact = vals[i]
            factors.append(RiskFactor(
                feature=feature_cols[i],
                impact=f"{impact:+.3f}",
                direction="increases_risk" if impact > 0 else "decreases_risk",
            ))
        return factors
    except Exception:
        return []

def _predict_one(customer: CustomerInput) -> PredictionResponse:
    if _model_bundle is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Run python train.py first.")

    X = prepare_input(customer)
    model = _model_bundle["model"]
    prob = float(model.predict_proba(X)[0, 1])
    factors = get_shap_factors(X)

    return PredictionResponse(
        customer_id=customer.customer_id,
        churn_probability=round(prob, 4),
        risk_tier=tier(prob),
        top_factors=factors,
        recommended_action=action(prob, customer),
    )

# ── Endpoints ─────────────────────────────────────────────────────────────────
# @app.get("/", response_class=HTMLResponse)
# def index():
#     status = "✅ Model loaded" if _model_bundle else "⚠️ Model not loaded — run <code>python train.py</code>"
#     metrics = _metadata.get("metrics", {}) if _metadata else {}
#     return f"""<!DOCTYPE html>
# <html><head><title>Churn API</title>
# <style>body{{font-family:monospace;background:#07080d;color:#dde1f0;padding:2rem}}
# a{{color:#00e5a0}} code{{background:#1c1f2e;padding:0.2rem 0.5rem;border-radius:3px}}</style></head>
# <body>
# <h2>🔁 Customer Churn Prediction API</h2>
# <p>Status: {status}</p>
# <p>Model metrics: AUC={metrics.get('roc_auc','N/A')} | F1={metrics.get('f1','N/A')}</p>
# <hr>
# <p><a href="/docs">→ Interactive API Docs (Swagger)</a></p>
# <p><a href="/redoc">→ ReDoc Documentation</a></p>
# </body></html>"""


@app.get("/")
def index():
    return FileResponse(os.path.join(os.path.dirname(__file__), "..", "churn_frontend.html"))

@app.get("/health")
def health():
    return {
        "status": "ok" if _model_bundle else "model_not_loaded",
        "metrics": _metadata.get("metrics") if _metadata else None,
    }

@app.post("/predict", response_model=PredictionResponse)
def predict(customer: CustomerInput):
    return _predict_one(customer)

@app.post("/predict/batch")
def predict_batch(body: BatchInput):
    results = [_predict_one(c) for c in body.customers]
    summary = {
        "total": len(results),
        "critical": sum(1 for r in results if r.risk_tier == "CRITICAL"),
        "high": sum(1 for r in results if r.risk_tier == "HIGH"),
        "medium": sum(1 for r in results if r.risk_tier == "MEDIUM"),
        "low": sum(1 for r in results if r.risk_tier == "LOW"),
    }
    return {"summary": summary, "predictions": results}

@app.get("/model/info")
def model_info():
    if not _metadata:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return _metadata


@app.get("/ui")
def frontend():
    return FileResponse(os.path.join(os.path.dirname(__file__), "..", "churn_frontend.html"))


