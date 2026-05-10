# 📉 Customer Churn Prediction API

A production-grade machine learning system that predicts customer churn probability, explains *why* a customer is at risk using SHAP, and serves predictions via a REST API with an interactive UI.

---

## 🎯 What is this?

Customer churn — when a subscriber cancels or stops using a service — is one of the most costly problems for SaaS, telecom, and subscription businesses. Acquiring a new customer costs 5–7x more than retaining an existing one.

Most churn models are black boxes: they tell you *who* will churn but not *why*, making targeted intervention impossible.

This project solves both problems:
- **Predicts** churn probability per customer (0–100%)
- **Explains** the top risk factors driving that prediction (via SHAP)
- **Recommends** a specific action based on risk tier
- **Serves** everything through a clean REST API + interactive UI

---

## 💡 How it Works

### 1. Data
Trained on the **Kaggle Telco Customer Churn dataset** (7,043 real telecom customers). Features include tenure, monthly charges, contract type, support ticket history, payment failures, and more.

### 2. Feature Engineering
Raw data is transformed into predictive signals:
- `lifetime_value` = monthly charges × tenure
- `usage_per_month` = usage minutes ÷ tenure
- `ticket_rate` = support tickets ÷ tenure
- `is_inactive` = flag if days since login > 60

### 3. Model
An **XGBoost + LightGBM stacking ensemble**, tuned with **Optuna** (20-trial Bayesian search):

```
XGBoost  (weight: 55%) ─┐
                          ├─► Blended prediction
LightGBM (weight: 45%) ─┘
```

| Metric | Score |
|---|---|
| ROC-AUC | 0.8395 |
| F1 Score | 0.571 |
| Precision | 0.739 |
| Recall | 0.664 |

### 4. Explainability
Every prediction includes **SHAP (SHapley Additive exPlanations)** values — showing exactly which features are pushing the churn probability up or down for that specific customer.

### 5. API
FastAPI REST endpoint with:
- Single customer prediction (`POST /predict`)
- Batch prediction (`POST /predict/batch`)
- Model info (`GET /model/info`)
- Interactive UI (`GET /`)
- Swagger docs (`GET /docs`)

---

## 🏗️ Architecture

```
Kaggle CSV Data
      │
      ▼
preprocess_kaggle.py  ←── column mapping + cleaning
      │
      ▼
train.py
  ├── Feature Engineering (derived features)
  ├── XGBoost (Optuna tuned, 20 trials)
  ├── LightGBM
  ├── Ensemble (weighted blend)
  ├── SHAP TreeExplainer
  └── models/model.pkl
      │
      ▼
api/main.py  (FastAPI)
  ├── POST /predict      → single prediction + SHAP
  ├── POST /predict/batch → bulk predictions
  ├── GET  /model/info   → metrics + feature list
  └── GET  /             → interactive UI
```

---

## 🚀 Quick Start

### Prerequisites
- Python 3.12
- pip

### Install & Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. (Optional) Use real Kaggle data
#    Download: https://www.kaggle.com/datasets/blastchar/telco-customer-churn
#    Place WA_Fn-UseC_-Telco-Customer-Churn.csv in this folder, then:
python preprocess_kaggle.py
python train.py --data telco_processed.csv

# 3. Or just use built-in sample data
python train.py

# 4. Start the API
uvicorn api.main:app --reload --port 8000

# 5. Open the UI
# http://localhost:8000
```

---

## 📡 API Usage

### Single Prediction

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "customer_id": "cust_001",
    "tenure_months": 8,
    "monthly_charges": 65.5,
    "total_charges": 524.0,
    "support_tickets_90d": 3,
    "days_since_last_login": 45,
    "monthly_usage_minutes": 120,
    "payment_failures_12m": 1,
    "plan_tier": "basic",
    "contract_type": "month-to-month",
    "has_tech_support": 0,
    "international_plan": 0
  }'
```

### Response

```json
{
  "customer_id": "cust_001",
  "churn_probability": 0.83,
  "risk_tier": "CRITICAL",
  "top_factors": [
    { "feature": "days_since_last_login", "impact": "+0.31", "direction": "increases_risk" },
    { "feature": "monthly_usage_minutes", "impact": "+0.22", "direction": "increases_risk" },
    { "feature": "contract_type",         "impact": "-0.14", "direction": "decreases_risk" }
  ],
  "recommended_action": "Immediate outreach required — escalate to senior CSM and offer retention incentive."
}
```

### Risk Tiers

| Tier | Probability | Action |
|---|---|---|
| 🔴 CRITICAL | ≥ 75% | Immediate CSM escalation |
| 🟡 HIGH | 55–75% | Proactive check-in within 7 days |
| 🔵 MEDIUM | 35–55% | Nurture campaign + monitor |
| 🟢 LOW | < 35% | Standard engagement |

---

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| ML Models | XGBoost 2.0, LightGBM 4.3 |
| Hyperparameter Tuning | Optuna 3.6 (Bayesian search) |
| Explainability | SHAP 0.45 (TreeExplainer) |
| Feature Engineering | pandas, scikit-learn |
| API Framework | FastAPI 0.111 + Uvicorn |
| Data Validation | Pydantic v2 |
| Deployment | Docker / HuggingFace Spaces |

---

## 📁 Project Structure

```
churn-api/
├── api/
│   ├── main.py          # FastAPI app + all endpoints
│   └── __init__.py
├── models/
│   ├── model.pkl        # Trained ensemble + SHAP explainer
│   └── metadata.json    # Feature list + metrics
├── train.py             # Full training pipeline
├── ensemble.py          # Shared EnsembleModel class
├── preprocess_kaggle.py # Kaggle dataset preprocessor
├── churn_frontend.html  # Interactive UI
├── requirements.txt
├── Dockerfile
└── README.md
```

---

## 🔮 Future Improvements

- **Real-time retraining** — trigger on data drift using evidently.ai
- **CRM integration** — connect to HubSpot / Salesforce via webhook
- **Time-series features** — use full event log history per customer
- **A/B testing** — track intervention success rates
- **Multiclass output** — predict churn reason (price, service, competitor)

---

