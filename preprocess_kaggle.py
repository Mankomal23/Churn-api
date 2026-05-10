"""
Preprocesses the Kaggle Telco Customer Churn dataset
to match our training pipeline's expected column names.

Usage: py -3.12 preprocess_kaggle.py
Output: telco_processed.csv
"""

import pandas as pd

df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

# Fix TotalCharges (has spaces for new customers)
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)

# Map to our column names
processed = pd.DataFrame({
    "customer_id":            df["customerID"],
    "tenure_months":          df["tenure"],
    "monthly_charges":        df["MonthlyCharges"],
    "total_charges":          df["TotalCharges"],
    "num_products":           df[["PhoneService","MultipleLines","InternetService",
                                  "OnlineSecurity","OnlineBackup"]].apply(
                                  lambda r: (r != "No").sum(), axis=1),
    "support_tickets_90d":    0,  # not in dataset, default 0
    "days_since_last_login":  0,  # not in dataset, default 0
    "monthly_usage_minutes":  df["tenure"] * 100,  # proxy
    "payment_failures_12m":   0,  # not in dataset, default 0
    "plan_tier":              df["InternetService"].map({
                                  "DSL": "basic",
                                  "Fiber optic": "premium",
                                  "No": "basic"
                              }).fillna("basic"),
    "contract_type":          df["Contract"].map({
                                  "Month-to-month": "month-to-month",
                                  "One year":       "one_year",
                                  "Two year":       "two_year"
                              }).fillna("month-to-month"),
    "has_tech_support":       (df["TechSupport"] == "Yes").astype(int),
    "international_plan":     0,  # not in dataset
    "churn":                  (df["Churn"] == "Yes").astype(int),
})

processed.to_csv("telco_processed.csv", index=False)
print(f"Saved telco_processed.csv — {len(processed)} rows, churn rate: {processed['churn'].mean():.2%}")