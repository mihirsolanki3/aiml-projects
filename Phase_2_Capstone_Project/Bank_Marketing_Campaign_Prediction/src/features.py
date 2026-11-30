"""
Feature Engineering Module for Bank Marketing Campaign Prediction.
Shared across training, evaluation, and batch inference (predict.py).
"""

import pandas as pd

# Exact training-set median balances per job (computed strictly on 80% X_train split, seed=42)
# Prevents data leakage during inference on unseen client records.
TRAIN_JOB_MEDIANS = {
    "admin.": 401.0,
    "blue-collar": 392.0,
    "entrepreneur": 355.0,
    "housemaid": 390.0,
    "management": 572.0,
    "retired": 779.5,
    "self-employed": 522.0,
    "services": 339.0,
    "student": 515.0,
    "technician": 426.0,
    "unemployed": 548.0,
    "unknown": 727.0,
}

REQUIRED_RAW_COLUMNS = [
    "age", "job", "marital", "education", "default", "balance",
    "housing", "loan", "contact", "day", "month", "campaign",
    "pdays", "previous", "poutcome"
]


def engineer_features(df_in: pd.DataFrame, medians: dict | None = None) -> pd.DataFrame:
    """
    Applies the exact Day 3 pre-call feature engineering transformations.
    Automatically drops leaky 'duration' and target 'y' if present in raw input.
    """
    if medians is None:
        medians = TRAIN_JOB_MEDIANS

    missing = [col for col in REQUIRED_RAW_COLUMNS if col not in df_in.columns]
    if missing:
        raise ValueError(f"Input data is missing required pre-call columns: {missing}")

    d = df_in[REQUIRED_RAW_COLUMNS].copy()

    # 1. Domain knowledge: unmask pdays=-1 sentinel
    d["was_previously_contacted"] = (d["pdays"] != -1).astype(int)
    # 2. Ratio: balance relative to outreach attempts
    d["balance_per_campaign"] = d["balance"] / (d["campaign"] + 1)
    # 3. Group aggregation: balance relative to job median (using train medians)
    d["balance_relative_to_job"] = d["balance"] - d["job"].map(medians).fillna(0.0)
    # 4. Time decomposition: fiscal promotional peak months
    d["is_peak_month"] = d["month"].isin(["mar", "sep", "oct", "dec"]).astype(int)
    # 5. Interactions: debt burden flags
    d["dual_debt"] = ((d["housing"] == "yes") & (d["loan"] == "yes")).astype(int)
    d["no_debt"] = ((d["housing"] == "no") & (d["loan"] == "no")).astype(int)
    # 6. Time decomposition: recency decay bins
    d["pdays_recency_bin"] = pd.cut(
        d["pdays"],
        bins=[-2, 0, 90, 180, 365, 1000],
        labels=["never", "recent_q1", "recent_q2", "past_year", "long_past"],
    ).astype(str)

    return d
