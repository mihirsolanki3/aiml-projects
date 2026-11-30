"""
Bank Marketing Campaign Prediction - Utility Functions
Phase 2 Capstone Project
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    average_precision_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)


def load_raw_data(filepath="data/bank-full.csv"):
    """
    Loads raw UCI Bank Marketing dataset from semicolon-delimited CSV.
    """
    df = pd.read_csv(filepath, sep=';')
    return df


def audit_columns(df):
    """
    Returns high-level summary of columns, types, nulls, and unique counts.
    """
    summary = []
    for col in df.columns:
        summary.append({
            "column": col,
            "dtype": str(df[col].dtype),
            "missing_nan": df[col].isnull().sum(),
            "missing_pct": (df[col].isnull().sum() / len(df)) * 100,
            "unique_count": df[col].nunique(),
            "sample_values": df[col].dropna().unique()[:4].tolist()
        })
    return pd.DataFrame(summary)


def evaluate_classifier(model, X_test, y_test, model_name="Model", threshold=0.5):
    """
    Comprehensive evaluation returning dictionary of key metrics and ROC curve data.
    """
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)
    
    auc = roc_auc_score(y_test, y_prob)
    pr_auc = average_precision_score(y_test, y_prob)
    report = classification_report(y_test, y_pred, target_names=["No", "Yes"], output_dict=True)
    
    metrics = {
        "model": model_name,
        "roc_auc": auc,
        "pr_auc": pr_auc,
        "f1_class_1": report["Yes"]["f1-score"],
        "precision_class_1": report["Yes"]["precision"],
        "recall_class_1": report["Yes"]["recall"],
        "accuracy": report["accuracy"]
    }
    return metrics, y_prob, y_pred
