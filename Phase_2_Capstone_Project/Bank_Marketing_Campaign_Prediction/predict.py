"""
Batch Inference CLI for Bank Marketing Campaign Prediction.

Loads the serialized champion pipeline (outputs/models/final_model.joblib),
applies pre-call feature engineering (excluding leaky 'duration'), scores each
client lead, ranks leads by subscription probability, and writes predictions CSV.

Usage:
    python predict.py --input data/sample_inference_input.csv --output outputs/predictions.csv
"""

import argparse
from pathlib import Path
import joblib
import pandas as pd

from src.features import engineer_features


def load_input_csv(path: Path) -> pd.DataFrame:
    """Reads either semicolon-delimited (UCI format) or comma-delimited CSV."""
    with open(path, "r", encoding="utf-8") as f:
        header = f.readline()
    sep = ";" if ";" in header else ","
    return pd.read_csv(path, sep=sep)


def assign_priority_tier(rank_pct: pd.Series) -> pd.Series:
    """Maps ranked percentile into operational call center routing tiers."""
    def _tier(p: float) -> str:
        if p <= 0.10:
            return "Tier 1 - Top 10% (Immediate Senior Agent)"
        if p <= 0.20:
            return "Tier 2 - Top 20% (In-Budget Priority Call)"
        return "Tier 3 - Deferred (Below 20% Budget Cutoff)"

    return rank_pct.apply(_tier)


def main() -> None:
    parser = argparse.ArgumentParser(description="Score and rank bank marketing client leads.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/sample_inference_input.csv"),
        help="Path to input client CSV file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/predictions.csv"),
        help="Path to write ranked prediction CSV.",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("outputs/models/final_model.joblib"),
        help="Path to serialized joblib sklearn pipeline.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.50,
        help="Probability threshold for binary predicted_label (default: 0.50).",
    )
    args = parser.parse_args()

    if not args.input.exists():
        raise FileNotFoundError(f"Input file not found: {args.input}")
    if not args.model.exists():
        raise FileNotFoundError(f"Model file not found: {args.model}")

    raw_df = load_input_csv(args.input)
    if "duration" in raw_df.columns:
        print("Notice: Dropped leaky 'duration' column prior to pre-call inference.")

    X_engineered = engineer_features(raw_df)
    model = joblib.load(args.model)

    probs = model.predict_proba(X_engineered)[:, 1]
    preds = (probs >= args.threshold).astype(int)

    out_df = raw_df.drop(columns=[c for c in ["duration", "y"] if c in raw_df.columns]).copy()
    out_df["predicted_prob_yes"] = probs.round(4)
    out_df["predicted_label"] = ["yes" if p == 1 else "no" for p in preds]

    out_df = out_df.sort_values(by="predicted_prob_yes", ascending=False).reset_index(drop=True)
    out_df["call_rank"] = out_df.index + 1
    out_df["priority_tier"] = assign_priority_tier(out_df["call_rank"] / len(out_df))

    # Operational safety flag from Day 4 Error Analysis: contested high-yield segments
    out_df["senior_review_flag"] = (
        out_df["month"].isin(["mar", "sep", "oct", "dec"])
        | (out_df["poutcome"] == "success")
        | (out_df["age"] >= 60)
        | (out_df["job"] == "student")
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.output, index=False)

    print(f"Scored {len(out_df):,} client leads using {args.model}")
    print(f"Predicted positive ('yes' >= {args.threshold:.2f}): {(preds == 1).sum():,} ({(preds == 1).mean()*100:.1f}%)")
    print(f"Top-20% Priority Leads (Tier 1 & 2): {(out_df['call_rank'] <= max(1, int(len(out_df)*0.20))).sum():,}")
    print(f"Ranked predictions written to: {args.output}")


if __name__ == "__main__":
    main()
