"""
preprocess.py
Cleans raw FBref data and engineers features for ML models.
"""

import pandas as pd
import numpy as np
import os

def preprocess(input_path="data/players_raw.csv", output_path="data/players_clean.csv"):
    print("Preprocessing data...")
    df = pd.read_csv(input_path)

    # Keep relevant columns (adjust based on actual FBref columns)
    keep_cols = ["Player", "Squad", "Comp", "Age", "90s",
                 "Tkl", "TklW", "Blocks", "Int", "Clr", "Err"]
    
    # Only keep columns that exist
    keep_cols = [c for c in keep_cols if c in df.columns]
    df = df[keep_cols].copy()

    # Convert numeric columns
    numeric_cols = [c for c in keep_cols if c not in ["Player", "Squad", "Comp"]]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Drop rows with too many nulls
    df = df.dropna(thresh=len(numeric_cols) // 2).reset_index(drop=True)

    # Fill remaining nulls with median
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())

    # Feature: overall defensive score (normalized)
    if all(c in df.columns for c in ["Tkl", "Int", "Clr", "Blocks"]):
        df["defensive_score"] = (
            df["Tkl"] * 0.3 +
            df["Int"] * 0.25 +
            df["Clr"] * 0.25 +
            df["Blocks"] * 0.2
        )
        # Normalize 0-100
        min_s = df["defensive_score"].min()
        max_s = df["defensive_score"].max()
        df["defensive_score"] = ((df["defensive_score"] - min_s) / (max_s - min_s) * 100).round(1)

    # Label: top 30% as "elite" (1), rest as 0
    if "defensive_score" in df.columns:
        threshold = df["defensive_score"].quantile(0.70)
        df["is_elite"] = (df["defensive_score"] >= threshold).astype(int)

    os.makedirs("data", exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Saved {len(df)} clean players to {output_path}")
    return df

if __name__ == "__main__":
    preprocess()
