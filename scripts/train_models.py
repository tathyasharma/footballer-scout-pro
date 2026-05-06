"""
train_models.py
Trains Random Forest and XGBoost classifiers to identify elite center-backs.
Saves models to models/ directory.
"""

import pandas as pd
import numpy as np
import os
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

FEATURES = ["Tkl", "TklW", "Blocks", "Int", "Clr", "Err", "90s"]
TARGET = "is_elite"

def train(data_path="data/players_clean.csv"):
    print("Loading data...")
    df = pd.read_csv(data_path)

    # Only use features that exist
    features = [f for f in FEATURES if f in df.columns]
    X = df[features]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    os.makedirs("models", exist_ok=True)

    # --- Random Forest ---
    print("\nTraining Random Forest...")
    rf = RandomForestClassifier(n_estimators=100, random_state=42, class_weight="balanced")
    rf.fit(X_train_scaled, y_train)
    rf_preds = rf.predict(X_test_scaled)
    rf_acc = accuracy_score(y_test, rf_preds)
    print(f"Random Forest Accuracy: {rf_acc:.2%}")
    print(classification_report(y_test, rf_preds))

    with open("models/random_forest.pkl", "wb") as f:
        pickle.dump(rf, f)

    # --- XGBoost ---
    print("\nTraining XGBoost...")
    xgb_model = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.1,
        use_label_encoder=False,
        eval_metric="logloss",
        random_state=42
    )
    xgb_model.fit(X_train_scaled, y_train)
    xgb_preds = xgb_model.predict(X_test_scaled)
    xgb_acc = accuracy_score(y_test, xgb_preds)
    print(f"XGBoost Accuracy: {xgb_acc:.2%}")
    print(classification_report(y_test, xgb_preds))

    with open("models/xgboost.pkl", "wb") as f:
        pickle.dump(xgb_model, f)

    # Save scaler
    with open("models/scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)

    # Save feature list
    with open("models/features.pkl", "wb") as f:
        pickle.dump(features, f)

    print("\nAll models saved to models/")
    return rf, xgb_model, scaler, features

if __name__ == "__main__":
    train()
