"""Do the numbers hold up? Uses each player's first half-season to predict the second.

1. Repeatability: correlation of each metric between the two halves.
2. Forecast: how far off is each way of guessing a player's second-half score?
3. Prediction: will a player be in the top 30% by score in the second half?
   Random Forest and XGBoost are compared with simply reusing the first-half score.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedKFold, RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.scoring import METRICS, score  # noqa: E402

MIN_HALF_MINUTES = 450
FEATURES = [f"{m}_pctl" for m in METRICS] + ["score"]


def paired_halves(halves):
    first, second = (score(halves[halves.half == h], MIN_HALF_MINUTES) for h in (1, 2))
    return first.merge(second, on=["player_id", "league"], suffixes=("_1", "_2"))


def forecast(pairs):
    """Mean absolute error, in score points, when guessing the second-half score."""
    X, own, y = pairs[[f"{f}_1" for f in FEATURES]], pairs[["score_1"]], pairs["score_2"]
    errors = {}
    for train, test in RepeatedKFold(n_splits=5, n_repeats=10, random_state=42).split(X):
        shrink = LinearRegression().fit(own.iloc[train], y.iloc[train])
        ridge = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 3, 20)))
        ridge.fit(X.iloc[train], y.iloc[train])
        guesses = {
            "Same as first half": own["score_1"].iloc[test],
            "League-wide average": np.full(len(test), y.iloc[train].mean()),
            "First-half score, pulled toward average": shrink.predict(own.iloc[test]),
            "Ridge regression on all first-half stats": ridge.predict(X.iloc[test]),
        }
        for name, guess in guesses.items():
            errors.setdefault(name, []).append(np.abs(guess - y.iloc[test]).mean())
    return {name: round(float(np.mean(v)), 2) for name, v in errors.items()}


def evaluate(halves):
    pairs = paired_halves(halves)
    repeatability = {m: round(float(pairs[f"{m}_1"].corr(pairs[f"{m}_2"])), 2)
                     for m in METRICS + ["score"]}

    X = pairs[[f"{f}_1" for f in FEATURES]]
    y = (pairs["score_2"] >= pairs["score_2"].quantile(0.70)).astype(int)
    models = {
        "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5, random_state=42),
        "XGBoost": XGBClassifier(n_estimators=100, max_depth=2, learning_rate=0.05, random_state=42),
    }
    aucs = {name: [] for name in ["First-half score (baseline)", *models]}
    for train, test in RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42).split(X, y):
        aucs["First-half score (baseline)"].append(roc_auc_score(y.iloc[test], pairs["score_1"].iloc[test]))
        for name, model in models.items():
            model.fit(X.iloc[train], y.iloc[train])
            aucs[name].append(roc_auc_score(y.iloc[test], model.predict_proba(X.iloc[test])[:, 1]))

    return {
        "players": len(pairs),
        "min_minutes_per_half": MIN_HALF_MINUTES,
        "repeatability": dict(sorted(repeatability.items(), key=lambda kv: -kv[1])),
        "forecast_error": forecast(pairs),
        "roc_auc": {n: {"mean": round(float(np.mean(v)), 3), "std": round(float(np.std(v)), 3)}
                    for n, v in aucs.items()},
    }


if __name__ == "__main__":
    result = evaluate(pd.read_csv("data/halves.csv"))
    Path("data/evaluation.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
