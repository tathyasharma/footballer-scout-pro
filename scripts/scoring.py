"""Turns season totals into rates, percentiles, a score and similar-player lists."""
import numpy as np
import pandas as pd

# Weights are a judgement call about what matters in a centre-back. Change them here.
WEIGHTS = {
    "aerial_win_pct": 0.25,
    "tackle_success_pct": 0.20,
    "interceptions_p90": 0.20,
    "tackles_won_p90": 0.10,
    "blocks_p90": 0.05,
    "pass_completion_pct": 0.10,
    "progressive_passes_p90": 0.10,
}
NEGATIVE = {"errors_p90": 0.05, "fouls_p90": 0.05}  # lower is better
METRICS = list(WEIGHTS) + list(NEGATIVE) + ["clearances_p90"]


def add_rates(df):
    out = df.copy()
    nineties = out["minutes"] / 90
    # tackles, interceptions, clearances and blocks use possession-adjusted counts
    for stat in ["tackles_won", "interceptions", "clearances", "blocks"]:
        out[f"{stat}_p90"] = out[f"{stat}_adj"] / nineties
    for stat in ["errors", "fouls", "progressive_passes"]:
        out[f"{stat}_p90"] = out[stat] / nineties
    out["aerial_win_pct"] = 100 * out["aerials_won"] / (out["aerials_won"] + out["aerials_lost"]).replace(0, np.nan)
    out["tackle_success_pct"] = 100 * out["tackles_won"] / (out["tackles"] + out["dribbled_past"]).replace(0, np.nan)
    out["pass_completion_pct"] = 100 * out["passes_completed"] / out["passes"].replace(0, np.nan)
    return out


def score(df, min_minutes):
    """Players with enough minutes, with percentile columns and a 0-100 score."""
    out = add_rates(df[df["minutes"] >= min_minutes]).reset_index(drop=True)
    for metric in METRICS:
        out[f"{metric}_pctl"] = (out[metric].rank(pct=True) * 100).fillna(50)
    total = sum(w * out[f"{m}_pctl"] for m, w in WEIGHTS.items())
    total += sum(w * (100 - out[f"{m}_pctl"]) for m, w in NEGATIVE.items())
    out["score"] = (total / (sum(WEIGHTS.values()) + sum(NEGATIVE.values()))).round(1)
    return out


def similar(scored, player_id, n=5):
    """Closest players by playing style (cosine similarity of percentile profiles)."""
    matrix = scored[[f"{m}_pctl" for m in METRICS]].to_numpy() - 50
    matrix = matrix / np.clip(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-9, None)
    index = scored.index[scored["player_id"] == player_id][0]
    result = scored.assign(similarity=(matrix @ matrix[index]).round(3))
    return result.drop(index).nlargest(n, "similarity")
