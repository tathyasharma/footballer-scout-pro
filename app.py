"""Streamlit dashboard. Run with: streamlit run app.py"""
import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from scripts.report_generator import generate_report
from scripts.scoring import METRICS, score, similar

ROOT = Path(__file__).resolve().parent
LABELS = {
    "aerial_win_pct": "Aerial win %",
    "tackle_success_pct": "Tackle success %",
    "interceptions_p90": "Interceptions",
    "tackles_won_p90": "Tackles won",
    "blocks_p90": "Blocks",
    "pass_completion_pct": "Pass completion %",
    "progressive_passes_p90": "Progressive passes",
    "errors_p90": "Errors",
    "fouls_p90": "Fouls",
    "clearances_p90": "Clearances",
    "score": "Overall score",
}

st.set_page_config(page_title="Footballer Scout Pro", page_icon="⚽", layout="wide")
st.title("⚽ Footballer Scout Pro")
st.caption("Centre-back scouting on 2015/16 data from the Premier League, La Liga, Serie A and Ligue 1. "
           "Data: StatsBomb open data.")


@st.cache_data
def load(name):
    return pd.read_csv(ROOT / "data" / name)


st.sidebar.header("Filters")
min_minutes = st.sidebar.slider("Minimum minutes at centre-back", 450, 3000, 900, 90)
scored = score(load("season.csv"), min_minutes)  # percentiles are against everyone with these minutes
league = st.sidebar.selectbox("League", ["All"] + sorted(scored["league"].unique()))
shown = scored if league == "All" else scored[scored["league"] == league]
shown = shown.sort_values("score", ascending=False)
names = {row.player_id: f"{row.player} ({row.team})" for row in scored.itertuples()}

ranking, compare, alike, evidence = st.tabs(
    ["📊 Rankings", "🕸️ Compare & report", "🔍 Similar players", "🧪 Does it hold up?"])

with ranking:
    st.metric("Centre-backs shown", len(shown))
    columns = ["player", "team", "league", "minutes", "score"] + METRICS
    table = shown[columns].rename(columns={m: LABELS[m] for m in METRICS})
    st.dataframe(table.round(1), width="stretch", hide_index=True)
    st.caption("Counts are per 90 minutes. Tackles, interceptions, blocks and clearances are possession-adjusted. "
               "Clearances are shown but not scored.")

with compare:
    chosen = st.multiselect("Players to compare (up to 3)", list(names), max_selections=3,
                            default=list(shown["player_id"].head(2)), format_func=names.get)
    if chosen:
        figure = go.Figure()
        for player_id in chosen:
            row = scored[scored["player_id"] == player_id].iloc[0]
            values = [row[f"{m}_pctl"] for m in METRICS]
            labels = [LABELS[m] for m in METRICS]
            figure.add_trace(go.Scatterpolar(r=values + values[:1], theta=labels + labels[:1],
                                             fill="toself", name=names[player_id]))
        figure.update_layout(polar=dict(radialaxis=dict(range=[0, 100])), height=550)
        st.plotly_chart(figure, width="stretch")
        st.caption("Percentiles. For errors and fouls, higher means more of them, which is worse.")

        st.subheader("Draft a scouting report")
        target = st.selectbox("Player", chosen, format_func=names.get)
        api_key = st.text_input("Anthropic API key (or set ANTHROPIC_API_KEY)", type="password")
        if st.button("Generate report"):
            try:
                with st.spinner("Writing..."):
                    player = scored[scored["player_id"] == target].iloc[0]
                    st.write(generate_report(player, api_key or None))
            except Exception as error:  # show API problems instead of crashing the page
                st.error(f"Could not generate the report: {error}")

with alike:
    base = st.selectbox("Find players similar to", list(shown["player_id"]), format_func=names.get)
    if base is not None:
        result = similar(scored, base)
        st.dataframe(result[["player", "team", "league", "score", "similarity"]],
                     width="stretch", hide_index=True)
        st.caption("Cosine similarity of percentile profiles: 1.0 means the same shape of strengths and weaknesses.")

with evidence:
    results = json.loads((ROOT / "data" / "evaluation.json").read_text())
    st.write(f"Each player's first half-season is used to predict his second half. "
             f"{results['players']} players had at least {results['min_minutes_per_half']} minutes in both.")
    st.subheader("Which numbers repeat?")
    st.dataframe(pd.DataFrame([(LABELS[k], v) for k, v in results["repeatability"].items()],
                              columns=["Metric", "First vs second half correlation"]),
                 width="stretch", hide_index=True)
    st.subheader("Forecasting the second-half score")
    st.dataframe(pd.DataFrame(results["forecast_error"].items(),
                              columns=["Method", "Average miss (score points, lower is better)"]),
                 width="stretch", hide_index=True)
    st.subheader("Predicting a top-30% second half")
    st.dataframe(pd.DataFrame([(k, v["mean"], v["std"]) for k, v in results["roc_auc"].items()],
                              columns=["Method", "ROC AUC", "Std dev"]),
                 width="stretch", hide_index=True)
    st.info("For a yes/no top-30% call, Random Forest and XGBoost do about the same as reusing the first-half score.")
