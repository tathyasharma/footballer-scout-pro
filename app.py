"""
app.py
Streamlit dashboard for the Footballer Scout Pro system.
Run with: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
import plotly.express as px
import plotly.graph_objects as go

# Page config
st.set_page_config(
    page_title="Footballer Scout Pro",
    page_icon="⚽",
    layout="wide"
)

st.title("⚽ Footballer Scout Pro")
st.markdown("*AI-powered center-back recruitment system inspired by Liverpool FC's analytics approach*")

tab1, tab2 = st.tabs(["📊 Dashboard", "🔍 Scout New Player"])

# ── Load Data ──────────────────────────────────────────────
@st.cache_data
def load_data():
    if os.path.exists("data/players_clean.csv"):
        return pd.read_csv("data/players_clean.csv")
    return None

df = load_data()

with tab1:
    if df is None:
        st.warning("No data found. Run scraper.py and preprocess.py first.")
        st.stop()

    # ── Sidebar Filters ─────────────────────────────────────────
    st.sidebar.header("Filters")

    if "Comp" in df.columns:
        leagues = ["All"] + sorted(df["Comp"].dropna().unique().tolist())
        selected_league = st.sidebar.selectbox("League", leagues)
        if selected_league != "All":
            df = df[df["Comp"] == selected_league]

    if "Age" in df.columns:
        min_age, max_age = int(df["Age"].min()), int(df["Age"].max())
        age_range = st.sidebar.slider("Age Range", min_age, max_age, (min_age, max_age))
        df = df[(df["Age"] >= age_range[0]) & (df["Age"] <= age_range[1])]

    min_score = st.sidebar.slider("Minimum Defensive Score", 0, 100, 50)
    if "defensive_score" in df.columns:
        df = df[df["defensive_score"] >= min_score]

    # ── KPI Cards ───────────────────────────────────────────────
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Players Analysed", len(df))
    if "defensive_score" in df.columns:
        col2.metric("Avg Defensive Score", f"{df['defensive_score'].mean():.1f}")
        col3.metric("Top Score", f"{df['defensive_score'].max():.1f}")
    if "is_elite" in df.columns:
        col4.metric("Elite Players", df["is_elite"].sum())

    st.divider()

    # ── Top Players Table ────────────────────────────────────────
    st.subheader("🏆 Top Players by Defensive Score")
    display_cols = [c for c in ["Player", "Squad", "Comp", "Age", "defensive_score",
                                  "Tkl", "Int", "Clr", "is_elite"] if c in df.columns]
    top_df = df[display_cols].sort_values("defensive_score", ascending=False).head(20)
    st.dataframe(top_df, use_container_width=True)

    st.divider()

    # ── Visualizations ───────────────────────────────────────────
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("📊 Defensive Score Distribution")
        if "defensive_score" in df.columns:
            fig = px.histogram(df, x="defensive_score", nbins=20,
                              color_discrete_sequence=["#e63946"])
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("🎯 Tackles vs Interceptions")
        if all(c in df.columns for c in ["Tkl", "Int", "Player"]):
            fig = px.scatter(df, x="Tkl", y="Int",
                            hover_data=["Player", "Squad"],
                            color="defensive_score" if "defensive_score" in df.columns else None,
                            color_continuous_scale="Reds")
            st.plotly_chart(fig, use_container_width=True)

    # ── Radar Chart ──────────────────────────────────────────────
    st.subheader("🕸️ Player Comparison (Radar Chart)")
    radar_cols = [c for c in ["Tkl", "TklW", "Int", "Clr", "Blocks"] if c in df.columns]

    if radar_cols and "Player" in df.columns:
        players_list = df["Player"].dropna().tolist()
        selected_players = st.multiselect("Select players to compare", players_list,
                                           default=players_list[:3] if len(players_list) >= 3 else players_list)

        if selected_players:
            fig = go.Figure()
            for player in selected_players:
                player_data = df[df["Player"] == player][radar_cols].values.flatten().tolist()
                fig.add_trace(go.Scatterpolar(
                    r=player_data,
                    theta=radar_cols,
                    fill="toself",
                    name=player
                ))
            fig.update_layout(polar=dict(radialaxis=dict(visible=True)))
            st.plotly_chart(fig, use_container_width=True)

    # ── Scouting Report ──────────────────────────────────────────
    st.subheader("📋 AI Scouting Report")

    if os.path.exists("reports/scouting_reports.txt"):
        with open("reports/scouting_reports.txt", "r") as f:
            reports_text = f.read()
        st.text_area("Generated Reports", reports_text, height=300)
    else:
        st.info("No reports generated yet. Run scripts/report_generator.py with your API key.")

        if "Player" in df.columns:
            selected_player = st.selectbox("Generate report for:", df["Player"].dropna().tolist())
            api_key = st.text_input("Anthropic API Key", type="password")

            if st.button("Generate Report") and api_key:
                from scripts.report_generator import generate_report
                player_data = df[df["Player"] == selected_player].iloc[0].to_dict()
                with st.spinner("Generating scouting report..."):
                    report = generate_report(player_data, api_key)
                st.markdown(f"**{selected_player}**")
                st.write(report)


with tab2:
    st.subheader("🔍 Scout a New Player")
    st.markdown("Enter a player's stats below and the ML model will predict whether they are **elite** or not.")

    if not os.path.exists("models/random_forest.pkl"):
        st.warning("No trained model found. Run scripts/train_models.py first.")
    else:
        col1, col2 = st.columns(2)

        with col1:
            player_name = st.text_input("Player Name", placeholder="e.g. John Smith")
            tkl = st.number_input("Tackles per 90", min_value=0.0, max_value=15.0, value=3.0, step=0.1)
            tklw = st.number_input("Tackles Won per 90", min_value=0.0, max_value=15.0, value=2.0, step=0.1)
            blocks = st.number_input("Blocks per 90", min_value=0.0, max_value=10.0, value=1.5, step=0.1)

        with col2:
            age = st.number_input("Age", min_value=16, max_value=40, value=24)
            ints = st.number_input("Interceptions per 90", min_value=0.0, max_value=10.0, value=2.0, step=0.1)
            clr = st.number_input("Clearances per 90", min_value=0.0, max_value=20.0, value=5.0, step=0.1)
            err = st.number_input("Errors per 90", min_value=0.0, max_value=5.0, value=0.1, step=0.05)
            nineties = st.number_input("90s Played", min_value=0.0, max_value=40.0, value=15.0, step=0.5)

        if st.button("🔍 Predict", type="primary"):
            with open("models/random_forest.pkl", "rb") as f:
                rf_model = pickle.load(f)
            with open("models/xgboost.pkl", "rb") as f:
                xgb_model = pickle.load(f)
            with open("models/scaler.pkl", "rb") as f:
                scaler = pickle.load(f)
            with open("models/features.pkl", "rb") as f:
                features = pickle.load(f)

            input_data = {"Tkl": tkl, "TklW": tklw, "Blocks": blocks,
                         "Int": ints, "Clr": clr, "Err": err, "90s": nineties}
            input_df = pd.DataFrame([[input_data.get(f, 0) for f in features]], columns=features)
            input_scaled = scaler.transform(input_df)

            rf_pred = rf_model.predict(input_scaled)[0]
            rf_prob = rf_model.predict_proba(input_scaled)[0][1]
            xgb_pred = xgb_model.predict(input_scaled)[0]
            xgb_prob = xgb_model.predict_proba(input_scaled)[0][1]

            st.divider()
            st.subheader(f"Results for {player_name or 'Player'}")

            col1, col2, col3 = st.columns(3)
            col1.metric("Random Forest", "✅ Elite" if rf_pred == 1 else "❌ Not Elite",
                       f"{rf_prob*100:.1f}% confidence")
            col2.metric("XGBoost", "✅ Elite" if xgb_pred == 1 else "❌ Not Elite",
                       f"{xgb_prob*100:.1f}% confidence")

            # Defensive score from formula
            def_score = (tkl*0.3 + ints*0.25 + clr*0.25 + blocks*0.2)
            col3.metric("Formula Score", f"{min(def_score*10, 100):.1f}/100")

            if rf_pred == 1 and xgb_pred == 1:
                st.success(f"Both models agree: {player_name or 'This player'} is **ELITE**. Recommend signing.")
            elif rf_pred == 0 and xgb_pred == 0:
                st.error(f"Both models agree: {player_name or 'This player'} is **NOT elite**. Pass.")
            else:
                st.warning("Models disagree. Monitor the player for more data before deciding.")
