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

# ── Load Data ──────────────────────────────────────────────
@st.cache_data
def load_data():
    if os.path.exists("data/players_clean.csv"):
        return pd.read_csv("data/players_clean.csv")
    return None

df = load_data()

if df is None:
    st.warning("No data found. Run `scripts/scraper.py` and `scripts/preprocess.py` first.")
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
    st.info("No reports generated yet. Run `scripts/report_generator.py` with your API key.")
    
    # Manual report generation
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
