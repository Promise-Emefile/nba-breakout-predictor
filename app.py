"""
app.py

Streamlit dashboard for the NBA Breakout Predictor.
Run with: streamlit run app.py
"""

import pickle
import pandas as pd
import streamlit as st

st.set_page_config(page_title="NBA Breakout Predictor", page_icon="🏀", layout="wide")


@st.cache_data
def load_features():
    return pd.read_csv("data/features.csv")


@st.cache_resource
def load_model():
    with open("data/model.pkl", "rb") as f:
        return pickle.load(f)


st.title("NBA Breakout Predictor")
st.write(
    "Predicts which players are most likely to significantly raise their "
    "efficiency (PER) next season, based on this season's underlying stats."
)

try:
    df = load_features()
    bundle = load_model()
    model = bundle["model"]
    feature_cols = bundle["feature_cols"]
except FileNotFoundError:
    st.error(
        "No trained model or feature data found. Run the pipeline first:\n\n"
        "1. `python src/fetch_data.py`\n"
        "2. `python src/build_features.py`\n"
        "3. `python src/train_model.py`"
    )
    st.stop()

st.sidebar.header("Filters")
season_choice = st.sidebar.selectbox(
    "Season to evaluate", sorted(df["SEASON"].unique(), reverse=True)
)
min_minutes = st.sidebar.slider("Minimum minutes per game", 0, 40, 15)

season_df = df[(df["SEASON"] == season_choice) & (df["MIN"] >= min_minutes)].copy()
season_df["BREAKOUT_PROBABILITY"] = model.predict_proba(season_df[feature_cols])[:, 1]

tab1, tab2, tab3 = st.tabs(["Leaderboard", "Player Lookup", "Model Insights"])

with tab1:
    st.subheader(f"Top Breakout Candidates — {season_choice}")
    top = season_df.sort_values("BREAKOUT_PROBABILITY", ascending=False).head(20)
    st.dataframe(
        top[["PLAYER_NAME", "AGE", "USG_PCT", "TS_PCT", "PER", "BREAKOUT_PROBABILITY"]]
        .rename(columns={"BREAKOUT_PROBABILITY": "Breakout Probability"})
        .style.format({"Breakout Probability": "{:.1%}", "USG_PCT": "{:.1%}", "TS_PCT": "{:.1%}"}),
        use_container_width=True,
    )
    st.bar_chart(top.set_index("PLAYER_NAME")["BREAKOUT_PROBABILITY"])

with tab2:
    st.subheader("Look Up a Player")
    player_choice = st.selectbox("Player", sorted(season_df["PLAYER_NAME"].unique()))
    row = season_df[season_df["PLAYER_NAME"] == player_choice].iloc[0]
    col1, col2, col3 = st.columns(3)
    col1.metric("Breakout Probability", f"{row['BREAKOUT_PROBABILITY']:.1%}")
    col2.metric("Current PER", f"{row['PER']:.1f}")
    col3.metric("Age", int(row["AGE"]))
    st.write(
        f"**{player_choice}** posted a usage rate of {row['USG_PCT']:.1%} and true "
        f"shooting of {row['TS_PCT']:.1%} in {season_choice}. Based on these underlying "
        f"efficiency signals, the model estimates a "
        f"**{row['BREAKOUT_PROBABILITY']:.1%} chance** of a significant PER jump next season."
    )

with tab3:
    st.subheader("What Drives the Model's Predictions")
    importances = pd.Series(model.feature_importances_, index=feature_cols).sort_values(ascending=False)
    st.bar_chart(importances)
    st.caption("Feature importance from the trained Random Forest.")