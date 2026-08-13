"""
build_features.py

Turns raw per season player stats into a model-ready dataset.
Labels a player-season as "breakout" if their PER jumps 4+ points in the next season.
Feaures only comes from the current season.
"""

import pandas as pd
import argparse

BREAKOUT_PER_THRESHOLD = 2.5

FEATURE_COLS = [
    "AGE", "GP", "MIN", "USG_PCT", "TS_PCT", "PER", "PTS", "REB", "AST", "STL", "BLK",
    "TOV", "FG_PCT", "FG3_PCT", "FT_PCT", "NET_RATING"

]

def season_to_year(season:str) -> int:
    return int(season[:4])

def build(in_path:str, out_path:str):
    df = pd.read_csv(in_path)

    if "PER" not in df.columns:
        if "PIE" in df.columns:
            df["PER"] = df["PIE"] * 100
        else:
            raise ValueError("No PER or PIE column found - check your raw data columns")

    df["SEASON_YEAR"] = df["SEASON"].apply(season_to_year)
    df = df.sort_values(by=["PLAYER_ID", "SEASON_YEAR"])

    per_lookup = df.set_index(["PLAYER_ID", "SEASON_YEAR"])["PER"].to_dict()

    def next_season_per(row):
        return per_lookup.get((row["PLAYER_ID"], row["SEASON_YEAR"] + 1), None)

    df["NEXT_SEASON_PER"] = df.apply(next_season_per, axis=1)
    df = df.dropna(subset=["NEXT_SEASON_PER"])

    df["PER_DELTA"] = df["NEXT_SEASON_PER"] - df["PER"]
    df["BREAKOUT"] = (df["PER_DELTA"] >= BREAKOUT_PER_THRESHOLD).astype(int)

    available_features = [c for c in FEATURE_COLS if c in df.columns]
    missing = set(FEATURE_COLS) - set(available_features)
    if missing:
        print(f"Warning: missing expected columns, skipping: {missing}")

    keep_cols = ["PLAYER_ID", "PLAYER_NAME", "SEASON"] + available_features + ["PER_DELTA", "BREAKOUT"]
    out_df = df[keep_cols].dropna(subset=available_features)

    out_df.to_csv(out_path, index=False)
    breakout_rate = out_df["BREAKOUT"].mean()
    print(f"Saved {len(out_df)} labeled player-seasons to {out_path}")
    print(f"Breakout rate: {breakout_rate:.1%}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--in_path", default="data/raw_player_stats.csv")
    parser.add_argument("--out_path", default="data/features.csv")
    args = parser.parse_args()
    build(args.in_path, args.out_path)