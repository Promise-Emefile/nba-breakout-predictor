"""
fetch_data.py

Pulls per-season player stats from the NBA stats API (via nba_api) for a
range of seasons, and saves a combined raw CSV to raw_player_stats.csv
"""

import pandas as pd
import argparse
import time
from nba_api.stats.endpoints import leaguedashplayerstats

def season_str_range(start_season: str, end_season: str):
    start_year = int(start_season[:4])
    end_year = int(end_season[:4])
    seasons = []
    for year in range(start_year, end_year + 1):
        seasons.append(f"{year}-{str(year + 1)[-2:]}")
    return seasons


def fetch_season(season: str, measure_type: str, min_minutes: int = 500) -> pd.DataFrame:
    print(f"  Fetching {measure_type} stats for {season}...")
    resp = leaguedashplayerstats.LeagueDashPlayerStats(
        season=season,
        season_type_all_star="Regular Season",
        measure_type_detailed_defense=measure_type,
        per_mode_detailed="PerGame",
    )
    df = resp.get_data_frames()[0]
    df["SEASON"] = season
    if "MIN" in df.columns:
        df = df[df["MIN"] * df["GP"] >= min_minutes]
    return df


def main(start_season: str, end_season: str, out_path: str):
    seasons = season_str_range(start_season, end_season)
    print(f"Pulling {len(seasons)} seasons: {seasons[0]} to {seasons[-1]}")

    all_rows = []
    for season in seasons:
        base = fetch_season(season, "Base")
        time.sleep(1)
        advanced = fetch_season(season, "Advanced")
        time.sleep(1)

        shared_cols = [c for c in advanced.columns if c in base.columns and c not in ("PLAYER_ID", "SEASON")]
        advanced_trimmed = advanced.drop(columns=shared_cols)
        merged = base.merge(advanced_trimmed, on=["PLAYER_ID", "SEASON"], how="inner")
        all_rows.append(merged)

    full = pd.concat(all_rows, ignore_index=True)
    full.to_csv(out_path, index=False)
    print(f"Saved {len(full)} player-season rows to {out_path}")


if __name__== "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--start_season", default="2012-13")
    parser.add_argument("--end_season", default="2023-24")
    parser.add_argument("--out_path", default="data/raw_player_stats.csv")
    args = parser.parse_args()
    main(args.start_season, args.end_season, args.out_path)

