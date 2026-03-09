"""Build NBA schedule data with game gaps and scheduling pattern flags.

Derives schedule features from game log data:
- Days between consecutive team games
- Back-to-back (B2B) flags
- 3-in-4, 4-in-5 scheduling patterns
- Home/away sequences as travel burden proxy
"""

import logging
from pathlib import Path
from typing import Optional

import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)


def build_team_schedule(gamelogs: pd.DataFrame) -> pd.DataFrame:
    """Build team-level schedule from player game logs.

    Args:
        gamelogs: Game log DataFrame with game_id, game_date, team_id, etc.

    Returns:
        DataFrame with one row per team-game.
    """
    # Get unique team-game combinations
    team_games = (
        gamelogs.groupby(["team_id", "team_abbr", "game_id", "game_date"])
        .agg(
            matchup=("matchup", "first"),
            is_home=("is_home", "first"),
            win_loss=("win_loss", "first"),
            n_players=("player_id", "nunique"),
        )
        .reset_index()
    )

    team_games = team_games.sort_values(["team_id", "game_date"]).reset_index(drop=True)

    # Game number within season per team
    team_games["team_game_number"] = team_games.groupby("team_id").cumcount() + 1

    logger.info(
        f"Built schedule: {len(team_games)} team-games, "
        f"{team_games['team_id'].nunique()} teams"
    )
    return team_games


def add_schedule_features(schedule: pd.DataFrame) -> pd.DataFrame:
    """Add scheduling pattern features to team schedule.

    Args:
        schedule: Team schedule DataFrame.

    Returns:
        Schedule with additional features.
    """
    df = schedule.copy()

    # Days between consecutive team games
    df["prev_game_date"] = df.groupby("team_id")["game_date"].shift(1)
    df["days_rest"] = (df["game_date"] - df["prev_game_date"]).dt.days
    df["days_rest"] = df["days_rest"].fillna(-1).astype(int)

    # B2B flag (0-1 days between games)
    df["is_b2b"] = (df["days_rest"].isin([0, 1])).astype(int)
    df.loc[df["days_rest"] == -1, "is_b2b"] = 0

    # B2B position: first or second game of B2B
    df["next_days_rest"] = df.groupby("team_id")["days_rest"].shift(-1)
    df["b2b_first"] = ((df["next_days_rest"].isin([0, 1])) & (~df["is_b2b"].astype(bool))).astype(int)
    df["b2b_second"] = df["is_b2b"]

    # 3-in-4 nights (3 games in 4 calendar days)
    # 4-in-5 nights
    is_3in4 = pd.Series(0, index=df.index, dtype=int)
    is_4in5 = pd.Series(0, index=df.index, dtype=int)

    for team_id, group in df.groupby("team_id"):
        idx = group.index
        for i, row in group.iterrows():
            date = row["game_date"]
            mask_4 = (group["game_date"] >= date - pd.Timedelta(days=3)) & (
                group["game_date"] <= date
            )
            mask_5 = (group["game_date"] >= date - pd.Timedelta(days=4)) & (
                group["game_date"] <= date
            )
            is_3in4.at[i] = int(mask_4.sum() >= 3)
            is_4in5.at[i] = int(mask_5.sum() >= 4)

    df["is_3in4"] = is_3in4
    df["is_4in5"] = is_4in5

    # Home/away sequence: travel burden proxy
    # Count road games in last 5 team games
    for team_id, group in df.groupby("team_id"):
        idx = group.index
        road_last_5 = group["is_home"].rolling(window=5, min_periods=1).apply(
            lambda x: (x == 0).sum()
        )
        df.loc[idx, "road_games_last_5"] = road_last_5.values

    # Consecutive road/home games
    df["home_streak"] = 0
    df["road_streak"] = 0
    for team_id, group in df.groupby("team_id"):
        idx = group.index
        h_streak = []
        r_streak = []
        hs = 0
        rs = 0
        for _, row in group.iterrows():
            if row["is_home"] == 1:
                hs += 1
                rs = 0
            else:
                rs += 1
                hs = 0
            h_streak.append(hs)
            r_streak.append(rs)
        df.loc[idx, "home_streak"] = h_streak
        df.loc[idx, "road_streak"] = r_streak

    # Gap type categories
    df["gap_type"] = pd.cut(
        df["days_rest"],
        bins=[-2, 1, 2, 3, 999],
        labels=["B2B", "short", "normal", "extended"],
    )
    df.loc[df["days_rest"] == -1, "gap_type"] = "extended"

    # Clean up
    df = df.drop(columns=["prev_game_date", "next_days_rest"], errors="ignore")

    logger.info(
        f"Schedule features added. "
        f"B2B: {df['is_b2b'].sum()} ({df['is_b2b'].mean()*100:.1f}%), "
        f"3-in-4: {df['is_3in4'].sum()} ({df['is_3in4'].mean()*100:.1f}%), "
        f"4-in-5: {df['is_4in5'].sum()} ({df['is_4in5'].mean()*100:.1f}%)"
    )
    return df


def main(
    gamelogs_path: str = "data/raw/gamelogs_2024_25.csv",
    output_dir: str = "data/raw",
    season: Optional[str] = None,
) -> Path:
    """Run schedule data pipeline.

    Args:
        gamelogs_path: Path to game logs CSV.
        output_dir: Output directory.
        season: Season label for output filename (e.g., "2024-25").
            If None, inferred from gamelogs_path.

    Returns:
        Path to output CSV.
    """
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    gamelogs = pd.read_csv(gamelogs_path, parse_dates=["game_date"])
    logger.info(f"Loaded {len(gamelogs)} game log rows")

    schedule = build_team_schedule(gamelogs)
    schedule = add_schedule_features(schedule)

    # Derive season label from filename or parameter
    if season is None:
        import re
        match = re.search(r"gamelogs_(\d{4}_\d{2})", str(gamelogs_path))
        season_label = match.group(1) if match else "unknown"
    else:
        season_label = season.replace("-", "_")

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    out_file = output_path / f"schedule_{season_label}.csv"
    schedule.to_csv(out_file, index=False)
    logger.info(f"Saved schedule to {out_file}")

    # Summary
    logger.info("Schedule Summary:")
    logger.info(f"  Teams: {schedule['team_id'].nunique()}")
    logger.info(f"  Games per team: {schedule.groupby('team_id').size().mean():.0f}")
    logger.info(f"  Date range: {schedule['game_date'].min()} to {schedule['game_date'].max()}")
    logger.info(f"  Gap type distribution:\n{schedule['gap_type'].value_counts().to_string()}")

    return out_file


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Build NBA schedule features from game logs")
    parser.add_argument(
        "--seasons", type=str, default="2024-25",
        help="Comma-separated seasons (e.g., '2022-23,2023-24,2024-25')",
    )
    parser.add_argument("--output-dir", type=str, default="data/raw")
    parser.add_argument("--gamelogs-dir", type=str, default="data/raw")
    args = parser.parse_args()

    for season in args.seasons.split(","):
        season = season.strip()
        season_label = season.replace("-", "_")
        gamelogs_path = f"{args.gamelogs_dir}/gamelogs_{season_label}.csv"
        logger.info(f"\n{'='*60}\nBuilding schedule: {season}\n{'='*60}")
        main(gamelogs_path=gamelogs_path, output_dir=args.output_dir, season=season)
