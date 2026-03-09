"""Collect NBA player game logs via nba_api.

Fetches all regular season game logs for the specified season using
the PlayerGameLogs endpoint. Outputs a tidy CSV with one row per
player-game observation.
"""

import logging
import time
from pathlib import Path

import pandas as pd
from nba_api.stats.endpoints import PlayerGameLogs, CommonAllPlayers
from nba_api.stats.static import teams

logger = logging.getLogger(__name__)

# NBA API rate limiting
REQUEST_DELAY = 0.6  # seconds between requests


def fetch_player_gamelogs(
    season: str = "2024-25",
    season_type: str = "Regular Season",
) -> pd.DataFrame:
    """Fetch all player game logs for a season.

    Args:
        season: NBA season string (e.g., "2024-25").
        season_type: "Regular Season" or "Playoffs".

    Returns:
        DataFrame with one row per player-game.
    """
    logger.info(f"Fetching player game logs for {season} ({season_type})...")

    for attempt in range(3):
        try:
            gamelogs = PlayerGameLogs(
                season_nullable=season,
                season_type_nullable=season_type,
                timeout=120,
            )
            time.sleep(REQUEST_DELAY)

            df = gamelogs.get_data_frames()[0]
            logger.info(f"Retrieved {len(df)} player-game rows")
            return df
        except Exception as e:
            logger.warning(f"Attempt {attempt + 1} failed: {e}")
            time.sleep(5 * (attempt + 1))

    raise RuntimeError(f"Failed to fetch gamelogs for {season} after 3 attempts")


def clean_gamelogs(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and standardize game log data.

    Args:
        df: Raw game log DataFrame from nba_api.

    Returns:
        Cleaned DataFrame with standardized columns.
    """
    # Rename columns to snake_case
    rename_map = {
        "SEASON_YEAR": "season",
        "PLAYER_ID": "player_id",
        "PLAYER_NAME": "player_name",
        "TEAM_ID": "team_id",
        "TEAM_ABBREVIATION": "team_abbr",
        "TEAM_NAME": "team_name",
        "GAME_ID": "game_id",
        "GAME_DATE": "game_date",
        "MATCHUP": "matchup",
        "WL": "win_loss",
        "MIN": "minutes",
        "FGM": "fgm",
        "FGA": "fga",
        "FG_PCT": "fg_pct",
        "FG3M": "fg3m",
        "FG3A": "fg3a",
        "FG3_PCT": "fg3_pct",
        "FTM": "ftm",
        "FTA": "fta",
        "FT_PCT": "ft_pct",
        "OREB": "oreb",
        "DREB": "dreb",
        "REB": "reb",
        "AST": "ast",
        "TOV": "tov",
        "STL": "stl",
        "BLK": "blk",
        "BLKA": "blka",
        "PF": "pf",
        "PFD": "pfd",
        "PTS": "pts",
        "PLUS_MINUS": "plus_minus",
        "NBA_FANTASY_PTS": "fantasy_pts",
        "DD2": "double_double",
        "TD3": "triple_double",
    }

    # Only rename columns that exist
    existing_renames = {k: v for k, v in rename_map.items() if k in df.columns}
    df = df.rename(columns=existing_renames)

    # Parse dates
    df["game_date"] = pd.to_datetime(df["game_date"])

    # Parse minutes (handle "MM:SS" format if present)
    if df["minutes"].dtype == object:
        df["minutes"] = df["minutes"].apply(_parse_minutes)
    df["minutes"] = pd.to_numeric(df["minutes"], errors="coerce")

    # Derive home/away from matchup
    df["is_home"] = df["matchup"].str.contains("vs.").astype(int)
    df["opponent"] = df["matchup"].str.extract(r"(?:vs\.|@)\s*(.+)")

    # Sort by player and date
    df = df.sort_values(["player_id", "game_date"]).reset_index(drop=True)

    logger.info(
        f"Cleaned game logs: {len(df)} rows, "
        f"{df['player_id'].nunique()} players, "
        f"{df['game_id'].nunique()} games"
    )

    return df


def _parse_minutes(val: str) -> float:
    """Parse minutes from 'MM:SS' or numeric string."""
    if pd.isna(val) or val == "":
        return 0.0
    val = str(val).strip()
    if ":" in val:
        parts = val.split(":")
        return float(parts[0]) + float(parts[1]) / 60.0
    return float(val)


def add_game_context(df: pd.DataFrame) -> pd.DataFrame:
    """Add game context columns: rest days, B2B flags, game number.

    Args:
        df: Cleaned game log DataFrame sorted by (player_id, game_date).

    Returns:
        DataFrame with additional context columns.
    """
    df = df.copy()

    # Per-player calculations
    df["game_number"] = df.groupby("player_id").cumcount() + 1

    # Days since last game (per player)
    df["prev_game_date"] = df.groupby("player_id")["game_date"].shift(1)
    df["rest_days"] = (df["game_date"] - df["prev_game_date"]).dt.days
    df["rest_days"] = df["rest_days"].fillna(-1).astype(int)  # -1 for first game

    # Game gap categories
    df["gap_type"] = pd.cut(
        df["rest_days"],
        bins=[-2, 1, 2, 3, 999],
        labels=["B2B", "short", "normal", "extended"],
    )
    # First game of season gets "extended"
    df.loc[df["rest_days"] == -1, "gap_type"] = "extended"

    # Back-to-back flag
    df["is_b2b"] = (df["rest_days"] <= 1).astype(int)
    df.loc[df["rest_days"] == -1, "is_b2b"] = 0

    # Cumulative minutes within season (per player)
    df["cum_minutes"] = df.groupby("player_id")["minutes"].cumsum()

    # Rolling load metrics (per player)
    for player_id, group in df.groupby("player_id"):
        idx = group.index

        # Recent load: sum of minutes in last 7 calendar days
        recent_7d = []
        recent_14d = []
        recent_28d = []
        for i, row in group.iterrows():
            date = row["game_date"]
            mask_7 = (group["game_date"] > date - pd.Timedelta(days=7)) & (
                group["game_date"] <= date
            )
            mask_14 = (group["game_date"] > date - pd.Timedelta(days=14)) & (
                group["game_date"] <= date
            )
            mask_28 = (group["game_date"] > date - pd.Timedelta(days=28)) & (
                group["game_date"] <= date
            )
            recent_7d.append(group.loc[mask_7, "minutes"].sum())
            recent_14d.append(group.loc[mask_14, "minutes"].sum())
            recent_28d.append(group.loc[mask_28, "minutes"].sum())

        df.loc[idx, "recent_load_7d"] = recent_7d
        df.loc[idx, "recent_load_14d"] = recent_14d
        df.loc[idx, "recent_load_28d"] = recent_28d

    # Load ratio (ACWR-like, but as covariate)
    df["load_ratio"] = df["recent_load_7d"] / df["recent_load_28d"].replace(0, 1)

    # Consecutive games without rest
    consecutive = []
    for _, group in df.groupby("player_id"):
        count = 0
        for _, row in group.iterrows():
            if row["rest_days"] <= 2 and row["rest_days"] >= 0:
                count += 1
            else:
                count = 1
            consecutive.append(count)
    df["consecutive_games"] = consecutive

    # Season phase
    df["season_phase"] = pd.cut(
        df["game_number"],
        bins=[0, 27, 55, 82],
        labels=["early", "mid", "late"],
    )

    # Drop helper column
    df = df.drop(columns=["prev_game_date"])

    logger.info("Added game context columns: rest_days, gap_type, cum_minutes, load metrics")
    return df


def main(
    season: str = "2024-25",
    output_dir: str = "data/raw",
) -> Path:
    """Run the full game log collection pipeline.

    Args:
        season: NBA season string.
        output_dir: Output directory for CSV file.

    Returns:
        Path to the output CSV file.
    """
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    # Fetch
    df_raw = fetch_player_gamelogs(season=season)

    # Clean
    df = clean_gamelogs(df_raw)

    # Add context
    df = add_game_context(df)

    # Save
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    out_file = output_path / f"gamelogs_{season.replace('-', '_')}.csv"
    df.to_csv(out_file, index=False)
    logger.info(f"Saved game logs to {out_file}")

    # Print summary
    logger.info(f"Summary:")
    logger.info(f"  Players: {df['player_id'].nunique()}")
    logger.info(f"  Games: {df['game_id'].nunique()}")
    logger.info(f"  Player-game rows: {len(df)}")
    logger.info(f"  Date range: {df['game_date'].min()} to {df['game_date'].max()}")
    logger.info(f"  B2B games: {df['is_b2b'].sum()} ({df['is_b2b'].mean()*100:.1f}%)")

    return out_file


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Collect NBA player game logs")
    parser.add_argument(
        "--seasons", type=str, default="2024-25",
        help="Comma-separated seasons (e.g., '2022-23,2023-24,2024-25')",
    )
    parser.add_argument("--output-dir", type=str, default="data/raw")
    args = parser.parse_args()

    for season in args.seasons.split(","):
        season = season.strip()
        logger.info(f"\n{'='*60}\nCollecting season: {season}\n{'='*60}")
        main(season=season, output_dir=args.output_dir)
