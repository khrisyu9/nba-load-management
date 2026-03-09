"""Collect NBA player biographical data via nba_api.

Fetches player attributes needed for survival analysis:
age, position, height, weight, experience, team.
"""

import logging
import time
from pathlib import Path

import pandas as pd
from nba_api.stats.endpoints import CommonAllPlayers, CommonPlayerInfo
from nba_api.stats.static import players as static_players

logger = logging.getLogger(__name__)

REQUEST_DELAY = 0.6


def fetch_active_players(season: str = "2024-25") -> pd.DataFrame:
    """Fetch all active NBA players for a season.

    Args:
        season: NBA season string.

    Returns:
        DataFrame with player roster info.
    """
    logger.info(f"Fetching active players for {season}...")

    all_players = CommonAllPlayers(
        is_only_current_season=1,
        league_id="00",
        season=season,
    )
    time.sleep(REQUEST_DELAY)

    df = all_players.get_data_frames()[0]
    logger.info(f"Found {len(df)} players")

    return df


def fetch_player_details(player_ids: list[int]) -> pd.DataFrame:
    """Fetch detailed info for each player.

    Args:
        player_ids: List of NBA player IDs.

    Returns:
        DataFrame with player biographical details.
    """
    records = []
    total = len(player_ids)

    for i, pid in enumerate(player_ids):
        if (i + 1) % 50 == 0:
            logger.info(f"  Fetching player {i + 1}/{total}...")

        try:
            info = CommonPlayerInfo(player_id=pid)
            time.sleep(REQUEST_DELAY)
            df = info.get_data_frames()[0]

            if not df.empty:
                row = df.iloc[0]
                records.append(
                    {
                        "player_id": pid,
                        "player_name": f"{row.get('FIRST_NAME', '')} {row.get('LAST_NAME', '')}".strip(),
                        "display_name": row.get("DISPLAY_FIRST_LAST", ""),
                        "birthdate": row.get("BIRTHDATE", ""),
                        "height": row.get("HEIGHT", ""),
                        "weight": row.get("WEIGHT", ""),
                        "position": row.get("POSITION", ""),
                        "team_id": row.get("TEAM_ID", ""),
                        "team_name": row.get("TEAM_NAME", ""),
                        "team_abbr": row.get("TEAM_ABBREVIATION", ""),
                        "jersey": row.get("JERSEY", ""),
                        "season_exp": row.get("SEASON_EXP", ""),
                        "draft_year": row.get("DRAFT_YEAR", ""),
                        "draft_round": row.get("DRAFT_ROUND", ""),
                        "draft_number": row.get("DRAFT_NUMBER", ""),
                        "from_year": row.get("FROM_YEAR", ""),
                        "to_year": row.get("TO_YEAR", ""),
                        "country": row.get("COUNTRY", ""),
                        "school": row.get("SCHOOL", ""),
                    }
                )
        except Exception as e:
            logger.warning(f"Failed to fetch player {pid}: {e}")
            continue

    return pd.DataFrame(records)


def clean_player_data(df: pd.DataFrame, season_year: int = 2025) -> pd.DataFrame:
    """Clean and derive player attributes for survival analysis.

    Args:
        df: Raw player details DataFrame.
        season_year: Year of the season (e.g., 2025 for 2024-25).

    Returns:
        Cleaned DataFrame with derived attributes.
    """
    df = df.copy()

    # Parse birthdate and compute age (if available)
    if "birthdate" in df.columns:
        df["birthdate"] = pd.to_datetime(df["birthdate"], errors="coerce")
        season_start = pd.Timestamp(f"{season_year - 1}-10-22")
        df["age"] = ((season_start - df["birthdate"]).dt.days / 365.25).round(1)
    else:
        df["age"] = None

    # Parse height (feet-inches to inches)
    if "height" in df.columns:
        df["height_inches"] = df["height"].apply(_parse_height)
    else:
        df["height_inches"] = None

    # Parse weight
    if "weight" in df.columns:
        df["weight_lbs"] = pd.to_numeric(df["weight"], errors="coerce")
    else:
        df["weight_lbs"] = None

    # Compute BMI (weight_lbs / height_inches^2 * 703)
    if "height_inches" in df.columns and "weight_lbs" in df.columns:
        h = pd.to_numeric(df["height_inches"], errors="coerce")
        w = pd.to_numeric(df["weight_lbs"], errors="coerce")
        df["bmi"] = (w / (h ** 2) * 703).round(1)
        df.loc[h == 0, "bmi"] = None
    else:
        df["bmi"] = None

    # Standardize position to G/F/C
    if "position" in df.columns:
        df["position_group"] = df["position"].apply(_simplify_position)
    else:
        df["position_group"] = "Unknown"

    # Experience
    if "season_exp" in df.columns:
        df["season_exp"] = pd.to_numeric(df["season_exp"], errors="coerce")

    # Draft info
    if "draft_year" in df.columns:
        df["draft_year"] = pd.to_numeric(df["draft_year"], errors="coerce")
        df["draft_number"] = pd.to_numeric(df.get("draft_number", pd.Series(dtype=float)), errors="coerce")
        df["is_undrafted"] = df["draft_year"].isna().astype(int)
        df["years_since_draft"] = season_year - df["draft_year"]

    age_info = ""
    if "age" in df.columns and df["age"].notna().any():
        age_info = f"age range: {df['age'].min():.0f}-{df['age'].max():.0f}, "

    logger.info(
        f"Cleaned player data: {len(df)} players, "
        f"{age_info}"
        f"positions: {df['position_group'].value_counts().to_dict()}"
    )

    return df


def _parse_height(height_str: str) -> float:
    """Parse height from 'X-Y' (feet-inches) format to inches."""
    if pd.isna(height_str) or height_str == "":
        return 0.0
    height_str = str(height_str).strip()
    if "-" in height_str:
        parts = height_str.split("-")
        return float(parts[0]) * 12 + float(parts[1])
    return 0.0


def _simplify_position(pos: str) -> str:
    """Simplify position to Guard/Forward/Center."""
    if pd.isna(pos) or pos == "":
        return "Unknown"
    pos = pos.upper().strip()
    if "CENTER" in pos or pos == "C":
        return "C"
    if "FORWARD" in pos or pos in ("F", "PF", "SF"):
        return "F"
    if "GUARD" in pos or pos in ("G", "PG", "SG"):
        return "G"
    # Handle combinations like "Guard-Forward"
    if "G" in pos.split("-")[0]:
        return "G"
    if "F" in pos.split("-")[0]:
        return "F"
    return "Unknown"


def main(
    season: str = "2024-25",
    output_dir: str = "data/raw",
    fetch_details: bool = True,
) -> Path:
    """Run the full player data collection pipeline.

    Args:
        season: NBA season string.
        output_dir: Output directory.
        fetch_details: Whether to fetch detailed per-player info (slow).

    Returns:
        Path to output CSV.
    """
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    # Fetch player list
    df_roster = fetch_active_players(season=season)

    if fetch_details:
        # Get detailed info for each player
        player_ids = df_roster["PERSON_ID"].tolist()
        logger.info(f"Fetching details for {len(player_ids)} players (this takes a while)...")
        df = fetch_player_details(player_ids)
    else:
        # Use basic roster info
        df = df_roster.rename(
            columns={
                "PERSON_ID": "player_id",
                "DISPLAY_FIRST_LAST": "player_name",
                "TEAM_ID": "team_id",
                "TEAM_NAME": "team_name",
                "TEAM_ABBREVIATION": "team_abbr",
            }
        )

    # Clean
    season_year = int(season.split("-")[0]) + 1  # "2024-25" -> 2025
    df = clean_player_data(df, season_year=season_year)

    # Save
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    out_file = output_path / f"players_{season.replace('-', '_')}.csv"
    df.to_csv(out_file, index=False)
    logger.info(f"Saved player data to {out_file}")

    return out_file


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Collect NBA player demographics")
    parser.add_argument(
        "--seasons", type=str, default="2024-25",
        help="Comma-separated seasons (e.g., '2022-23,2023-24,2024-25')",
    )
    parser.add_argument("--output-dir", type=str, default="data/raw")
    parser.add_argument("--no-details", action="store_true", help="Skip per-player detail fetch")
    args = parser.parse_args()

    for season in args.seasons.split(","):
        season = season.strip()
        logger.info(f"\n{'='*60}\nCollecting season: {season}\n{'='*60}")
        main(season=season, output_dir=args.output_dir, fetch_details=not args.no_details)
