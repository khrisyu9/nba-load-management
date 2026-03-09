"""Process NBA injury data from prosportstransactions.com (via Kaggle).

Converts the Kaggle dataset "NBA Injury Stats (1951-2023)" into our
standard injury format. This data covers seasons where official NBA
injury report PDFs are unavailable (2016-17, 2017-18, early 2018-19).

Data source: https://www.kaggle.com/datasets/loganlauton/nba-injury-stats-1951-2023
Original source: https://www.prosportstransactions.com/basketball/

Columns in source:
    Date, Team, Acquired, Relinquished, Notes

Records with Relinquished = "placed on IL" (injury onset).
Records with Acquired = "activated from IL" (return from injury).
"""

import logging
import re
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

# Map prosportstransactions short team names to full names
TEAM_NAME_MAP = {
    "76ers": "Philadelphia 76ers",
    "Blazers": "Portland Trail Blazers",
    "Bucks": "Milwaukee Bucks",
    "Bulls": "Chicago Bulls",
    "Cavaliers": "Cleveland Cavaliers",
    "Celtics": "Boston Celtics",
    "Clippers": "LA Clippers",
    "Grizzlies": "Memphis Grizzlies",
    "Hawks": "Atlanta Hawks",
    "Heat": "Miami Heat",
    "Hornets": "Charlotte Hornets",
    "Jazz": "Utah Jazz",
    "Kings": "Sacramento Kings",
    "Knicks": "New York Knicks",
    "Lakers": "Los Angeles Lakers",
    "Magic": "Orlando Magic",
    "Mavericks": "Dallas Mavericks",
    "Nets": "Brooklyn Nets",
    "Nuggets": "Denver Nuggets",
    "Pacers": "Indiana Pacers",
    "Pelicans": "New Orleans Pelicans",
    "Pistons": "Detroit Pistons",
    "Raptors": "Toronto Raptors",
    "Rockets": "Houston Rockets",
    "Spurs": "San Antonio Spurs",
    "Suns": "Phoenix Suns",
    "Thunder": "Oklahoma City Thunder",
    "Timberwolves": "Minnesota Timberwolves",
    "Warriors": "Golden State Warriors",
    "Wizards": "Washington Wizards",
}

# NBA season date ranges for filtering
NBA_SEASON_DATES = {
    "2016-17": ("2016-10-25", "2017-04-12"),
    "2017-18": ("2017-10-17", "2018-04-11"),
    "2018-19": ("2018-10-16", "2019-04-10"),
}

# Body part keywords for extraction from notes
BODY_PARTS = [
    "knee", "ankle", "foot", "shoulder", "hamstring", "calf", "wrist",
    "thumb", "groin", "quadricep", "quad", "back", "achilles", "elbow",
    "finger", "hip", "neck", "shin", "rib", "adductor", "abdominal",
    "hand", "forearm", "bicep", "toe", "pectoral", "concussion",
    "tibia", "fibula", "meniscus", "acl", "mcl", "plantar",
]

ILLNESS_KEYWORDS = [
    "illness", "flu", "cold", "virus", "stomach", "migraine",
    "covid", "infection", "appendicitis", "pneumonia",
]


def _clean_player_name(name: str) -> str:
    """Clean player name from prosportstransactions format.

    Handles:
    - Leading/trailing spaces
    - Alternate names: "Kahlil Felder / Kay Felder" -> "Kahlil Felder"
    - Parenthetical notes: "James McAdoo (Michael)" -> "James McAdoo"
    """
    if pd.isna(name):
        return ""
    name = name.strip()
    # Take first name if alternates exist
    if " / " in name:
        name = name.split(" / ")[0].strip()
    # Remove parenthetical suffixes
    name = re.sub(r"\s*\(.*?\)\s*$", "", name)
    return name.strip()


def _extract_injury_info(notes: str) -> dict:
    """Extract body part and injury type from notes text.

    Args:
        notes: Free-text notes (e.g., "placed on IL with sore left knee").

    Returns:
        Dict with body_part, injury_type, reason_category.
    """
    if pd.isna(notes) or not notes:
        return {
            "body_part": "unspecified",
            "injury_type": "unspecified",
            "reason_category": "injury",
        }

    notes_lower = notes.lower()

    # Check for illness
    if any(kw in notes_lower for kw in ILLNESS_KEYWORDS):
        return {
            "body_part": "illness",
            "injury_type": "illness",
            "reason_category": "illness",
        }

    # Check for personal reasons
    if "personal" in notes_lower:
        return {
            "body_part": "n/a",
            "injury_type": "personal",
            "reason_category": "personal",
        }

    # Check for rest / load management
    if "rest" in notes_lower or "load management" in notes_lower:
        return {
            "body_part": "n/a",
            "injury_type": "rest",
            "reason_category": "rest",
        }

    # Extract body part
    body_part = "unspecified"
    for bp in BODY_PARTS:
        if bp in notes_lower:
            body_part = bp
            break

    # Determine injury type
    injury_type = "unspecified"
    if "surgery" in notes_lower:
        injury_type = "surgery"
    elif "fracture" in notes_lower or "broken" in notes_lower:
        injury_type = "fracture"
    elif "torn" in notes_lower or "tear" in notes_lower:
        injury_type = "tear"
    elif "strain" in notes_lower:
        injury_type = "strain"
    elif "sprain" in notes_lower:
        injury_type = "sprain"
    elif "sore" in notes_lower or "soreness" in notes_lower:
        injury_type = "soreness"
    elif "contusion" in notes_lower or "bruise" in notes_lower:
        injury_type = "contusion"
    elif "concussion" in notes_lower:
        injury_type = "concussion"
    elif "dislocation" in notes_lower or "dislocated" in notes_lower:
        injury_type = "dislocation"
    elif "inflammation" in notes_lower:
        injury_type = "inflammation"

    return {
        "body_part": body_part,
        "injury_type": injury_type,
        "reason_category": "injury",
    }


def _determine_season(date: pd.Timestamp) -> str:
    """Map a date to its NBA season label."""
    for season, (start, end) in NBA_SEASON_DATES.items():
        if pd.Timestamp(start) <= date <= pd.Timestamp(end):
            return season
    # Handle dates outside strict regular season
    year = date.year
    month = date.month
    if month >= 10:
        end_year = year + 1
        return f"{year}-{str(end_year)[-2:]}"
    else:
        start_year = year - 1
        return f"{start_year}-{str(year)[-2:]}"


def process_kaggle_injuries(
    input_path: str = "data/external/NBA Player Injury Stats(1951 - 2023).csv",
    output_dir: str = "data/raw",
    seasons: list[str] | None = None,
) -> dict[str, Path]:
    """Process Kaggle prosportstransactions dataset into per-season injury files.

    Filters to "placed on IL" records (injury onset) and converts to our
    standard format with: game_date, team, player_name, status, reason,
    reason_category, body_part, injury_type, data_source.

    Args:
        input_path: Path to the Kaggle CSV.
        output_dir: Directory for output CSVs.
        seasons: List of seasons to process (e.g., ["2016-17", "2017-18"]).
                 Defaults to all pre-COVID seasons.

    Returns:
        Dict mapping season label to output path.
    """
    if seasons is None:
        seasons = ["2016-17", "2017-18", "2018-19"]

    logger.info(f"Loading Kaggle injury data from {input_path}")
    df = pd.read_csv(input_path)
    df["date_parsed"] = pd.to_datetime(df["Date"], format="mixed", errors="coerce")

    # Filter to "placed on IL" records only (injury onset)
    placed = df[df["Relinquished"].notna()].copy()
    placed = placed[placed["Notes"].str.contains("placed on", case=False, na=False)]
    logger.info(f"Total 'placed on IL' records: {len(placed)}")

    # Clean player names
    placed["player_name"] = placed["Relinquished"].apply(_clean_player_name)

    # Map team names
    placed["team_full"] = placed["Team"].map(TEAM_NAME_MAP)
    unmapped = placed[placed["team_full"].isna()]["Team"].unique()
    if len(unmapped) > 0:
        logger.warning(f"Unmapped teams: {unmapped}")

    # Extract injury info
    injury_info = placed["Notes"].apply(_extract_injury_info)
    placed["body_part"] = injury_info.apply(lambda x: x["body_part"])
    placed["injury_type"] = injury_info.apply(lambda x: x["injury_type"])
    placed["reason_category"] = injury_info.apply(lambda x: x["reason_category"])

    # Determine season
    placed["season"] = placed["date_parsed"].apply(_determine_season)

    output_paths = {}
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    for season in seasons:
        season_df = placed[placed["season"] == season].copy()
        if season_df.empty:
            logger.warning(f"No records for season {season}")
            continue

        # Build output dataframe in standard format
        out = pd.DataFrame({
            "game_date": season_df["date_parsed"],
            "game_time": "",
            "matchup": "",
            "team": season_df["team_full"],
            "player_name_raw": season_df["Relinquished"].str.strip(),
            "player_name": season_df["player_name"],
            "status": "Out",  # IL placement = Out
            "reason": season_df["Notes"],
            "reason_category": season_df["reason_category"],
            "body_part": season_df["body_part"],
            "injury_type": season_df["injury_type"],
            "data_source": "prosportstransactions",
        })

        out = out.sort_values("game_date").reset_index(drop=True)

        season_label = season.replace("-", "_")
        file_path = output_path / f"injuries_prosports_{season_label}.csv"
        out.to_csv(file_path, index=False)

        logger.info(
            f"Season {season}: {len(out)} records, "
            f"{out['player_name'].nunique()} unique players, "
            f"date range: {out['game_date'].min().date()} to {out['game_date'].max().date()}"
        )
        output_paths[season] = file_path

    return output_paths


if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    parser = argparse.ArgumentParser(
        description="Process Kaggle prosportstransactions NBA injury data"
    )
    parser.add_argument(
        "--input", type=str,
        default="data/external/NBA Player Injury Stats(1951 - 2023).csv",
        help="Path to Kaggle CSV file",
    )
    parser.add_argument("--output-dir", type=str, default="data/raw")
    parser.add_argument(
        "--seasons", type=str, default="2016-17,2017-18,2018-19",
        help="Comma-separated seasons",
    )
    args = parser.parse_args()

    seasons = [s.strip() for s in args.seasons.split(",")]
    process_kaggle_injuries(
        input_path=args.input,
        output_dir=args.output_dir,
        seasons=seasons,
    )
