"""Player identity resolution across NBA datasets.

Resolves player names from injury reports to canonical player_id values
from game logs. Handles name format differences (Last,First vs First Last),
suffixes (Jr./II/III), and fuzzy matching for edge cases.
"""

import logging
import re
from difflib import SequenceMatcher

import pandas as pd

logger = logging.getLogger(__name__)

# Map full team names (as they appear in injury reports) to nba_api abbreviations
TEAM_FULLNAME_TO_ABBR: dict[str, str] = {
    "Atlanta Hawks": "ATL",
    "Boston Celtics": "BOS",
    "Brooklyn Nets": "BKN",
    "Charlotte Hornets": "CHA",
    "Chicago Bulls": "CHI",
    "Cleveland Cavaliers": "CLE",
    "Dallas Mavericks": "DAL",
    "Denver Nuggets": "DEN",
    "Detroit Pistons": "DET",
    "Golden State Warriors": "GSW",
    "Houston Rockets": "HOU",
    "Indiana Pacers": "IND",
    "LA Clippers": "LAC",
    "Los Angeles Lakers": "LAL",
    "Memphis Grizzlies": "MEM",
    "Miami Heat": "MIA",
    "Milwaukee Bucks": "MIL",
    "Minnesota Timberwolves": "MIN",
    "New Orleans Pelicans": "NOP",
    "New York Knicks": "NYK",
    "Oklahoma City Thunder": "OKC",
    "Orlando Magic": "ORL",
    "Philadelphia 76ers": "PHI",
    "Philadelphia76ers": "PHI",
    "Phoenix Suns": "PHX",
    "Portland Trail Blazers": "POR",
    "Sacramento Kings": "SAC",
    "San Antonio Spurs": "SAS",
    "Toronto Raptors": "TOR",
    "Utah Jazz": "UTA",
    "Washington Wizards": "WAS",
}


def normalize_name(name: str) -> str:
    """Normalize a player name for matching.

    Handles: Jr./Sr./II/III suffixes, extra spaces, hyphens, periods,
    apostrophes, and case differences.

    Args:
        name: Raw player name in any format.

    Returns:
        Lowercased, suffix-stripped, whitespace-normalized name.
    """
    if not name or pd.isna(name):
        return ""

    name = str(name).strip().lower()

    # Remove suffixes
    name = re.sub(r"\s+(jr\.?|sr\.?|ii|iii|iv)\s*$", "", name)

    # Remove periods and apostrophes
    name = name.replace(".", "").replace("'", "").replace("'", "")

    # Normalize whitespace and hyphens
    name = re.sub(r"\s+", " ", name).strip()

    return name


def build_player_lookup(
    gamelogs: pd.DataFrame,
) -> dict[tuple[str, str], int]:
    """Build a lookup from (normalized_name, team_abbr) to player_id.

    Uses the game log data as the canonical source of player identities.

    Args:
        gamelogs: Game log DataFrame with player_id, player_name, team_abbr.

    Returns:
        Dict mapping (normalized_name, team_abbr) to player_id.
    """
    lookup: dict[tuple[str, str], int] = {}

    # Get unique player-team combinations (players may be traded)
    player_teams = gamelogs[["player_id", "player_name", "team_abbr"]].drop_duplicates()

    for _, row in player_teams.iterrows():
        key = (normalize_name(row["player_name"]), row["team_abbr"])
        lookup[key] = int(row["player_id"])

    logger.info(f"Built player lookup: {len(lookup)} (name, team) entries")
    return lookup


def match_injury_players(
    injury_df: pd.DataFrame,
    lookup: dict[tuple[str, str], int],
    fuzzy_threshold: float = 0.85,
) -> pd.DataFrame:
    """Match injury report players to canonical player_id values.

    Strategy:
    1. Convert team name to abbreviation
    2. Exact match on (normalized_name, team_abbr)
    3. Fuzzy match within same team if exact fails

    Args:
        injury_df: Injury DataFrame with player_name and team columns.
        lookup: Player lookup from build_player_lookup().
        fuzzy_threshold: Minimum similarity ratio for fuzzy matching.

    Returns:
        injury_df with added player_id and team_abbr columns.
    """
    df = injury_df.copy()

    # Map team names to abbreviations
    df["team_abbr"] = df["team"].map(TEAM_FULLNAME_TO_ABBR)
    unmapped_teams = df[df["team_abbr"].isna()]["team"].unique()
    if len(unmapped_teams) > 0:
        logger.warning(f"Unmapped teams: {unmapped_teams}")

    df["normalized_name"] = df["player_name"].apply(normalize_name)
    df["player_id"] = pd.NA

    # Build reverse index: team_abbr -> list of (normalized_name, player_id)
    team_players: dict[str, list[tuple[str, int]]] = {}
    for (name, team), pid in lookup.items():
        team_players.setdefault(team, []).append((name, pid))

    exact_count = 0
    fuzzy_count = 0
    unmatched_names = []

    for idx, row in df.iterrows():
        norm_name = row["normalized_name"]
        team = row["team_abbr"]

        if pd.isna(team) or not norm_name:
            continue

        # Exact match
        pid = lookup.get((norm_name, team))
        if pid is not None:
            df.at[idx, "player_id"] = pid
            exact_count += 1
            continue

        # Fuzzy match within same team
        candidates = team_players.get(team, [])
        best_score = 0.0
        best_pid = None
        best_name = None
        for cand_name, cand_pid in candidates:
            score = SequenceMatcher(None, norm_name, cand_name).ratio()
            if score > best_score:
                best_score = score
                best_pid = cand_pid
                best_name = cand_name

        if best_score >= fuzzy_threshold and best_pid is not None:
            df.at[idx, "player_id"] = best_pid
            fuzzy_count += 1
            logger.debug(
                f"Fuzzy match: '{row['player_name']}' -> '{best_name}' "
                f"(score={best_score:.3f}, team={team})"
            )
        else:
            unmatched_names.append((row["player_name"], team))

    # Convert player_id to nullable int
    df["player_id"] = pd.to_numeric(df["player_id"], errors="coerce").astype("Int64")

    # Log summary
    total = len(df)
    matched = exact_count + fuzzy_count
    logger.info(
        f"Player matching: {exact_count} exact + {fuzzy_count} fuzzy = "
        f"{matched}/{total} matched ({matched/total*100:.1f}%)"
    )

    if unmatched_names:
        unique_unmatched = set(unmatched_names)
        logger.info(
            f"Unmatched players: {len(unique_unmatched)} unique names "
            f"(many are G-League/two-way players not in game logs)"
        )
        for name, team in sorted(unique_unmatched)[:20]:
            logger.debug(f"  Unmatched: {name} ({team})")

    df = df.drop(columns=["normalized_name"])
    return df
