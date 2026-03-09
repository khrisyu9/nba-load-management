"""Collect NBA official injury report data.

Downloads and parses the NBA's official injury report PDFs from
https://ak-static.cms.nba.com/referee/injury/Injury-Report_*.pdf

These reports contain team-submitted injury data with exact reasons:
- Injury/Illness (with body part and condition)
- Rest
- G League assignment
- Personal reasons
- Not with team

This gives us ground-truth absence categorization — no heuristics needed.
"""

import logging
import re
import time
from datetime import datetime, timedelta
from io import BytesIO
from pathlib import Path
from typing import Optional

import pandas as pd
import pdfplumber
import requests

logger = logging.getLogger(__name__)

URL_TEMPLATE = "https://ak-static.cms.nba.com/referee/injury/Injury-Report_{stamp}.pdf"
HEADERS = {"User-Agent": "Mozilla/5.0"}
REQUEST_DELAY = 1.0


def generate_report_url(date: datetime, hour: int = 17, minute: int = 0) -> str:
    """Generate URL for an NBA injury report PDF.

    Args:
        date: Report date.
        hour: Hour in ET (24h format). Reports typically at 5 PM = 17.
        minute: Minute (0 or 30).

    Returns:
        Full URL to the PDF.
    """
    # Format: YYYY-MM-DD_HHPM or YYYY-MM-DD_HH_MMPM
    ampm = "AM" if hour < 12 else "PM"
    display_hour = hour if hour <= 12 else hour - 12
    if display_hour == 0:
        display_hour = 12

    if minute == 0:
        time_str = f"{display_hour:02d}{ampm}"
    else:
        time_str = f"{display_hour:02d}_{minute:02d}{ampm}"

    date_str = date.strftime("%Y-%m-%d")
    stamp = f"{date_str}_{time_str}"
    return URL_TEMPLATE.format(stamp=stamp)


def download_report(url: str) -> Optional[bytes]:
    """Download a single injury report PDF.

    Args:
        url: URL to the PDF.

    Returns:
        PDF content as bytes, or None if not found.
    """
    try:
        r = requests.get(url, headers=HEADERS, timeout=15)
        if r.status_code == 200 and len(r.content) > 1000:
            return r.content
        return None
    except requests.RequestException:
        return None


def parse_injury_pdf(pdf_bytes: bytes) -> list[dict]:
    """Parse an NBA injury report PDF into structured records.

    Auto-detects format:
    - 2018-19 (spaced format): Uses pdfplumber table extraction (9-column table)
    - 2022+ (CamelCase format): Uses text-based parsing

    Args:
        pdf_bytes: Raw PDF content.

    Returns:
        List of dicts with fields: game_date, game_time, matchup, team,
        player_name, status, reason, reason_category.
    """
    with pdfplumber.open(BytesIO(pdf_bytes)) as pdf:
        # Auto-detect format by checking if table extraction yields a 9-column table
        # with "Player Name" header (2018-19 spaced format)
        first_page = pdf.pages[0]
        tables = first_page.extract_tables()
        is_table_format = False
        for table in tables:
            if (len(table) > 1 and len(table[0]) >= 8
                    and table[0][4] in ("Player Name", "PlayerName")):
                is_table_format = True
                break

        if is_table_format:
            return _parse_table_format(pdf)

        # Fall back to text-based parsing (2022+ CamelCase format)
        all_text_parts = []
        for page in pdf.pages:
            text = page.extract_text()
            if text:
                all_text_parts.append(text)

    combined_text = "\n".join(all_text_parts)
    records = _parse_page_text(combined_text)
    records = _fix_malformed_records(records)
    return records


def _parse_table_format(pdf) -> list[dict]:
    """Parse 2018-19 spaced-format PDFs using pdfplumber table extraction.

    The 2018-19 PDFs have a proper 9-column table layout:
    Game Date | Game Time | Matchup | Team | Player Name |
    Category | Reason | Current Status | Previous Status

    Context (game_date, game_time, matchup, team) is carried forward
    across rows where those cells are None.

    Args:
        pdf: An open pdfplumber PDF object.

    Returns:
        List of record dicts.
    """
    records = []
    current_game_date = ""
    current_game_time = ""
    current_matchup = ""
    current_team = ""

    for page in pdf.pages:
        tables = page.extract_tables()
        for table in tables:
            if not table or len(table[0]) < 8:
                continue
            # Skip header row
            for row in table:
                if row[4] in ("Player Name", "PlayerName", None) and not row[5]:
                    continue
                # Skip rows that are just the header repeated
                if row[0] == "Game Date":
                    continue

                # Update context from non-None cells
                if row[0]:
                    current_game_date = row[0].strip()
                if row[1]:
                    current_game_time = row[1].strip()
                if row[2]:
                    current_matchup = row[2].strip()
                if row[3]:
                    current_team = row[3].strip()

                player_name_raw = row[4]
                if not player_name_raw or not player_name_raw.strip():
                    continue

                player_name_raw = player_name_raw.strip()
                category = (row[5] or "").strip()
                reason = (row[6] or "").strip()
                status = (row[7] or "").strip()

                # Clean multi-line reason (pdfplumber joins with \n)
                reason = reason.replace("\n", " ").strip()

                # Build full reason string: "Category Reason" for consistency
                # with the text-based parser output
                if category and reason and reason != "-":
                    full_reason = f"{category} {reason}"
                elif category and (not reason or reason == "-"):
                    full_reason = category
                else:
                    full_reason = reason

                # Skip if no valid status
                if status not in ("Out", "Questionable", "Probable",
                                  "Doubtful", "Available"):
                    continue

                clean_name = _clean_player_name(player_name_raw)
                team_formatted = _format_team_name(current_team)

                records.append({
                    "game_date": current_game_date,
                    "game_time": current_game_time,
                    "matchup": current_matchup,
                    "team": team_formatted,
                    "player_name_raw": player_name_raw,
                    "player_name": clean_name,
                    "status": status,
                    "reason": full_reason,
                    "reason_category": _categorize_reason(full_reason),
                })

    return records


def _fix_malformed_records(records: list[dict]) -> list[dict]:
    """Fix records where page-boundary parsing leaked headers into player names.

    When a game block spans a PDF page boundary, the next game's header
    or team name gets prepended to the last player's name. Patterns:
    1. "AWAY@HOME TeamName LastName,FirstName" (matchup + team leaked)
    2. "TeamName LastName,FirstName" (team name only leaked)
    3. "HH:MM (ET) AWAY@HOME TeamName LastName,..." (time + matchup + team)

    Args:
        records: Parsed records (may contain malformed player_name_raw).

    Returns:
        Cleaned records with corrected player names and teams.
    """
    teams_alt = "|".join(re.escape(t) for t in NBA_TEAMS)

    # Pattern 1: optional date/time prefix + matchup + team + player
    matchup_in_name = re.compile(
        r"^(?:\d{2}/\d{2}/\d{4}\s+)?(?:\d{2}:\d{2}\s*\(ET\)\s+)?(\S+@\S+)\s+("
        + teams_alt + r")\s+(.+)$"
    )

    # Pattern 2: team name only (no matchup) + player with comma
    team_in_name = re.compile(
        r"^(" + teams_alt + r")\s+(.+,.+)$"
    )

    fixed_count = 0
    for record in records:
        raw = record.get("player_name_raw", "")
        if not raw:
            continue

        # Try pattern 1 first (matchup + team)
        if "@" in raw:
            m = matchup_in_name.match(raw)
            if m:
                leaked_team = m.group(2)
                real_player_raw = m.group(3).strip()
                record["player_name_raw"] = real_player_raw
                record["player_name"] = _clean_player_name(real_player_raw)
                record["team"] = _format_team_name(leaked_team)
                fixed_count += 1
                continue

        # Try pattern 2 (team name only, must have comma for player name)
        m2 = team_in_name.match(raw)
        if m2:
            leaked_team = m2.group(1)
            real_player_raw = m2.group(2).strip()
            record["player_name_raw"] = real_player_raw
            record["player_name"] = _clean_player_name(real_player_raw)
            # Only set team if record has no team
            if not record.get("team") or pd.isna(record.get("team")):
                record["team"] = _format_team_name(leaked_team)
            fixed_count += 1

    if fixed_count:
        logger.info(f"Fixed {fixed_count} records with leaked headers in player names")

    return records


def _parse_page_text(text: str) -> list[dict]:
    """Parse a single page of injury report text.

    The NBA PDF has a complex layout where multi-line reasons can appear
    BEFORE and/or AFTER the player line. For example:
        Injury/Illness-RightShoulder;    <-- reason prefix (before player)
        Brunson,Jalen Probable           <-- player line (no reason yet)
        Soreness                         <-- reason suffix (after player)
    Full reason = "Injury/Illness-RightShoulder;Soreness"

    Args:
        text: Extracted text from one page.

    Returns:
        List of record dicts.
    """
    records = []
    lines = text.strip().split("\n")

    current_game_date = ""
    current_game_time = ""
    current_matchup = ""
    current_team = ""
    pending_reason = ""  # Reason fragment that appears before a player line

    for line in lines:
        line = line.strip()

        # Skip header/footer
        if not line:
            continue
        if line.startswith("Injury Report:") or line.startswith("GameDate"):
            continue
        if line.startswith("Game Date"):
            continue
        # Footer pattern: "Page1of10", "Page 2 of 10", etc.
        if re.match(r"Page\s*\d+\s*of\s*\d+", line):
            continue
        # Skip "NOT YET SUBMITTED" lines (both compact and spaced)
        if "NOT YET SUBMITTED" in line or line == "NOTYETSUBMITTED":
            # Still update team context if team name precedes it
            if _is_team_name(line):
                parts = _split_team_player(line)
                if parts:
                    current_team = parts[0]
            continue

        # Check for game header: starts with date pattern MM/DD/YYYY
        # Note: older PDFs have "07:30 (ET)" with space, newer have "07:30(ET)"
        date_match = re.match(
            r"(\d{2}/\d{2}/\d{4})\s+(\d{2}:\d{2}\s*\(ET\))\s+(\S+@\S+)\s+(.*)",
            line,
        )
        if date_match:
            current_game_date = date_match.group(1)
            current_game_time = date_match.group(2)
            current_matchup = date_match.group(3)
            rest = date_match.group(4).strip()
            current_team, player_data = _extract_team_and_player(rest)
            if player_data:
                record = _parse_player_line(
                    player_data, current_game_date, current_game_time,
                    current_matchup, current_team,
                    reason_prefix=pending_reason,
                )
                pending_reason = ""
                if record:
                    records.append(record)
            else:
                pending_reason = ""
            continue

        # Check for time-only header (same date, new game)
        time_match = re.match(r"(\d{2}:\d{2}\s*\(ET\))\s+(\S+@\S+)\s+(.*)", line)
        if time_match:
            current_game_time = time_match.group(1)
            current_matchup = time_match.group(2)
            rest = time_match.group(3).strip()
            current_team, player_data = _extract_team_and_player(rest)
            if player_data:
                record = _parse_player_line(
                    player_data, current_game_date, current_game_time,
                    current_matchup, current_team,
                    reason_prefix=pending_reason,
                )
                pending_reason = ""
                if record:
                    records.append(record)
            else:
                pending_reason = ""
            continue

        # Check for team name line
        if _is_team_name(line):
            parts = _split_team_player(line)
            if parts:
                current_team = parts[0]
                if parts[1]:
                    record = _parse_player_line(
                        parts[1], current_game_date, current_game_time,
                        current_matchup, current_team,
                        reason_prefix=pending_reason,
                    )
                    pending_reason = ""
                    if record:
                        records.append(record)
                else:
                    pending_reason = ""
            continue

        # Check if this is a reason-only line (no player name pattern)
        # Reason lines typically start with "Injury/Illness", or are
        # short continuation words like "Soreness", "Surgery", "Reaction"
        is_reason_fragment = (
            line.startswith("Injury/Illness")
            or line.startswith("Rest")
            or line.startswith("GLeague")
            or line.startswith("G League")
            or line.startswith("Personal")
            or line.startswith("Not With Team")
            or line.startswith("Trade")
            or line.startswith("Suspension")
        )

        # Also check for continuation suffixes (short words, no comma = not a player name)
        is_continuation = (
            not is_reason_fragment
            and "," not in line
            and not _is_team_name(line)
            and len(line.split()) <= 3
            and not re.match(r"\d", line)
        )

        if is_reason_fragment:
            if records and not records[-1]["reason"]:
                # Attach to previous record that has no reason yet
                records[-1]["reason"] = line
                records[-1]["reason_category"] = _categorize_reason(line)
            else:
                # This is a prefix for the NEXT player line
                pending_reason = line
            continue

        if is_continuation and records:
            # Append to the last record's reason (e.g., "Soreness", "Surgery")
            if records[-1]["reason"]:
                records[-1]["reason"] += " " + line
            else:
                records[-1]["reason"] = line
            records[-1]["reason_category"] = _categorize_reason(records[-1]["reason"])
            continue

        # Otherwise, try to parse as a player line
        record = _parse_player_line(
            line, current_game_date, current_game_time,
            current_matchup, current_team,
            reason_prefix=pending_reason,
        )
        pending_reason = ""
        if record:
            records.append(record)

    return records


# Known NBA team names — CamelCase (newer PDFs) and spaced (older PDFs)
NBA_TEAMS_CAMEL = [
    "AtlantaHawks", "BostonCeltics", "BrooklynNets", "CharlotteHornets",
    "ChicagoBulls", "ClevelandCavaliers", "DallasMavericks", "DenverNuggets",
    "DetroitPistons", "GoldenStateWarriors", "HoustonRockets", "IndianaPacers",
    "LAClippers", "LosAngelesLakers", "MemphisGrizzlies", "MiamiHeat",
    "MilwaukeeBucks", "MinnesotaTimberwolves", "NewOrleansPelicans",
    "NewYorkKnicks", "OklahomaCityThunder", "OrlandoMagic", "Philadelphia76ers",
    "PhoenixSuns", "PortlandTrailBlazers", "SacramentoKings",
    "SanAntonioSpurs", "TorontoRaptors", "UtahJazz", "WashingtonWizards",
]

NBA_TEAMS_SPACED = [
    "Atlanta Hawks", "Boston Celtics", "Brooklyn Nets", "Charlotte Hornets",
    "Chicago Bulls", "Cleveland Cavaliers", "Dallas Mavericks", "Denver Nuggets",
    "Detroit Pistons", "Golden State Warriors", "Houston Rockets", "Indiana Pacers",
    "LA Clippers", "Los Angeles Lakers", "Memphis Grizzlies", "Miami Heat",
    "Milwaukee Bucks", "Minnesota Timberwolves", "New Orleans Pelicans",
    "New York Knicks", "Oklahoma City Thunder", "Orlando Magic", "Philadelphia 76ers",
    "Phoenix Suns", "Portland Trail Blazers", "Sacramento Kings",
    "San Antonio Spurs", "Toronto Raptors", "Utah Jazz", "Washington Wizards",
]

# Combined list: check spaced first (longer match), then camel
# Sort by length descending to avoid partial matches (e.g., "New York" before "New")
NBA_TEAMS = sorted(NBA_TEAMS_SPACED + NBA_TEAMS_CAMEL, key=len, reverse=True)


def _is_team_name(text: str) -> bool:
    """Check if text starts with a known NBA team name."""
    for team in NBA_TEAMS:
        if text.startswith(team):
            return True
    return False


def _extract_team_and_player(text: str) -> tuple[str, str]:
    """Split a line into team name and remaining player data."""
    for team in NBA_TEAMS:
        if text.startswith(team):
            return team, text[len(team):].strip()
    return text, ""


def _split_team_player(text: str) -> Optional[tuple[str, str]]:
    """Split a team+player line."""
    for team in NBA_TEAMS:
        if text.startswith(team):
            return team, text[len(team):].strip()
    return None


def _parse_player_line(
    text: str,
    game_date: str,
    game_time: str,
    matchup: str,
    team: str,
    reason_prefix: str = "",
) -> Optional[dict]:
    """Parse a player status line.

    Expected patterns:
    - "LastName,FirstName Status Reason"
    - "LastNameJr.,FirstName Status Reason"

    Args:
        reason_prefix: Reason fragment from a preceding line to prepend.
    """
    if not text.strip():
        return None

    # Match player name (Last,First or LastJr.,First etc.)
    # Status is one of: Out, Questionable, Probable, Doubtful, Available
    status_pattern = r"(Out|Questionable|Probable|Doubtful|Available)"
    match = re.match(rf"(.+?)\s+{status_pattern}\s*(.*)", text)

    if not match:
        return None

    player_name = match.group(1).strip()
    status = match.group(2).strip()
    reason = match.group(3).strip()

    # Combine reason_prefix with inline reason
    if reason_prefix and reason:
        full_reason = reason_prefix + " " + reason
    elif reason_prefix:
        full_reason = reason_prefix
    else:
        full_reason = reason

    # Clean player name: "LastName,FirstName" -> "FirstName LastName"
    clean_name = _clean_player_name(player_name)

    return {
        "game_date": game_date,
        "game_time": game_time,
        "matchup": matchup,
        "team": _format_team_name(team),
        "player_name_raw": player_name,
        "player_name": clean_name,
        "status": status,
        "reason": full_reason,
        "reason_category": _categorize_reason(full_reason),
    }


def _clean_player_name(name: str) -> str:
    """Convert 'LastName,FirstName' to 'FirstName LastName'."""
    if "," in name:
        parts = name.split(",", 1)
        return f"{parts[1].strip()} {parts[0].strip()}"
    return name


def _format_team_name(team: str) -> str:
    """Add spaces to CamelCase team name."""
    # Insert space before capitals (but not at start)
    return re.sub(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", team)


def _categorize_reason(reason: str) -> str:
    """Categorize the absence reason into standard categories.

    Categories:
    - injury: Injury/Illness with specific body part
    - rest: Rest or load management
    - g_league: G League assignment
    - personal: Personal reasons
    - illness: Non-injury illness (e.g., flu)
    - other: Everything else
    """
    if not reason:
        return "unknown"

    reason_lower = reason.lower()

    if "injury/illness" in reason_lower:
        # Distinguish injury from illness
        if any(w in reason_lower for w in [
            "ankle", "knee", "hip", "foot", "shoulder", "hamstring", "calf",
            "wrist", "thumb", "groin", "quad", "back", "achilles", "elbow",
            "finger", "toe", "neck", "thigh", "shin", "rib", "adductor",
            "abdominal", "hand", "forearm", "bicep", "tricep", "pectoral",
            "acl", "mcl", "meniscus", "surgery", "sprain", "strain",
            "soreness", "fracture", "contusion", "inflammation", "tendon",
        ]):
            return "injury"
        if any(w in reason_lower for w in [
            "illness", "flu", "cold", "virus", "stomach", "migraine",
        ]):
            return "illness"
        return "injury"  # Default injury/illness to injury

    if "rest" in reason_lower or "load management" in reason_lower:
        return "rest"

    if "g league" in reason_lower or "gleague" in reason_lower or "g-league" in reason_lower:
        return "g_league"

    if "personal" in reason_lower or "not with team" in reason_lower:
        return "personal"

    if "trade" in reason_lower or "suspension" in reason_lower:
        return "other"

    return "other"


def scrape_season_injuries(
    season_start: datetime = datetime(2024, 10, 22),
    season_end: datetime = datetime(2025, 4, 13),
    report_hour: int = 17,
) -> pd.DataFrame:
    """Scrape all injury reports for a full season.

    Downloads one report per game day at the specified hour.

    Args:
        season_start: First day of regular season.
        season_end: Last day of regular season.
        report_hour: Hour (ET, 24h) to fetch reports.

    Returns:
        DataFrame of all injury records.
    """
    all_records = []
    current_date = season_start
    total_days = (season_end - season_start).days + 1
    success_count = 0
    fail_count = 0

    logger.info(
        f"Scraping NBA injury reports from {season_start.date()} to {season_end.date()} "
        f"({total_days} days)..."
    )

    while current_date <= season_end:
        # Try multiple hours — NBA publishes at different times across seasons
        # Common times: 5PM, 1AM, 4AM, 12PM, 10AM, 1PM
        # Use short delay between attempts to avoid rate-limiting
        pdf_bytes = None
        for hour in [report_hour, 1, 12, 10, 13, 4, 19, 15]:
            for minute in [0, 30]:
                url = generate_report_url(current_date, hour=hour, minute=minute)
                pdf_bytes = download_report(url)
                if pdf_bytes:
                    break
                time.sleep(0.3)
            if pdf_bytes:
                break

        if pdf_bytes:
            try:
                records = parse_injury_pdf(pdf_bytes)
                all_records.extend(records)
                success_count += 1
                if success_count % 20 == 0:
                    logger.info(
                        f"  Progress: {success_count} reports scraped, "
                        f"{len(all_records)} records so far "
                        f"({current_date.date()})"
                    )
            except Exception as e:
                logger.warning(f"Failed to parse {current_date.date()}: {e}")
                fail_count += 1
        else:
            fail_count += 1  # No games on this day, or report not available

        current_date += timedelta(days=1)
        time.sleep(REQUEST_DELAY)

    logger.info(
        f"Scraping complete: {success_count} reports downloaded, "
        f"{fail_count} days without reports, "
        f"{len(all_records)} total records"
    )

    if not all_records:
        return pd.DataFrame()

    df = pd.DataFrame(all_records)

    # Parse game_date
    df["game_date"] = pd.to_datetime(df["game_date"], format="%m/%d/%Y", errors="coerce")

    # Deduplicate: same player can appear in multiple reports on the same day
    # Keep the latest status (reports are updated throughout the day)
    df = df.drop_duplicates(
        subset=["game_date", "player_name_raw", "team"],
        keep="last",
    )

    df = df.sort_values(["game_date", "team", "player_name"]).reset_index(drop=True)

    return df


def _season_label_from_dates(season_start: str, season_end: str) -> str:
    """Derive season label from date range (e.g., '2024_25' from '2024-10-22' to '2025-04-13')."""
    start_year = int(season_start[:4])
    end_year = int(season_end[:4])
    if end_year > start_year:
        return f"{start_year}_{str(end_year)[-2:]}"
    return f"{start_year}_{str(start_year + 1)[-2:]}"


# NBA season date ranges
NBA_SEASON_DATES = {
    "2016-17": ("2016-10-25", "2017-04-12"),
    "2017-18": ("2017-10-17", "2018-04-11"),
    "2018-19": ("2018-10-16", "2019-04-10"),
    "2022-23": ("2022-10-18", "2023-04-09"),
    "2023-24": ("2023-10-24", "2024-04-14"),
    "2024-25": ("2024-10-22", "2025-04-13"),
}


def main(
    output_dir: str = "data/raw",
    season_start: str = "2024-10-22",
    season_end: str = "2025-04-13",
) -> Path:
    """Run the full injury report scraping pipeline.

    Args:
        output_dir: Output directory.
        season_start: Season start date (YYYY-MM-DD).
        season_end: Season end date (YYYY-MM-DD).

    Returns:
        Path to output CSV.
    """
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    start = datetime.strptime(season_start, "%Y-%m-%d")
    end = datetime.strptime(season_end, "%Y-%m-%d")
    season_label = _season_label_from_dates(season_start, season_end)

    df = scrape_season_injuries(season_start=start, season_end=end)

    if df.empty:
        logger.error("No injury data collected!")
        return Path(output_dir) / f"injuries_official_{season_label}.csv"

    # Save full dataset
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    full_file = output_path / f"injuries_official_{season_label}.csv"
    df.to_csv(full_file, index=False)
    logger.info(f"Saved {len(df)} records to {full_file}")

    # Save injury-only subset (excluding G League, available players)
    df_injuries = df[df["reason_category"].isin(["injury", "illness", "rest", "personal"])].copy()
    injury_file = output_path / f"injuries_{season_label}.csv"
    df_injuries.to_csv(injury_file, index=False)
    logger.info(f"Saved {len(df_injuries)} injury/rest records to {injury_file}")

    # Summary
    logger.info("Summary:")
    logger.info(f"  Total records: {len(df)}")
    logger.info(f"  Unique players: {df['player_name'].nunique()}")
    logger.info(f"  Date range: {df['game_date'].min()} to {df['game_date'].max()}")
    logger.info(f"  Categories:\n{df['reason_category'].value_counts().to_string()}")
    logger.info(f"  Statuses:\n{df['status'].value_counts().to_string()}")

    return injury_file


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Collect NBA official injury reports")
    parser.add_argument(
        "--seasons", type=str, default="2024-25",
        help="Comma-separated seasons (e.g., '2022-23,2023-24,2024-25'). "
             "Uses known season date ranges.",
    )
    parser.add_argument("--output-dir", type=str, default="data/raw")
    parser.add_argument("--season-start", type=str, help="Override start date (YYYY-MM-DD)")
    parser.add_argument("--season-end", type=str, help="Override end date (YYYY-MM-DD)")
    args = parser.parse_args()

    if args.season_start and args.season_end:
        # Manual date override
        main(output_dir=args.output_dir, season_start=args.season_start, season_end=args.season_end)
    else:
        for season in args.seasons.split(","):
            season = season.strip()
            if season not in NBA_SEASON_DATES:
                logger.error(f"Unknown season '{season}'. Known: {list(NBA_SEASON_DATES.keys())}")
                continue
            start_date, end_date = NBA_SEASON_DATES[season]
            logger.info(f"\n{'='*60}\nCollecting injuries: {season} ({start_date} to {end_date})\n{'='*60}")
            main(output_dir=args.output_dir, season_start=start_date, season_end=end_date)
