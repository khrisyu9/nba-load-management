"""Merge pre-COVID injury data from multiple sources into standard format.

Combines prosportstransactions (Kaggle) data with official NBA injury
report PDFs to produce unified injuries_official_{season}.csv files
for the 2016-17, 2017-18, and 2018-19 seasons.

Data sources:
    - 2016-17, 2017-18: prosportstransactions only (no official PDFs available)
    - 2018-19: official PDFs (Dec 17, 2018 onward) + prosportstransactions (Oct-Dec 16)
"""

import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

# Date when official 2018-19 PDFs become available
OFFICIAL_2018_19_START = "2018-12-17"

# Standard output columns (matches what build_survival_data expects)
STANDARD_COLS = [
    "game_date", "game_time", "matchup", "team",
    "player_name_raw", "player_name", "status", "reason", "reason_category",
]


def _standardize_prosports(df: pd.DataFrame) -> pd.DataFrame:
    """Convert prosportstransactions data to standard injury format.

    Args:
        df: Raw prosportstransactions DataFrame.

    Returns:
        Standardized DataFrame with STANDARD_COLS.
    """
    out = df[STANDARD_COLS].copy()
    out["game_date"] = pd.to_datetime(out["game_date"])
    # Fill empty game_time/matchup with empty strings
    out["game_time"] = out["game_time"].fillna("")
    out["matchup"] = out["matchup"].fillna("")
    return out


def _filter_regular_season(
    df: pd.DataFrame,
    season_start: str,
    season_end: str,
) -> pd.DataFrame:
    """Filter to regular season date range.

    Args:
        df: DataFrame with game_date column.
        season_start: Season start date string.
        season_end: Season end date string.

    Returns:
        Filtered DataFrame.
    """
    df = df.copy()
    df["game_date"] = pd.to_datetime(df["game_date"])
    mask = (df["game_date"] >= season_start) & (df["game_date"] <= season_end)
    filtered = df[mask]
    logger.info(
        f"  Filtered to {season_start} - {season_end}: "
        f"{len(filtered)} rows (dropped {len(df) - len(filtered)})"
    )
    return filtered


def merge_2016_17(raw_dir: str = "data/raw") -> Path:
    """Create injuries_official_2016_17.csv from prosportstransactions only."""
    path = Path(raw_dir)
    prosports = pd.read_csv(path / "injuries_prosports_2016_17.csv")
    logger.info(f"2016-17: Loaded {len(prosports)} prosportstransactions records")

    out = _standardize_prosports(prosports)
    out = _filter_regular_season(out, "2016-10-25", "2017-04-12")
    out = out.sort_values("game_date").reset_index(drop=True)

    output_path = path / "injuries_official_2016_17.csv"
    out.to_csv(output_path, index=False)
    logger.info(
        f"2016-17: Saved {len(out)} records, "
        f"{out['player_name'].nunique()} unique players -> {output_path}"
    )
    return output_path


def merge_2017_18(raw_dir: str = "data/raw") -> Path:
    """Create injuries_official_2017_18.csv from prosportstransactions only."""
    path = Path(raw_dir)
    prosports = pd.read_csv(path / "injuries_prosports_2017_18.csv")
    logger.info(f"2017-18: Loaded {len(prosports)} prosportstransactions records")

    out = _standardize_prosports(prosports)
    out = _filter_regular_season(out, "2017-10-17", "2018-04-11")
    out = out.sort_values("game_date").reset_index(drop=True)

    output_path = path / "injuries_official_2017_18.csv"
    out.to_csv(output_path, index=False)
    logger.info(
        f"2017-18: Saved {len(out)} records, "
        f"{out['player_name'].nunique()} unique players -> {output_path}"
    )
    return output_path


def merge_2018_19(raw_dir: str = "data/raw") -> Path:
    """Create injuries_official_2018_19.csv from official PDFs + prosportstransactions.

    Uses prosportstransactions for Oct 16 - Dec 16, 2018 (before official PDFs),
    then official PDF data from Dec 17, 2018 onward.
    """
    path = Path(raw_dir)

    # Load official PDF data (Dec 17, 2018 -> Apr 10, 2019)
    official = pd.read_csv(path / "injuries_official_2018_19.csv")
    official["game_date"] = pd.to_datetime(official["game_date"])
    logger.info(f"2018-19 official: {len(official)} records")

    # Load prosportstransactions data
    prosports = pd.read_csv(path / "injuries_prosports_2018_19.csv")
    prosports_std = _standardize_prosports(prosports)

    # Use prosportstransactions only for dates BEFORE official coverage starts
    prosports_gap = prosports_std[
        prosports_std["game_date"] < OFFICIAL_2018_19_START
    ].copy()
    prosports_gap = _filter_regular_season(
        prosports_gap, "2018-10-16", "2018-12-16"
    )
    logger.info(
        f"2018-19 prosports gap fill: {len(prosports_gap)} records "
        f"(Oct 16 - Dec 16)"
    )

    # Ensure official data has same columns
    official_std = official[STANDARD_COLS].copy()

    # Concatenate: prosports gap + official
    combined = pd.concat([prosports_gap, official_std], ignore_index=True)
    combined = combined.sort_values("game_date").reset_index(drop=True)

    output_path = path / "injuries_official_2018_19.csv"
    output_path_backup = path / "injuries_official_2018_19_pdfonly.csv"

    # Back up the PDF-only file before overwriting
    if not output_path_backup.exists():
        official.to_csv(output_path_backup, index=False)
        logger.info(f"  Backed up PDF-only data to {output_path_backup}")

    combined.to_csv(output_path, index=False)
    logger.info(
        f"2018-19 merged: {len(combined)} records "
        f"({len(prosports_gap)} prosports + {len(official_std)} official), "
        f"{combined['player_name'].nunique()} unique players -> {output_path}"
    )
    return output_path


def merge_all_precovid(raw_dir: str = "data/raw") -> dict[str, Path]:
    """Merge all pre-COVID season injury data.

    Returns:
        Dict mapping season to output file path.
    """
    logger.info("Merging pre-COVID injury data from multiple sources")
    results = {}
    results["2016-17"] = merge_2016_17(raw_dir)
    results["2017-18"] = merge_2017_18(raw_dir)
    results["2018-19"] = merge_2018_19(raw_dir)

    logger.info("=== Pre-COVID Merge Summary ===")
    for season, fpath in results.items():
        df = pd.read_csv(fpath)
        logger.info(
            f"  {season}: {len(df)} records, "
            f"{df['player_name'].nunique()} players, "
            f"dates: {df['game_date'].min()} to {df['game_date'].max()}"
        )
    return results


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    merge_all_precovid()
