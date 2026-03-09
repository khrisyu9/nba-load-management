"""Build counting-process survival dataset for NBA injury analysis.

Merges game logs, player demographics, schedule features, and injury spells
into a single dataset in Andersen-Gill counting-process format suitable for
Cox regression, PAMM, and other time-to-event models.

Time scale: cumulative minutes played (not calendar time).
Event: injury onset (linked from injury spell detection).
"""

import logging
from pathlib import Path

import pandas as pd

from .injury_spells import build_injury_spells
from .name_matching import build_player_lookup, match_injury_players
from .player_clustering import assign_unclustered_players, build_player_clusters

logger = logging.getLogger(__name__)

# Columns to keep from gamelogs (drop ranking columns)
GAMELOG_KEEP_COLS = [
    "season", "player_id", "player_name", "team_id", "team_abbr", "team_name",
    "game_id", "game_date", "matchup", "win_loss", "minutes",
    "fgm", "fga", "fg_pct", "pts", "reb", "ast", "tov", "plus_minus",
    "is_home", "opponent", "game_number", "rest_days", "gap_type", "is_b2b",
    "cum_minutes", "recent_load_7d", "recent_load_14d", "recent_load_28d",
    "load_ratio", "consecutive_games", "season_phase",
]

# Columns from players table
PLAYER_KEEP_COLS = [
    "player_id", "age", "position_approx", "height_inches", "weight_lbs",
    "bmi", "experience",
]

# Columns from schedule table
SCHEDULE_KEEP_COLS = [
    "team_id", "game_date", "is_3in4", "is_4in5", "road_games_last_5",
]


def _load_gamelogs(path: str) -> pd.DataFrame:
    """Load and filter game log data."""
    df = pd.read_csv(path, parse_dates=["game_date"])

    # Keep only relevant columns
    keep = [c for c in GAMELOG_KEEP_COLS if c in df.columns]
    df = df[keep].copy()

    logger.info(f"Loaded gamelogs: {len(df)} rows, {df['player_id'].nunique()} players")
    return df


def _load_players(path: str) -> pd.DataFrame:
    """Load player demographics."""
    df = pd.read_csv(path)
    keep = [c for c in PLAYER_KEEP_COLS if c in df.columns]
    df = df[keep].copy()
    logger.info(f"Loaded players: {len(df)} rows")
    return df


def _load_schedule(path: str) -> pd.DataFrame:
    """Load team schedule features."""
    df = pd.read_csv(path, parse_dates=["game_date"])
    keep = [c for c in SCHEDULE_KEEP_COLS if c in df.columns]
    df = df[keep].copy()
    # Ensure team_id is int for join
    df["team_id"] = df["team_id"].astype(int)
    logger.info(f"Loaded schedule: {len(df)} rows")
    return df


def _load_injuries(path: str) -> pd.DataFrame:
    """Load official injury report data."""
    df = pd.read_csv(path, parse_dates=["game_date"])
    logger.info(f"Loaded injuries: {len(df)} rows")
    return df


def _merge_datasets(
    gamelogs: pd.DataFrame,
    players: pd.DataFrame,
    schedule: pd.DataFrame,
) -> pd.DataFrame:
    """Merge gamelogs with player demographics and schedule features.

    Args:
        gamelogs: Game log DataFrame (one row per player-game).
        players: Player demographics DataFrame.
        schedule: Team schedule features DataFrame.

    Returns:
        Merged DataFrame.
    """
    # Join players on player_id
    df = gamelogs.merge(players, on="player_id", how="left")
    n_before = len(df)

    # Join schedule on (team_id, game_date)
    df["team_id"] = df["team_id"].astype(int)
    df = df.merge(schedule, on=["team_id", "game_date"], how="left", suffixes=("", "_sched"))

    if len(df) != n_before:
        logger.warning(
            f"Row count changed after schedule merge: {n_before} -> {len(df)} "
            f"(possible duplicate team-date entries)"
        )

    logger.info(f"Merged dataset: {len(df)} rows, {df.columns.tolist()}")
    return df


def _link_injury_events(
    df: pd.DataFrame,
    spells: pd.DataFrame,
) -> pd.DataFrame:
    """Link injury spell onsets to game log rows.

    For each injury onset_date, find the player's last game played
    ON or BEFORE that date and mark it as event=1.

    Args:
        df: Merged game log DataFrame sorted by (player_id, game_date).
        spells: Injury spells DataFrame with player_id, onset_date.

    Returns:
        df with event, spell_number, body_part, injury_type columns.
    """
    df = df.copy()
    df["event"] = 0
    df["body_part"] = pd.NA
    df["injury_type"] = pd.NA
    df["spell_number"] = 0

    if spells.empty:
        logger.warning("No injury spells to link")
        return df

    linked_count = 0
    unlinked = []

    for _, spell in spells.iterrows():
        pid = spell["player_id"]
        onset = spell["onset_date"]

        # Find this player's games on or before onset date
        player_mask = (df["player_id"] == pid) & (df["game_date"] <= onset)
        player_games = df.loc[player_mask]

        if player_games.empty:
            unlinked.append((pid, onset))
            continue

        # Last game on or before onset
        last_game_idx = player_games["game_date"].idxmax()

        df.at[last_game_idx, "event"] = 1
        df.at[last_game_idx, "body_part"] = spell["body_part"]
        df.at[last_game_idx, "injury_type"] = spell["injury_type"]
        df.at[last_game_idx, "spell_number"] = spell["spell_id"]
        linked_count += 1

    logger.info(
        f"Linked {linked_count}/{len(spells)} injury events to game rows "
        f"({len(unlinked)} unlinked — player not yet in game logs at onset)"
    )

    return df


def _build_counting_process(df: pd.DataFrame) -> pd.DataFrame:
    """Construct Andersen-Gill counting process intervals.

    Per player, sorted by game_date:
    - t_start = previous row's cum_minutes (0 for first game)
    - t_stop = current row's cum_minutes
    - Filter out zero-exposure rows (minutes == 0)

    Args:
        df: Merged DataFrame with cum_minutes and event columns.

    Returns:
        DataFrame with t_start, t_stop columns added.
    """
    df = df.sort_values(["player_id", "game_date"]).reset_index(drop=True)

    # t_start = lag of cum_minutes within player, 0 for first game
    df["t_start"] = df.groupby("player_id")["cum_minutes"].shift(1).fillna(0.0)
    df["t_stop"] = df["cum_minutes"]

    # Assign player-level spell counter for Andersen-Gill recurrent events
    df["spell_number"] = df.groupby("player_id")["event"].cumsum()

    # Filter out zero-exposure rows
    n_before = len(df)
    df = df[df["minutes"] > 0].copy()
    n_removed = n_before - len(df)
    if n_removed > 0:
        logger.info(f"Removed {n_removed} zero-minute rows")

    return df


def _validate_dataset(df: pd.DataFrame) -> None:
    """Run quality checks on the survival dataset.

    Raises:
        ValueError: If critical validation fails.
    """
    errors = []

    # Check for duplicate player-game rows
    dupes = df.duplicated(subset=["player_id", "game_id"], keep=False)
    n_dupes = dupes.sum()
    if n_dupes > 0:
        errors.append(f"Found {n_dupes} duplicate (player_id, game_id) rows")

    # Check t_start < t_stop
    bad_intervals = df[df["t_start"] >= df["t_stop"]]
    if len(bad_intervals) > 0:
        logger.warning(
            f"Found {len(bad_intervals)} rows where t_start >= t_stop "
            f"(may be due to 0-minute rows; consider filtering)"
        )

    # Check monotonic t_start per player
    for pid, group in df.groupby("player_id"):
        if not group["t_start"].is_monotonic_increasing:
            errors.append(f"t_start not monotonic for player {pid}")
            break  # Just report first violation

    # Covariate range checks
    if "age" in df.columns:
        age_range = df["age"].dropna()
        if age_range.min() < 17 or age_range.max() > 45:
            logger.warning(f"Age range: {age_range.min():.0f}-{age_range.max():.0f}")

    if "minutes" in df.columns:
        if df["minutes"].max() > 65:
            logger.warning(f"Max minutes: {df['minutes'].max():.1f}")

    if "bmi" in df.columns:
        bmi_range = df["bmi"].dropna()
        if bmi_range.min() < 15 or bmi_range.max() > 40:
            logger.warning(f"BMI range: {bmi_range.min():.1f}-{bmi_range.max():.1f}")

    # Summary
    n_events = df["event"].sum()
    n_players = df["player_id"].nunique()
    logger.info(
        f"Validation: {len(df)} rows, {n_players} players, "
        f"{n_events} events ({n_events/n_players:.2f} per player)"
    )

    if errors:
        for e in errors:
            logger.error(e)
        raise ValueError(f"Dataset validation failed: {errors}")


def _reorder_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Reorder columns into standard groups."""
    id_cols = ["player_id", "player_name", "team_id", "team_abbr", "game_id", "game_date"]
    surv_cols = ["t_start", "t_stop", "event", "spell_number"]
    meta_cols = ["season", "era"]
    workload_cols = [
        "minutes", "cum_minutes", "rest_days", "gap_type", "is_b2b",
        "recent_load_7d", "recent_load_14d", "recent_load_28d",
        "load_ratio", "consecutive_games", "game_number",
    ]
    schedule_cols = ["is_home", "is_3in4", "is_4in5", "road_games_last_5", "season_phase"]
    baseline_cols = [
        "age", "position_approx", "workload_tier",
        "height_inches", "weight_lbs", "bmi", "experience",
    ]
    injury_cols = ["body_part", "injury_type"]

    all_ordered = id_cols + surv_cols + meta_cols + workload_cols + schedule_cols + baseline_cols + injury_cols
    ordered = [c for c in all_ordered if c in df.columns]
    remaining = [c for c in df.columns if c not in ordered]
    return df[ordered + remaining]


def build_survival_dataset(
    gamelogs_path: str = "data/raw/gamelogs_2024_25.csv",
    players_path: str = "data/raw/players_2024_25.csv",
    schedule_path: str = "data/raw/schedule_2024_25.csv",
    injuries_path: str = "data/raw/injuries_official_2024_25.csv",
    output_path: str = "data/processed/survival_data_2024_25.parquet",
    season: str = "2024-25",
) -> pd.DataFrame:
    """Run the full survival dataset construction pipeline.

    Args:
        gamelogs_path: Path to game logs CSV.
        players_path: Path to players CSV.
        schedule_path: Path to schedule CSV.
        injuries_path: Path to official injury reports CSV.
        output_path: Path to save the output parquet file.
        season: Season label (e.g., "2024-25") for metadata column.

    Returns:
        Final survival DataFrame.
    """
    # Load data
    gamelogs_raw = pd.read_csv(gamelogs_path, parse_dates=["game_date"])
    gamelogs = _load_gamelogs(gamelogs_path)
    players_raw = pd.read_csv(players_path)
    players = _load_players(players_path)
    schedule = _load_schedule(schedule_path)
    injuries = _load_injuries(injuries_path)

    # Player clustering (workload tiers)
    cluster_df, _ = build_player_clusters(gamelogs_raw, players_raw)
    cluster_df = assign_unclustered_players(
        cluster_df, gamelogs["player_id"].unique()
    )

    # Match injury players to game log player IDs
    lookup = build_player_lookup(gamelogs)
    injuries_matched = match_injury_players(injuries, lookup)

    # Build injury spells
    spells = build_injury_spells(injuries_matched)

    # Merge gamelogs + players + schedule
    df = _merge_datasets(gamelogs, players, schedule)

    # Merge workload tiers
    df = df.merge(
        cluster_df[["player_id", "workload_tier"]],
        on="player_id",
        how="left",
    )
    df["workload_tier"] = df["workload_tier"].fillna("Low-Minutes Reserve")

    # Link injury events to game rows
    df = _link_injury_events(df, spells)

    # Build counting process
    df = _build_counting_process(df)

    # Add season metadata
    df["season"] = season

    # Validate
    _validate_dataset(df)

    # Reorder columns
    df = _reorder_columns(df)

    # Save
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    logger.info(f"Saved survival dataset: {len(df)} rows to {out}")

    # Also save CSV for inspection
    csv_out = out.with_suffix(".csv")
    df.to_csv(csv_out, index=False)
    logger.info(f"Saved CSV copy: {csv_out}")

    # Print summary
    logger.info("=== Survival Dataset Summary ===")
    logger.info(f"  Season: {season}")
    logger.info(f"  Rows: {len(df):,}")
    logger.info(f"  Players: {df['player_id'].nunique()}")
    logger.info(f"  Games: {df['game_id'].nunique()}")
    logger.info(f"  Events: {df['event'].sum()}")
    logger.info(f"  Event rate: {df['event'].mean()*100:.2f}%")
    logger.info(f"  Date range: {df['game_date'].min()} to {df['game_date'].max()}")
    logger.info(f"  Columns: {len(df.columns)}")

    return df


def _fill_missing_demographics(
    df: pd.DataFrame,
    raw_dir: str,
    seasons: list[str],
) -> pd.DataFrame:
    """Fill missing player demographics from cross-season player files.

    When a season's player file only covers a subset of players,
    we fill NaN demographics (age, bmi, height, weight, experience)
    from other seasons' player files, adjusting age for season offset.

    Args:
        df: Combined survival DataFrame with possible NaN demographics.
        raw_dir: Directory with per-season player CSV files.
        seasons: List of season strings processed.

    Returns:
        DataFrame with NaN demographics filled where possible.
    """
    demo_cols = ["age", "height_inches", "weight_lbs", "bmi", "experience"]
    n_missing_before = df[demo_cols].isna().sum().sum()
    if n_missing_before == 0:
        return df

    # Build master player lookup: for each player, gather demographics
    # from whichever season file has data, preferring more recent seasons
    master = {}
    for season in sorted(seasons, reverse=True):  # newest first
        season_label = season.replace("-", "_")
        path = Path(raw_dir) / f"players_{season_label}.csv"
        if not path.exists():
            continue
        pdf = pd.read_csv(path)
        season_year = int(season.split("-")[0]) + 1
        for _, row in pdf.iterrows():
            pid = row.get("player_id")
            if pid is None or pd.isna(pid):
                continue
            pid = int(pid)
            if pid not in master:
                master[pid] = {
                    "age": row.get("age"),
                    "height_inches": row.get("height_inches"),
                    "weight_lbs": row.get("weight_lbs"),
                    "bmi": row.get("bmi"),
                    "experience": row.get("season_exp", row.get("experience")),
                    "position_approx": row.get("position_approx", row.get("position_group")),
                    "ref_season_year": season_year,
                }

    # Build lookup DataFrame for vectorized fill
    lookup_df = pd.DataFrame.from_dict(master, orient="index")
    lookup_df.index.name = "player_id"
    lookup_df = lookup_df.reset_index()

    # Compute season_year for each row
    df = df.copy()
    df["_season_year"] = df["season"].str.split("-").str[0].astype(int) + 1

    # Merge lookup
    fill_cols = demo_cols + ["position_approx"] if "position_approx" in df.columns else demo_cols
    merge_cols = [c for c in fill_cols if c in lookup_df.columns]
    lookup_merge = lookup_df[["player_id", "ref_season_year"] + merge_cols].copy()
    lookup_merge = lookup_merge.rename(columns={c: f"_fill_{c}" for c in merge_cols})
    lookup_merge = lookup_merge.rename(columns={"ref_season_year": "_ref_year"})

    df = df.merge(lookup_merge, on="player_id", how="left")

    # Fill each column
    for col in merge_cols:
        fill_col = f"_fill_{col}"
        if fill_col not in df.columns:
            continue
        mask = df[col].isna() & df[fill_col].notna()
        if col == "age":
            df.loc[mask, col] = (
                df.loc[mask, fill_col] + (df.loc[mask, "_season_year"] - df.loc[mask, "_ref_year"])
            ).round(1)
        elif col == "experience":
            df.loc[mask, col] = (
                df.loc[mask, fill_col] + (df.loc[mask, "_season_year"] - df.loc[mask, "_ref_year"])
            ).clip(lower=0)
        else:
            df.loc[mask, col] = df.loc[mask, fill_col]

    # Drop temporary columns
    temp_cols = [c for c in df.columns if c.startswith("_fill_") or c in ("_season_year", "_ref_year")]
    df = df.drop(columns=temp_cols)

    n_missing_after = df[demo_cols].isna().sum().sum()
    logger.info(
        f"Filled missing demographics: {n_missing_before} -> {n_missing_after} NaN cells "
        f"({n_missing_before - n_missing_after} filled from cross-season lookup)"
    )

    return df


def build_multi_season_dataset(
    seasons: list[str],
    raw_dir: str = "data/raw",
    output_path: str = "data/processed/survival_data_multi.parquet",
) -> pd.DataFrame:
    """Build combined multi-season survival dataset.

    Processes each season independently (preserving per-season cumulative minutes),
    then concatenates with season and era metadata columns.

    Args:
        seasons: List of season strings (e.g., ["2022-23", "2023-24", "2024-25"]).
        raw_dir: Directory containing per-season raw data files.
        output_path: Path to save combined parquet.

    Returns:
        Combined survival DataFrame.
    """
    # Era classification
    PRE_COVID_SEASONS = {"2016-17", "2017-18", "2018-19"}
    POST_COVID_SEASONS = {"2022-23", "2023-24", "2024-25"}

    season_dfs = []
    for season in seasons:
        season_label = season.replace("-", "_")
        logger.info(f"\n{'='*60}\nProcessing season: {season}\n{'='*60}")

        gamelogs_path = f"{raw_dir}/gamelogs_{season_label}.csv"
        players_path = f"{raw_dir}/players_{season_label}.csv"
        schedule_path = f"{raw_dir}/schedule_{season_label}.csv"
        injuries_path = f"{raw_dir}/injuries_official_{season_label}.csv"
        per_season_output = f"data/processed/survival_data_{season_label}.parquet"

        df = build_survival_dataset(
            gamelogs_path=gamelogs_path,
            players_path=players_path,
            schedule_path=schedule_path,
            injuries_path=injuries_path,
            output_path=per_season_output,
            season=season,
        )

        # Add era column
        if season in PRE_COVID_SEASONS:
            df["era"] = "pre_covid"
        elif season in POST_COVID_SEASONS:
            df["era"] = "post_covid"
        else:
            df["era"] = "other"

        season_dfs.append(df)

    # Concatenate
    combined = pd.concat(season_dfs, ignore_index=True)

    # Fill missing demographics from cross-season player lookup
    combined = _fill_missing_demographics(combined, raw_dir, seasons)

    combined = _reorder_columns(combined)

    # Save combined
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    combined.to_parquet(out, index=False)
    logger.info(f"Saved combined dataset: {len(combined)} rows to {out}")

    csv_out = out.with_suffix(".csv")
    combined.to_csv(csv_out, index=False)

    # Summary
    logger.info("=== Multi-Season Dataset Summary ===")
    logger.info(f"  Seasons: {seasons}")
    logger.info(f"  Total rows: {len(combined):,}")
    logger.info(f"  Total players: {combined['player_id'].nunique()}")
    logger.info(f"  Total events: {combined['event'].sum()}")
    for s in seasons:
        s_df = combined[combined["season"] == s]
        logger.info(
            f"  {s}: {len(s_df):,} rows, {s_df['player_id'].nunique()} players, "
            f"{s_df['event'].sum()} events"
        )

    return combined


if __name__ == "__main__":
    import argparse

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    parser = argparse.ArgumentParser(description="Build NBA survival dataset")
    parser.add_argument(
        "--seasons", type=str, default="2024-25",
        help="Comma-separated seasons (e.g., '2022-23,2023-24,2024-25')",
    )
    parser.add_argument("--raw-dir", type=str, default="data/raw")
    parser.add_argument("--output", type=str, default=None,
                        help="Output path. Auto-generated if not specified.")
    args = parser.parse_args()

    seasons = [s.strip() for s in args.seasons.split(",")]

    if len(seasons) == 1:
        season = seasons[0]
        season_label = season.replace("-", "_")
        output = args.output or f"data/processed/survival_data_{season_label}.parquet"
        build_survival_dataset(
            gamelogs_path=f"{args.raw_dir}/gamelogs_{season_label}.csv",
            players_path=f"{args.raw_dir}/players_{season_label}.csv",
            schedule_path=f"{args.raw_dir}/schedule_{season_label}.csv",
            injuries_path=f"{args.raw_dir}/injuries_official_{season_label}.csv",
            output_path=output,
            season=season,
        )
    else:
        output = args.output or "data/processed/survival_data_multi.parquet"
        build_multi_season_dataset(
            seasons=seasons,
            raw_dir=args.raw_dir,
            output_path=output,
        )
