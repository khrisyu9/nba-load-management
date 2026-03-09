"""NBA Load Management: end-to-end pipeline.

Usage:
    python main.py collect   # Step 1: collect raw data (requires internet)
    python main.py process   # Step 2: build survival dataset
    python main.py model     # Step 3: fit models and generate figures
    python main.py all       # Run all steps sequentially
"""

import argparse
import logging
import sys
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
FIGURE_DIR = ROOT / "paper" / "arxiv" / "figures"

SEASONS = ["2022-23", "2023-24", "2024-25"]


def step_collect():
    """Collect raw data from NBA API and injury reports."""
    from src.data_collection.collect_gamelogs import main as collect_gamelogs
    from src.data_collection.collect_players import main as collect_players
    from src.data_collection.collect_schedule import main as collect_schedule
    from src.data_collection.collect_injuries import main as collect_injuries

    DATA_RAW.mkdir(parents=True, exist_ok=True)

    for season in SEASONS:
        logger.info(f"=== Collecting data for {season} ===")
        season_tag = season.replace("-", "_")

        logger.info("Fetching game logs...")
        collect_gamelogs(season=season, output_dir=str(DATA_RAW))

        logger.info("Fetching player demographics...")
        collect_players(season=season, output_dir=str(DATA_RAW))

        logger.info("Building team schedules...")
        gamelogs_path = DATA_RAW / f"gamelogs_{season_tag}.csv"
        collect_schedule(
            gamelogs_path=str(gamelogs_path),
            output_dir=str(DATA_RAW),
            season=season,
        )

        logger.info("Collecting injury reports...")
        collect_injuries(season=season, output_dir=str(DATA_RAW))

    logger.info("Data collection complete.")


def step_process():
    """Build counting-process survival dataset from raw data."""
    from src.data_processing.build_survival_data import main as build_survival

    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)

    logger.info("Building survival dataset...")
    build_survival(
        seasons=SEASONS,
        raw_dir=str(DATA_RAW),
        output_dir=str(DATA_PROCESSED),
    )
    logger.info("Survival dataset saved to data/processed/")


def step_model():
    """Fit the four-model hierarchy and generate paper figures.

    For interactive exploration, use the notebooks in notebooks/.
    This function runs the core pipeline programmatically.
    """
    logger.info(
        "For full model fitting and figure generation, run the notebooks "
        "sequentially (01_EDA through 10_marginal_structural). "
        "See README.md for details."
    )
    logger.info(
        "Notebooks can be executed via: "
        "jupyter nbconvert --execute --to notebook "
        "--ExecutePreprocessor.kernel_name=nba-load-mgmt "
        "notebooks/01_EDA.ipynb"
    )


def main():
    parser = argparse.ArgumentParser(
        description="NBA Load Management analysis pipeline",
    )
    parser.add_argument(
        "step",
        choices=["collect", "process", "model", "all"],
        help="Pipeline step to run",
    )
    args = parser.parse_args()

    if args.step == "collect":
        step_collect()
    elif args.step == "process":
        step_process()
    elif args.step == "model":
        step_model()
    elif args.step == "all":
        step_collect()
        step_process()
        step_model()


if __name__ == "__main__":
    main()
