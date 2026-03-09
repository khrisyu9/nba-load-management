"""Data processing pipeline for NBA survival analysis.

Modules:
    name_matching: Player identity resolution across datasets.
    injury_spells: Injury onset detection from daily reports.
    build_survival_data: Merge datasets and construct counting-process format.
    player_clustering: Workload-tier clustering via PCA + K-Means.
"""

from .name_matching import build_player_lookup, match_injury_players
from .injury_spells import build_injury_spells
from .build_survival_data import build_survival_dataset, build_multi_season_dataset
from .player_clustering import build_player_clusters

__all__ = [
    "build_player_lookup",
    "match_injury_players",
    "build_injury_spells",
    "build_survival_dataset",
    "build_multi_season_dataset",
    "build_player_clusters",
]
