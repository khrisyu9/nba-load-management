"""Player workload-tier clustering via PCA + K-Means.

Clusters NBA players by functional workload profile rather than
traditional position labels. Features are domain-justified based on
Lewis (2018) and Morikawa (2022) injury-relevant workload variables.

Pipeline:
    1. Aggregate game logs to player-season level (broad feature set)
    2. Standardize features (z-score)
    3. PCA to decorrelate (retain 85% variance)
    4. K-Means on PC scores with silhouette-based k selection
    5. Interpret and label clusters by centroid profiles
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

# Minimum games to include in clustering (exclude cup-of-coffee players)
MIN_GAMES = 10

# PCA variance threshold
PCA_VARIANCE_THRESHOLD = 0.85

# K-Means search range
K_RANGE = range(3, 8)

# Features grouped by domain rationale
# Volume: how much a player does per game (Lewis 2018: minutes, FGA, REB are injury predictors)
# Availability: how often a player plays (Morikawa 2022: MPG tiers predict injury risk)
# Style: what type of activity (contact vs perimeter, playmaking vs scoring)
FEATURE_GROUPS = {
    "volume": ["avg_minutes", "avg_fga", "avg_reb", "avg_pf"],
    "availability": ["games_played", "pct_high_min"],
    "usage": ["usg_pct"],
    "playmaking": ["avg_ast"],
    "defense_style": ["avg_stl", "avg_blk"],
    "efficiency": ["ts_pct"],
    "physicality": ["avg_oreb", "avg_fta"],
}


def aggregate_player_features(
    gamelogs: pd.DataFrame,
    players: pd.DataFrame,
    min_games: int = MIN_GAMES,
) -> pd.DataFrame:
    """Aggregate game logs to player-season level features.

    Args:
        gamelogs: Game log DataFrame (one row per player-game).
        players: Player demographics with usg_pct, ts_pct.
        min_games: Minimum games played to include.

    Returns:
        Player-season DataFrame with aggregated features.
    """
    agg = gamelogs.groupby("player_id").agg(
        player_name=("player_name", "first"),
        games_played=("game_id", "count"),
        avg_minutes=("minutes", "mean"),
        avg_fga=("fga", "mean"),
        avg_fta=("fta", "mean"),
        avg_reb=("reb", "mean"),
        avg_oreb=("oreb", "mean"),
        avg_pts=("pts", "mean"),
        avg_ast=("ast", "mean"),
        avg_tov=("tov", "mean"),
        avg_stl=("stl", "mean"),
        avg_blk=("blk", "mean"),
        avg_pf=("pf", "mean"),
        pct_high_min=("minutes", lambda x: (x >= 30).mean()),
    ).reset_index()

    # Merge advanced stats from players table (if available)
    merge_cols = ["player_id"]
    for col in ["usg_pct", "ts_pct", "position_approx"]:
        if col in players.columns:
            merge_cols.append(col)
    if len(merge_cols) > 1:
        agg = agg.merge(players[merge_cols], on="player_id", how="left")

    # Compute usg_pct from gamelogs if not in players table
    # USG% ≈ (FGA + 0.44*FTA + TOV) / (Minutes * Team_possessions_per_min)
    # Simplified proxy: (FGA + 0.44*FTA + TOV) / Minutes
    if "usg_pct" not in agg.columns:
        agg["usg_pct"] = (
            (agg["avg_fga"] + 0.44 * agg["avg_fta"] + agg["avg_tov"]) / agg["avg_minutes"].replace(0, 1)
        ) * 100  # Scale to percentage
        logger.info("Computed usg_pct proxy from gamelogs")

    # Compute ts_pct from gamelogs if not in players table
    # TS% = PTS / (2 * (FGA + 0.44 * FTA))
    if "ts_pct" not in agg.columns:
        denom = 2 * (agg["avg_fga"] + 0.44 * agg["avg_fta"])
        agg["ts_pct"] = (agg["avg_pts"] / denom.replace(0, 1)) * 100
        logger.info("Computed ts_pct proxy from gamelogs")

    # Map position_group to position_approx if needed
    if "position_approx" not in agg.columns:
        if "position_group" in players.columns:
            pos_map = players.set_index("player_id")["position_group"].to_dict()
            agg["position_approx"] = agg["player_id"].map(pos_map).fillna("Unknown")
        else:
            agg["position_approx"] = "Unknown"
        logger.info("Derived position_approx from players table")

    # Filter by minimum games
    n_before = len(agg)
    agg = agg[agg["games_played"] >= min_games].copy()
    logger.info(
        f"Aggregated {len(agg)} players (dropped {n_before - len(agg)} "
        f"with <{min_games} games)"
    )

    return agg


def get_feature_columns() -> list[str]:
    """Return the flat list of clustering features."""
    features = []
    for cols in FEATURE_GROUPS.values():
        features.extend(cols)
    return features


def run_pca(
    X_scaled: np.ndarray,
    feature_names: list[str],
    variance_threshold: float = PCA_VARIANCE_THRESHOLD,
) -> tuple[np.ndarray, PCA]:
    """Run PCA and return transformed data.

    Args:
        X_scaled: Standardized feature matrix.
        feature_names: Column names for loading interpretation.
        variance_threshold: Cumulative variance to retain.

    Returns:
        Tuple of (X_pca, fitted PCA object).
    """
    pca = PCA(n_components=variance_threshold, random_state=42)
    X_pca = pca.fit_transform(X_scaled)

    logger.info(
        f"PCA: {X_scaled.shape[1]} features -> {pca.n_components_} components "
        f"(explained variance: {pca.explained_variance_ratio_.sum():.1%})"
    )

    # Log top loadings per component
    for i in range(min(pca.n_components_, 4)):
        loadings = pd.Series(pca.components_[i], index=feature_names)
        top = loadings.abs().nlargest(3)
        top_str = ", ".join(f"{n}({loadings[n]:+.2f})" for n in top.index)
        logger.info(f"  PC{i+1} ({pca.explained_variance_ratio_[i]:.1%}): {top_str}")

    return X_pca, pca


def find_optimal_k(
    X_pca: np.ndarray,
    k_range: range = K_RANGE,
) -> tuple[int, dict[int, float]]:
    """Find optimal k via silhouette score.

    Args:
        X_pca: PCA-transformed feature matrix.
        k_range: Range of k values to test.

    Returns:
        Tuple of (best_k, dict of k -> silhouette_score).
    """
    scores = {}
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X_pca)
        scores[k] = silhouette_score(X_pca, labels)
        logger.info(f"  k={k}: silhouette={scores[k]:.4f}")

    best_k = max(scores, key=scores.get)
    logger.info(f"Best k={best_k} (silhouette={scores[best_k]:.4f})")

    return best_k, scores


def label_clusters(
    player_df: pd.DataFrame,
    features: list[str],
    cluster_col: str = "cluster",
) -> dict[int, str]:
    """Assign interpretable labels to clusters based on centroid profiles.

    Uses a rule-based approach: rank clusters by avg_minutes, then
    refine labels using usage and style indicators.

    Args:
        player_df: DataFrame with cluster assignments and original features.
        features: Feature columns used for clustering.
        cluster_col: Column name containing cluster IDs.

    Returns:
        Dict mapping cluster_id -> human-readable label.
    """
    centroids = player_df.groupby(cluster_col)[features].mean()

    # Rank clusters by avg_minutes (primary workload indicator)
    ranked = centroids["avg_minutes"].sort_values(ascending=False)

    labels = {}
    tier_names = [
        "High-Usage Star",
        "Starting Role Player",
        "Rotation Player",
        "Low-Minutes Reserve",
        "Spot Minutes",  # if k=5
        "Deep Bench",    # if k=6
        "Minimal Role",  # if k=7
    ]

    for rank, (cluster_id, _) in enumerate(ranked.items()):
        c = centroids.loc[cluster_id]

        # Base label from workload tier
        base = tier_names[rank] if rank < len(tier_names) else f"Tier {rank+1}"

        # Refine: if high USG% relative to minutes, label as star/primary
        if rank == 0 and "usg_pct" in centroids.columns:
            if c.get("usg_pct", 0) > 0.22:
                base = "High-Usage Star"
            else:
                base = "High-Minutes Starter"

        labels[cluster_id] = base

    return labels


def build_player_clusters(
    gamelogs: pd.DataFrame,
    players: pd.DataFrame,
    min_games: int = MIN_GAMES,
    k: Optional[int] = None,
) -> tuple[pd.DataFrame, dict]:
    """Run the full clustering pipeline.

    Args:
        gamelogs: Game log DataFrame.
        players: Player demographics DataFrame.
        min_games: Minimum games for inclusion.
        k: Force specific k (None = auto-select via silhouette).

    Returns:
        Tuple of:
        - DataFrame with player_id, workload_tier, cluster columns
        - Diagnostics dict with PCA, silhouette scores, centroids, etc.
    """
    # Step 1: Aggregate features
    player_df = aggregate_player_features(gamelogs, players, min_games)

    # Step 2: Prepare feature matrix
    features = get_feature_columns()
    available = [f for f in features if f in player_df.columns]
    missing = set(features) - set(available)
    if missing:
        logger.warning(f"Missing features (skipped): {missing}")

    X_raw = player_df[available].copy()
    X_raw = X_raw.fillna(X_raw.median())

    # Step 3: Standardize
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)

    # Step 4: PCA
    X_pca, pca = run_pca(X_scaled, available)

    # Step 5: Find optimal k (or use provided)
    if k is None:
        best_k, sil_scores = find_optimal_k(X_pca)
    else:
        best_k = k
        km_temp = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels_temp = km_temp.fit_predict(X_pca)
        sil_scores = {k: silhouette_score(X_pca, labels_temp)}

    # Step 6: Final clustering
    km = KMeans(n_clusters=best_k, random_state=42, n_init=10)
    player_df["cluster"] = km.fit_predict(X_pca)

    # Step 7: Label clusters
    cluster_labels = label_clusters(player_df, available)
    player_df["workload_tier"] = player_df["cluster"].map(cluster_labels)

    # Log cluster summary
    logger.info("=== Cluster Summary ===")
    for cid, label in sorted(cluster_labels.items(), key=lambda x: x[1]):
        mask = player_df["cluster"] == cid
        n = mask.sum()
        avg_min = player_df.loc[mask, "avg_minutes"].mean()
        avg_gp = player_df.loc[mask, "games_played"].mean()
        avg_usg = player_df.loc[mask, "usg_pct"].mean()
        logger.info(
            f"  {label:25s}: n={n:3d}, avg_min={avg_min:5.1f}, "
            f"games={avg_gp:4.1f}, usg={avg_usg:.1%}"
        )

    # Build output
    result = player_df[["player_id", "player_name", "cluster", "workload_tier"]].copy()

    # Diagnostics for EDA notebook
    diagnostics = {
        "pca": pca,
        "scaler": scaler,
        "kmeans": km,
        "silhouette_scores": sil_scores,
        "feature_names": available,
        "X_pca": X_pca,
        "X_scaled": X_scaled,
        "player_df": player_df,
        "cluster_labels": cluster_labels,
        "n_components": pca.n_components_,
        "explained_variance": pca.explained_variance_ratio_,
    }

    return result, diagnostics


def assign_unclustered_players(
    cluster_df: pd.DataFrame,
    all_player_ids: pd.Series,
) -> pd.DataFrame:
    """Assign 'Low-Minutes Reserve' to players excluded from clustering.

    Players with fewer than MIN_GAMES games weren't clustered.
    They are assigned the lowest workload tier by default.

    Args:
        cluster_df: DataFrame with clustered player assignments.
        all_player_ids: Series of all player_ids in the dataset.

    Returns:
        Complete DataFrame covering all players.
    """
    missing = set(all_player_ids) - set(cluster_df["player_id"])
    if not missing:
        return cluster_df

    filler = pd.DataFrame({
        "player_id": list(missing),
        "cluster": -1,
        "workload_tier": "Low-Minutes Reserve",
    })

    result = pd.concat([cluster_df, filler], ignore_index=True)
    logger.info(f"Assigned {len(missing)} unclustered players as 'Low-Minutes Reserve'")

    return result


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    gamelogs = pd.read_csv("data/raw/gamelogs_2024_25.csv", parse_dates=["game_date"])
    players = pd.read_csv("data/raw/players_2024_25.csv")

    clusters, diag = build_player_clusters(gamelogs, players)

    # Save
    clusters.to_csv("data/processed/player_clusters.csv", index=False)
    logger.info(f"Saved {len(clusters)} player cluster assignments")

    # Print examples
    print("\n=== Sample Assignments ===")
    stars = ["LeBron James", "Stephen Curry", "Joel Embiid", "Kawhi Leonard",
             "Anthony Davis", "Kyrie Irving", "Damian Lillard"]
    for name in stars:
        row = clusters[clusters["player_name"] == name]
        if not row.empty:
            print(f"  {name:25s} -> {row.iloc[0]['workload_tier']}")
