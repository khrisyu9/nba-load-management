"""Rest threshold derivation from PAMM hazard surface.

Derives player-tier-specific rest recommendations by finding the rest_days
value where the predicted hazard rate drops below a target threshold
(e.g., population-average hazard or a clinically meaningful cutoff).

This is the key policy deliverable of the paper: quantitative rest
recommendations backed by the hazard model.
"""

import logging
from dataclasses import dataclass
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .pamm import PAMMConfig, PAMMResult, predict_hazard_surface

logger = logging.getLogger(__name__)

DEFAULT_FIG_DIR = "papers/figures"


def _savefig(fig: plt.Figure, save_path: str, dpi: int = 300) -> None:
    """Save figure as PNG and PDF."""
    from pathlib import Path
    p = Path(save_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    stem = p.parent / p.stem
    fig.savefig(stem.with_suffix(".png"), dpi=dpi, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    logger.info(f"Figure saved: {stem}.png + .pdf")


@dataclass(frozen=True)
class RestThresholdConfig:
    """Configuration for rest threshold analysis.

    Args:
        rest_grid: Rest days values to evaluate.
        time_percentiles: Cumulative-minute percentiles for tier-specific thresholds.
        hazard_threshold_method: 'population_mean' or 'relative_reduction'.
        relative_reduction: Fraction below peak hazard to define "safe" (e.g., 0.5 = 50%).
    """
    rest_grid: tuple[float, ...] = (0, 0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 7)
    time_percentiles: tuple[float, ...] = (25, 50, 75, 90)
    hazard_threshold_method: str = "population_mean"
    relative_reduction: float = 0.5


def compute_rest_thresholds(
    result: PAMMResult,
    survival_df: pd.DataFrame,
    config: Optional[RestThresholdConfig] = None,
) -> pd.DataFrame:
    """Compute optimal rest days for each workload tier.

    For each tier, evaluates the hazard surface at tier-representative
    cumulative-minute values and finds the minimum rest_days where
    hazard drops below the threshold.

    Args:
        result: Fitted PAMMResult (PAMM or PAMM+WCE).
        survival_df: Original survival DataFrame (for tier statistics).
        config: Rest threshold configuration.

    Returns:
        DataFrame with columns: tier, cum_minutes_pct, cum_minutes,
        optimal_rest_days, hazard_at_optimal, hazard_at_zero_rest,
        hazard_reduction_pct.
    """
    if config is None:
        config = RestThresholdConfig()

    rest_grid = np.array(config.rest_grid)
    tiers = ["High-Usage Star", "Starting Role Player", "Rotation Player", "Low-Minutes Reserve"]

    # Compute population-average hazard as threshold
    time_grid = np.linspace(
        result.cut_points.min() + 1,
        result.cut_points.max(),
        50,
    )
    full_surface = predict_hazard_surface(result, rest_grid, time_grid)
    pop_mean_hazard = full_surface.mean()
    logger.info(f"Population mean hazard: {pop_mean_hazard:.6f}")

    rows = []
    for tier in tiers:
        tier_col = f"tier_{tier}"
        tier_data = survival_df[survival_df.get("workload_tier", "") == tier]

        if tier_data.empty:
            logger.warning(f"No data for tier '{tier}', skipping")
            continue

        # Get cumulative-minute distribution for this tier
        cum_mins = tier_data["cum_minutes"].values

        for pct in config.time_percentiles:
            cum_min_val = np.percentile(cum_mins, pct)

            # Build reference covariates for this tier
            ref_covariates = {
                "age": survival_df["age"].median(),
                "bmi": survival_df["bmi"].median(),
                "is_home": 0.5,
            }
            # Set tier dummies
            for t in tiers:
                ref_covariates[f"tier_{t}"] = 1.0 if t == tier else 0.0

            # Predict hazard across rest_days at this cumulative-minute level
            hazard_surface = predict_hazard_surface(
                result, rest_grid,
                np.array([cum_min_val]),
                reference_covariates=ref_covariates,
            )
            hazard_curve = hazard_surface[0, :]  # shape (n_rest,)

            # Find threshold
            if config.hazard_threshold_method == "population_mean":
                threshold = pop_mean_hazard
            else:
                threshold = hazard_curve.max() * (1 - config.relative_reduction)

            # Find first rest_days where hazard <= threshold
            below_threshold = rest_grid[hazard_curve <= threshold]
            if len(below_threshold) > 0:
                optimal_rest = below_threshold[0]
            else:
                optimal_rest = rest_grid[-1]  # max rest if never reaches threshold

            hazard_at_zero = hazard_curve[0] if 0 in rest_grid else hazard_curve[np.argmin(rest_grid)]
            hazard_at_optimal = hazard_curve[np.argmin(np.abs(rest_grid - optimal_rest))]

            reduction_pct = (
                100 * (hazard_at_zero - hazard_at_optimal) / hazard_at_zero
                if hazard_at_zero > 0 else 0
            )

            rows.append({
                "Tier": tier,
                "Cum Minutes Percentile": f"P{int(pct)}",
                "Cum Minutes": round(cum_min_val, 0),
                "Optimal Rest (days)": optimal_rest,
                "Hazard at 0 Rest": hazard_at_zero,
                "Hazard at Optimal": hazard_at_optimal,
                "Hazard Reduction (%)": round(reduction_pct, 1),
                "Threshold": threshold,
            })

    df = pd.DataFrame(rows)
    logger.info(f"Rest thresholds computed for {len(df)} tier × percentile combinations")
    return df


def plot_rest_threshold_contours(
    result: PAMMResult,
    survival_df: pd.DataFrame,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Plot the key rest threshold contour figure (Figure 9).

    Shows hazard contours in cumulative_minutes × rest_days space,
    with tier-specific threshold lines and recommendations.

    Args:
        result: Fitted PAMMResult.
        survival_df: Survival DataFrame (for tier median values).
        save_path: Path for saving figure.

    Returns:
        matplotlib Figure.
    """
    if save_path is None:
        save_path = f"{DEFAULT_FIG_DIR}/fig_rest_thresholds"

    tiers = ["High-Usage Star", "Starting Role Player", "Rotation Player", "Low-Minutes Reserve"]
    tier_colors = ["#E74C3C", "#3498DB", "#2ECC71", "#95A5A6"]

    rest_grid = np.linspace(0, 7, 60)
    cut_pts = result.cut_points
    time_grid = np.linspace(cut_pts.min() + 1, cut_pts.max(), 60)

    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    axes = axes.ravel()

    for i, (tier, color) in enumerate(zip(tiers, tier_colors)):
        ax = axes[i]

        # Set reference covariates for this tier
        ref = {
            "age": survival_df["age"].median(),
            "bmi": survival_df["bmi"].median(),
            "is_home": 0.5,
        }
        for t in tiers:
            ref[f"tier_{t}"] = 1.0 if t == tier else 0.0

        hazard = predict_hazard_surface(result, rest_grid, time_grid, reference_covariates=ref)

        # Contour plot
        cs = ax.contourf(rest_grid, time_grid, hazard, levels=20, cmap="YlOrRd")
        plt.colorbar(cs, ax=ax, label="Hazard Rate", shrink=0.8)

        # Population mean contour
        pop_mean = hazard.mean()
        ax.contour(
            rest_grid, time_grid, hazard,
            levels=[pop_mean], colors="black", linewidths=2, linestyles="--",
        )

        # Annotate tier-specific median cumulative minutes
        tier_data = survival_df[survival_df.get("workload_tier", "") == tier]
        if not tier_data.empty:
            median_cum = tier_data["cum_minutes"].median()
            if time_grid.min() <= median_cum <= time_grid.max():
                ax.axhline(median_cum, color="white", linestyle=":", linewidth=1.5, alpha=0.8)
                ax.text(
                    0.3, median_cum, f"Median: {median_cum:.0f} min",
                    color="white", fontsize=8, va="bottom",
                    bbox=dict(boxstyle="round,pad=0.2", facecolor="black", alpha=0.5),
                )

        ax.set_xlabel("Rest Days Since Last Game")
        ax.set_ylabel("Cumulative Minutes Played")
        ax.set_title(f"{tier}", fontsize=11, fontweight="bold", color=color)

    plt.suptitle(
        "Figure 9: Rest Threshold Contours by Workload Tier\n"
        "(dashed line = population-average hazard)",
        fontsize=13, fontweight="bold",
    )
    plt.tight_layout()
    _savefig(fig, save_path)
    return fig


def simulate_rest_allocation(
    result: PAMMResult,
    team_schedule: pd.DataFrame,
    player_roster: pd.DataFrame,
    n_simulations: int = 1000,
    seed: int = 42,
) -> pd.DataFrame:
    """Monte Carlo simulation comparing rest allocation strategies.

    Compares:
    1. No rest (play every game)
    2. Random rest (current NBA practice approximation)
    3. Model-guided rest (rest when hazard exceeds threshold)

    Args:
        result: Fitted PAMMResult.
        team_schedule: Team schedule with game dates.
        player_roster: Player info with workload_tier.
        n_simulations: Number of simulation runs.
        seed: Random seed.

    Returns:
        DataFrame with expected injury counts per strategy.
    """
    rng = np.random.default_rng(seed)

    rest_grid = np.linspace(0, 7, 50)
    cut_pts = result.cut_points
    time_grid = np.linspace(cut_pts.min() + 1, cut_pts.max(), 50)

    # Get average hazard surface
    hazard_surface = predict_hazard_surface(result, rest_grid, time_grid)
    pop_mean_hazard = hazard_surface.mean()

    strategies = ["no_rest", "random_rest", "model_guided"]
    results_list = []

    n_games = len(team_schedule)
    n_players = len(player_roster)

    for sim in range(n_simulations):
        for strategy in strategies:
            # Simulate season
            total_injuries = 0
            total_games_missed = 0

            for _, player in player_roster.iterrows():
                cum_minutes = 0
                rest_days = 2  # Start of season
                games_played = 0

                for game_idx in range(n_games):
                    # Decide whether to play
                    if strategy == "no_rest":
                        plays = True
                    elif strategy == "random_rest":
                        # ~5% random rest probability (NBA average)
                        plays = rng.random() > 0.05
                    else:
                        # Model-guided: rest if hazard > threshold
                        # Look up hazard at current (cum_minutes, rest_days)
                        t_idx = np.argmin(np.abs(time_grid - cum_minutes))
                        rd_idx = np.argmin(np.abs(rest_grid - rest_days))
                        t_idx = min(t_idx, len(time_grid) - 1)
                        rd_idx = min(rd_idx, len(rest_grid) - 1)
                        current_hazard = hazard_surface[t_idx, rd_idx]
                        plays = current_hazard <= pop_mean_hazard * 1.5

                    if plays:
                        # Simulate ~30 minutes
                        minutes = rng.normal(28, 8)
                        minutes = max(0, min(48, minutes))
                        cum_minutes += minutes
                        games_played += 1

                        # Check if injury occurs (Bernoulli with hazard rate)
                        t_idx = np.argmin(np.abs(time_grid - cum_minutes))
                        rd_idx = np.argmin(np.abs(rest_grid - rest_days))
                        t_idx = min(t_idx, len(time_grid) - 1)
                        rd_idx = min(rd_idx, len(rest_grid) - 1)
                        injury_prob = hazard_surface[t_idx, rd_idx]
                        injury_prob = min(injury_prob, 0.1)  # Cap at 10%

                        if rng.random() < injury_prob:
                            total_injuries += 1
                            # Miss ~10 games after injury
                            total_games_missed += 10
                            rest_days = 10
                        else:
                            rest_days = 1  # Next game is ~2 days away
                    else:
                        rest_days += 2  # Rested, add rest days
                        total_games_missed += 1

            results_list.append({
                "simulation": sim,
                "strategy": strategy,
                "total_injuries": total_injuries,
                "total_games_missed": total_games_missed,
                "games_played_per_player": games_played / max(n_players, 1),
            })

    sim_df = pd.DataFrame(results_list)

    # Summarize
    summary = sim_df.groupby("strategy").agg(
        mean_injuries=("total_injuries", "mean"),
        std_injuries=("total_injuries", "std"),
        mean_games_missed=("total_games_missed", "mean"),
        std_games_missed=("total_games_missed", "std"),
    ).round(2)

    logger.info(f"Simulation results ({n_simulations} runs):\n{summary.to_string()}")
    return sim_df


def plot_simulation_results(
    sim_df: pd.DataFrame,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Plot Monte Carlo simulation results comparing rest strategies.

    Args:
        sim_df: DataFrame from simulate_rest_allocation.
        save_path: Path for saving figure.

    Returns:
        matplotlib Figure.
    """
    if save_path is None:
        save_path = f"{DEFAULT_FIG_DIR}/fig_rest_simulation"

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    strategy_labels = {
        "no_rest": "No Rest",
        "random_rest": "Random Rest\n(~5% games)",
        "model_guided": "Model-Guided\nRest",
    }
    strategy_colors = ["#E74C3C", "#F39C12", "#27AE60"]

    # Panel A: Injury count distribution
    ax = axes[0]
    for i, strategy in enumerate(["no_rest", "random_rest", "model_guided"]):
        data = sim_df[sim_df["strategy"] == strategy]["total_injuries"]
        ax.hist(
            data, bins=20, alpha=0.6, color=strategy_colors[i],
            label=strategy_labels[strategy], edgecolor="white",
        )
    ax.set_xlabel("Total Injuries per Season")
    ax.set_ylabel("Frequency")
    ax.set_title("A) Injury Count Distribution")
    ax.legend(fontsize=9)

    # Panel B: Games missed
    ax2 = axes[1]
    summary = sim_df.groupby("strategy")["total_games_missed"].agg(["mean", "std"])
    bars = ax2.bar(
        range(3),
        [summary.loc[s, "mean"] for s in ["no_rest", "random_rest", "model_guided"]],
        yerr=[summary.loc[s, "std"] for s in ["no_rest", "random_rest", "model_guided"]],
        color=strategy_colors, edgecolor="white", capsize=5,
    )
    ax2.set_xticks(range(3))
    ax2.set_xticklabels([strategy_labels[s] for s in ["no_rest", "random_rest", "model_guided"]])
    ax2.set_ylabel("Total Games Missed (injuries + rest)")
    ax2.set_title("B) Games Missed per Season")

    plt.suptitle("Rest Strategy Comparison (Monte Carlo Simulation)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    _savefig(fig, save_path)
    return fig
