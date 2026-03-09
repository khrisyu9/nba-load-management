"""Counterfactual analysis for NBA rest strategy evaluation.

Simulates player seasons under different rest strategies using the fitted
PAMM+WCE hazard model, comparing:
1. Actual: What the team actually did
2. Never rest: Player plays every game
3. B2B-only rest: Rest only on back-to-back second games
4. Model-guided: Rest whenever predicted hazard exceeds threshold

Also generates per-game hazard trajectory plots for individual player
case studies (Figure 6 in the paper).
"""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..models.pamm import PAMMResult, predict_hazard_surface
from ..models.wce import extract_weight_function, compute_fatigue_score

logger = logging.getLogger(__name__)

DEFAULT_FIG_DIR = "papers/figures"


def _savefig(fig: plt.Figure, save_path: str, dpi: int = 300) -> None:
    """Save figure as PNG and PDF."""
    p = Path(save_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    stem = p.parent / p.stem
    fig.savefig(stem.with_suffix(".png"), dpi=dpi, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    logger.info(f"Figure saved: {stem}.png + .pdf")


def compute_player_hazard_trajectory(
    player_df: pd.DataFrame,
    pamm_result: PAMMResult,
    reference_covariates: Optional[dict] = None,
) -> np.ndarray:
    """Compute per-game predicted hazard for a single player.

    Uses the PAMM hazard surface evaluated at each game's
    (cumulative_minutes, rest_days) coordinates.

    Args:
        player_df: Player's game log sorted by game_date.
        pamm_result: Fitted PAMMResult.
        reference_covariates: Baseline covariate values for prediction.

    Returns:
        1D array of hazard rates, one per game.
    """
    cut_pts = pamm_result.cut_points
    rest_grid = np.linspace(0, 10, 80)
    time_grid = np.linspace(cut_pts.min() + 1, cut_pts.max(), 80)

    surface = predict_hazard_surface(
        pamm_result, rest_grid, time_grid,
        reference_covariates=reference_covariates,
    )

    hazards = np.zeros(len(player_df))
    for i, (_, row) in enumerate(player_df.iterrows()):
        cm = row["cum_minutes"]
        rd = row["rest_days"] if row["rest_days"] >= 0 else 2.0

        t_idx = np.argmin(np.abs(time_grid - cm))
        r_idx = np.argmin(np.abs(rest_grid - rd))
        t_idx = min(t_idx, len(time_grid) - 1)
        r_idx = min(r_idx, len(rest_grid) - 1)
        hazards[i] = surface[t_idx, r_idx]

    return hazards


def plot_player_hazard_case_studies(
    df: pd.DataFrame,
    pamm_result: PAMMResult,
    player_names: list[str],
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Figure 6: Player season hazard trajectories with risk zones.

    For each player, shows:
    - Per-game predicted hazard ratio (relative to population mean)
    - Green/yellow/red risk zones
    - Actual injury events marked with X
    - Actual rest days marked with O

    Args:
        df: Full survival dataset.
        pamm_result: Fitted PAMMResult.
        player_names: List of player names for case studies.
        save_path: Figure save path.

    Returns:
        matplotlib Figure.
    """
    if save_path is None:
        save_path = f"{DEFAULT_FIG_DIR}/fig_player_hazard_trajectories"

    # Compute population mean hazard for HR reference
    cut_pts = pamm_result.cut_points
    rest_grid = np.linspace(0, 7, 40)
    time_grid = np.linspace(cut_pts.min() + 1, cut_pts.max(), 40)
    full_surface = predict_hazard_surface(pamm_result, rest_grid, time_grid)
    pop_mean = full_surface.mean()

    n_players = len(player_names)
    fig, axes = plt.subplots(n_players, 1, figsize=(14, 3.5 * n_players), sharex=False)
    if n_players == 1:
        axes = [axes]

    for ax, name in zip(axes, player_names):
        player = df[df["player_name"] == name].sort_values("game_date").copy()
        if player.empty:
            ax.set_title(f"{name} -- NOT FOUND", fontsize=11)
            continue

        # Get player's tier for reference covariates
        tier = player["workload_tier"].iloc[0] if "workload_tier" in player.columns else "Rotation Player"
        tiers = ["High-Usage Star", "Starting Role Player", "Rotation Player", "Low-Minutes Reserve"]
        ref = {"age": player["age"].iloc[0], "bmi": player["bmi"].median(), "is_home": 0.5}
        for t in tiers:
            ref[f"tier_{t}"] = 1.0 if t == tier else 0.0

        # Compute hazard trajectory
        hazards = compute_player_hazard_trajectory(player, pamm_result, ref)
        hr = hazards / pop_mean  # Hazard ratio relative to population

        game_nums = range(1, len(player) + 1)

        # Risk zone bands
        ax.axhspan(0, 1.0, alpha=0.15, color="green", label="Low risk (HR<1.0)")
        ax.axhspan(1.0, 1.5, alpha=0.15, color="gold", label="Moderate (1.0-1.5)")
        ax.axhspan(1.5, max(hr.max() * 1.2, 2.5), alpha=0.15, color="red", label="High risk (HR>1.5)")

        # HR trajectory line
        ax.plot(game_nums, hr, color="#2c3e50", linewidth=1.5, alpha=0.8)

        # Mark injury events
        events = player[player["event"] == 1]
        if not events.empty:
            ev_indices = [list(player.index).index(idx) + 1 for idx in events.index]
            ev_hr = [hr[i - 1] for i in ev_indices]
            ax.scatter(ev_indices, ev_hr, marker="X", s=120, c="red",
                       zorder=5, edgecolors="darkred", linewidths=1, label="Injury")

        # Stats
        n_events = int(player["event"].sum())
        n_games = len(player)
        season = player["season"].iloc[0] if "season" in player.columns else ""
        avg_min = player["minutes"].mean()

        ax.set_ylabel("Hazard Ratio", fontsize=10)
        ax.set_title(
            f"{name} ({tier}) -- {n_games} games, {avg_min:.1f} avg min, "
            f"{n_events} injury event{'s' if n_events != 1 else ''} [{season}]",
            fontsize=11, fontweight="bold",
        )
        ax.set_ylim(0, max(hr.max() * 1.2, 2.5))
        ax.axhline(1.0, color="gray", linestyle="--", linewidth=0.8, alpha=0.5)

        if name == player_names[0]:
            ax.legend(loc="upper right", fontsize=8, ncol=2)

    axes[-1].set_xlabel("Player Game Number", fontsize=11)
    fig.suptitle(
        "Figure 6: Player Season Hazard Trajectories\n"
        "(HR relative to population mean; shaded = risk zones)",
        fontsize=13, fontweight="bold", y=1.01,
    )
    plt.tight_layout()
    _savefig(fig, save_path)
    return fig


def plot_rest_prescription_chart(
    pamm_result: PAMMResult,
    fatigue_levels: tuple[float, ...] = (50, 100, 150, 200, 250),
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Figure 7: Rest-gap prescription chart.

    Shows how many rest days are needed to bring hazard below threshold
    at different cumulative minute levels (proxy for fatigue).

    Args:
        pamm_result: Fitted PAMMResult.
        fatigue_levels: Cumulative minute values representing fatigue stages.
        save_path: Figure save path.

    Returns:
        matplotlib Figure.
    """
    if save_path is None:
        save_path = f"{DEFAULT_FIG_DIR}/fig_rest_prescription"

    cut_pts = pamm_result.cut_points
    rest_grid = np.linspace(0, 7, 100)

    # Get population mean hazard
    time_grid_full = np.linspace(cut_pts.min() + 1, cut_pts.max(), 40)
    full_surface = predict_hazard_surface(pamm_result, rest_grid, time_grid_full)
    pop_mean = full_surface.mean()

    # Cumulative minute values at different season stages
    cum_minute_levels = np.percentile(
        np.linspace(cut_pts.min() + 1, cut_pts.max(), 100),
        [10, 25, 50, 75, 90],
    )
    labels = ["Early season (P10)", "Quarter (P25)", "Mid-season (P50)",
              "Three-quarter (P75)", "Late season (P90)"]
    colors = ["#2ecc71", "#3498db", "#f39c12", "#e67e22", "#e74c3c"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    # Panel A: Hazard curves by season stage
    for cm, label, color in zip(cum_minute_levels, labels, colors):
        surface = predict_hazard_surface(pamm_result, rest_grid, np.array([cm]))
        hazard_curve = surface[0, :]
        hr = hazard_curve / pop_mean
        ax1.plot(rest_grid, hr, label=f"{label} ({cm:.0f} min)", color=color, linewidth=2)

    ax1.axhline(1.0, color="gray", linestyle="--", linewidth=0.8, label="Population avg")
    ax1.axhline(1.5, color="red", linestyle=":", linewidth=0.8, alpha=0.7, label="High-risk (1.5x)")
    ax1.set_xlabel("Rest Days Since Last Game")
    ax1.set_ylabel("Hazard Ratio (vs population mean)")
    ax1.set_title("A) Hazard by Rest Days at Different Season Stages")
    ax1.legend(fontsize=8)
    ax1.set_xlim(0, 7)

    # Panel B: Required rest days to reach HR < 1.0 by cumulative minutes
    time_grid_b = np.linspace(cut_pts.min() + 1, cut_pts.max(), 100)
    required_rest = []
    for cm in time_grid_b:
        surface = predict_hazard_surface(pamm_result, rest_grid, np.array([cm]))
        hazard_curve = surface[0, :]
        hr_curve = hazard_curve / pop_mean

        # Find first rest_days where HR <= 1.0
        below = rest_grid[hr_curve <= 1.0]
        if len(below) > 0:
            required_rest.append(below[0])
        else:
            required_rest.append(rest_grid[-1])

    required_rest = np.array(required_rest)

    ax2.fill_between(time_grid_b, 0, required_rest, alpha=0.3, color="#3498db")
    ax2.plot(time_grid_b, required_rest, color="#2c3e50", linewidth=2)
    ax2.set_xlabel("Cumulative Minutes Played")
    ax2.set_ylabel("Rest Days Needed (HR < 1.0)")
    ax2.set_title("B) Minimum Rest to Reach Population-Average Hazard")
    ax2.set_ylim(0, max(required_rest.max() * 1.2, 3))

    fig.suptitle(
        "Figure 7: Rest-Gap Prescription Chart",
        fontsize=13, fontweight="bold",
    )
    plt.tight_layout()
    _savefig(fig, save_path)
    return fig


@dataclass(frozen=True)
class CounterfactualConfig:
    """Configuration for counterfactual simulation.

    Args:
        n_simulations: Number of Monte Carlo runs.
        injury_absence_games: Mean games missed per injury.
        minutes_mean: Mean minutes per game when playing.
        minutes_std: Std of minutes per game.
        hr_threshold: HR threshold for model-guided rest.
        seed: Random seed.
    """
    n_simulations: int = 500
    injury_absence_games: int = 8
    minutes_mean: float = 28.0
    minutes_std: float = 8.0
    hr_threshold: float = 1.5
    seed: int = 42


def run_counterfactual_analysis(
    df: pd.DataFrame,
    pamm_result: PAMMResult,
    player_names: list[str],
    config: Optional[CounterfactualConfig] = None,
) -> pd.DataFrame:
    """Run counterfactual simulation for specific players.

    For each player, simulates an 82-game season under 4 strategies:
    1. actual: Replay their real season
    2. never_rest: Play every game
    3. b2b_rest: Rest on second game of back-to-backs only
    4. model_guided: Rest when predicted HR exceeds threshold

    Args:
        df: Full survival dataset.
        pamm_result: Fitted PAMMResult.
        player_names: Players to simulate.
        config: Simulation configuration.

    Returns:
        DataFrame with per-player, per-strategy results.
    """
    if config is None:
        config = CounterfactualConfig()

    rng = np.random.default_rng(config.seed)

    # Build hazard lookup surface
    cut_pts = pamm_result.cut_points
    rest_grid = np.linspace(0, 10, 80)
    time_grid = np.linspace(cut_pts.min() + 1, cut_pts.max(), 80)
    surface = predict_hazard_surface(pamm_result, rest_grid, time_grid)
    pop_mean = surface.mean()

    results = []

    for name in player_names:
        player = df[df["player_name"] == name].sort_values("game_date")
        if player.empty:
            logger.warning(f"Player '{name}' not found")
            continue

        # Get player's team schedule (all team game dates)
        team = player["team_abbr"].iloc[0]
        team_dates = df[df["team_abbr"] == team]["game_date"].drop_duplicates().sort_values()
        n_team_games = len(team_dates)

        # Compute rest_days for each team game date
        team_rest = team_dates.diff().dt.days.fillna(3).values
        b2b_mask = team_rest <= 1

        # Actual season
        actual_games = len(player)
        actual_events = int(player["event"].sum())
        actual_minutes = player["minutes"].sum()

        results.append({
            "player": name,
            "strategy": "actual",
            "games_played": actual_games,
            "games_rested": n_team_games - actual_games,
            "injuries": actual_events,
            "total_minutes": actual_minutes,
            "games_available": n_team_games - actual_events * config.injury_absence_games,
        })

        avg_min = player["minutes"].mean()
        player_age = player["age"].iloc[0]
        tier = player["workload_tier"].iloc[0] if "workload_tier" in player.columns else "Rotation Player"
        tiers = ["High-Usage Star", "Starting Role Player", "Rotation Player", "Low-Minutes Reserve"]

        # Simulation for other strategies
        for strategy in ["never_rest", "b2b_rest", "model_guided"]:
            sim_injuries_list = []
            sim_games_played_list = []
            sim_games_rested_list = []

            for _ in range(config.n_simulations):
                cum_min = 0.0
                injuries = 0
                games_played = 0
                games_rested = 0
                injury_cooldown = 0

                for g in range(n_team_games):
                    if injury_cooldown > 0:
                        injury_cooldown -= 1
                        continue

                    rd = team_rest[g]

                    # Decide whether to play
                    if strategy == "never_rest":
                        plays = True
                    elif strategy == "b2b_rest":
                        plays = not b2b_mask[g]
                    else:
                        # Model-guided: check hazard
                        t_idx = np.argmin(np.abs(time_grid - cum_min))
                        r_idx = np.argmin(np.abs(rest_grid - rd))
                        t_idx = min(t_idx, len(time_grid) - 1)
                        r_idx = min(r_idx, len(rest_grid) - 1)
                        current_hr = surface[t_idx, r_idx] / pop_mean
                        plays = current_hr <= config.hr_threshold

                    if plays:
                        minutes = rng.normal(avg_min, config.minutes_std)
                        minutes = max(5, min(48, minutes))
                        cum_min += minutes
                        games_played += 1

                        # Check injury
                        t_idx = np.argmin(np.abs(time_grid - cum_min))
                        r_idx = np.argmin(np.abs(rest_grid - rd))
                        t_idx = min(t_idx, len(time_grid) - 1)
                        r_idx = min(r_idx, len(rest_grid) - 1)
                        injury_prob = surface[t_idx, r_idx]
                        injury_prob = min(injury_prob, 0.15)

                        if rng.random() < injury_prob:
                            injuries += 1
                            injury_cooldown = rng.integers(
                                config.injury_absence_games - 3,
                                config.injury_absence_games + 3,
                            )
                    else:
                        games_rested += 1

                sim_injuries_list.append(injuries)
                sim_games_played_list.append(games_played)
                sim_games_rested_list.append(games_rested)

            mean_injuries = np.mean(sim_injuries_list)
            mean_played = np.mean(sim_games_played_list)
            mean_rested = np.mean(sim_games_rested_list)
            mean_available = n_team_games - mean_injuries * config.injury_absence_games - mean_rested

            results.append({
                "player": name,
                "strategy": strategy,
                "games_played": round(mean_played, 1),
                "games_rested": round(mean_rested, 1),
                "injuries": round(mean_injuries, 2),
                "total_minutes": round(mean_played * avg_min, 0),
                "games_available": round(max(mean_available, 0), 1),
            })

    return pd.DataFrame(results)


def plot_counterfactual_comparison(
    cf_df: pd.DataFrame,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Figure 8: Strategy comparison for case study players.

    Bar chart showing games available under each strategy.

    Args:
        cf_df: DataFrame from run_counterfactual_analysis.
        save_path: Figure save path.

    Returns:
        matplotlib Figure.
    """
    if save_path is None:
        save_path = f"{DEFAULT_FIG_DIR}/fig_counterfactual_comparison"

    strategies = ["actual", "never_rest", "b2b_rest", "model_guided"]
    strategy_labels = {
        "actual": "Actual",
        "never_rest": "Never Rest",
        "b2b_rest": "B2B-Only Rest",
        "model_guided": "Model-Guided",
    }
    strategy_colors = ["#95a5a6", "#e74c3c", "#f39c12", "#27ae60"]

    players = cf_df["player"].unique()
    n_players = len(players)

    fig, axes = plt.subplots(1, 2, figsize=(14, max(5, n_players * 0.5 + 2)))

    # Panel A: Games available
    ax = axes[0]
    y_pos = np.arange(n_players)
    bar_height = 0.2

    for i, strategy in enumerate(strategies):
        data = cf_df[cf_df["strategy"] == strategy]
        values = [data[data["player"] == p]["games_available"].values[0]
                  for p in players if len(data[data["player"] == p]) > 0]
        ax.barh(y_pos + i * bar_height, values, bar_height,
                label=strategy_labels[strategy], color=strategy_colors[i],
                edgecolor="white", linewidth=0.5)

    ax.set_yticks(y_pos + 1.5 * bar_height)
    ax.set_yticklabels(players, fontsize=9)
    ax.set_xlabel("Games Available")
    ax.set_title("A) Games Available by Strategy")
    ax.legend(loc="lower right", fontsize=8)
    ax.invert_yaxis()

    # Panel B: Expected injuries
    ax2 = axes[1]
    for i, strategy in enumerate(strategies):
        data = cf_df[cf_df["strategy"] == strategy]
        values = [data[data["player"] == p]["injuries"].values[0]
                  for p in players if len(data[data["player"] == p]) > 0]
        ax2.barh(y_pos + i * bar_height, values, bar_height,
                 label=strategy_labels[strategy], color=strategy_colors[i],
                 edgecolor="white", linewidth=0.5)

    ax2.set_yticks(y_pos + 1.5 * bar_height)
    ax2.set_yticklabels(players, fontsize=9)
    ax2.set_xlabel("Expected Injuries")
    ax2.set_title("B) Expected Injuries by Strategy")
    ax2.legend(loc="lower right", fontsize=8)
    ax2.invert_yaxis()

    fig.suptitle(
        "Figure 8: Counterfactual Strategy Comparison\n"
        "(Model-guided rest vs alternatives)",
        fontsize=13, fontweight="bold",
    )
    plt.tight_layout()
    _savefig(fig, save_path)
    return fig


def build_counterfactual_table(cf_df: pd.DataFrame) -> pd.DataFrame:
    """Table 4: Summary of counterfactual analysis.

    Aggregates across all players: mean games available, injuries, etc.

    Args:
        cf_df: DataFrame from run_counterfactual_analysis.

    Returns:
        Pivot table with strategies as columns.
    """
    strategy_labels = {
        "actual": "Actual",
        "never_rest": "Never Rest",
        "b2b_rest": "B2B-Only Rest",
        "model_guided": "Model-Guided",
    }

    summary = cf_df.groupby("strategy").agg(
        mean_games_played=("games_played", "mean"),
        mean_games_rested=("games_rested", "mean"),
        mean_injuries=("injuries", "mean"),
        mean_games_available=("games_available", "mean"),
        mean_total_minutes=("total_minutes", "mean"),
    ).round(1)

    summary.index = summary.index.map(strategy_labels)
    summary.columns = [
        "Avg Games Played", "Avg Games Rested", "Avg Injuries",
        "Avg Games Available", "Avg Total Minutes",
    ]

    return summary
