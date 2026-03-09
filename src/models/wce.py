"""Weighted Cumulative Exposure (WCE) model for fatigue effects.

Estimates a lag-weight function w(l) that captures how past game loads
(minutes played) contribute to current injury hazard. The cumulative
fatigue effect is: Σ_l w(l) × minutes_{t-l}.

The weight function is represented as a B-spline basis expansion,
yielding a smooth, interpretable decay curve.

References:
    Bender et al. (2024) — PAMM + WCE for sports injury modeling
    Sylvestre & Bherer (2009) — WCE methodology
"""

import logging
from dataclasses import dataclass, field
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .ped import BSplineBasisConfig, build_bspline_basis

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
class WCEConfig:
    """Configuration for WCE model.

    Args:
        lag_window: Number of past games to consider.
        exposure_col: Column name for the exposure variable (minutes).
        basis_config: B-spline configuration for the weight function.
    """
    lag_window: int = 10
    exposure_col: str = "minutes"
    basis_config: BSplineBasisConfig = field(
        default_factory=lambda: BSplineBasisConfig(n_knots=5, degree=3)
    )


def build_lag_matrix(
    df: pd.DataFrame,
    config: WCEConfig,
    id_col: str = "player_id",
    time_col: str = "game_number",
) -> np.ndarray:
    """Build lag matrix of past exposures for each observation.

    For each row, looks back `lag_window` games within the same player
    and extracts the exposure (minutes) at each lag.

    Zero-padding is used when fewer than lag_window prior games exist.

    Args:
        df: DataFrame sorted by player and time, with exposure column.
        config: WCE configuration.
        id_col: Player identifier column.
        time_col: Game ordering column.

    Returns:
        Lag matrix of shape (n_obs, lag_window). Column j = exposure
        at lag j+1 (1-indexed: lag 1 = previous game).
    """
    L = config.lag_window
    exposure_col = config.exposure_col
    n_obs = len(df)

    lag_matrix = np.zeros((n_obs, L))

    # Process by player for efficiency
    df_sorted = df.sort_values([id_col, time_col]).reset_index(drop=True)
    exposures = df_sorted[exposure_col].values
    player_ids = df_sorted[id_col].values

    # Find player boundaries
    player_changes = np.where(np.diff(player_ids) != 0)[0] + 1
    starts = np.concatenate([[0], player_changes])
    ends = np.concatenate([player_changes, [n_obs]])

    for s, e in zip(starts, ends):
        player_exp = exposures[s:e]
        n_games = len(player_exp)

        for i in range(n_games):
            for lag in range(L):
                game_idx = i - lag - 1  # lag 0 → previous game
                if game_idx >= 0:
                    lag_matrix[s + i, lag] = player_exp[game_idx]
                # else: zero-padded

    n_zero_padded = np.sum(lag_matrix.sum(axis=1) == 0)
    logger.info(
        f"Lag matrix: {n_obs} × {L}, "
        f"{n_zero_padded} rows fully zero-padded "
        f"({n_zero_padded / n_obs * 100:.1f}%)"
    )
    return lag_matrix


def build_lag_matrix_for_ped(
    ped_df: pd.DataFrame,
    orig_lag_matrix: np.ndarray,
    orig_df: pd.DataFrame,
    id_col: str = "player_id",
) -> np.ndarray:
    """Map lag matrix from original data to PED rows.

    Each PED row inherits the lag matrix from its original observation
    (identified by player_id + orig_t_start + orig_t_stop).

    Args:
        ped_df: PED DataFrame with orig_t_start, orig_t_stop columns.
        orig_lag_matrix: Lag matrix aligned with orig_df.
        orig_df: Original counting-process DataFrame.
        id_col: Player identifier column.

    Returns:
        Lag matrix aligned with ped_df rows.
    """
    # Create index mapping from (player, t_start, t_stop) to row index
    orig_sorted = orig_df.sort_values([id_col, "t_stop"]).reset_index(drop=True)

    # Build lookup: (player_id, t_start, t_stop) -> row_idx
    lookup = {}
    for idx in range(len(orig_sorted)):
        key = (
            orig_sorted[id_col].iloc[idx],
            round(orig_sorted["t_start"].iloc[idx], 4),
            round(orig_sorted["t_stop"].iloc[idx], 4),
        )
        lookup[key] = idx

    # Map PED rows
    n_ped = len(ped_df)
    L = orig_lag_matrix.shape[1]
    ped_lag = np.zeros((n_ped, L))

    mapped = 0
    for i in range(n_ped):
        key = (
            ped_df[id_col].iloc[i],
            round(ped_df["orig_t_start"].iloc[i], 4),
            round(ped_df["orig_t_stop"].iloc[i], 4),
        )
        if key in lookup:
            ped_lag[i] = orig_lag_matrix[lookup[key]]
            mapped += 1

    logger.info(f"PED lag matrix: mapped {mapped}/{n_ped} rows ({mapped / n_ped * 100:.1f}%)")
    return ped_lag


def build_wce_design_matrix(
    lag_matrix: np.ndarray,
    config: WCEConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Build WCE design matrix Q from lag matrix and B-spline basis.

    Q[i,k] = Σ_l B_k(l) × Z[i,l]

    where B_k(l) is the k-th basis function evaluated at lag l,
    and Z[i,l] is the exposure at lag l for observation i.

    Args:
        lag_matrix: (n_obs, L) matrix of past exposures.
        config: WCE configuration.

    Returns:
        Tuple of (Q, basis_on_lags):
        - Q: (n_obs, n_basis) WCE design matrix.
        - basis_on_lags: (L, n_basis) basis functions evaluated at lag points.
    """
    L = lag_matrix.shape[1]
    lag_points = np.arange(1, L + 1).astype(float)  # 1-indexed lags
    lag_range = (1.0, float(L))

    basis_on_lags, knots = build_bspline_basis(
        lag_points, lag_range, config.basis_config
    )

    # Q[i,k] = Σ_l B_k(l) × Z[i,l] = lag_matrix @ basis_on_lags
    Q = lag_matrix @ basis_on_lags

    n_basis = basis_on_lags.shape[1]
    logger.info(
        f"WCE design matrix: {lag_matrix.shape[0]} × {n_basis} "
        f"(from {L} lags, {config.basis_config.n_knots} knots)"
    )
    return Q, basis_on_lags


def extract_weight_function(
    wce_coeffs: np.ndarray,
    basis_on_lags: np.ndarray,
) -> np.ndarray:
    """Extract the estimated weight function w(l) from WCE coefficients.

    w(l) = Σ_k β_k × B_k(l)

    Args:
        wce_coeffs: Fitted coefficients for WCE basis (length n_basis).
        basis_on_lags: (L, n_basis) basis evaluated at lag points.

    Returns:
        Weight function values at each lag point (length L).
    """
    w = basis_on_lags @ wce_coeffs
    return w


def extract_weight_function_smooth(
    wce_coeffs: np.ndarray,
    config: WCEConfig,
    n_points: int = 100,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract smooth weight function for plotting.

    Args:
        wce_coeffs: Fitted WCE coefficients.
        config: WCE configuration.
        n_points: Number of evaluation points.

    Returns:
        Tuple of (lag_grid, weight_values).
    """
    lag_grid = np.linspace(1, config.lag_window, n_points)
    lag_range = (1.0, float(config.lag_window))
    basis, _ = build_bspline_basis(lag_grid, lag_range, config.basis_config)
    w = basis @ wce_coeffs
    return lag_grid, w


def compute_fatigue_score(
    lag_matrix: np.ndarray,
    weight_function: np.ndarray,
) -> np.ndarray:
    """Compute fatigue score for each observation.

    Fatigue = Σ_l w(l) × minutes_{t-l}

    This is the WCE-derived single number interpretable to
    non-technical audiences.

    Args:
        lag_matrix: (n_obs, L) past exposures.
        weight_function: (L,) estimated lag weights.

    Returns:
        Fatigue scores (n_obs,).
    """
    fatigue = lag_matrix @ weight_function
    return fatigue


def plot_weight_function(
    wce_coeffs: np.ndarray,
    basis_on_lags: np.ndarray,
    config: WCEConfig,
    cov_wce: Optional[np.ndarray] = None,
    save_path: Optional[str] = None,
) -> None:
    """Plot the estimated lag-weight function (Figure 5).

    Args:
        wce_coeffs: Fitted WCE coefficients.
        basis_on_lags: (L, n_basis) basis at lag points.
        config: WCE configuration.
        cov_wce: Covariance matrix for WCE coefficients (for CI).
        save_path: Output path.
    """
    if save_path is None:
        save_path = f"{DEFAULT_FIG_DIR}/fig_wce_weight_function"

    # Smooth curve
    lag_grid, w_smooth = extract_weight_function_smooth(wce_coeffs, config, n_points=200)

    # Discrete points
    w_discrete = extract_weight_function(wce_coeffs, basis_on_lags)
    lag_points = np.arange(1, config.lag_window + 1)

    fig, ax = plt.subplots(figsize=(8, 5))

    # Smooth curve
    ax.plot(lag_grid, w_smooth, color="steelblue", linewidth=2, label="Weight function w(l)")

    # CI if covariance available
    if cov_wce is not None:
        basis_smooth, _ = build_bspline_basis(
            lag_grid, (1.0, float(config.lag_window)), config.basis_config
        )
        var_w = np.sum((basis_smooth @ cov_wce) * basis_smooth, axis=1)
        se_w = np.sqrt(np.maximum(var_w, 0))
        ax.fill_between(
            lag_grid,
            w_smooth - 1.96 * se_w,
            w_smooth + 1.96 * se_w,
            alpha=0.2, color="steelblue", label="95% CI"
        )

    # Discrete points
    ax.scatter(
        lag_points, w_discrete,
        color="steelblue", s=40, zorder=5, edgecolors="white"
    )

    ax.axhline(0, color="gray", linestyle="--", linewidth=0.8)
    ax.set_xlabel("Lag (Games)")
    ax.set_ylabel("Weight w(l)")
    ax.set_title("Figure 5: Estimated Fatigue Decay — WCE Weight Function")
    ax.legend()

    # Annotate interpretation
    ax.annotate(
        "Recent games\ncontribute more",
        xy=(1.5, w_discrete[0] * 0.9),
        fontsize=9, color="gray", style="italic",
    )

    plt.tight_layout()
    _savefig(fig, save_path)
    plt.close(fig)


def plot_exposure_lag_response(
    wce_coeffs: np.ndarray,
    config: WCEConfig,
    minutes_grid: Optional[np.ndarray] = None,
    save_path: Optional[str] = None,
) -> None:
    """Plot exposure-lag-response surface (Figure 6).

    Shows how the hazard contribution varies jointly over
    minutes played and lag.

    Args:
        wce_coeffs: Fitted WCE coefficients.
        config: WCE configuration.
        minutes_grid: Grid of minutes values. Defaults to typical range.
        save_path: Output path.
    """
    if save_path is None:
        save_path = f"{DEFAULT_FIG_DIR}/fig_wce_exposure_lag_response"

    if minutes_grid is None:
        minutes_grid = np.linspace(0, 40, 50)

    lag_grid = np.linspace(1, config.lag_window, 50)
    lag_range = (1.0, float(config.lag_window))
    basis_smooth, _ = build_bspline_basis(lag_grid, lag_range, config.basis_config)
    w = basis_smooth @ wce_coeffs

    # ELR surface: contribution = minutes × w(lag)
    MIN, W = np.meshgrid(minutes_grid, w, indexing="ij")
    elr = MIN * W

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Contour
    ax = axes[0]
    cs = ax.contourf(lag_grid, minutes_grid, elr, levels=20, cmap="RdBu_r")
    plt.colorbar(cs, ax=ax, label="Hazard Contribution")
    ax.set_xlabel("Lag (Games)")
    ax.set_ylabel("Minutes Played")
    ax.set_title("Exposure-Lag-Response Surface")

    # Slices at fixed minutes
    ax2 = axes[1]
    min_slices = [15, 20, 25, 30, 35]
    colors = plt.cm.plasma(np.linspace(0.2, 0.8, len(min_slices)))
    for mins, color in zip(min_slices, colors):
        idx = np.argmin(np.abs(minutes_grid - mins))
        ax2.plot(
            lag_grid, elr[idx, :],
            color=color, linewidth=1.5,
            label=f"{mins} min"
        )
    ax2.set_xlabel("Lag (Games)")
    ax2.set_ylabel("Hazard Contribution")
    ax2.set_title("ELR Slices by Minutes Played")
    ax2.legend(fontsize=9)
    ax2.axhline(0, color="gray", linestyle="--", linewidth=0.8)

    plt.suptitle("Figure 6: Exposure-Lag-Response Surface", fontsize=13)
    plt.tight_layout()
    _savefig(fig, save_path)
    plt.close(fig)
