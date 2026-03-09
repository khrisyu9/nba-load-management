"""Model comparison utilities for Week 8 analysis.

Provides AIC/BIC comparison, calibration plots, and leave-one-team-out
cross-validation for evaluating Cox, PAMM, and PAMM+WCE models.
"""

import logging
from pathlib import Path
from typing import Callable, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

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


def compute_model_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_params: float,
    n_obs: int,
    log_lik: Optional[float] = None,
) -> dict:
    """Compute model comparison metrics.

    Args:
        y_true: Observed event indicators.
        y_pred: Predicted hazard/rate (mu).
        n_params: Number of effective parameters.
        n_obs: Number of observations.
        log_lik: Pre-computed log-likelihood. If None, computed from Poisson.

    Returns:
        Dict with AIC, BIC, deviance, Brier score, log-likelihood.
    """
    y_pred = np.clip(y_pred, 1e-10, None)

    if log_lik is None:
        log_lik = float(np.sum(y_true * np.log(y_pred) - y_pred))

    aic = -2 * log_lik + 2 * n_params
    bic = -2 * log_lik + np.log(n_obs) * n_params
    deviance = -2 * log_lik

    # Brier score (for binary outcomes)
    brier = float(np.mean((y_true - y_pred) ** 2))

    return {
        "log_likelihood": log_lik,
        "AIC": aic,
        "BIC": bic,
        "deviance": deviance,
        "brier_score": brier,
        "n_obs": n_obs,
        "n_params_effective": n_params,
        "n_events": int(y_true.sum()),
    }


def build_comparison_table(models: dict[str, dict]) -> pd.DataFrame:
    """Build Table 3: model comparison summary.

    Args:
        models: Dict mapping model name to metrics dict
            (from compute_model_metrics).

    Returns:
        DataFrame with one row per model.
    """
    rows = []
    for name, metrics in models.items():
        row = {"Model": name}
        row.update(metrics)
        rows.append(row)

    table = pd.DataFrame(rows)
    table = table.set_index("Model")

    # Sort by AIC
    table = table.sort_values("AIC")

    # Add delta AIC
    best_aic = table["AIC"].min()
    table["delta_AIC"] = table["AIC"] - best_aic

    # Format for display
    display_cols = [
        "n_obs", "n_events", "n_params_effective",
        "log_likelihood", "AIC", "delta_AIC", "BIC",
        "brier_score",
    ]
    display_cols = [c for c in display_cols if c in table.columns]

    logger.info(f"Model comparison table ({len(models)} models):\n{table[display_cols].to_string()}")
    return table[display_cols]


def plot_calibration(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_groups: int = 10,
    model_name: str = "Model",
    ax: Optional[plt.Axes] = None,
    save_path: Optional[str] = None,
) -> Optional[plt.Figure]:
    """Plot calibration curve (observed vs predicted event rates).

    Groups observations by predicted risk deciles and compares
    observed vs expected event rates.

    Args:
        y_true: Observed events.
        y_pred: Predicted probabilities/rates.
        n_groups: Number of calibration groups.
        model_name: Label for the model.
        ax: Existing axes to plot on (for multi-model panels).
        save_path: Path for saving standalone figure.

    Returns:
        Figure if save_path provided, else None.
    """
    # Group by predicted risk quantiles
    pred_quantiles = pd.qcut(y_pred, n_groups, duplicates="drop")
    df_cal = pd.DataFrame({"y_true": y_true, "y_pred": y_pred, "group": pred_quantiles})
    grouped = df_cal.groupby("group", observed=True).agg(
        observed=("y_true", "mean"),
        predicted=("y_pred", "mean"),
        count=("y_true", "count"),
    ).sort_values("predicted")

    own_fig = ax is None
    if own_fig:
        fig, ax = plt.subplots(figsize=(6, 6))
    else:
        fig = None

    ax.scatter(
        grouped["predicted"], grouped["observed"],
        s=grouped["count"] / grouped["count"].max() * 200,
        color="steelblue", alpha=0.7, edgecolors="white", zorder=5,
    )
    # Perfect calibration line
    lims = [0, max(grouped["predicted"].max(), grouped["observed"].max()) * 1.1]
    ax.plot(lims, lims, "k--", linewidth=0.8, alpha=0.5, label="Perfect calibration")
    ax.set_xlabel("Predicted Event Rate")
    ax.set_ylabel("Observed Event Rate")
    ax.set_title(f"Calibration: {model_name}")
    ax.legend(fontsize=9)

    if own_fig and save_path:
        plt.tight_layout()
        _savefig(fig, save_path)
        plt.close(fig)
        return fig

    return None


def plot_calibration_panel(
    models: dict[str, tuple[np.ndarray, np.ndarray]],
    n_groups: int = 10,
    save_path: Optional[str] = None,
) -> None:
    """Plot calibration panel for multiple models.

    Args:
        models: Dict mapping model name to (y_true, y_pred) tuples.
        n_groups: Number of calibration groups.
        save_path: Path for saving figure.
    """
    if save_path is None:
        save_path = f"{DEFAULT_FIG_DIR}/fig_model_calibration"

    n_models = len(models)
    fig, axes = plt.subplots(1, n_models, figsize=(5 * n_models, 5))

    if n_models == 1:
        axes = [axes]

    for ax, (name, (y_true, y_pred)) in zip(axes, models.items()):
        plot_calibration(y_true, y_pred, n_groups, name, ax=ax)

    plt.suptitle("Model Calibration Comparison", fontsize=13)
    plt.tight_layout()
    _savefig(fig, save_path)
    plt.close(fig)


def leave_one_team_out_cv(
    df: pd.DataFrame,
    fit_fn: Callable,
    predict_fn: Callable,
    team_col: str = "team_abbr",
) -> pd.DataFrame:
    """Leave-one-team-out cross-validation.

    Fits model on all teams except one, predicts on held-out team.
    Aggregates performance across all team folds.

    Args:
        df: Full dataset with team column.
        fit_fn: Function(train_df) -> fitted model.
        predict_fn: Function(model, test_df) -> predictions.
        team_col: Team identifier column.

    Returns:
        DataFrame with per-team CV results.
    """
    teams = df[team_col].unique()
    results = []

    for team in teams:
        train_df = df[df[team_col] != team].copy()
        test_df = df[df[team_col] == team].copy()

        try:
            model = fit_fn(train_df)
            y_pred = predict_fn(model, test_df)
            y_true = test_df["ped_event"].values if "ped_event" in test_df.columns else test_df["event"].values

            y_pred = np.clip(y_pred, 1e-10, None)
            log_lik = float(np.sum(y_true * np.log(y_pred) - y_pred))
            brier = float(np.mean((y_true - y_pred) ** 2))

            results.append({
                "team": team,
                "n_obs": len(test_df),
                "n_events": int(y_true.sum()),
                "log_likelihood": log_lik,
                "brier_score": brier,
            })
        except Exception as e:
            logger.warning(f"LOTO-CV failed for team {team}: {e}")
            results.append({
                "team": team,
                "n_obs": len(test_df),
                "n_events": 0,
                "log_likelihood": np.nan,
                "brier_score": np.nan,
            })

    cv_results = pd.DataFrame(results)

    # Summary
    mean_ll = cv_results["log_likelihood"].mean()
    mean_brier = cv_results["brier_score"].mean()
    logger.info(
        f"LOTO-CV: {len(teams)} teams, "
        f"mean log-lik={mean_ll:.2f}, mean Brier={mean_brier:.6f}"
    )

    return cv_results


def plot_robustness_lag_sensitivity(
    lag_results: dict[int, np.ndarray],
    config_template: "WCEConfig",
    save_path: Optional[str] = None,
) -> None:
    """Plot lag window sensitivity analysis (Figure 7).

    Args:
        lag_results: Dict mapping lag_window value to weight function array.
        config_template: WCE config template (for basis info).
        save_path: Output path.
    """
    if save_path is None:
        save_path = f"{DEFAULT_FIG_DIR}/fig_robustness_lag_sensitivity"

    fig, ax = plt.subplots(figsize=(8, 5))

    colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(lag_results)))
    for (lag, weights), color in zip(sorted(lag_results.items()), colors):
        lags = np.arange(1, len(weights) + 1)
        ax.plot(lags, weights, color=color, linewidth=1.5, label=f"L={lag}")

    ax.axhline(0, color="gray", linestyle="--", linewidth=0.8)
    ax.set_xlabel("Lag (Games)")
    ax.set_ylabel("Weight w(l)")
    ax.set_title("Lag Window Sensitivity Analysis")
    ax.legend()

    plt.tight_layout()
    _savefig(fig, save_path)
    plt.close(fig)
