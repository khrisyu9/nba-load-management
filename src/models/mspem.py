"""Marginal Structural Piecewise-Exponential Model (MS-PEM).

Unifies IPW and PAMM+WCE into a single causal inference framework,
correcting for healthy-worker selection bias via stabilized IPW weights
and fitting an IPW-weighted Poisson GLM with B-spline smooth terms.

References:
    Hernan & Robins (2020) -- Causal Inference: What If (MSM chapter)
    Bender et al. (2024) -- PAMM + WCE for sports injury modeling
    Robins, Hernan & Brumback (2000) -- Marginal structural models
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from .ipw import (
    IPWConfig,
    build_selection_dataset,
    compute_ipw_weights,
    fit_selection_model,
)
from .pamm import PAMMConfig, PAMMResult, build_pamm_design_matrix, _build_penalty_vector
from .wce import WCEConfig, extract_weight_function_smooth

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


@dataclass(frozen=True)
class MSPEMConfig:
    """Configuration for Marginal Structural PEM."""

    pamm_config: PAMMConfig = field(default_factory=PAMMConfig)
    wce_config: WCEConfig = field(default_factory=WCEConfig)
    selection_covariates: tuple[str, ...] = (
        "age", "bmi", "recent_load_7d", "rest_days", "is_b2b",
    )
    truncation_lower: float = 1.0
    truncation_upper: float = 99.0
    stabilized: bool = True


@dataclass
class MSPEMResult:
    """Container for fitted MS-PEM results (corrected + naive comparison)."""

    corrected_result: PAMMResult
    naive_result: PAMMResult
    ipw_weights: np.ndarray
    selection_model: LogisticRegression
    weight_diagnostics: dict
    config: MSPEMConfig


def _compute_weight_diagnostics(weights: np.ndarray) -> dict:
    """Compute summary statistics and ESS for IPW weight distribution."""
    ess = (weights.sum() ** 2) / (weights ** 2).sum()
    return {
        "mean": float(np.mean(weights)),
        "median": float(np.median(weights)),
        "std": float(np.std(weights)),
        "min": float(np.min(weights)),
        "max": float(np.max(weights)),
        "p5": float(np.percentile(weights, 5)),
        "p25": float(np.percentile(weights, 25)),
        "p75": float(np.percentile(weights, 75)),
        "p95": float(np.percentile(weights, 95)),
        "ess": float(ess),
        "ess_fraction": float(ess / len(weights)),
        "n_obs": int(len(weights)),
    }


def _map_ipw_to_ped(
    ped_df: pd.DataFrame,
    survival_df: pd.DataFrame,
    player_weights: np.ndarray,
) -> np.ndarray:
    """Map player-game IPW weights to PED rows via vectorized merge."""
    required = {"player_id", "orig_t_start", "orig_t_stop"}
    missing = required - set(ped_df.columns)
    if missing:
        raise ValueError(
            f"PED DataFrame missing columns for IPW mapping: {missing}. "
            f"Ensure convert_to_ped was called with track_original=True."
        )

    surv_keyed = survival_df[["player_id", "t_start", "t_stop"]].copy()
    surv_keyed["_ipw_w"] = player_weights
    surv_keyed["t_start"] = surv_keyed["t_start"].round(4)
    surv_keyed["t_stop"] = surv_keyed["t_stop"].round(4)

    ped_keyed = ped_df[["player_id", "orig_t_start", "orig_t_stop"]].copy()
    ped_keyed["orig_t_start"] = ped_keyed["orig_t_start"].round(4)
    ped_keyed["orig_t_stop"] = ped_keyed["orig_t_stop"].round(4)

    merged = ped_keyed.merge(
        surv_keyed,
        left_on=["player_id", "orig_t_start", "orig_t_stop"],
        right_on=["player_id", "t_start", "t_stop"],
        how="left",
    )
    weights = merged["_ipw_w"].fillna(1.0).values
    mapped = int((~merged["_ipw_w"].isna()).sum())

    logger.info(
        f"IPW weight mapping: {mapped}/{len(ped_df)} PED rows mapped "
        f"({100 * mapped / len(ped_df):.1f}%)"
    )
    return weights


def _fit_weighted_pamm(
    ped_df: pd.DataFrame,
    config: PAMMConfig,
    wce_matrix: Optional[np.ndarray],
    wce_col_names: Optional[list[str]],
    freq_weights: Optional[np.ndarray] = None,
) -> PAMMResult:
    """Fit a (possibly weighted) PAMM+WCE via regularized Poisson GLM."""
    import statsmodels.api as sm

    y = ped_df["ped_event"].values.astype(float)
    offset = ped_df["offset"].values
    groups = ped_df["player_id"].values

    X, column_info = build_pamm_design_matrix(ped_df, config)

    if wce_matrix is not None:
        n_wce = wce_matrix.shape[1]
        col_start = X.shape[1]
        X = np.hstack([X, wce_matrix])
        if wce_col_names is None:
            wce_col_names = [f"wce_{i}" for i in range(n_wce)]
        column_info["wce"] = {
            "start": col_start,
            "end": col_start + n_wce,
            "names": wce_col_names,
        }

    # Select ridge penalty
    if config.ridge_alpha is None:
        from .pamm import select_ridge_alpha
        alpha = select_ridge_alpha(X, y, offset, groups, column_info, config)
    else:
        alpha = config.ridge_alpha

    penalty = _build_penalty_vector(column_info, alpha)

    model = sm.GLM(
        y, X,
        family=sm.families.Poisson(),
        offset=offset,
        freq_weights=freq_weights,
    )
    fit_result = model.fit_regularized(
        alpha=penalty, L1_wt=0.0, maxiter=200, cnvrg_tol=1e-8,
        start_params=np.zeros(X.shape[1]),
    )

    # Compute AIC/BIC
    mu = np.exp(X @ fit_result.params + offset)
    mu = np.clip(mu, 1e-10, None)
    w = freq_weights if freq_weights is not None else np.ones(len(y))
    log_lik = float(np.sum(w * (y * np.log(mu) - mu)))

    try:
        XtWX = X.T @ (X * w[:, None])
        penalty_diag = np.diag(penalty * len(y))
        n_eff = float(np.trace(np.linalg.solve(XtWX + penalty_diag, XtWX)))
    except np.linalg.LinAlgError:
        n_eff = float(X.shape[1])

    aic = -2 * log_lik + 2 * n_eff
    bic = -2 * log_lik + np.log(len(y)) * n_eff

    baseline_knots = column_info["baseline"].get("knots", np.array([]))
    rest_knots = column_info["rest_days"].get("knots", np.array([]))

    return PAMMResult(
        model=model,
        fit_result=fit_result,
        config=config,
        column_info=column_info,
        cut_points=np.unique(ped_df[["ped_t_start", "ped_t_stop"]].values),
        baseline_knots=baseline_knots,
        rest_days_knots=rest_knots,
        n_obs=len(y),
        n_events=int(y.sum()),
        aic=aic,
        bic=bic,
        deviance=-2 * log_lik,
        n_params_effective=n_eff,
    )


def fit_mspem(
    survival_df: pd.DataFrame,
    ped_df: pd.DataFrame,
    config: Optional[MSPEMConfig] = None,
    wce_matrix: Optional[np.ndarray] = None,
    wce_col_names: Optional[list[str]] = None,
) -> MSPEMResult:
    """Fit a Marginal Structural Piecewise-Exponential Model.

    Steps: build selection dataset, fit P(plays|X), compute stabilized
    IPW weights, map to PED rows, fit weighted + unweighted PAMM+WCE.

    Args:
        survival_df: Survival DataFrame (played games, counting-process).
        ped_df: Piecewise-exponential DataFrame from convert_to_ped.
        config: MS-PEM configuration. Defaults to MSPEMConfig().
        wce_matrix: Optional WCE design matrix (aligned with ped_df rows).
        wce_col_names: Column names for WCE matrix.

    Returns:
        MSPEMResult with corrected/naive results, weights, diagnostics.
    """
    if config is None:
        config = MSPEMConfig()

    logger.info("=== Fitting MS-PEM ===")

    # Step 1: Build selection dataset
    ipw_cfg = IPWConfig(
        selection_covariates=config.selection_covariates,
        truncation_lower=config.truncation_lower,
        truncation_upper=config.truncation_upper,
        stabilized=config.stabilized,
    )
    logger.info("Step 1: Building selection dataset...")
    selection_df = build_selection_dataset(survival_df)

    # Step 2: Fit selection model
    logger.info("Step 2: Fitting selection model P(plays | X)...")
    sel_model, sel_coefs = fit_selection_model(selection_df, ipw_cfg)
    logger.info(f"Selection model coefficients:\n{sel_coefs.to_string()}")

    # Step 3: Compute stabilized IPW weights
    logger.info("Step 3: Computing IPW weights...")
    p_marginal = float(selection_df["played"].mean())
    logger.info(f"Marginal P(plays) from selection data: {p_marginal:.3f}")
    player_weights = compute_ipw_weights(survival_df, sel_model, ipw_cfg, p_marginal=p_marginal)

    # Step 4: Map weights to PED rows
    logger.info("Step 4: Mapping IPW weights to PED rows...")
    ped_weights = _map_ipw_to_ped(ped_df, survival_df, player_weights)
    weight_diag = _compute_weight_diagnostics(ped_weights)
    logger.info(
        f"PED weight distribution: mean={weight_diag['mean']:.3f}, "
        f"ESS={weight_diag['ess']:.0f}/{weight_diag['n_obs']} "
        f"({100 * weight_diag['ess_fraction']:.1f}%)"
    )

    # Step 5: Fit IPW-weighted PAMM+WCE (marginal structural model)
    logger.info("Step 5: Fitting IPW-weighted PAMM+WCE...")
    corrected = _fit_weighted_pamm(
        ped_df, config.pamm_config, wce_matrix, wce_col_names,
        freq_weights=ped_weights,
    )
    logger.info(
        f"MS-PEM (corrected): AIC={corrected.aic:.1f}, "
        f"eff_params={corrected.n_params_effective:.1f}"
    )

    # Step 6: Fit unweighted PAMM+WCE for comparison
    logger.info("Step 6: Fitting unweighted (naive) PAMM+WCE...")
    naive = _fit_weighted_pamm(
        ped_df, config.pamm_config, wce_matrix, wce_col_names,
        freq_weights=None,
    )
    logger.info(
        f"PAMM (naive): AIC={naive.aic:.1f}, "
        f"eff_params={naive.n_params_effective:.1f}"
    )

    logger.info("=== MS-PEM fitting complete ===")
    return MSPEMResult(
        corrected_result=corrected,
        naive_result=naive,
        ipw_weights=ped_weights,
        selection_model=sel_model,
        weight_diagnostics=weight_diag,
        config=config,
    )


def compare_naive_corrected(result: MSPEMResult) -> pd.DataFrame:
    """Compare naive (unweighted) vs MS-PEM (IPW-corrected) linear HRs.

    Args:
        result: Fitted MSPEMResult.

    Returns:
        DataFrame with naive/corrected HRs, coefficient shift, % change.
    """
    naive = result.naive_result
    corrected = result.corrected_result
    rows: list[dict] = []

    naive_info = naive.column_info.get("linear", {})
    corrected_info = corrected.column_info.get("linear", {})
    names = naive_info.get("names", [])

    for i, name in enumerate(names):
        naive_idx = naive_info["start"] + i
        corrected_idx = corrected_info["start"] + i

        coef_naive = naive.fit_result.params[naive_idx]
        coef_corrected = corrected.fit_result.params[corrected_idx]
        shift = coef_corrected - coef_naive
        pct = 100 * shift / abs(coef_naive) if coef_naive != 0 else 0.0

        rows.append({
            "Covariate": name,
            "HR (Naive)": np.exp(coef_naive),
            "HR (MS-PEM)": np.exp(coef_corrected),
            "Coef (Naive)": coef_naive,
            "Coef (MS-PEM)": coef_corrected,
            "Coef Shift": shift,
            "% Change": pct,
        })

    comparison = pd.DataFrame(rows)
    if len(comparison) > 0:
        comparison = comparison.set_index("Covariate")
    else:
        logger.warning("No linear covariates found in model; comparison table is empty.")

    logger.info(f"Naive vs MS-PEM comparison:\n{comparison.to_string()}")
    return comparison


def _extract_wce_coeffs(result: PAMMResult) -> Optional[np.ndarray]:
    """Extract WCE coefficients from a PAMMResult, or None if absent."""
    wce_info = result.column_info.get("wce")
    if wce_info is None:
        return None
    s, e = wce_info["start"], wce_info["end"]
    return result.fit_result.params[s:e]


def plot_naive_vs_mspem_weights(
    result: MSPEMResult,
    save_path: Optional[str] = None,
) -> None:
    """Side-by-side naive vs IPW-corrected WCE weight functions w(l)."""
    if save_path is None:
        save_path = f"{DEFAULT_FIG_DIR}/fig_mspem_weight_comparison"

    wce_cfg = result.config.wce_config
    naive_coeffs = _extract_wce_coeffs(result.naive_result)
    corrected_coeffs = _extract_wce_coeffs(result.corrected_result)

    if naive_coeffs is None or corrected_coeffs is None:
        logger.warning("WCE not present in one or both models; skipping weight plot.")
        return

    lag_grid_n, w_naive = extract_weight_function_smooth(naive_coeffs, wce_cfg, n_points=200)
    lag_grid_c, w_corrected = extract_weight_function_smooth(corrected_coeffs, wce_cfg, n_points=200)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)

    # Naive
    ax = axes[0]
    ax.plot(lag_grid_n, w_naive, color="steelblue", linewidth=2)
    ax.axhline(0, color="gray", linestyle="--", linewidth=0.8)
    ax.set_xlabel("Lag (Games)")
    ax.set_ylabel("Weight w(l)")
    ax.set_title("Naive (Unweighted)")

    # Corrected
    ax = axes[1]
    ax.plot(lag_grid_c, w_corrected, color="firebrick", linewidth=2)
    ax.axhline(0, color="gray", linestyle="--", linewidth=0.8)
    ax.set_xlabel("Lag (Games)")
    ax.set_title("MS-PEM (IPW-Corrected)")

    fig.suptitle("WCE Weight Function: Naive vs. Marginal Structural Model", fontsize=13)
    plt.tight_layout()
    _savefig(fig, save_path)
    plt.close(fig)


def plot_naive_vs_mspem_surface(
    result: MSPEMResult,
    save_path: Optional[str] = None,
) -> None:
    """Side-by-side naive vs IPW-corrected hazard surfaces (shared color scale)."""
    from .pamm import predict_hazard_surface

    if save_path is None:
        save_path = f"{DEFAULT_FIG_DIR}/fig_mspem_hazard_surface"

    naive = result.naive_result
    corrected = result.corrected_result

    cut_pts = naive.cut_points
    rest_grid = np.linspace(0, 7, 50)
    time_grid = np.linspace(cut_pts.min() + 1, cut_pts.max(), 50)

    h_naive = predict_hazard_surface(naive, rest_grid, time_grid)
    h_corrected = predict_hazard_surface(corrected, rest_grid, time_grid)

    # Shared color scale
    vmin = min(h_naive.min(), h_corrected.min())
    vmax = max(h_naive.max(), h_corrected.max())

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)

    for ax, hazard, title in [
        (axes[0], h_naive, "Naive (Unweighted)"),
        (axes[1], h_corrected, "MS-PEM (IPW-Corrected)"),
    ]:
        cs = ax.contourf(
            rest_grid, time_grid, hazard,
            levels=20, cmap="YlOrRd", vmin=vmin, vmax=vmax,
        )
        plt.colorbar(cs, ax=ax, label="Hazard Rate")
        ax.set_xlabel("Rest Days Since Last Game")
        ax.set_ylabel("Cumulative Minutes Played")
        ax.set_title(title)

    fig.suptitle("Hazard Surface: Naive vs. Marginal Structural Model", fontsize=13)
    plt.tight_layout()
    _savefig(fig, save_path)
    plt.close(fig)
