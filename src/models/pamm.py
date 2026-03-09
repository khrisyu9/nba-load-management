"""Piecewise-Additive Mixed Model (PAMM) for NBA injury hazard estimation.

Fits a Poisson GLM with log-link on piecewise-exponential data (PED),
using B-spline bases for smooth baseline hazard, smooth rest-days effect,
and a tensor product interaction (rest_days × cumulative_time).

Penalty: Differential ridge via GLM.fit_regularized(L1_wt=0.0).

References:
    Bender et al. (2024) — PAMM + WCE for sports injury modeling
    Bender & Scheipl (2018) — Piecewise exponential additive mixed models
"""

import logging
from dataclasses import dataclass, field
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.model_selection import GroupKFold

from .ped import BSplineBasisConfig, build_bspline_basis, build_tensor_product_basis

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
class PAMMConfig:
    """Configuration for PAMM model.

    Args:
        baseline_basis: B-spline config for baseline hazard over cumulative time.
        rest_days_basis: B-spline config for smooth rest_days effect.
        interaction_basis: B-spline config for rest_days × time tensor product.
        ridge_alpha: Ridge penalty strength. None = CV-selected.
        n_cv_folds: Number of cross-validation folds for penalty selection.
        alpha_grid: Grid of alpha values for CV search.
    """
    baseline_basis: BSplineBasisConfig = field(
        default_factory=lambda: BSplineBasisConfig(n_knots=6, degree=3)
    )
    rest_days_basis: BSplineBasisConfig = field(
        default_factory=lambda: BSplineBasisConfig(n_knots=4, degree=3)
    )
    interaction_basis: BSplineBasisConfig = field(
        default_factory=lambda: BSplineBasisConfig(n_knots=2, degree=3)
    )
    ridge_alpha: Optional[float] = None
    n_cv_folds: int = 5
    alpha_grid: tuple[float, ...] = (0.001, 0.01, 0.1, 1.0, 10.0)


# Linear covariates (no spline transformation)
PAMM_LINEAR_COVARIATES = [
    "age", "bmi", "is_home",
    "tier_High-Usage Star", "tier_Starting Role Player", "tier_Rotation Player",
]


@dataclass
class PAMMResult:
    """Container for fitted PAMM results."""
    model: sm.GLM
    fit_result: sm.regression.linear_model.RegressionResultsWrapper
    config: PAMMConfig
    column_info: dict
    cut_points: np.ndarray
    baseline_knots: np.ndarray
    rest_days_knots: np.ndarray
    n_obs: int
    n_events: int
    aic: float
    bic: float
    deviance: float
    n_params_effective: float


def build_pamm_design_matrix(
    ped_df: pd.DataFrame,
    config: PAMMConfig,
) -> tuple[np.ndarray, dict]:
    """Build full PAMM design matrix from PED data.

    Components:
    1. Baseline hazard B-splines on ped_time (interval midpoint)
    2. Linear covariates (age, bmi, is_home, tier dummies)
    3. Rest_days smooth B-splines
    4. Tensor product: rest_days × ped_time interaction

    Args:
        ped_df: Piecewise-exponential DataFrame from convert_to_ped.
        config: PAMM configuration.

    Returns:
        Tuple of (X, column_info) where column_info maps group names
        to column index ranges.
    """
    t = ped_df["ped_time"].values
    t_range = (t.min(), t.max())

    # 1. Baseline hazard splines
    baseline_basis, baseline_knots = build_bspline_basis(
        t, t_range, config.baseline_basis
    )
    n_baseline = baseline_basis.shape[1]

    # 2. Linear covariates
    available_linear = [c for c in PAMM_LINEAR_COVARIATES if c in ped_df.columns]
    linear_matrix = ped_df[available_linear].values.astype(float)
    n_linear = linear_matrix.shape[1]

    # 3. Rest_days smooth
    rest_days = ped_df["rest_days"].values.astype(float)
    rd_range = (rest_days.min(), max(rest_days.max(), 1.0))
    rest_basis, rest_knots = build_bspline_basis(
        rest_days, rd_range, config.rest_days_basis
    )
    n_rest = rest_basis.shape[1]

    # 4. Tensor product: rest_days × ped_time interaction
    # Use coarser bases for interaction to limit parameters
    t_interaction_basis, _ = build_bspline_basis(
        t, t_range, config.interaction_basis
    )
    rd_interaction_basis, _ = build_bspline_basis(
        rest_days, rd_range, config.interaction_basis
    )
    tensor_basis = build_tensor_product_basis(
        t_interaction_basis, rd_interaction_basis
    )
    n_tensor = tensor_basis.shape[1]

    # Concatenate
    X = np.hstack([baseline_basis, linear_matrix, rest_basis, tensor_basis])

    # Column info for differential penalty
    col = 0
    column_info = {
        "baseline": {
            "start": col, "end": col + n_baseline,
            "names": [f"bs_t_{i}" for i in range(n_baseline)],
            "knots": baseline_knots,
        },
    }
    col += n_baseline

    column_info["linear"] = {
        "start": col, "end": col + n_linear,
        "names": available_linear,
    }
    col += n_linear

    column_info["rest_days"] = {
        "start": col, "end": col + n_rest,
        "names": [f"bs_rd_{i}" for i in range(n_rest)],
        "knots": rest_knots,
    }
    col += n_rest

    column_info["interaction"] = {
        "start": col, "end": col + n_tensor,
        "names": [f"tensor_{i}" for i in range(n_tensor)],
    }

    total = n_baseline + n_linear + n_rest + n_tensor
    logger.info(
        f"PAMM design matrix: {X.shape[0]} × {total} "
        f"(baseline={n_baseline}, linear={n_linear}, "
        f"rest_days={n_rest}, tensor={n_tensor})"
    )
    return X, column_info


def _build_penalty_vector(column_info: dict, alpha: float) -> np.ndarray:
    """Build differential ridge penalty vector.

    Linear covariates get light penalty, B-splines moderate, tensor heavy.

    Args:
        column_info: Column group metadata from build_pamm_design_matrix.
        alpha: Base penalty strength.

    Returns:
        Penalty vector (one per column).
    """
    total_cols = max(
        info["end"] for info in column_info.values()
    )
    penalty = np.zeros(total_cols)

    for group, info in column_info.items():
        s, e = info["start"], info["end"]
        if group == "linear":
            penalty[s:e] = alpha * 0.1       # light
        elif group == "baseline":
            penalty[s:e] = alpha * 1.0        # moderate
        elif group == "rest_days":
            penalty[s:e] = alpha * 1.0        # moderate
        elif group == "interaction":
            penalty[s:e] = alpha * 5.0        # heavy
        elif group == "wce":
            penalty[s:e] = alpha * 3.0        # moderate-heavy

    return penalty


def select_ridge_alpha(
    X: np.ndarray,
    y: np.ndarray,
    offset: np.ndarray,
    groups: np.ndarray,
    column_info: dict,
    config: PAMMConfig,
) -> float:
    """Select ridge penalty via player-grouped cross-validation.

    Minimizes mean Poisson deviance across folds.

    Args:
        X: Design matrix.
        y: Response (ped_event).
        offset: Log-exposure offset.
        groups: Player IDs for grouped CV.
        column_info: Column group metadata.
        config: PAMM configuration.

    Returns:
        Best alpha value.
    """
    gkf = GroupKFold(n_splits=config.n_cv_folds)
    alpha_scores = {}

    for alpha in config.alpha_grid:
        penalty = _build_penalty_vector(column_info, alpha)
        fold_deviances = []

        for train_idx, val_idx in gkf.split(X, y, groups):
            X_tr, X_val = X[train_idx], X[val_idx]
            y_tr, y_val = y[train_idx], y[val_idx]
            off_tr, off_val = offset[train_idx], offset[val_idx]

            try:
                model = sm.GLM(
                    y_tr, X_tr,
                    family=sm.families.Poisson(),
                    offset=off_tr,
                )
                result = model.fit_regularized(
                    alpha=penalty, L1_wt=0.0, maxiter=100, cnvrg_tol=1e-6,
                    start_params=np.zeros(X_tr.shape[1]),
                )

                # Poisson deviance on validation
                mu_val = np.exp(X_val @ result.params + off_val)
                mu_val = np.clip(mu_val, 1e-10, None)
                deviance = 2.0 * np.sum(
                    y_val * np.log(np.maximum(y_val, 1e-10) / mu_val)
                    - (y_val - mu_val)
                )
                fold_deviances.append(deviance)
            except Exception as e:
                logger.warning(f"CV fold failed for alpha={alpha}: {e}")
                fold_deviances.append(np.inf)

        mean_dev = np.mean(fold_deviances)
        alpha_scores[alpha] = mean_dev
        logger.info(f"  alpha={alpha:.4f}: mean deviance={mean_dev:.2f}")

    best_alpha = min(alpha_scores, key=alpha_scores.get)
    logger.info(f"Best ridge alpha: {best_alpha} (deviance={alpha_scores[best_alpha]:.2f})")
    return best_alpha


def fit_pamm(
    ped_df: pd.DataFrame,
    config: Optional[PAMMConfig] = None,
    wce_matrix: Optional[np.ndarray] = None,
    wce_col_names: Optional[list[str]] = None,
) -> PAMMResult:
    """Fit PAMM model on PED data.

    Args:
        ped_df: Piecewise-exponential DataFrame.
        config: PAMM configuration. Defaults to PAMMConfig().
        wce_matrix: Optional WCE design matrix columns to append.
        wce_col_names: Column names for WCE matrix.

    Returns:
        PAMMResult with fitted model and metadata.
    """
    if config is None:
        config = PAMMConfig()

    y = ped_df["ped_event"].values.astype(float)
    offset = ped_df["offset"].values
    groups = ped_df["player_id"].values

    # Build design matrix
    X, column_info = build_pamm_design_matrix(ped_df, config)

    # Append WCE columns if provided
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
        logger.info(f"Appended {n_wce} WCE columns to design matrix")

    # Select penalty
    if config.ridge_alpha is None:
        logger.info("Selecting ridge alpha via grouped CV...")
        alpha = select_ridge_alpha(X, y, offset, groups, column_info, config)
    else:
        alpha = config.ridge_alpha

    penalty = _build_penalty_vector(column_info, alpha)

    # Fit final model
    start_params = np.zeros(X.shape[1])
    model = sm.GLM(y, X, family=sm.families.Poisson(), offset=offset)
    fit_result = model.fit_regularized(
        alpha=penalty, L1_wt=0.0, maxiter=200, cnvrg_tol=1e-8,
        start_params=start_params,
    )

    # Compute AIC/BIC manually for regularized model
    mu = np.exp(X @ fit_result.params + offset)
    mu = np.clip(mu, 1e-10, None)
    log_lik = np.sum(y * np.log(mu) - mu)

    # Effective parameters via trace trick (avoids n×n hat matrix)
    # trace(H) = trace(X(X'X + λI)^{-1}X') = trace((X'X + λI)^{-1} X'X)
    try:
        XtX = X.T @ X
        penalty_diag = np.diag(penalty * len(y))
        n_eff = float(np.trace(np.linalg.solve(XtX + penalty_diag, XtX)))
    except np.linalg.LinAlgError:
        n_eff = X.shape[1]  # fallback

    aic = -2 * log_lik + 2 * n_eff
    bic = -2 * log_lik + np.log(len(y)) * n_eff
    deviance = -2 * log_lik

    # Extract baseline knots
    baseline_knots = column_info["baseline"].get("knots", np.array([]))
    rest_knots = column_info["rest_days"].get("knots", np.array([]))

    result = PAMMResult(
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
        deviance=deviance,
        n_params_effective=n_eff,
    )

    logger.info(
        f"PAMM fitted: {result.n_obs} obs, {result.n_events} events, "
        f"AIC={aic:.1f}, BIC={bic:.1f}, "
        f"effective params={n_eff:.1f}/{X.shape[1]}"
    )
    return result


def predict_hazard_surface(
    result: PAMMResult,
    rest_days_grid: np.ndarray,
    time_grid: np.ndarray,
    reference_covariates: Optional[dict] = None,
) -> np.ndarray:
    """Predict hazard on a 2D grid of rest_days × cumulative_time.

    All linear covariates are held at reference values (mean or 0).

    Args:
        result: Fitted PAMMResult.
        rest_days_grid: 1D array of rest_days values.
        time_grid: 1D array of cumulative time values.
        reference_covariates: Dict of covariate name → value. Defaults to 0.

    Returns:
        2D array (len(time_grid), len(rest_days_grid)) of hazard rates.
    """
    if reference_covariates is None:
        reference_covariates = {}

    config = result.config
    col_info = result.column_info
    params = result.fit_result.params

    n_rd = len(rest_days_grid)
    n_t = len(time_grid)

    # Create meshgrid
    T, RD = np.meshgrid(time_grid, rest_days_grid, indexing="ij")
    t_flat = T.ravel()
    rd_flat = RD.ravel()
    n_pts = len(t_flat)

    # Build prediction design matrix
    # Use original model cut_points range to ensure valid B-spline domain
    # even when time_grid or rest_days_grid contains a single value
    cut_pts = result.cut_points
    t_range = (cut_pts.min(), cut_pts.max())
    rd_range = (0.0, max(rest_days_grid.max(), 10.0))

    # Baseline splines
    bl_basis, _ = build_bspline_basis(t_flat, t_range, config.baseline_basis)

    # Linear covariates (at reference values)
    linear_names = col_info["linear"]["names"]
    linear_vals = np.zeros((n_pts, len(linear_names)))
    for i, name in enumerate(linear_names):
        linear_vals[:, i] = reference_covariates.get(name, 0.0)

    # Rest_days splines
    rest_basis, _ = build_bspline_basis(rd_flat, rd_range, config.rest_days_basis)

    # Tensor product
    t_int_basis, _ = build_bspline_basis(t_flat, t_range, config.interaction_basis)
    rd_int_basis, _ = build_bspline_basis(rd_flat, rd_range, config.interaction_basis)
    tensor = build_tensor_product_basis(t_int_basis, rd_int_basis)

    X_pred = np.hstack([bl_basis, linear_vals, rest_basis, tensor])

    # Handle WCE columns: set to 0 (or mean effect) for surface prediction
    if "wce" in col_info:
        n_wce = col_info["wce"]["end"] - col_info["wce"]["start"]
        wce_placeholder = np.zeros((n_pts, n_wce))
        X_pred = np.hstack([X_pred, wce_placeholder])

    # Predict log-hazard (no offset for rate prediction)
    log_hazard = X_pred @ params
    hazard = np.exp(log_hazard).reshape(n_t, n_rd)

    return hazard


def plot_baseline_hazard(
    result: PAMMResult,
    save_path: Optional[str] = None,
) -> None:
    """Plot smooth baseline hazard with confidence interval.

    Args:
        result: Fitted PAMMResult.
        save_path: Path for saving figure.
    """
    if save_path is None:
        save_path = f"{DEFAULT_FIG_DIR}/fig_pamm_baseline_hazard"

    config = result.config
    col_info = result.column_info
    params = result.fit_result.params

    # Evaluate baseline over time grid
    cut_pts = result.cut_points
    t_grid = np.linspace(cut_pts.min(), cut_pts.max(), 200)
    t_range = (cut_pts.min(), cut_pts.max())

    bl_basis, _ = build_bspline_basis(t_grid, t_range, config.baseline_basis)

    bl_start = col_info["baseline"]["start"]
    bl_end = col_info["baseline"]["end"]
    bl_params = params[bl_start:bl_end]

    log_h0 = bl_basis @ bl_params
    h0 = np.exp(log_h0)

    # CI via delta method (approximate)
    # Var(log h0) = B @ Var(beta_bl) @ B'
    try:
        # Use sandwich covariance if available
        cov_full = result.fit_result.cov_params()
        cov_bl = cov_full[bl_start:bl_end, bl_start:bl_end]
        se_log = np.sqrt(np.sum((bl_basis @ cov_bl) * bl_basis, axis=1))
        ci_lower = np.exp(log_h0 - 1.96 * se_log)
        ci_upper = np.exp(log_h0 + 1.96 * se_log)
        has_ci = True
    except Exception:
        has_ci = False

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(t_grid, h0, color="steelblue", linewidth=2, label="Baseline hazard")
    if has_ci:
        ax.fill_between(
            t_grid, ci_lower, ci_upper,
            alpha=0.2, color="steelblue", label="95% CI"
        )
    ax.set_xlabel("Cumulative Minutes Played")
    ax.set_ylabel("Baseline Hazard Rate")
    ax.set_title("PAMM Baseline Hazard")
    ax.legend()

    plt.tight_layout()
    _savefig(fig, save_path)
    plt.close(fig)


def plot_rest_days_effect(
    result: PAMMResult,
    save_path: Optional[str] = None,
) -> None:
    """Plot smooth rest_days effect.

    Args:
        result: Fitted PAMMResult.
        save_path: Path for saving figure.
    """
    if save_path is None:
        save_path = f"{DEFAULT_FIG_DIR}/fig_pamm_rest_days"

    config = result.config
    col_info = result.column_info
    params = result.fit_result.params

    rd_grid = np.linspace(0, 10, 200)
    rd_range = (0, max(10, 1.0))

    rd_basis, _ = build_bspline_basis(rd_grid, rd_range, config.rest_days_basis)

    rd_start = col_info["rest_days"]["start"]
    rd_end = col_info["rest_days"]["end"]
    rd_params = params[rd_start:rd_end]

    log_effect = rd_basis @ rd_params

    # CI
    try:
        cov_full = result.fit_result.cov_params()
        cov_rd = cov_full[rd_start:rd_end, rd_start:rd_end]
        se = np.sqrt(np.sum((rd_basis @ cov_rd) * rd_basis, axis=1))
        ci_lower = log_effect - 1.96 * se
        ci_upper = log_effect + 1.96 * se
        has_ci = True
    except Exception:
        has_ci = False

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(rd_grid, log_effect, color="darkorange", linewidth=2, label="Rest days effect")
    if has_ci:
        ax.fill_between(
            rd_grid, ci_lower, ci_upper,
            alpha=0.2, color="darkorange", label="95% CI"
        )
    ax.axhline(0, color="gray", linestyle="--", linewidth=0.8)
    ax.set_xlabel("Rest Days Since Last Game")
    ax.set_ylabel("Log Hazard Ratio (vs. reference)")
    ax.set_title("PAMM: Non-linear Rest Days Effect on Injury Hazard")
    ax.legend()

    plt.tight_layout()
    _savefig(fig, save_path)
    plt.close(fig)


def plot_hazard_surface(
    result: PAMMResult,
    save_path: Optional[str] = None,
) -> None:
    """Plot the key hazard surface: rest_days × cumulative load interaction.

    This is Figure 4 — the main deliverable of the paper.

    Args:
        result: Fitted PAMMResult.
        save_path: Path for saving figure.
    """
    if save_path is None:
        save_path = f"{DEFAULT_FIG_DIR}/fig_pamm_hazard_surface"

    cut_pts = result.cut_points
    rest_grid = np.linspace(0, 7, 50)
    time_grid = np.linspace(cut_pts.min() + 1, cut_pts.max(), 50)

    hazard = predict_hazard_surface(result, rest_grid, time_grid)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Contour plot
    ax = axes[0]
    cs = ax.contourf(
        rest_grid, time_grid, hazard,
        levels=20, cmap="YlOrRd"
    )
    plt.colorbar(cs, ax=ax, label="Hazard Rate")
    ax.set_xlabel("Rest Days Since Last Game")
    ax.set_ylabel("Cumulative Minutes Played")
    ax.set_title("Injury Hazard Surface")

    # Slices at fixed rest days
    ax2 = axes[1]
    rest_slices = [0, 1, 2, 3, 5]
    colors = plt.cm.viridis(np.linspace(0, 1, len(rest_slices)))
    for rd, color in zip(rest_slices, colors):
        rd_idx = np.argmin(np.abs(rest_grid - rd))
        ax2.plot(
            time_grid, hazard[:, rd_idx],
            color=color, linewidth=1.5,
            label=f"{rd} rest days"
        )
    ax2.set_xlabel("Cumulative Minutes Played")
    ax2.set_ylabel("Hazard Rate")
    ax2.set_title("Hazard by Rest Days (Slices)")
    ax2.legend(fontsize=9)

    plt.suptitle("Figure 4: Rest × Cumulative Load Interaction", fontsize=13)
    plt.tight_layout()
    _savefig(fig, save_path)
    plt.close(fig)


def format_pamm_table(result: PAMMResult) -> pd.DataFrame:
    """Format PAMM coefficients as publication-ready table.

    Args:
        result: Fitted PAMMResult.

    Returns:
        DataFrame with coefficient, SE, HR (for linear terms), and group labels.
    """
    params = result.fit_result.params
    col_info = result.column_info

    rows = []
    for group, info in col_info.items():
        for i, name in enumerate(info["names"]):
            idx = info["start"] + i
            coef = params[idx]

            # Try to get SE
            try:
                cov = result.fit_result.cov_params()
                se = np.sqrt(cov[idx, idx])
                z = coef / se if se > 0 else 0
                from scipy import stats
                p_val = 2 * (1 - stats.norm.cdf(abs(z)))
            except Exception:
                se = np.nan
                p_val = np.nan

            row = {
                "Group": group,
                "Term": name,
                "Coefficient": coef,
                "SE": se,
                "p-value": p_val,
            }

            # HR only for linear covariates
            if group == "linear":
                row["HR"] = np.exp(coef)
                row["HR 95% CI Lower"] = np.exp(coef - 1.96 * se) if not np.isnan(se) else np.nan
                row["HR 95% CI Upper"] = np.exp(coef + 1.96 * se) if not np.isnan(se) else np.nan

            rows.append(row)

    table = pd.DataFrame(rows)
    return table
