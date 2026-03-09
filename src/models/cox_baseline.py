"""Cox proportional hazards baseline model for NBA injury analysis.

Fits two complementary models:
1. CoxTimeVaryingFitter on full counting-process data (correct for time-varying covariates)
2. CoxPHFitter on first-event data (for Schoenfeld residual diagnostics)

This baseline establishes the reference that every reviewer expects before
presenting the PAMM + WCE model in Week 6.
"""

import logging
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, CoxTimeVaryingFitter
from lifelines.statistics import proportional_hazard_test

logger = logging.getLogger(__name__)

# Default output directory for paper figures
DEFAULT_FIG_DIR = "papers/figures"


def _savefig(fig: plt.Figure, save_path: str, dpi: int = 300) -> None:
    """Save figure as both PNG and PDF for paper preparation.

    Args:
        fig: Matplotlib figure to save.
        save_path: Base path (with or without extension). Saves .png and .pdf.
        dpi: Resolution for PNG output.
    """
    p = Path(save_path)
    p.parent.mkdir(parents=True, exist_ok=True)

    # Normalize to stem (remove extension if present)
    stem = p.parent / p.stem

    png_path = stem.with_suffix(".png")
    pdf_path = stem.with_suffix(".pdf")

    fig.savefig(png_path, dpi=dpi, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    logger.info(f"Figure saved: {png_path} + {pdf_path}")


# Reference categories (dropped in dummy encoding)
GAP_TYPE_REF = "B2B"
WORKLOAD_TIER_REF = "Low-Minutes Reserve"
SEASON_PHASE_REF = "early"

# Model covariates (after dummy encoding)
CONTINUOUS_COVARIATES = [
    "age",
    "bmi",
    "recent_load_7d",
    "consecutive_games",
]

BINARY_COVARIATES = [
    "is_home",
    "is_b2b",
]

# Dummy columns created by prepare_covariates()
DUMMY_COVARIATES = [
    "gap_short",
    "gap_normal",
    "gap_extended",
    "tier_High-Usage Star",
    "tier_Starting Role Player",
    "tier_Rotation Player",
    "phase_mid",
    "phase_late",
]

ALL_COVARIATES = CONTINUOUS_COVARIATES + BINARY_COVARIATES + DUMMY_COVARIATES


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------

def load_survival_data(
    path: str = "data/processed/survival_data_2022_25.parquet",
) -> pd.DataFrame:
    """Load survival dataset and set correct dtypes.

    Args:
        path: Path to parquet file.

    Returns:
        DataFrame with correct dtypes.
    """
    df = pd.read_parquet(path)
    df["game_date"] = pd.to_datetime(df["game_date"])
    df["event"] = df["event"].astype(int)
    df["player_id"] = df["player_id"].astype(int)
    logger.info(f"Loaded {len(df)} rows, {df['event'].sum()} events")
    return df


def prepare_covariates(df: pd.DataFrame) -> pd.DataFrame:
    """Encode categoricals and handle missing values for Cox model.

    Creates dummy variables with reference categories:
    - gap_type: B2B (reference)
    - workload_tier: Low-Minutes Reserve (reference)
    - season_phase: early (reference)

    Args:
        df: Raw survival DataFrame.

    Returns:
        DataFrame with model-ready covariates.
    """
    df = df.copy()

    # Handle missing age: median imputation
    age_median = df["age"].median()
    n_missing_age = df["age"].isna().sum()
    if n_missing_age > 0:
        df["age"] = df["age"].fillna(age_median)
        logger.info(f"Imputed {n_missing_age} missing age values with median={age_median:.1f}")

    # Handle missing BMI: median imputation
    bmi_median = df["bmi"].median()
    n_missing = df["bmi"].isna().sum()
    if n_missing > 0:
        df["bmi"] = df["bmi"].fillna(bmi_median)
        logger.info(f"Imputed {n_missing} missing BMI values with median={bmi_median:.1f}")

    # Dummy encode gap_type (reference: B2B)
    df["gap_short"] = (df["gap_type"] == "short").astype(int)
    df["gap_normal"] = (df["gap_type"] == "normal").astype(int)
    df["gap_extended"] = (df["gap_type"] == "extended").astype(int)

    # Dummy encode workload_tier (reference: Low-Minutes Reserve)
    df["tier_High-Usage Star"] = (df["workload_tier"] == "High-Usage Star").astype(int)
    df["tier_Starting Role Player"] = (df["workload_tier"] == "Starting Role Player").astype(int)
    df["tier_Rotation Player"] = (df["workload_tier"] == "Rotation Player").astype(int)

    # Dummy encode season_phase (reference: early)
    df["phase_mid"] = (df["season_phase"] == "mid").astype(int)
    df["phase_late"] = (df["season_phase"] == "late").astype(int)

    # Verify no missing in model covariates
    missing = df[ALL_COVARIATES].isna().sum()
    if missing.any():
        logger.warning(f"Missing values in covariates:\n{missing[missing > 0]}")

    return df


def prepare_first_event_data(df: pd.DataFrame) -> pd.DataFrame:
    """Collapse counting-process data to one row per player for CoxPHFitter.

    Takes the first event per player (or last observation if censored).
    Duration = t_stop of the event/censoring row.

    Args:
        df: Full counting-process DataFrame with covariates prepared.

    Returns:
        One-row-per-player DataFrame with duration and event columns.
    """
    records = []
    for pid, group in df.groupby("player_id"):
        group = group.sort_values("t_stop")
        event_rows = group[group["event"] == 1]

        if len(event_rows) > 0:
            # First event
            row = event_rows.iloc[0].copy()
            row["duration"] = row["t_stop"]
            row["event"] = 1
        else:
            # Censored: last observation
            row = group.iloc[-1].copy()
            row["duration"] = row["t_stop"]
            row["event"] = 0

        records.append(row)

    df_first = pd.DataFrame(records).reset_index(drop=True)

    n_events = df_first["event"].sum()
    logger.info(
        f"First-event data: {len(df_first)} players, "
        f"{n_events} events, {len(df_first) - n_events} censored"
    )
    return df_first


# ---------------------------------------------------------------------------
# Model fitting
# ---------------------------------------------------------------------------

def fit_cox_tv(
    df: pd.DataFrame,
    covariate_cols: Optional[list[str]] = None,
) -> CoxTimeVaryingFitter:
    """Fit CoxTimeVaryingFitter on full counting-process data.

    Args:
        df: Prepared counting-process DataFrame.
        covariate_cols: Covariates to include. Defaults to ALL_COVARIATES.

    Returns:
        Fitted CoxTimeVaryingFitter.
    """
    if covariate_cols is None:
        covariate_cols = ALL_COVARIATES

    cols = ["player_id", "t_start", "t_stop", "event"] + covariate_cols
    model_df = df[cols].copy()

    # Drop rows with any missing covariates
    n_before = len(model_df)
    model_df = model_df.dropna(subset=covariate_cols)
    if len(model_df) < n_before:
        logger.warning(f"Dropped {n_before - len(model_df)} rows with missing covariates")

    ctv = CoxTimeVaryingFitter(penalizer=0.01)
    ctv.fit(
        model_df,
        id_col="player_id",
        event_col="event",
        start_col="t_start",
        stop_col="t_stop",
    )

    logger.info(f"CoxTimeVaryingFitter fitted: {len(covariate_cols)} covariates")
    return ctv


def fit_cox_ph(
    df_first: pd.DataFrame,
    covariate_cols: Optional[list[str]] = None,
) -> CoxPHFitter:
    """Fit CoxPHFitter on first-event data with robust clustered SE.

    Args:
        df_first: One-row-per-player DataFrame from prepare_first_event_data().
        covariate_cols: Covariates to include. Defaults to ALL_COVARIATES.

    Returns:
        Fitted CoxPHFitter.
    """
    if covariate_cols is None:
        covariate_cols = ALL_COVARIATES

    cols = ["player_id", "duration", "event"] + covariate_cols
    model_df = df_first[cols].copy()

    # Drop rows with missing covariates
    n_before = len(model_df)
    model_df = model_df.dropna(subset=covariate_cols)
    if len(model_df) < n_before:
        logger.warning(f"Dropped {n_before - len(model_df)} rows with missing covariates")

    cph = CoxPHFitter(penalizer=0.01)
    cph.fit(
        model_df,
        duration_col="duration",
        event_col="event",
        cluster_col="player_id",
        robust=True,
    )

    logger.info(f"CoxPHFitter fitted: {len(covariate_cols)} covariates, robust SE")
    return cph


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------

def check_ph_assumption(
    cph: CoxPHFitter,
    df_first: pd.DataFrame,
) -> pd.DataFrame:
    """Run proportional hazards test using Schoenfeld residuals.

    Args:
        cph: Fitted CoxPHFitter.
        df_first: First-event DataFrame used for fitting.

    Returns:
        DataFrame with test statistics and p-values per covariate.
    """
    cols = ["player_id", "duration", "event"] + list(cph.params_.index)
    test_df = df_first[cols].dropna()

    results = proportional_hazard_test(cph, test_df, time_transform="rank")
    logger.info(f"PH test results:\n{results.summary}")

    # Flag violators at alpha=0.05
    violators = results.summary[results.summary["p"] < 0.05]
    if len(violators) > 0:
        logger.warning(f"PH assumption violated for: {list(violators.index.get_level_values(0))}")
    else:
        logger.info("PH assumption holds for all covariates at alpha=0.05")

    return results.summary


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def plot_forest(
    cph: CoxPHFitter,
    save_path: Optional[str] = None,
) -> None:
    """Create forest plot of hazard ratios with 95% CI.

    Args:
        cph: Fitted CoxPHFitter (or CoxTimeVaryingFitter).
        save_path: Path to save the figure (PNG+PDF). Defaults to papers/figures/.
    """
    if save_path is None:
        save_path = f"{DEFAULT_FIG_DIR}/fig_cox_forest.png"

    fig, ax = plt.subplots(figsize=(8, 6))

    # Get summary with HR
    summary = cph.summary
    hr = np.exp(summary["coef"])
    ci_lower = np.exp(summary["coef lower 95%"])
    ci_upper = np.exp(summary["coef upper 95%"])
    p_values = summary["p"]

    covariates = summary.index.tolist()
    y_pos = range(len(covariates))

    # Plot
    ax.errorbar(
        hr, y_pos,
        xerr=[hr - ci_lower, ci_upper - hr],
        fmt="o", color="steelblue", capsize=4, markersize=6,
    )
    ax.axvline(x=1.0, color="gray", linestyle="--", linewidth=0.8)
    ax.set_yticks(list(y_pos))

    # Add significance markers
    labels = []
    for i, cov in enumerate(covariates):
        sig = ""
        if p_values.iloc[i] < 0.001:
            sig = " ***"
        elif p_values.iloc[i] < 0.01:
            sig = " **"
        elif p_values.iloc[i] < 0.05:
            sig = " *"
        labels.append(f"{cov}{sig}")

    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("Hazard Ratio (95% CI)")
    ax.set_title("Cox PH Model — Hazard Ratios for Injury Risk")
    ax.invert_yaxis()

    plt.tight_layout()
    _savefig(fig, save_path)
    plt.close(fig)


def plot_schoenfeld(
    cph: CoxPHFitter,
    df_first: pd.DataFrame,
    save_path: Optional[str] = None,
) -> None:
    """Plot partial effects for key covariates.

    Args:
        cph: Fitted CoxPHFitter.
        df_first: First-event DataFrame.
        save_path: Path to save the figure (PNG+PDF). Defaults to papers/figures/.
    """
    if save_path is None:
        save_path = f"{DEFAULT_FIG_DIR}/fig_cox_partial_effects.png"

    cols = ["player_id", "duration", "event"] + list(cph.params_.index)
    test_df = df_first[cols].dropna()

    # Select covariates of interest
    key_covariates = [
        c for c in ["gap_short", "gap_extended", "recent_load_7d", "age"]
        if c in cph.params_.index
    ]

    if not key_covariates:
        logger.warning("No key covariates found for partial effects plot")
        return

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.ravel()

    for i, cov in enumerate(key_covariates[:4]):
        ax = axes[i]
        cph.plot_partial_effects_on_outcome(
            cov,
            values=[test_df[cov].quantile(0.25), test_df[cov].median(), test_df[cov].quantile(0.75)],
            ax=ax,
        )
        ax.set_title(f"Partial effect: {cov}")

    # Hide unused axes
    for j in range(len(key_covariates), 4):
        axes[j].set_visible(False)

    plt.suptitle("Partial Effects on Survival", fontsize=14)
    plt.tight_layout()
    _savefig(fig, save_path)
    plt.close(fig)


def plot_martingale_functional_form(
    cph: CoxPHFitter,
    df_first: pd.DataFrame,
    covariate: str,
    save_path: Optional[str] = None,
) -> None:
    """Plot martingale residuals vs a continuous covariate to check functional form.

    Args:
        cph: Fitted CoxPHFitter.
        df_first: First-event DataFrame.
        covariate: Name of the continuous covariate.
        save_path: Path to save figure. Auto-generated if None.
    """
    if save_path is None:
        save_path = f"{DEFAULT_FIG_DIR}/fig_cox_martingale_{covariate}.png"

    cols = ["player_id", "duration", "event"] + list(cph.params_.index)
    test_df = df_first[cols].dropna()

    # Compute martingale residuals
    # Martingale = event_i - cumulative_hazard_i(t_i)
    expected = cph.predict_cumulative_hazard(test_df).iloc[-1].values
    observed = test_df["event"].values
    martingale = observed - expected

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(test_df[covariate].values, martingale, alpha=0.3, s=10, color="steelblue")

    # Add LOWESS smooth
    try:
        from statsmodels.nonparametric.smoothers_lowess import lowess
        smoothed = lowess(martingale, test_df[covariate].values, frac=0.3)
        ax.plot(smoothed[:, 0], smoothed[:, 1], color="red", linewidth=2, label="LOWESS")
        ax.legend()
    except ImportError:
        logger.warning("statsmodels not available; skipping LOWESS smooth")

    ax.axhline(y=0, color="gray", linestyle="--", linewidth=0.8)
    ax.set_xlabel(covariate)
    ax.set_ylabel("Martingale Residual")
    ax.set_title(f"Functional Form Check: {covariate}")

    plt.tight_layout()
    _savefig(fig, save_path)
    plt.close(fig)


def format_hr_table(model) -> pd.DataFrame:
    """Format model summary as a publication-ready HR table.

    Args:
        model: Fitted CoxPHFitter or CoxTimeVaryingFitter.

    Returns:
        DataFrame with HR, 95% CI, and p-value columns.
    """
    s = model.summary.copy()
    hr_table = pd.DataFrame({
        "HR": np.exp(s["coef"]),
        "95% CI Lower": np.exp(s["coef lower 95%"]),
        "95% CI Upper": np.exp(s["coef upper 95%"]),
        "p-value": s["p"],
    })

    # Format CI string
    hr_table["95% CI"] = hr_table.apply(
        lambda r: f"({r['95% CI Lower']:.3f}, {r['95% CI Upper']:.3f})", axis=1
    )

    # Significance stars
    hr_table["Sig"] = hr_table["p-value"].apply(
        lambda p: "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else ""))
    )

    return hr_table[["HR", "95% CI", "p-value", "Sig"]]


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def run_cox_baseline(
    data_path: str = "data/processed/survival_data_2024_25.parquet",
    fig_dir: str = DEFAULT_FIG_DIR,
) -> dict:
    """Run full Cox PH baseline analysis.

    Args:
        data_path: Path to survival data parquet.
        fig_dir: Directory for saving figures.

    Returns:
        Dict with fitted models and diagnostics.
    """
    # Load and prepare
    df = load_survival_data(data_path)
    df = prepare_covariates(df)

    # Model 1: CoxTimeVaryingFitter (full counting process)
    logger.info("=" * 60)
    logger.info("Fitting CoxTimeVaryingFitter on counting-process data...")
    ctv = fit_cox_tv(df)
    ctv.print_summary()

    # Model 2: CoxPHFitter (first-event, for diagnostics)
    logger.info("=" * 60)
    logger.info("Fitting CoxPHFitter on first-event data...")
    df_first = prepare_first_event_data(df)
    cph = fit_cox_ph(df_first)
    cph.print_summary()

    # Concordance
    # CoxTimeVaryingFitter doesn't provide concordance_index_ directly
    c_cph = cph.concordance_index_
    logger.info(f"Concordance: CoxPH={c_cph:.4f}")

    # PH diagnostics
    logger.info("=" * 60)
    logger.info("Checking proportional hazards assumption...")
    ph_results = check_ph_assumption(cph, df_first)

    # Plots
    logger.info("=" * 60)
    logger.info("Generating plots...")
    plot_forest(ctv, save_path=f"{fig_dir}/fig_cox_forest.png")
    plot_schoenfeld(cph, df_first, save_path=f"{fig_dir}/fig_cox_schoenfeld.png")

    for cov in ["age", "recent_load_7d", "bmi"]:
        plot_martingale_functional_form(
            cph, df_first, cov,
            save_path=f"{fig_dir}/fig_cox_martingale_{cov}.png",
        )

    # HR table
    hr_table = format_hr_table(ctv)
    logger.info(f"Hazard Ratio Table:\n{hr_table.to_string()}")

    return {
        "ctv": ctv,
        "cph": cph,
        "df": df,
        "df_first": df_first,
        "ph_results": ph_results,
        "hr_table": hr_table,
    }


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    results = run_cox_baseline()
    print("\n=== DONE ===")
    print(f"CoxPH concordance: {results['cph'].concordance_index_:.4f}")
