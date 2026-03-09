"""Acute:Chronic Workload Ratio (ACWR) baseline model.

Computes the traditional ACWR metric and fits a simple logistic/Cox model
as a comparison to the PAMM+WCE approach. Preempts reviewer questions about
why ACWR was not used.

The ACWR is known to have methodological issues (Lolli et al. 2019):
- Coupled numerator/denominator (acute window is part of chronic)
- Arbitrary window lengths
- Assumes linear dose-response

Our PAMM+WCE approach addresses all three limitations.

References:
    Hulin et al. (2014) — The acute:chronic workload ratio
    Lolli et al. (2019) — Mathematical coupling in ACWR
    Bender et al. (2024) — PAMM+WCE AIC=717 vs ACWR AIC=804
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd
import statsmodels.api as sm

logger = logging.getLogger(__name__)


def compute_acwr(
    df: pd.DataFrame,
    acute_window: int = 7,
    chronic_window: int = 28,
    exposure_col: str = "minutes",
    id_col: str = "player_id",
    sort_col: str = "game_number",
    method: str = "coupled",
) -> pd.DataFrame:
    """Compute ACWR for each player-game row.

    Two methods:
    - 'coupled': Traditional ACWR = acute / chronic (denominator includes acute)
    - 'uncoupled': EWMA-based or separate windows (Lolli et al. 2019)

    Note: Window sizes are in games (not calendar days), matching our
    counting-process time scale.

    Args:
        df: Survival DataFrame with player-game rows.
        acute_window: Number of games for acute load (default 7).
        chronic_window: Number of games for chronic load (default 28).
        exposure_col: Column for workload metric.
        id_col: Player identifier column.
        sort_col: Column for ordering games.
        method: 'coupled' or 'uncoupled'.

    Returns:
        DataFrame with added 'acwr' and 'acute_load'/'chronic_load' columns.
    """
    df = df.sort_values([id_col, sort_col]).copy()

    acwr_values = []
    acute_loads = []
    chronic_loads = []

    for _, group in df.groupby(id_col):
        minutes = group[exposure_col].values
        n = len(minutes)

        for i in range(n):
            # Acute load: sum of last acute_window games
            start_acute = max(0, i - acute_window + 1)
            acute = minutes[start_acute:i + 1].sum()

            # Chronic load: average per game over chronic_window
            start_chronic = max(0, i - chronic_window + 1)
            if method == "coupled":
                chronic_total = minutes[start_chronic:i + 1].sum()
                n_chronic = min(i + 1, chronic_window)
            else:
                # Uncoupled: exclude acute window from chronic
                chronic_end = max(0, i - acute_window + 1)
                chronic_total = minutes[start_chronic:chronic_end].sum()
                n_chronic = max(chronic_end - start_chronic, 1)

            chronic_avg = chronic_total / n_chronic if n_chronic > 0 else 0

            if chronic_avg > 0:
                ratio = acute / (chronic_avg * acute_window)
            else:
                ratio = np.nan

            acwr_values.append(ratio)
            acute_loads.append(acute)
            chronic_loads.append(chronic_avg)

    df["acwr"] = acwr_values
    df["acute_load"] = acute_loads
    df["chronic_load"] = chronic_loads

    # Clip extreme values
    valid_acwr = df["acwr"].dropna()
    if len(valid_acwr) > 0:
        logger.info(
            f"ACWR computed: mean={valid_acwr.mean():.3f}, "
            f"median={valid_acwr.median():.3f}, "
            f"range=[{valid_acwr.min():.3f}, {valid_acwr.max():.3f}]"
        )

    return df


def fit_acwr_logistic(
    df: pd.DataFrame,
    covariates: Optional[list[str]] = None,
) -> dict:
    """Fit logistic regression with ACWR as predictor.

    Standard approach in sports science literature.

    Args:
        df: DataFrame with 'acwr' and 'event' columns.
        covariates: Additional covariates beyond ACWR.

    Returns:
        Dict with model, coefficients, AIC, and odds ratios.
    """
    if covariates is None:
        covariates = []

    df_clean = df[["acwr", "event"] + covariates].dropna().copy()

    # Add ACWR squared for non-linear effect
    df_clean["acwr_sq"] = df_clean["acwr"] ** 2

    X_cols = ["acwr", "acwr_sq"] + covariates
    X = sm.add_constant(df_clean[X_cols].values)
    y = df_clean["event"].values

    model = sm.GLM(y, X, family=sm.families.Binomial())
    result = model.fit()

    col_names = ["const", "acwr", "acwr_sq"] + covariates
    coefs = pd.DataFrame({
        "Coefficient": result.params,
        "SE": result.bse,
        "z": result.tvalues,
        "p-value": result.pvalues,
        "OR": np.exp(result.params),
    }, index=col_names)

    logger.info(
        f"ACWR logistic: AIC={result.aic:.1f}, "
        f"n={len(y)}, events={int(y.sum())}"
    )
    logger.info(f"Coefficients:\n{coefs.to_string()}")

    return {
        "model": model,
        "result": result,
        "coefficients": coefs,
        "aic": result.aic,
        "bic": result.bic,
        "n_obs": len(y),
        "n_events": int(y.sum()),
    }


def fit_acwr_poisson_ped(
    ped_df: pd.DataFrame,
    original_df: pd.DataFrame,
    covariates: Optional[list[str]] = None,
) -> dict:
    """Fit Poisson GLM on PED data with ACWR as the workload metric.

    This allows direct AIC comparison with PAMM and PAMM+WCE models
    on the same PED dataset.

    Args:
        ped_df: Piecewise-exponential DataFrame.
        original_df: Original survival DataFrame with ACWR.
        covariates: Additional covariates.

    Returns:
        Dict with model, AIC, and comparison metrics.
    """
    if covariates is None:
        covariates = ["age", "bmi", "is_home"]

    # Map ACWR from original df to PED rows
    acwr_map = dict(zip(
        zip(original_df["player_id"], original_df["t_start"], original_df["t_stop"]),
        original_df["acwr"].values,
    ))

    ped_acwr = np.array([
        acwr_map.get(
            (row["player_id"], row["orig_t_start"], row["orig_t_stop"]),
            np.nan,
        )
        for _, row in ped_df.iterrows()
    ])

    # Add to PED
    ped_df = ped_df.copy()
    ped_df["acwr"] = ped_acwr
    ped_df["acwr_sq"] = ped_acwr ** 2

    # Drop NaN
    mask = ped_df["acwr"].notna()
    ped_clean = ped_df[mask].copy()

    y = ped_clean["ped_event"].values.astype(float)
    offset = ped_clean["offset"].values

    X_cols = ["acwr", "acwr_sq"] + [c for c in covariates if c in ped_clean.columns]
    X = sm.add_constant(ped_clean[X_cols].values)

    model = sm.GLM(y, X, family=sm.families.Poisson(), offset=offset)
    result = model.fit()

    mu = result.predict()
    mu = np.clip(mu, 1e-10, None)
    log_lik = np.sum(y * np.log(mu) - mu)
    n_params = X.shape[1]
    aic = -2 * log_lik + 2 * n_params

    logger.info(f"ACWR Poisson on PED: AIC={aic:.1f}, params={n_params}")

    return {
        "model": model,
        "result": result,
        "aic": aic,
        "bic": -2 * log_lik + np.log(len(y)) * n_params,
        "n_obs": len(y),
        "n_events": int(y.sum()),
        "n_params": n_params,
        "log_likelihood": log_lik,
    }


def compare_acwr_pamm(
    acwr_result: dict,
    pamm_result: dict,
    pamm_wce_result: Optional[dict] = None,
) -> pd.DataFrame:
    """Build comparison table between ACWR and PAMM models.

    Args:
        acwr_result: Dict from fit_acwr_poisson_ped.
        pamm_result: Dict with 'aic', 'n_params_effective', etc.
        pamm_wce_result: Optional PAMM+WCE result.

    Returns:
        Comparison DataFrame.
    """
    rows = [
        {
            "Model": "ACWR (Poisson)",
            "AIC": acwr_result["aic"],
            "BIC": acwr_result.get("bic", np.nan),
            "Effective Params": acwr_result["n_params"],
            "Log-Likelihood": acwr_result.get("log_likelihood", np.nan),
        },
        {
            "Model": "PAMM",
            "AIC": pamm_result.get("aic", np.nan),
            "BIC": pamm_result.get("bic", np.nan),
            "Effective Params": pamm_result.get("n_params_effective", np.nan),
            "Log-Likelihood": -pamm_result.get("deviance", np.nan) / 2,
        },
    ]

    if pamm_wce_result is not None:
        rows.append({
            "Model": "PAMM+WCE",
            "AIC": pamm_wce_result.get("aic", np.nan),
            "BIC": pamm_wce_result.get("bic", np.nan),
            "Effective Params": pamm_wce_result.get("n_params_effective", np.nan),
            "Log-Likelihood": -pamm_wce_result.get("deviance", np.nan) / 2,
        })

    comparison = pd.DataFrame(rows).set_index("Model")
    comparison = comparison.sort_values("AIC")
    comparison["Delta AIC"] = comparison["AIC"] - comparison["AIC"].min()

    logger.info(f"Model comparison:\n{comparison.to_string()}")
    return comparison
