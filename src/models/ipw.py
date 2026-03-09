"""Inverse Probability Weighting (IPW) for selection-into-playing bias.

Estimates stabilized IPW weights for the selection model P(plays | covariates),
then refits the PAMM with these weights to assess sensitivity of hazard
estimates to selection bias.

The key insight: in our counting-process data, we only observe rows where a
player actually played. Players who are rested/injured are absent. This
creates a "healthy-worker" selection bias. IPW attempts to create a
pseudo-population where playing is independent of covariates.
"""

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import LogisticRegression

from .pamm import PAMMConfig, PAMMResult, build_pamm_design_matrix, _build_penalty_vector

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class IPWConfig:
    """Configuration for IPW analysis.

    Args:
        selection_covariates: Covariates for P(plays | X) model.
        truncation_lower: Lower percentile for weight truncation.
        truncation_upper: Upper percentile for weight truncation.
        stabilized: Whether to use stabilized weights.
    """
    selection_covariates: tuple[str, ...] = (
        "age", "bmi", "recent_load_7d", "rest_days", "is_b2b",
    )
    truncation_lower: float = 1.0   # percentile
    truncation_upper: float = 99.0  # percentile
    stabilized: bool = True


def build_selection_dataset(
    survival_df: pd.DataFrame,
    schedule_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Build dataset with both played and missed games for selection model.

    For each player-team-game combination, create a row indicating whether
    the player played. Missed games are inferred from the team schedule.

    Args:
        survival_df: Survival dataset (played games only).
        schedule_df: Team schedule with all game dates. If None, constructs
            from survival_df (all unique game_date × team combinations).

    Returns:
        DataFrame with 'played' indicator column and covariates.
    """
    # Get all team-game combinations from the survival data
    team_games = survival_df.groupby("team_abbr")["game_date"].apply(
        lambda x: sorted(x.unique())
    ).to_dict()

    # Get all players per team
    player_teams = survival_df.groupby("player_id").agg(
        team_abbr=("team_abbr", "first"),
        age=("age", "first"),
        bmi=("bmi", "first"),
    ).reset_index()

    # Create full panel: every player × every team game
    rows = []
    for _, player in player_teams.iterrows():
        pid = player["player_id"]
        team = player["team_abbr"]
        games = team_games.get(team, [])

        # Get this player's actually played games
        player_games = survival_df[survival_df["player_id"] == pid].set_index("game_date")

        prev_game_date = None
        recent_minutes = []
        running_streak = 0  # lagged consecutive-games streak

        for gdate in games:
            played = gdate in player_games.index

            # Compute schedule-based rest_days (same for played/missed)
            if prev_game_date is not None:
                rest = (pd.Timestamp(gdate) - pd.Timestamp(prev_game_date)).days - 1
            else:
                rest = -1
            is_b2b = int(rest == 0) if rest >= 0 else 0

            # recent_load_7d: sum of minutes in last 7 game slots
            recent_7d = sum(recent_minutes[-7:]) if recent_minutes else 0

            if played:
                game_row = player_games.loc[gdate]
                if isinstance(game_row, pd.DataFrame):
                    game_row = game_row.iloc[0]
                minutes = game_row.get("minutes", 0)
            else:
                minutes = 0

            rows.append({
                "player_id": pid,
                "team_abbr": team,
                "game_date": gdate,
                "played": int(played),
                "age": player["age"],
                "bmi": player["bmi"],
                "rest_days": rest,
                "consecutive_games": running_streak,
                "recent_load_7d": recent_7d,
                "is_b2b": is_b2b,
            })

            # Update lagged state AFTER appending the row
            if played:
                running_streak += 1
                prev_game_date = gdate
                recent_minutes.append(minutes)
            else:
                running_streak = 0
                recent_minutes.append(0)

    selection_df = pd.DataFrame(rows)
    n_played = selection_df["played"].sum()
    n_total = len(selection_df)
    logger.info(
        f"Selection dataset: {n_total} player-games, "
        f"{n_played} played ({100*n_played/n_total:.1f}%)"
    )
    return selection_df


def fit_selection_model(
    selection_df: pd.DataFrame,
    config: Optional[IPWConfig] = None,
) -> tuple[LogisticRegression, pd.DataFrame]:
    """Fit logistic regression for P(plays_game | covariates).

    Args:
        selection_df: Dataset from build_selection_dataset().
        config: IPW configuration.

    Returns:
        Tuple of (fitted model, summary DataFrame).
    """
    if config is None:
        config = IPWConfig()

    available_covs = [c for c in config.selection_covariates if c in selection_df.columns]

    # Drop rows with missing values
    df_clean = selection_df[["played"] + available_covs].dropna()
    X = df_clean[available_covs].values
    y = df_clean["played"].values

    model = LogisticRegression(
        penalty="l2", C=1.0, max_iter=1000, solver="lbfgs",
    )
    model.fit(X, y)

    # Model summary
    coefs = pd.DataFrame({
        "covariate": available_covs,
        "coefficient": model.coef_[0],
        "odds_ratio": np.exp(model.coef_[0]),
    })
    coefs = coefs.set_index("covariate")

    accuracy = model.score(X, y)
    logger.info(f"Selection model accuracy: {accuracy:.3f}")
    logger.info(f"Selection model coefficients:\n{coefs.to_string()}")

    return model, coefs


def compute_ipw_weights(
    survival_df: pd.DataFrame,
    selection_model: LogisticRegression,
    config: Optional[IPWConfig] = None,
    p_marginal: Optional[float] = None,
) -> np.ndarray:
    """Compute stabilized IPW weights for played games.

    Weight = P(plays) / P(plays | covariates)  (stabilized)
    or       1 / P(plays | covariates)          (unstabilized)

    Args:
        survival_df: Survival dataset (played games only).
        selection_model: Fitted selection model.
        config: IPW configuration.
        p_marginal: Marginal probability of playing. If None, estimated
            from the selection model's training data mean prediction.

    Returns:
        Weight array (one per row of survival_df).
    """
    if config is None:
        config = IPWConfig()

    available_covs = [c for c in config.selection_covariates if c in survival_df.columns]
    X = survival_df[available_covs].values

    # Handle missing values
    X = np.nan_to_num(X, nan=0.0)

    # P(plays | X) for each observation
    p_plays_given_x = selection_model.predict_proba(X)[:, 1]
    p_plays_given_x = np.clip(p_plays_given_x, 0.01, 0.99)  # avoid extreme values

    if config.stabilized:
        # Marginal P(plays) — computed from data or provided
        if p_marginal is not None:
            p_plays = p_marginal
        else:
            p_plays = float(np.mean(p_plays_given_x))
            logger.info(f"Estimated marginal P(plays) = {p_plays:.3f}")
        weights = p_plays / p_plays_given_x
    else:
        weights = 1.0 / p_plays_given_x

    # Truncation
    lower = np.percentile(weights, config.truncation_lower)
    upper = np.percentile(weights, config.truncation_upper)
    weights = np.clip(weights, lower, upper)

    logger.info(
        f"IPW weights: mean={weights.mean():.3f}, "
        f"median={np.median(weights):.3f}, "
        f"min={weights.min():.3f}, max={weights.max():.3f}, "
        f"truncated to [{lower:.3f}, {upper:.3f}]"
    )
    return weights


def fit_pamm_ipw(
    ped_df: pd.DataFrame,
    ipw_weights: np.ndarray,
    original_df: pd.DataFrame,
    config: Optional[PAMMConfig] = None,
    wce_matrix: Optional[np.ndarray] = None,
    wce_col_names: Optional[list[str]] = None,
) -> PAMMResult:
    """Fit PAMM with IPW weights using weighted Poisson GLM.

    Maps player-game-level IPW weights to PED rows, then fits a weighted GLM.

    Args:
        ped_df: Piecewise-exponential DataFrame.
        ipw_weights: Weights from compute_ipw_weights (one per original row).
        original_df: Original survival DataFrame (for mapping weights).
        config: PAMM configuration.
        wce_matrix: Optional WCE design matrix.
        wce_col_names: WCE column names.

    Returns:
        PAMMResult with IPW-weighted estimates.
    """
    if config is None:
        config = PAMMConfig()

    # Map weights from original df to PED rows
    # Each PED row maps to an original (player_id, t_start, t_stop) row
    weight_map = dict(zip(
        zip(original_df["player_id"], original_df["t_start"], original_df["t_stop"]),
        ipw_weights,
    ))

    ped_weights = np.array([
        weight_map.get(
            (row["player_id"], row["orig_t_start"], row["orig_t_stop"]),
            1.0,
        )
        for _, row in ped_df.iterrows()
    ])

    # Build design matrix
    y = ped_df["ped_event"].values.astype(float)
    offset = ped_df["offset"].values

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

    # Select or use fixed alpha
    if config.ridge_alpha is None:
        from .pamm import select_ridge_alpha
        groups = ped_df["player_id"].values
        alpha = select_ridge_alpha(X, y, offset, groups, column_info, config)
    else:
        alpha = config.ridge_alpha

    penalty = _build_penalty_vector(column_info, alpha)

    # Fit weighted Poisson GLM
    model = sm.GLM(
        y, X,
        family=sm.families.Poisson(),
        offset=offset,
        freq_weights=ped_weights,
    )
    fit_result = model.fit_regularized(
        alpha=penalty, L1_wt=0.0, maxiter=200, cnvrg_tol=1e-8,
        start_params=np.zeros(X.shape[1]),
    )

    # Metrics
    mu = np.exp(X @ fit_result.params + offset)
    mu = np.clip(mu, 1e-10, None)
    log_lik = np.sum(ped_weights * (y * np.log(mu) - mu))

    try:
        XtWX = X.T @ (X * ped_weights[:, None])
        penalty_diag = np.diag(penalty * len(y))
        n_eff = float(np.trace(np.linalg.solve(XtWX + penalty_diag, XtWX)))
    except np.linalg.LinAlgError:
        n_eff = X.shape[1]

    aic = -2 * log_lik + 2 * n_eff
    bic = -2 * log_lik + np.log(len(y)) * n_eff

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
        deviance=-2 * log_lik,
        n_params_effective=n_eff,
    )

    logger.info(
        f"PAMM-IPW fitted: AIC={aic:.1f}, eff_params={n_eff:.1f}"
    )
    return result


def compare_weighted_unweighted(
    result_plain: PAMMResult,
    result_ipw: PAMMResult,
) -> pd.DataFrame:
    """Compare unweighted vs IPW-weighted PAMM estimates.

    Args:
        result_plain: Unweighted PAMM result.
        result_ipw: IPW-weighted PAMM result.

    Returns:
        DataFrame comparing coefficients side by side.
    """
    rows = []
    for group in ["linear"]:
        info = result_plain.column_info.get(group, {})
        names = info.get("names", [])
        for i, name in enumerate(names):
            idx = info["start"] + i

            coef_plain = result_plain.fit_result.params[idx]
            coef_ipw = result_ipw.fit_result.params[idx]

            rows.append({
                "Covariate": name,
                "HR (Unweighted)": np.exp(coef_plain),
                "HR (IPW)": np.exp(coef_ipw),
                "Coef Shift": coef_ipw - coef_plain,
                "% Change": 100 * (coef_ipw - coef_plain) / abs(coef_plain) if coef_plain != 0 else 0,
            })

    comparison = pd.DataFrame(rows).set_index("Covariate")
    logger.info(f"IPW comparison:\n{comparison.to_string()}")
    return comparison
