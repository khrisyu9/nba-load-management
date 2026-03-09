"""Piecewise-Exponential Data (PED) conversion for PAMM models.

Splits counting-process survival data into discrete time intervals
suitable for fitting with Poisson GLM (the PAMM approach).

Also provides B-spline basis construction for smooth covariate effects
and tensor product bases for interaction terms.

References:
    Bender et al. (2024) — PAMM + WCE for sports injury modeling
    Bender et al. (2018) — pammtools: PED framework in R
"""

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.interpolate import BSpline

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PEDConfig:
    """Configuration for PED conversion.

    Args:
        n_intervals: Number of time intervals for discretization.
        method: How to choose cut points ('quantile' or 'equal').
    """
    n_intervals: int = 20
    method: str = "quantile"


@dataclass(frozen=True)
class BSplineBasisConfig:
    """Configuration for B-spline basis construction.

    Args:
        n_knots: Number of interior knots.
        degree: Polynomial degree (3 = cubic).
    """
    n_knots: int = 10
    degree: int = 3


def compute_cut_points(
    t_stop: np.ndarray,
    event: np.ndarray,
    config: PEDConfig,
) -> np.ndarray:
    """Compute time interval cut points from event times.

    For 'quantile' method, uses quantiles of observed event times
    so that events are approximately uniformly distributed across intervals.

    Args:
        t_stop: End times for each observation.
        event: Event indicator (1 = event, 0 = censored).
        config: PED configuration.

    Returns:
        Sorted array of cut points including 0 and max(t_stop).
    """
    event_times = t_stop[event == 1]
    t_max = t_stop.max()

    if config.method == "quantile":
        # Quantiles of event times → uniform event distribution per interval
        probs = np.linspace(0, 1, config.n_intervals + 1)
        cuts = np.quantile(event_times, probs)
    elif config.method == "equal":
        cuts = np.linspace(0, t_max, config.n_intervals + 1)
    else:
        raise ValueError(f"Unknown method: {config.method}")

    # Ensure 0 at start and t_max at end
    cuts[0] = 0.0
    cuts[-1] = t_max

    # Remove duplicates and sort
    cuts = np.unique(cuts)

    logger.info(
        f"Cut points: {len(cuts)} boundaries, "
        f"{len(cuts) - 1} intervals, range [{cuts[0]:.0f}, {cuts[-1]:.0f}]"
    )
    return cuts


def convert_to_ped(
    df: pd.DataFrame,
    cut_points: np.ndarray,
    id_col: str = "player_id",
    t_start_col: str = "t_start",
    t_stop_col: str = "t_stop",
    event_col: str = "event",
    covariate_cols: list[str] | None = None,
) -> pd.DataFrame:
    """Convert counting-process data to piecewise-exponential format.

    Each original row is split across the time intervals it overlaps.
    The event is assigned to the interval containing t_stop (if event=1).
    Exposure (offset) is the time spent in each interval.

    Args:
        df: Counting-process DataFrame.
        cut_points: Sorted array of interval boundaries.
        id_col: Subject identifier column.
        t_start_col: Interval start time column.
        t_stop_col: Interval stop time column.
        event_col: Event indicator column.
        covariate_cols: Columns to carry through (time-varying covariates
            are held constant within original row).

    Returns:
        PED DataFrame with columns: id, interval, t_start, t_stop,
        ped_time (interval midpoint), offset (log exposure), ped_event,
        plus all covariates.
    """
    if covariate_cols is None:
        covariate_cols = []

    records = []
    n_intervals = len(cut_points) - 1

    for _, row in df.iterrows():
        t0 = row[t_start_col]
        t1 = row[t_stop_col]
        evt = int(row[event_col])

        for j in range(n_intervals):
            int_left = cut_points[j]
            int_right = cut_points[j + 1]

            # Skip intervals that don't overlap with this row
            if t0 >= int_right or t1 <= int_left:
                continue

            # Compute exposure in this interval
            clipped_start = max(t0, int_left)
            clipped_stop = min(t1, int_right)
            exposure = clipped_stop - clipped_start

            if exposure <= 0:
                continue

            # Event occurs in the interval containing t_stop
            ped_event = 1 if (evt == 1 and int_left < t1 <= int_right) else 0

            rec = {
                id_col: row[id_col],
                "interval": j,
                "ped_t_start": int_left,
                "ped_t_stop": int_right,
                "ped_time": (int_left + int_right) / 2.0,
                "offset": np.log(exposure),
                "ped_event": ped_event,
                "orig_t_start": t0,
                "orig_t_stop": t1,
            }

            # Carry covariates
            for col in covariate_cols:
                rec[col] = row[col]

            records.append(rec)

    ped = pd.DataFrame(records)

    # Validation
    total_events = ped["ped_event"].sum()
    original_events = df[event_col].sum()

    if total_events != original_events:
        logger.warning(
            f"Event count mismatch: PED={total_events}, original={original_events}. "
            "Check cut points cover all event times."
        )
    else:
        logger.info(f"PED conversion: {len(df)} → {len(ped)} rows, {total_events} events preserved")

    return ped


def convert_to_ped_vectorized(
    df: pd.DataFrame,
    cut_points: np.ndarray,
    id_col: str = "player_id",
    t_start_col: str = "t_start",
    t_stop_col: str = "t_stop",
    event_col: str = "event",
    covariate_cols: list[str] | None = None,
) -> pd.DataFrame:
    """Vectorized PED conversion — much faster for large datasets.

    Uses numpy broadcasting to avoid row-by-row iteration.

    Args:
        df: Counting-process DataFrame.
        cut_points: Sorted array of interval boundaries.
        id_col: Subject identifier column.
        t_start_col: Interval start time column.
        t_stop_col: Interval stop time column.
        event_col: Event indicator column.
        covariate_cols: Columns to carry through.

    Returns:
        PED DataFrame (same schema as convert_to_ped).
    """
    if covariate_cols is None:
        covariate_cols = []

    t0 = df[t_start_col].values
    t1 = df[t_stop_col].values
    evt = df[event_col].values.astype(int)
    n_obs = len(df)
    n_intervals = len(cut_points) - 1

    # Broadcasting: (n_obs, 1) vs (1, n_intervals)
    int_left = cut_points[:-1].reshape(1, -1)   # (1, n_int)
    int_right = cut_points[1:].reshape(1, -1)   # (1, n_int)
    t0_2d = t0.reshape(-1, 1)                   # (n_obs, 1)
    t1_2d = t1.reshape(-1, 1)                   # (n_obs, 1)

    # Overlap mask
    overlap = (t0_2d < int_right) & (t1_2d > int_left)

    # Exposure
    clipped_start = np.maximum(t0_2d, int_left)
    clipped_stop = np.minimum(t1_2d, int_right)
    exposure = np.maximum(clipped_stop - clipped_start, 0.0)

    # Event assignment: event in interval containing t_stop
    evt_2d = evt.reshape(-1, 1)
    ped_event = (evt_2d == 1) & (int_left < t1_2d) & (t1_2d <= int_right)

    # Valid entries (overlap and positive exposure)
    valid = overlap & (exposure > 0)

    # Extract indices
    row_idx, col_idx = np.where(valid)

    ped_data = {
        id_col: df[id_col].values[row_idx],
        "interval": col_idx,
        "ped_t_start": cut_points[col_idx],
        "ped_t_stop": cut_points[col_idx + 1],
        "ped_time": (cut_points[col_idx] + cut_points[col_idx + 1]) / 2.0,
        "offset": np.log(exposure[row_idx, col_idx]),
        "ped_event": ped_event[row_idx, col_idx].astype(int),
        "orig_t_start": t0[row_idx],
        "orig_t_stop": t1[row_idx],
    }

    # Carry covariates
    for col in covariate_cols:
        ped_data[col] = df[col].values[row_idx]

    ped = pd.DataFrame(ped_data)

    total_events = ped["ped_event"].sum()
    original_events = evt.sum()

    if total_events != original_events:
        logger.warning(
            f"Event count mismatch: PED={total_events}, original={original_events}"
        )
    else:
        logger.info(
            f"PED conversion (vectorized): {n_obs} → {len(ped)} rows, "
            f"{total_events} events preserved"
        )

    return ped


def build_bspline_basis(
    x: np.ndarray,
    x_range: tuple[float, float],
    config: BSplineBasisConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct B-spline basis matrix for given values.

    Args:
        x: Values at which to evaluate the basis (1D array).
        x_range: (min, max) range for knot placement.
        config: B-spline configuration.

    Returns:
        Tuple of (basis_matrix, knots):
        - basis_matrix: (len(x), n_knots + degree - 1) array.
        - knots: Interior knot positions.
    """
    n_knots = config.n_knots
    degree = config.degree

    # Place interior knots at quantiles of x within range
    x_in_range = x[(x >= x_range[0]) & (x <= x_range[1])]
    if len(x_in_range) < n_knots:
        knots = np.linspace(x_range[0], x_range[1], n_knots + 2)[1:-1]
    else:
        probs = np.linspace(0, 1, n_knots + 2)[1:-1]
        knots = np.quantile(x_in_range, probs)

    # Full knot vector with boundary knots repeated (degree+1) times
    t = np.concatenate([
        np.repeat(x_range[0], degree + 1),
        knots,
        np.repeat(x_range[1], degree + 1),
    ])

    n_basis = len(t) - degree - 1

    # Evaluate each basis function
    basis = np.zeros((len(x), n_basis))
    for i in range(n_basis):
        c = np.zeros(n_basis)
        c[i] = 1.0
        spline = BSpline(t, c, degree, extrapolate=False)
        vals = spline(x)
        # Replace NaN (extrapolation) with 0
        vals = np.nan_to_num(vals, nan=0.0)
        basis[:, i] = vals

    logger.debug(
        f"B-spline basis: {n_knots} knots, degree {degree}, "
        f"{n_basis} basis functions, evaluated at {len(x)} points"
    )
    return basis, knots


def build_tensor_product_basis(
    basis1: np.ndarray,
    basis2: np.ndarray,
) -> np.ndarray:
    """Construct tensor product basis from two marginal bases.

    For each observation i, the tensor product row is the Kronecker
    product of basis1[i,:] and basis2[i,:].

    Args:
        basis1: First marginal basis (n, p1).
        basis2: Second marginal basis (n, p2).

    Returns:
        Tensor product basis (n, p1 * p2).
    """
    n = basis1.shape[0]
    p1 = basis1.shape[1]
    p2 = basis2.shape[1]

    # Row-wise Kronecker product
    tensor = np.zeros((n, p1 * p2))
    for k in range(p1):
        tensor[:, k * p2:(k + 1) * p2] = basis1[:, k:k + 1] * basis2

    logger.debug(f"Tensor product basis: ({p1} × {p2}) = {p1 * p2} columns")
    return tensor
