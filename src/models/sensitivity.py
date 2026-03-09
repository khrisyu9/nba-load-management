"""E-value sensitivity analysis for unmeasured confounding.

Computes E-values (VanderWeele & Ding, 2017) to quantify how strong an
unmeasured confounder would need to be to explain away observed associations.

References:
    VanderWeele & Ding (2017) — Sensitivity analysis in observational
    research: introducing the E-value. Annals of Internal Medicine.
"""

import logging
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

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


def compute_evalue(
    hr: float,
    ci_lower: Optional[float] = None,
    ci_upper: Optional[float] = None,
) -> dict:
    """Compute E-value for a hazard ratio.

    The E-value is the minimum strength of association (on the RR scale)
    that an unmeasured confounder would need to have with both treatment
    and outcome to explain away the observed HR.

    For HR < 1 (protective): convert to 1/HR before computing.

    Args:
        hr: Observed hazard ratio (point estimate).
        ci_lower: Lower bound of 95% CI.
        ci_upper: Upper bound of 95% CI.

    Returns:
        Dict with 'evalue_point', 'evalue_ci', and metadata.
    """
    # E-value formula: E = HR + sqrt(HR * (HR - 1))  for HR >= 1
    # For HR < 1: E = 1/HR + sqrt(1/HR * (1/HR - 1))
    def _evalue(rr: float) -> float:
        if rr < 1.0:
            rr = 1.0 / rr
        if rr <= 1.0:
            return 1.0
        return rr + np.sqrt(rr * (rr - 1))

    evalue_point = _evalue(hr)

    # E-value for CI: use the bound closest to 1.0
    evalue_ci = None
    if ci_lower is not None and ci_upper is not None:
        if hr >= 1.0:
            evalue_ci = _evalue(ci_lower)
        else:
            evalue_ci = _evalue(ci_upper)

    result = {
        "hr": hr,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "evalue_point": evalue_point,
        "evalue_ci": evalue_ci,
    }

    logger.info(
        f"E-value: HR={hr:.3f} → E={evalue_point:.2f}"
        + (f", E(CI)={evalue_ci:.2f}" if evalue_ci else "")
    )
    return result


def compute_evalues_from_table(hr_table: pd.DataFrame) -> pd.DataFrame:
    """Compute E-values for all HRs in a formatted table.

    Expects columns: 'HR', '95% CI Lower', '95% CI Upper' (or parse from '95% CI').

    Args:
        hr_table: DataFrame with HR estimates.

    Returns:
        DataFrame with added E-value columns.
    """
    results = []
    for idx, row in hr_table.iterrows():
        hr = row.get("HR", row.get("hr", None))
        if hr is None or np.isnan(hr):
            continue

        ci_lower = row.get("95% CI Lower", None)
        ci_upper = row.get("95% CI Upper", None)

        # Parse from string if needed: "(0.xxx, 0.yyy)"
        if ci_lower is None and "95% CI" in row.index:
            ci_str = str(row["95% CI"])
            try:
                parts = ci_str.strip("()").split(",")
                ci_lower = float(parts[0].strip())
                ci_upper = float(parts[1].strip())
            except (ValueError, IndexError):
                ci_lower = ci_upper = None

        ev = compute_evalue(hr, ci_lower, ci_upper)
        ev["covariate"] = idx if isinstance(idx, str) else row.get("Term", str(idx))
        results.append(ev)

    df = pd.DataFrame(results)
    df = df.set_index("covariate")
    return df


def plot_evalue_contour(
    observed_hrs: dict[str, tuple[float, float, float]],
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Plot E-value tipping-point contour for key HRs.

    Shows how strong an unmeasured confounder must be (association with
    both treatment and outcome) to reduce each observed HR to null.

    Args:
        observed_hrs: Dict of name → (HR, CI_lower, CI_upper).
        save_path: Path for saving figure.

    Returns:
        matplotlib Figure.
    """
    if save_path is None:
        save_path = f"{DEFAULT_FIG_DIR}/fig_evalue_sensitivity"

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Panel A: E-value bar chart
    ax = axes[0]
    names = list(observed_hrs.keys())
    evalues_point = []
    evalues_ci = []
    for name, (hr, ci_lo, ci_hi) in observed_hrs.items():
        ev = compute_evalue(hr, ci_lo, ci_hi)
        evalues_point.append(ev["evalue_point"])
        evalues_ci.append(ev["evalue_ci"] if ev["evalue_ci"] is not None else 0)

    y_pos = np.arange(len(names))
    bars = ax.barh(y_pos, evalues_point, height=0.4, color="#4A90D9", label="E-value (point)")
    if any(e > 0 for e in evalues_ci):
        ax.barh(
            y_pos + 0.4, evalues_ci, height=0.35,
            color="#7FB3DE", alpha=0.7, label="E-value (CI bound)",
        )
    ax.set_yticks(y_pos + 0.2)
    ax.set_yticklabels(names, fontsize=9)
    ax.set_xlabel("E-value (minimum confounding RR)")
    ax.set_title("A) E-values for Key Estimates")
    ax.axvline(1.0, color="gray", linestyle="--", linewidth=0.8)
    ax.legend(fontsize=8)

    # Panel B: Tipping-point contour for strongest effect
    ax2 = axes[1]
    # Find the HR farthest from 1.0
    hr_max_name = max(observed_hrs, key=lambda k: abs(np.log(observed_hrs[k][0])))
    hr_max = observed_hrs[hr_max_name][0]

    # Confounding parameters grid
    rr_ud_grid = np.linspace(1.0, 5.0, 100)  # RR(U→D)
    rr_eu_grid = np.linspace(1.0, 5.0, 100)  # RR(E→U)
    RR_UD, RR_EU = np.meshgrid(rr_ud_grid, rr_eu_grid)

    # Bias factor: B = (RR_UD * RR_EU) / (RR_UD + RR_EU - 1)
    bias_factor = (RR_UD * RR_EU) / (RR_UD + RR_EU - 1)

    # Corrected HR: observed_HR / bias_factor (for HR > 1)
    # or observed_HR * bias_factor (for HR < 1)
    if hr_max >= 1.0:
        corrected_hr = hr_max / bias_factor
    else:
        corrected_hr = hr_max * bias_factor

    cs = ax2.contourf(
        rr_ud_grid, rr_eu_grid, corrected_hr,
        levels=20, cmap="RdYlGn",
    )
    plt.colorbar(cs, ax=ax2, label="Corrected HR")

    # Null contour (HR = 1.0)
    ax2.contour(
        rr_ud_grid, rr_eu_grid, corrected_hr,
        levels=[1.0], colors="black", linewidths=2,
    )
    ax2.set_xlabel("RR (Confounder → Injury)")
    ax2.set_ylabel("RR (Exposure → Confounder)")
    ax2.set_title(f"B) Tipping Point: {hr_max_name} (HR={hr_max:.3f})")

    plt.suptitle(
        "Figure 8: Sensitivity to Unmeasured Confounding (E-values)",
        fontsize=12, fontweight="bold",
    )
    plt.tight_layout()
    _savefig(fig, save_path)
    return fig
