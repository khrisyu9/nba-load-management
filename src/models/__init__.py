"""Survival analysis models for NBA injury prediction.

Modules:
    cox_baseline: Cox proportional hazards baseline model with diagnostics.
    ped: Piecewise-exponential data conversion and B-spline basis construction.
    pamm: Piecewise-additive mixed model fitting and visualization.
    wce: Weighted cumulative exposure model for fatigue effects.
    model_comparison: Model comparison utilities (AIC, calibration, LOTO-CV).
    causal_dag: Causal DAG specification for selection bias analysis.
    sensitivity: E-value sensitivity analysis for unmeasured confounding.
    ipw: Inverse probability weighting for selection-into-playing bias.
    acwr: Acute:Chronic Workload Ratio baseline comparison.
    mspem: Marginal Structural PEM (unified IPW + PAMM+WCE causal framework).
"""

from .cox_baseline import (
    DEFAULT_FIG_DIR,
    fit_cox_ph,
    fit_cox_tv,
    load_survival_data,
    prepare_covariates,
)
from .model_comparison import (
    build_comparison_table,
    compute_model_metrics,
    leave_one_team_out_cv,
    plot_calibration_panel,
)
from .pamm import PAMMConfig, PAMMResult, fit_pamm, plot_hazard_surface
from .ped import BSplineBasisConfig, PEDConfig, compute_cut_points, convert_to_ped_vectorized
from .wce import WCEConfig, build_lag_matrix, build_wce_design_matrix, compute_fatigue_score
from .causal_dag import (
    build_dag,
    plot_dag,
    describe_bias_paths,
    plot_longitudinal_dag,
    plot_msm_identification_dag,
)
from .sensitivity import compute_evalue, compute_evalues_from_table, plot_evalue_contour
from .ipw import IPWConfig, build_selection_dataset, fit_selection_model, compute_ipw_weights
from .acwr import compute_acwr, fit_acwr_logistic, compare_acwr_pamm
from .mspem import (
    MSPEMConfig,
    MSPEMResult,
    fit_mspem,
    compare_naive_corrected,
    plot_naive_vs_mspem_weights,
    plot_naive_vs_mspem_surface,
)
from .rest_thresholds import (
    compute_rest_thresholds,
    plot_rest_threshold_contours,
    simulate_rest_allocation,
)

__all__ = [
    # Cox baseline
    "fit_cox_tv",
    "fit_cox_ph",
    "load_survival_data",
    "prepare_covariates",
    "DEFAULT_FIG_DIR",
    # PED
    "PEDConfig",
    "BSplineBasisConfig",
    "compute_cut_points",
    "convert_to_ped_vectorized",
    # PAMM
    "PAMMConfig",
    "PAMMResult",
    "fit_pamm",
    "plot_hazard_surface",
    # WCE
    "WCEConfig",
    "build_lag_matrix",
    "build_wce_design_matrix",
    "compute_fatigue_score",
    # Model comparison
    "compute_model_metrics",
    "build_comparison_table",
    "plot_calibration_panel",
    "leave_one_team_out_cv",
    # Causal DAG
    "build_dag",
    "plot_dag",
    "describe_bias_paths",
    "plot_longitudinal_dag",
    "plot_msm_identification_dag",
    # Sensitivity
    "compute_evalue",
    "compute_evalues_from_table",
    "plot_evalue_contour",
    # IPW
    "IPWConfig",
    "build_selection_dataset",
    "fit_selection_model",
    "compute_ipw_weights",
    # ACWR
    "compute_acwr",
    "fit_acwr_logistic",
    "compare_acwr_pamm",
    # MS-PEM
    "MSPEMConfig",
    "MSPEMResult",
    "fit_mspem",
    "compare_naive_corrected",
    "plot_naive_vs_mspem_weights",
    "plot_naive_vs_mspem_surface",
    # Rest thresholds
    "compute_rest_thresholds",
    "plot_rest_threshold_contours",
    "simulate_rest_allocation",
]
