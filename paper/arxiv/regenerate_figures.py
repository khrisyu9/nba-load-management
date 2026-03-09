"""Regenerate ALL paper figures with publication-quality font sizes.

Run from project root:
    python paper/arxiv/regenerate_figures.py

Requires the survival dataset at data/processed/survival_data_2022_25.parquet.
Re-fits models (Cox, PAMM, WCE) and generates every figure referenced in main.tex.
"""

import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter

warnings.filterwarnings("ignore", category=FutureWarning)

# --------------- PATHS ---------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

FIG_DIR = Path(__file__).resolve().parent / "figures"
FIG_DIR.mkdir(exist_ok=True)
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "survival_data_2022_25.parquet"

# --------------- PUBLICATION STYLE ---------------
RCPARAMS = {
    "font.size": 13,
    "axes.titlesize": 15,
    "axes.labelsize": 14,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 12,
    "figure.titlesize": 16,
    "figure.dpi": 200,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
    "savefig.facecolor": "white",
    "axes.grid": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
}
plt.rcParams.update(RCPARAMS)


def _save(fig, name):
    """Save figure as PNG."""
    path = FIG_DIR / name
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Saved: {path.name}")


# ================================================================
#  LOAD DATA
# ================================================================
def load_data():
    print("Loading data...")
    df = pd.read_parquet(DATA_PATH)
    df["game_date"] = pd.to_datetime(df["game_date"])
    # Impute missing numerics with column medians (age, bmi, rest_days)
    for col in ["age", "bmi", "rest_days", "height_inches", "weight_lbs"]:
        if col in df.columns and df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())
    print(f"  {len(df):,} rows, {df['player_name'].nunique()} players, "
          f"{int(df['event'].sum())} events")
    return df


# ================================================================
#  1. KAPLAN-MEIER BY GAP TYPE  (Figure 1)
# ================================================================
def fig_km_gap_type(df):
    print("Generating KM by gap type...")
    fig, ax = plt.subplots(figsize=(10, 6.5))

    # Use predominant gap type per player
    gap_order = ["B2B", "short", "normal", "extended"]
    colors = {"B2B": "#e41a1c", "short": "#ff7f00",
              "normal": "#377eb8", "extended": "#4daf4a"}

    for gap in gap_order:
        mask = df["gap_type"] == gap
        sub = df[mask].copy()
        if sub.empty:
            continue

        kmf = KaplanMeierFitter()
        kmf.fit(sub["t_stop"] - sub["t_start"], event_observed=sub["event"],
                label=f"{gap} (n={mask.sum():,})")
        kmf.plot_survival_function(ax=ax, color=colors[gap], linewidth=2.2)

    ax.set_xlabel("Cumulative Minutes Played")
    ax.set_ylabel("Survival Probability")
    ax.set_title("Kaplan-Meier: Time to First Injury by Gap Type")
    ax.legend(fontsize=12, loc="lower left")
    ax.set_xlim(left=0)
    ax.set_ylim(0, 1.02)
    fig.tight_layout()
    _save(fig, "fig_km_gap_type.png")


# ================================================================
#  2. COX FOREST PLOT  (Figure 2)
# ================================================================
def fig_cox_forest(df):
    print("Fitting Cox model & generating forest plot...")
    from src.models.cox_baseline import prepare_covariates, fit_cox_tv

    df_prep = prepare_covariates(df)
    ctv = fit_cox_tv(df_prep)

    summary = ctv.summary
    hr = np.exp(summary["coef"])
    ci_lo = np.exp(summary["coef"] - 1.96 * summary["se(coef)"])
    ci_hi = np.exp(summary["coef"] + 1.96 * summary["se(coef)"])
    pvals = summary["p"]

    # Clean covariate names
    labels = []
    for name in summary.index:
        label = name.replace("_", " ").replace("gap ", "Gap: ").replace("tier ", "Tier: ")
        label = label.replace("phase ", "Phase: ").title()
        sig = ""
        if pvals[name] < 0.001:
            sig = " ***"
        elif pvals[name] < 0.01:
            sig = " **"
        elif pvals[name] < 0.05:
            sig = " *"
        labels.append(label + sig)

    y_pos = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(9, 7))
    ax.errorbar(hr, y_pos, xerr=[hr - ci_lo, ci_hi - hr],
                fmt="o", color="#336699", ecolor="#336699",
                elinewidth=1.8, capsize=4, markersize=7)
    ax.axvline(1.0, color="gray", linestyle="--", alpha=0.6, linewidth=1)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=11)
    ax.set_xlabel("Hazard Ratio (95% CI)", fontsize=14)
    ax.set_title("Cox PH Model: Hazard Ratios for Injury Risk", fontsize=15,
                 fontweight="bold")
    ax.invert_yaxis()
    fig.tight_layout()
    _save(fig, "fig_cox_forest.png")
    return ctv


# ================================================================
#  3. LOG-LOG PH CHECK  (Figure 3)
# ================================================================
def fig_loglog_ph_check(df):
    print("Generating log-log PH check...")
    fig, ax = plt.subplots(figsize=(10, 6.5))

    gap_order = ["B2B", "short", "normal", "extended"]
    colors = {"B2B": "#e41a1c", "short": "#ff7f00",
              "normal": "#377eb8", "extended": "#4daf4a"}

    for gap in gap_order:
        mask = df["gap_type"] == gap
        sub = df[mask].copy()
        if sub.empty:
            continue

        kmf = KaplanMeierFitter()
        durations = sub["t_stop"] - sub["t_start"]
        durations = durations.clip(lower=0.001)
        kmf.fit(durations, event_observed=sub["event"])

        sf = kmf.survival_function_.copy()
        sf = sf[sf.iloc[:, 0] > 0]
        log_t = np.log(sf.index.values + 1e-6)
        log_log_s = np.log(-np.log(sf.iloc[:, 0].values))

        ax.plot(log_t, log_log_s, color=colors[gap], linewidth=2.2,
                label=f"{gap} (n={mask.sum():,})")

    ax.set_xlabel("log(Cumulative Minutes)")
    ax.set_ylabel("log(-log(S(t)))")
    ax.set_title("Log-Log Survival Plot by Gap Type\n(Parallel = PH assumption holds)",
                 fontsize=14)
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    _save(fig, "fig_loglog_ph_check.png")


# ================================================================
#  4. PAMM BASELINE HAZARD  (Figure 4)
# ================================================================
def fig_pamm_baseline(pamm_result):
    print("Generating PAMM baseline hazard...")
    from src.models.pamm import plot_baseline_hazard
    # Monkey-patch font sizes via rcParams (already set globally)
    fig = plot_baseline_hazard(
        pamm_result,
        save_path=str(FIG_DIR / "fig_pamm_baseline_hazard"),
    )
    if fig is not None:
        plt.close(fig)


# ================================================================
#  5. HAZARD SURFACE  (Figure 5)
# ================================================================
def fig_hazard_surface(pamm_result):
    print("Generating hazard surface...")
    from src.models.pamm import plot_hazard_surface
    fig = plot_hazard_surface(
        pamm_result,
        save_path=str(FIG_DIR / "fig_pamm_hazard_surface"),
    )
    if fig is not None:
        plt.close(fig)


# ================================================================
#  6. WCE WEIGHT FUNCTION  (Figure 6)
# ================================================================
def fig_wce_weight(wce_coeffs, basis_on_lags, wce_config, cov_wce=None):
    print("Generating WCE weight function...")
    lags = np.arange(1, wce_config.lag_window + 1)
    w_hat = basis_on_lags @ wce_coeffs

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.axhline(0, color="gray", linestyle="--", alpha=0.5, linewidth=1)

    if cov_wce is not None:
        w_var = np.diag(basis_on_lags @ cov_wce @ basis_on_lags.T)
        w_se = np.sqrt(w_var)
        ax.fill_between(lags, w_hat - 1.96 * w_se, w_hat + 1.96 * w_se,
                        alpha=0.2, color="#1f77b4")

    ax.plot(lags, w_hat, "o-", color="#1f77b4", linewidth=2.5, markersize=8)

    # Annotate
    ax.annotate("Recent games\ncontribute more", xy=(1, w_hat[0]),
                xytext=(2.5, w_hat[0] * 0.7),
                fontsize=12, fontstyle="italic", color="#d62728",
                arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.5))

    ax.set_xlabel("Lag (Games)")
    ax.set_ylabel(r"Weight $\hat{w}(\ell)$")
    ax.set_title("Estimated Fatigue Decay: WCE Weight Function", fontsize=15,
                 fontweight="bold")
    ax.set_xticks(lags)
    ax.legend(["Weight function $w(\\ell)$"], fontsize=12, loc="lower right")
    fig.tight_layout()
    _save(fig, "fig_wce_weight_function.png")


# ================================================================
#  7. MODEL CALIBRATION  (Figure 7)
# ================================================================
def fig_calibration(pamm_pred, wce_pred, events):
    print("Generating calibration plot...")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))

    for ax, (name, pred) in zip(axes, [("PAMM", pamm_pred), ("PAMM + WCE", wce_pred)]):
        n_groups = 10
        sorted_idx = np.argsort(pred)
        groups = np.array_split(sorted_idx, n_groups)

        pred_rates = [pred[g].mean() for g in groups]
        obs_rates = [events[g].mean() for g in groups]

        lim = max(max(pred_rates), max(obs_rates)) * 1.15
        ax.plot([-0.005, lim], [-0.005, lim], "--", color="gray", alpha=0.6,
                linewidth=1, label="Perfect calibration")
        ax.scatter(pred_rates, obs_rates, s=80, color="#336699", zorder=5)

        ax.set_xlabel("Predicted Event Rate", fontsize=13)
        ax.set_ylabel("Observed Event Rate", fontsize=13)
        ax.set_title(f"Calibration: {name}", fontsize=14, fontweight="bold")
        ax.legend(fontsize=11)
        ax.set_xlim(-0.005, lim)
        ax.set_ylim(-0.005, lim)
        ax.tick_params(labelsize=11)

    fig.suptitle("Model Calibration Comparison", fontsize=15, fontweight="bold", y=1.02)
    fig.tight_layout()
    _save(fig, "fig_model_calibration.png")


# ================================================================
#  8. CAUSAL DAG  (Figure 8)
# ================================================================
def fig_dag():
    print("Generating causal DAG...")
    from src.models.causal_dag import plot_dag
    fig = plot_dag(save_path=str(FIG_DIR / "fig_dag"))
    if fig is not None:
        plt.close(fig)


# ================================================================
#  APPENDIX: Event Distribution
# ================================================================
def fig_event_distribution(df):
    print("Generating event distribution...")
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))

    # Position
    ax = axes[0, 0]
    pos_rates = df.groupby("position_approx")["event"].mean() * 100
    pos_rates = pos_rates.sort_values(ascending=False)
    ax.bar(pos_rates.index, pos_rates.values, color="#4e79a7")
    ax.set_ylabel("Event %")
    ax.set_xlabel("Position")
    ax.set_title("Event Rate by Position (%)", fontweight="bold")

    # Gap type
    ax = axes[0, 1]
    gap_rates = df.groupby("gap_type")["event"].mean() * 100
    gap_order = ["B2B", "short", "normal", "extended"]
    gap_rates = gap_rates.reindex(gap_order).dropna()
    ax.bar(gap_rates.index, gap_rates.values, color="#f28e2b")
    ax.set_ylabel("Event %")
    ax.set_xlabel("Gap Type")
    ax.set_title("Event Rate by Gap Type (%)", fontweight="bold")

    # Season phase
    ax = axes[1, 0]
    phase_rates = df.groupby("season_phase")["event"].mean() * 100
    phase_order = ["early", "mid", "late"]
    phase_rates = phase_rates.reindex(phase_order).dropna()
    ax.bar(phase_rates.index, phase_rates.values, color="#59a14f")
    ax.set_ylabel("Event %")
    ax.set_xlabel("Season Phase")
    ax.set_title("Event Rate by Season Phase (%)", fontweight="bold")

    # Body part
    ax = axes[1, 1]
    if "body_part" in df.columns:
        bp_counts = df[df["event"] == 1]["body_part"].value_counts().head(10)
        bp_counts = bp_counts.sort_values()
        ax.barh(bp_counts.index, bp_counts.values, color="#b07aa1")
        ax.set_xlabel("Count")
        ax.set_title("Top 10 Injury Body Parts", fontweight="bold")
    else:
        ax.text(0.5, 0.5, "No body_part column", ha="center", va="center",
                transform=ax.transAxes, fontsize=13)

    fig.tight_layout(h_pad=3, w_pad=3)
    _save(fig, "fig_event_distribution.png")


# ================================================================
#  APPENDIX: Cumulative Hazard by Position
# ================================================================
def fig_cumhaz_position(df):
    print("Generating cumulative hazard by position...")
    from lifelines import NelsonAalenFitter

    fig, ax = plt.subplots(figsize=(10, 6.5))
    positions = sorted(df["position_approx"].dropna().unique())
    colors_pos = plt.cm.Set2(np.linspace(0, 1, len(positions)))

    for pos, color in zip(positions, colors_pos):
        sub = df[df["position_approx"] == pos]
        naf = NelsonAalenFitter()
        durations = sub["t_stop"] - sub["t_start"]
        durations = durations.clip(lower=0.001)
        naf.fit(durations, event_observed=sub["event"],
                label=f"{pos} (n={len(sub):,})")
        naf.plot_cumulative_hazard(ax=ax, color=color, linewidth=2)

    ax.set_xlabel("Cumulative Minutes Played")
    ax.set_ylabel("Cumulative Hazard")
    ax.set_title("Nelson-Aalen Cumulative Hazard by Position")
    ax.legend(fontsize=11)
    fig.tight_layout()
    _save(fig, "fig_cumhaz_position.png")


# ================================================================
#  APPENDIX: Workload Distributions
# ================================================================
def fig_workload_dist(df):
    print("Generating workload distributions...")
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))

    cols = [("minutes", "Minutes Per Game"),
            ("recent_load_7d", "Recent 7-Day Load (min)"),
            ("load_ratio", "Acute:Chronic Load Ratio"),
            ("consecutive_games", "Consecutive Games")]

    for ax, (col, label) in zip(axes.flat, cols):
        if col not in df.columns:
            ax.text(0.5, 0.5, f"Column '{col}' not found", ha="center",
                    va="center", transform=ax.transAxes)
            continue

        no_event = df[df["event"] == 0][col].dropna()
        event = df[df["event"] == 1][col].dropna()

        bins = np.linspace(
            min(no_event.min(), event.min()),
            np.percentile(pd.concat([no_event, event]), 99),
            40
        )

        ax.hist(no_event, bins=bins, alpha=0.6, density=True, color="#7bafd4",
                label="No event")
        ax.hist(event, bins=bins, alpha=0.6, density=True, color="#e8945a",
                label="Event")
        ax.set_xlabel(label)
        ax.set_title(label, fontweight="bold")
        ax.legend(fontsize=11)

    fig.suptitle("Workload Distributions: Event vs No Event", fontsize=15,
                 fontweight="bold", y=1.01)
    fig.tight_layout()
    _save(fig, "fig_workload_dist.png")


# ================================================================
#  APPENDIX: Cluster Radar
# ================================================================
def fig_cluster_radar(df):
    print("Generating cluster radar...")
    if "workload_tier" not in df.columns:
        print("  Skipping: no workload_tier column")
        return

    stats_cols = [c for c in ["minutes", "games_played", "recent_load_7d",
                              "recent_load_14d", "consecutive_games",
                              "rest_days", "age", "bmi"]
                  if c in df.columns]

    # Compute cluster means
    tier_means = df.groupby("workload_tier")[stats_cols].mean()
    # Normalize 0-1
    tier_norm = (tier_means - tier_means.min()) / (tier_means.max() - tier_means.min() + 1e-9)

    tiers = tier_norm.index.tolist()
    categories = [c.replace("_", " ").title() for c in stats_cols]
    N = len(categories)

    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]

    tier_colors = {"High-Usage Star": "#e41a1c", "Starting Role Player": "#ff7f00",
                   "Rotation Player": "#377eb8", "Low-Minutes Reserve": "#999999"}

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))

    for tier in tiers:
        values = tier_norm.loc[tier].tolist()
        values += values[:1]
        color = tier_colors.get(tier, "#333333")
        ax.plot(angles, values, "o-", linewidth=2, color=color, label=tier, markersize=5)
        ax.fill(angles, values, alpha=0.08, color=color)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=11)
    ax.set_ylim(0, 1.05)
    ax.set_title("Cluster Profiles (Normalized Centroids)", fontsize=14,
                 fontweight="bold", pad=25)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.18),
              fontsize=10, ncol=2, framealpha=0.9)
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    _save(fig, "fig_cluster_radar.png")


# ================================================================
#  APPENDIX: Injury Rate by Tier
# ================================================================
def fig_injury_rate_tier(df):
    print("Generating injury rate by tier...")
    if "workload_tier" not in df.columns:
        print("  Skipping: no workload_tier column")
        return

    tier_stats = df.groupby("workload_tier").agg(
        events=("event", "sum"),
        total_minutes=("minutes", "sum")
    )
    tier_stats["rate_per_1000"] = tier_stats["events"] / tier_stats["total_minutes"] * 1000

    tier_order = ["High-Usage Star", "Starting Role Player",
                  "Rotation Player", "Low-Minutes Reserve"]
    tier_stats = tier_stats.reindex(tier_order).dropna()

    tier_colors = ["#e41a1c", "#ff7f00", "#377eb8", "#999999"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    # Event counts
    ax = axes[0]
    ax.barh(tier_stats.index, tier_stats["events"], color=tier_colors)
    for i, v in enumerate(tier_stats["events"]):
        ax.text(v + 5, i, f"{int(v)}", va="center", fontsize=12)
    ax.set_xlabel("Number of Injury Events")
    ax.set_title("Injury Events by Workload Tier", fontweight="bold")

    # Rate per 1000 min
    ax = axes[1]
    ax.barh(tier_stats.index, tier_stats["rate_per_1000"], color=tier_colors)
    for i, v in enumerate(tier_stats["rate_per_1000"]):
        ax.text(v + 0.03, i, f"{v:.3f}", va="center", fontsize=12)
    ax.set_xlabel("Injury Rate per 1,000 Minutes")
    ax.set_title("Injury Rate by Workload Tier", fontweight="bold")

    fig.tight_layout(w_pad=4)
    _save(fig, "fig_injury_rate_tier.png")


# ================================================================
#  APPENDIX: Correlation Matrix
# ================================================================
def fig_correlation(df):
    print("Generating correlation matrix...")
    import seaborn as sns

    corr_cols = [c for c in ["minutes", "cum_minutes", "rest_days", "is_b2b",
                             "recent_load_7d", "recent_load_14d", "recent_load_28d",
                             "load_ratio", "consecutive_games", "game_number",
                             "is_home", "age", "bmi", "event"]
                 if c in df.columns]

    corr = df[corr_cols].corr()

    # Clean labels
    label_map = {
        "minutes": "Minutes", "cum_minutes": "Cum. Minutes",
        "rest_days": "Rest Days", "is_b2b": "B2B",
        "recent_load_7d": "Load 7d", "recent_load_14d": "Load 14d",
        "recent_load_28d": "Load 28d", "load_ratio": "Load Ratio",
        "consecutive_games": "Consec. Games", "game_number": "Game #",
        "is_home": "Home", "age": "Age", "bmi": "BMI", "event": "Event"
    }
    clean_labels = [label_map.get(c, c) for c in corr.columns]

    fig, ax = plt.subplots(figsize=(10, 9))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
                center=0, square=True, linewidths=0.5,
                xticklabels=clean_labels, yticklabels=clean_labels,
                annot_kws={"size": 10}, ax=ax,
                cbar_kws={"shrink": 0.8})
    ax.set_title("Covariate Correlation Matrix", fontsize=15, fontweight="bold",
                 pad=15)
    ax.tick_params(labelsize=11)
    fig.tight_layout()
    _save(fig, "fig_correlation.png")


# ================================================================
#  APPENDIX: E-Value Sensitivity
# ================================================================
def fig_evalue():
    print("Generating E-value sensitivity...")
    from src.models.sensitivity import plot_evalue_contour

    observed_hrs = {
        "tier_Rotation Player": (0.841, 0.740, 0.956),
        "recent_load_7d": (0.992, 0.990, 0.993),
        "gap_short": (1.003, 0.860, 1.170),
        "gap_extended": (1.004, 0.841, 1.199),
    }
    fig = plot_evalue_contour(observed_hrs,
                              save_path=str(FIG_DIR / "fig_evalue_sensitivity"))
    if fig is not None:
        plt.close(fig)


# ================================================================
#  APPENDIX: Robustness / Lag Sensitivity
# ================================================================
def fig_robustness_lag(df, ped_df):
    print("Generating lag sensitivity analysis...")
    from src.models.wce import (
        WCEConfig, build_lag_matrix, build_lag_matrix_for_ped,
        build_wce_design_matrix,
    )
    from src.models.pamm import fit_pamm

    fig, ax = plt.subplots(figsize=(10, 6))
    lag_colors = {7: "#2b2d42", 10: "#00838f", 12: "#7cb342"}

    for L in [7, 10, 12]:
        wce_cfg = WCEConfig(lag_window=L)
        try:
            lag_orig = build_lag_matrix(df, wce_cfg)
            lag_ped = build_lag_matrix_for_ped(ped_df, lag_orig, df)
            wce_mat, basis = build_wce_design_matrix(lag_ped, wce_cfg)
            n_b = wce_mat.shape[1]
            col_names = [f"wce_{i}" for i in range(n_b)]

            result = fit_pamm(ped_df, wce_matrix=wce_mat,
                              wce_col_names=col_names)
            wce_start = result.column_info["wce"]["start"]
            wce_end = result.column_info["wce"]["end"]
            wce_coefs = result.fit_result.params[wce_start:wce_end]

            lags = np.arange(1, L + 1)
            w = basis @ wce_coefs

            ax.plot(lags, w, "o-", color=lag_colors[L], linewidth=2.2,
                    markersize=6, label=f"L={L}")
        except Exception as e:
            print(f"  Warning: L={L} failed: {e}")

    ax.axhline(0, color="gray", linestyle="--", alpha=0.5)
    ax.set_xlabel("Lag (Games)")
    ax.set_ylabel(r"Weight $w(\ell)$")
    ax.set_title("Lag Window Sensitivity Analysis", fontsize=15, fontweight="bold")
    ax.legend(fontsize=12)
    fig.tight_layout()
    _save(fig, "fig_robustness_lag_sensitivity.png")


# ================================================================
#  APPENDIX: Fatigue Distribution
# ================================================================
def fig_fatigue_dist(df, fatigue_scores):
    print("Generating fatigue distribution...")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    # Histogram
    ax = axes[0]
    event_col = "ped_event" if "ped_event" in df.columns else "event"
    no_inj = fatigue_scores[df[event_col] == 0]
    inj = fatigue_scores[df[event_col] == 1]
    bins = np.linspace(fatigue_scores.min(), fatigue_scores.max(), 50)

    ax.hist(no_inj, bins=bins, alpha=0.6, color="#7bafd4", label="No injury")
    ax.hist(inj, bins=bins, alpha=0.6, color="#e8945a", label="Injury")
    ax.set_xlabel("Fatigue Score")
    ax.set_ylabel("Count")
    ax.set_title("Fatigue Score Distribution", fontweight="bold")
    ax.legend(fontsize=12)

    # By tier
    ax = axes[1]
    if "workload_tier" in df.columns:
        tier_order = ["High-Usage Star", "Starting Role Player",
                      "Rotation Player", "Low-Minutes Reserve"]
        tier_means = []
        tier_labels = []
        for t in tier_order:
            mask = df["workload_tier"] == t
            if mask.any():
                tier_means.append(fatigue_scores[mask].mean())
                tier_labels.append(t)

        tier_colors = ["#e41a1c", "#ff7f00", "#377eb8", "#999999"]
        ax.barh(tier_labels, tier_means, color=tier_colors[:len(tier_labels)])
        ax.set_xlabel("Mean Fatigue Score")
        ax.set_title("Mean Fatigue by Workload Tier", fontweight="bold")

    fig.tight_layout(w_pad=3)
    _save(fig, "fig_fatigue_distribution.png")


# ================================================================
#  APPENDIX: Cox Schoenfeld / Partial Effects
# ================================================================
def fig_schoenfeld(ctv, df):
    print("Generating Schoenfeld / partial effects...")
    from src.models.cox_baseline import prepare_first_event_data, plot_schoenfeld
    try:
        df_first = prepare_first_event_data(df)
        fig = plot_schoenfeld(ctv, df_first,
                              save_path=str(FIG_DIR / "fig_cox_schoenfeld"))
        if fig is not None:
            plt.close(fig)
    except Exception as e:
        print(f"  Warning: Schoenfeld plot failed: {e}")


# ================================================================
#  APPENDIX: WCE Exposure-Lag-Response Surface
# ================================================================
def fig_elr_surface(wce_coeffs, wce_config):
    print("Generating exposure-lag-response surface...")
    from src.models.wce import plot_exposure_lag_response
    fig = plot_exposure_lag_response(
        wce_coeffs, wce_config,
        save_path=str(FIG_DIR / "fig_wce_exposure_lag_response"),
    )
    if fig is not None:
        plt.close(fig)


# ================================================================
#  APPENDIX: Rest Threshold Contours
# ================================================================
def fig_rest_thresholds(pamm_result, df):
    print("Generating rest threshold contours...")
    try:
        from src.models.rest_thresholds import plot_rest_threshold_contours
        fig = plot_rest_threshold_contours(
            pamm_result, df,
            save_path=str(FIG_DIR / "fig_rest_thresholds"),
        )
        if fig is not None:
            plt.close(fig)
    except Exception as e:
        print(f"  Warning: rest thresholds failed: {e}")


# ================================================================
#  APPENDIX: Player Hazard Trajectories
# ================================================================
def fig_player_hazards(df, pamm_result):
    print("Generating player hazard trajectories...")
    try:
        from src.analysis.counterfactual import plot_player_hazard_case_studies
        players = ["Anthony Davis", "Kawhi Leonard", "Joel Embiid", "LeBron James"]
        fig = plot_player_hazard_case_studies(
            df, pamm_result, players,
            save_path=str(FIG_DIR / "fig_player_hazard_trajectories"),
        )
        if fig is not None:
            plt.close(fig)
    except Exception as e:
        print(f"  Warning: player hazards failed: {e}")


# ================================================================
#  APPENDIX: Counterfactual Comparison
# ================================================================
def fig_counterfactual(df, pamm_result):
    print("Generating counterfactual comparison...")
    from src.analysis.counterfactual import (
        run_counterfactual_analysis, plot_counterfactual_comparison
    )
    try:
        cf_df = run_counterfactual_analysis(df, pamm_result)
        fig = plot_counterfactual_comparison(
            cf_df,
            save_path=str(FIG_DIR / "fig_counterfactual_comparison"),
        )
        if fig is not None:
            plt.close(fig)
    except Exception as e:
        print(f"  Warning: counterfactual failed: {e}")


# ================================================================
#  MAIN PIPELINE
# ================================================================
def main():
    import logging
    logging.basicConfig(level=logging.WARNING)

    df = load_data()

    # ----- Data-only figures (no model fitting) -----
    fig_km_gap_type(df)
    fig_loglog_ph_check(df)
    fig_event_distribution(df)
    fig_cumhaz_position(df)
    fig_workload_dist(df)
    fig_cluster_radar(df)
    fig_injury_rate_tier(df)
    fig_correlation(df)
    fig_dag()
    fig_evalue()

    # ----- Cox model -----
    from src.models.cox_baseline import prepare_covariates
    df_prep = prepare_covariates(df)
    ctv = fig_cox_forest(df)
    fig_schoenfeld(ctv, df_prep)

    # ----- PAMM model -----
    print("\nFitting PAMM model...")
    from src.models.ped import PEDConfig, compute_cut_points, convert_to_ped
    from src.models.pamm import PAMMConfig, fit_pamm

    # Create tier dummies before PED conversion
    if "workload_tier" in df.columns:
        tier_dummies = pd.get_dummies(df["workload_tier"], prefix="tier")
        # Drop reference category (Low-Minutes Reserve)
        tier_dummies = tier_dummies.drop(
            columns=[c for c in tier_dummies.columns if "Low-Minutes" in c],
            errors="ignore",
        )
        df = pd.concat([df, tier_dummies], axis=1)

    ped_cfg = PEDConfig(n_intervals=20)
    cut_points = compute_cut_points(
        df["t_stop"].values, df["event"].values, ped_cfg
    )
    # Covariates needed by PAMM
    pamm_covariates = [
        c for c in ["rest_days", "age", "bmi", "is_home",
                     "tier_High-Usage Star", "tier_Starting Role Player",
                     "tier_Rotation Player", "minutes", "cum_minutes",
                     "recent_load_7d", "recent_load_14d", "recent_load_28d",
                     "game_number", "season"]
        if c in df.columns
    ]
    ped_df = convert_to_ped(df, cut_points, covariate_cols=pamm_covariates)
    print(f"  PED: {len(ped_df):,} rows")

    pamm_result = fit_pamm(ped_df)
    fig_pamm_baseline(pamm_result)
    fig_hazard_surface(pamm_result)

    # ----- WCE model -----
    print("\nFitting PAMM + WCE model...")
    from src.models.wce import (
        WCEConfig, build_lag_matrix, build_lag_matrix_for_ped,
        build_wce_design_matrix,
    )
    from src.models.ped import build_bspline_basis

    wce_cfg = WCEConfig(lag_window=10)

    # Build lag matrix on original data, then map to PED rows
    lag_matrix_orig = build_lag_matrix(df, wce_cfg)
    lag_matrix_ped = build_lag_matrix_for_ped(ped_df, lag_matrix_orig, df)

    # Build WCE design matrix from lag matrix
    wce_matrix, basis_on_lags = build_wce_design_matrix(lag_matrix_ped, wce_cfg)
    n_basis = wce_matrix.shape[1]
    wce_col_names = [f"wce_{i}" for i in range(n_basis)]

    wce_result = fit_pamm(ped_df, wce_matrix=wce_matrix,
                          wce_col_names=wce_col_names)

    # Extract WCE coefficients
    wce_start = wce_result.column_info["wce"]["start"]
    wce_end = wce_result.column_info["wce"]["end"]
    wce_coeffs = wce_result.fit_result.params[wce_start:wce_end]

    # Covariance for WCE coefficients
    try:
        full_cov = wce_result.fit_result.cov_params()
        cov_wce = full_cov[wce_start:wce_end, wce_start:wce_end]
    except Exception:
        cov_wce = None

    fig_wce_weight(wce_coeffs, basis_on_lags, wce_cfg, cov_wce)
    fig_elr_surface(wce_coeffs, wce_cfg)

    # ----- Calibration -----
    # Use fitted values from the model results
    from src.models.pamm import build_pamm_design_matrix as _build_dm
    pamm_X, _ = _build_dm(ped_df, pamm_result.config)
    pamm_offset = ped_df["offset"].values
    pamm_pred = np.exp(pamm_X @ pamm_result.fit_result.params + pamm_offset)

    # WCE model: rebuild design matrix with WCE columns appended
    wce_X_base, _ = _build_dm(ped_df, wce_result.config)
    wce_X = np.hstack([wce_X_base, wce_matrix])
    wce_offset = ped_df["offset"].values
    wce_pred = np.exp(wce_X @ wce_result.fit_result.params + wce_offset)
    events = ped_df["ped_event"].values.astype(float)
    fig_calibration(pamm_pred, wce_pred, events)

    # ----- Fatigue score -----
    fatigue_scores_ped = (basis_on_lags @ wce_coeffs)
    # Compute per-observation fatigue from WCE features
    wce_features = wce_matrix  # n_obs x n_basis
    fatigue_all = wce_features @ wce_coeffs
    # Map back to original df length (approximate)
    fig_fatigue_dist(ped_df, fatigue_all)

    # ----- Model-dependent appendix figures -----
    fig_rest_thresholds(pamm_result, df)
    fig_player_hazards(df, pamm_result)
    fig_counterfactual(df, pamm_result)

    # ----- Lag sensitivity -----
    try:
        fig_robustness_lag(df, ped_df)
    except Exception as e:
        print(f"  Warning: lag sensitivity failed: {e}")

    # ----- Player timelines (separate script) -----
    print("\nRegenerating player timelines...")
    timeline_script = Path(__file__).parent / "generate_player_timelines.py"
    if timeline_script.exists():
        import subprocess
        python_exe = str(PROJECT_ROOT / ".venv" / "Scripts" / "python.exe")
        subprocess.run([python_exe, str(timeline_script)], check=True)
    else:
        print("  Skipping: generate_player_timelines.py not found")

    print(f"\nDone! All figures saved to {FIG_DIR}")


if __name__ == "__main__":
    main()
