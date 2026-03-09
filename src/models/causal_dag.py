"""Causal DAG specification for NBA load management study.

Formalizes the causal structure underlying the healthy-worker selection bias.
The DAG identifies the collider at "Playing" that opens a non-causal path
when conditioning on game participation (i.e., analyzing only played games).

References:
    Shrier (2022) — Causal inference in sports injury research
    Impellizzeri (2024) — Workload-injury causal framework
    Kalkhoven (2024) — Selection bias in sport epidemiology
"""

import logging
from dataclasses import dataclass, field
from typing import Optional

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_FIG_DIR = "papers/figures"


@dataclass(frozen=True)
class DAGNode:
    """Node in the causal DAG."""
    name: str
    label: str
    x: float
    y: float
    observed: bool = True


@dataclass(frozen=True)
class DAGEdge:
    """Directed edge in the causal DAG."""
    source: str
    target: str
    label: str = ""
    style: str = "solid"  # "solid" or "dashed" for unobserved


# Causal DAG for NBA load management
DAG_NODES = [
    DAGNode("U_fitness", "U (Latent\nFitness)", -0.5, 2.5, observed=False),
    DAGNode("age", "Age /\nPhysical", -0.5, -0.2, observed=True),
    DAGNode("prior_injury", "Prior\nInjury", 1.8, 4.0, observed=True),
    DAGNode("cumulative_load", "Cumulative\nLoad", 1.8, 0.5, observed=True),
    DAGNode("playing", "Playing\n(Selection)", 3.8, 2.5, observed=True),
    DAGNode("minutes", "Minutes\nPlayed", 5.8, 0.5, observed=True),
    DAGNode("rest_days", "Rest\nDays", 5.8, 4.0, observed=True),
    DAGNode("injury", "Injury", 7.8, 2.5, observed=True),
]

DAG_EDGES = [
    # Latent fitness affects both selection and injury
    DAGEdge("U_fitness", "playing", "selection", "dashed"),
    DAGEdge("U_fitness", "injury", "direct protection", "dashed"),
    # Age/physical affects load capacity (injury effect mediated through load)
    DAGEdge("age", "cumulative_load", ""),
    # Prior injury affects fitness and future risk
    DAGEdge("prior_injury", "U_fitness", "", "dashed"),
    DAGEdge("prior_injury", "playing", "rest decision"),
    DAGEdge("prior_injury", "injury", "recurrence"),
    # Cumulative load affects playing decision and injury
    DAGEdge("cumulative_load", "playing", "load mgmt"),
    DAGEdge("cumulative_load", "injury", "fatigue"),
    # Playing is a COLLIDER — conditioning opens non-causal path
    DAGEdge("playing", "minutes", ""),
    DAGEdge("playing", "rest_days", ""),
    # Minutes and rest affect injury
    DAGEdge("minutes", "cumulative_load", "accumulation"),
    DAGEdge("minutes", "injury", "acute workload"),
    DAGEdge("rest_days", "injury", "recovery"),
]


def _savefig(fig: plt.Figure, save_path: str, dpi: int = 300) -> None:
    """Save figure as PNG and PDF."""
    from pathlib import Path
    p = Path(save_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    stem = p.parent / p.stem
    fig.savefig(stem.with_suffix(".png"), dpi=dpi, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    logger.info(f"Figure saved: {stem}.png + .pdf")


def build_dag() -> dict:
    """Build the causal DAG as a structured dictionary.

    Returns:
        Dict with 'nodes', 'edges', and 'colliders' keys.
    """
    nodes = {n.name: n for n in DAG_NODES}
    edges = DAG_EDGES

    # Identify colliders (nodes with 2+ parents)
    parent_counts: dict[str, list[str]] = {}
    for edge in edges:
        parent_counts.setdefault(edge.target, []).append(edge.source)
    colliders = [name for name, parents in parent_counts.items() if len(parents) >= 2]

    dag = {
        "nodes": nodes,
        "edges": edges,
        "colliders": colliders,
    }

    logger.info(
        f"DAG: {len(nodes)} nodes, {len(edges)} edges, "
        f"colliders: {colliders}"
    )
    return dag


def plot_dag(
    save_path: Optional[str] = None,
    highlight_collider: bool = True,
    annotate_bias: bool = True,
) -> plt.Figure:
    """Plot publication-quality causal DAG.

    Args:
        save_path: Path for saving figure.
        highlight_collider: Whether to highlight collider nodes.
        annotate_bias: Whether to annotate the selection bias path.

    Returns:
        matplotlib Figure.
    """
    if save_path is None:
        save_path = f"{DEFAULT_FIG_DIR}/fig_causal_dag"

    dag = build_dag()
    nodes = dag["nodes"]
    colliders = dag["colliders"]

    fig, ax = plt.subplots(figsize=(14, 8))
    ax.set_xlim(-1.5, 9.5)
    ax.set_ylim(-1.2, 5.5)
    ax.set_aspect("equal")
    ax.axis("off")

    node_radius = 0.5
    node_positions = {}

    # Draw nodes
    for name, node in nodes.items():
        node_positions[name] = (node.x, node.y)

        is_collider = highlight_collider and name in colliders
        is_unobserved = not node.observed

        if is_collider:
            facecolor = "#FFD700"
            edgecolor = "#B8860B"
            linewidth = 2.5
        elif is_unobserved:
            facecolor = "#E8E8E8"
            edgecolor = "#999999"
            linewidth = 2.0
        else:
            facecolor = "#B3D9FF"
            edgecolor = "#336699"
            linewidth = 1.5

        linestyle = "dashed" if is_unobserved else "solid"

        circle = plt.Circle(
            (node.x, node.y), node_radius,
            facecolor=facecolor, edgecolor=edgecolor,
            linewidth=linewidth, linestyle=linestyle,
            zorder=3,
        )
        ax.add_patch(circle)

        fontsize = 10 if "\n" in node.label else 11
        ax.text(
            node.x, node.y, node.label,
            ha="center", va="center",
            fontsize=fontsize, fontweight="bold",
            zorder=4,
        )

    # Draw edges
    for edge in dag["edges"]:
        src = node_positions[edge.source]
        tgt = node_positions[edge.target]

        # Compute arrow start/end (offset by node radius)
        dx = tgt[0] - src[0]
        dy = tgt[1] - src[1]
        dist = np.sqrt(dx**2 + dy**2)
        if dist < 1e-6:
            continue

        ux, uy = dx / dist, dy / dist
        x0 = src[0] + ux * node_radius
        y0 = src[1] + uy * node_radius
        x1 = tgt[0] - ux * (node_radius + 0.08)
        y1 = tgt[1] - uy * (node_radius + 0.08)

        linestyle = "--" if edge.style == "dashed" else "-"
        color = "#999999" if edge.style == "dashed" else "#333333"

        ax.annotate(
            "",
            xy=(x1, y1), xytext=(x0, y0),
            arrowprops=dict(
                arrowstyle="-|>",
                color=color,
                linewidth=1.5,
                linestyle=linestyle,
                shrinkA=0, shrinkB=0,
            ),
            zorder=2,
        )

        # Edge label
        if edge.label:
            # Place long-span labels closer to the target to avoid node overlap
            if edge.label == "direct protection":
                t = 0.72  # toward target (Injury) end
            else:
                t = 0.5   # midpoint
            mx = x0 + t * (x1 - x0)
            my = y0 + t * (y1 - y0)
            # Offset label perpendicular to edge
            offset = 0.28
            ax.text(
                mx - uy * offset, my + ux * offset,
                edge.label,
                fontsize=8.5, ha="center", va="center",
                color="#555555", style="italic",
                zorder=5,
                bbox=dict(boxstyle="round,pad=0.1", facecolor="white",
                          edgecolor="none", alpha=0.8),
            )

    # Annotation: selection bias explanation
    if annotate_bias:
        ax.annotate(
            "COLLIDER: Conditioning on Playing\n"
            "opens U_fitness \u2192 Playing \u2190 Cumulative_Load\n"
            "creating spurious negative association\n"
            "between load and injury",
            xy=(3.8, 2.0), xytext=(3.8, -0.8),
            fontsize=10, ha="center", va="top",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#FFF3CD", edgecolor="#FFC107"),
            arrowprops=dict(arrowstyle="-|>", color="#FFC107", linewidth=1.5),
            zorder=6,
        )

    # Legend
    legend_elements = [
        mpatches.Patch(facecolor="#B3D9FF", edgecolor="#336699", label="Observed"),
        mpatches.Patch(facecolor="#E8E8E8", edgecolor="#999999",
                       linestyle="dashed", label="Unobserved (U)"),
        mpatches.Patch(facecolor="#FFD700", edgecolor="#B8860B", label="Collider"),
    ]
    ax.legend(handles=legend_elements, loc="upper right", fontsize=11, framealpha=0.9)

    ax.set_title(
        "Causal DAG: Healthy-Worker Selection Bias in Load Management Studies",
        fontsize=15, fontweight="bold", pad=15,
    )

    plt.tight_layout()
    _savefig(fig, save_path)
    return fig


def describe_bias_paths() -> str:
    """Return a text description of the key causal and non-causal paths.

    Returns:
        Formatted string for paper Methods section.
    """
    return """
Causal Paths (of interest):
  1. Cumulative_Load → Injury  (direct fatigue effect)
  2. Minutes → Cumulative_Load → Injury  (accumulated exposure)
  3. Rest_Days → Injury  (recovery effect)

Non-Causal Paths (bias sources):
  1. Cumulative_Load → Playing ← U_fitness → Injury
     COLLIDER BIAS: Conditioning on Playing (selecting only played games)
     opens the path through U_fitness, creating a spurious negative
     association between cumulative load and injury.
     → This explains the "healthy-worker effect" in our WCE weight function.

  2. Prior_Injury → Playing ← Cumulative_Load → Injury
     Selection on playing status confounds the prior-injury → injury path.

Implications:
  - The uniformly negative WCE weight function likely reflects selection
    (healthier players accumulate more minutes) rather than a protective
    effect of workload.
  - Without measuring U_fitness directly (e.g., via internal load data),
    the causal effect of cumulative load on injury is NOT identifiable
    from public game-log data.
  - IPW on P(Playing | covariates) can partially adjust for observed
    confounders but cannot eliminate bias from unobserved U_fitness.
"""


# -- Longitudinal DAG helpers (two-timepoint time-varying confounding) ------
_NW, _NH = 1.2, 0.35   # rect half-width/height  (observed nodes)
_EW, _EH = 1.2, 0.4    # ellipse half-width/height (unobserved nodes)

def _draw_node(ax: plt.Axes, x: float, y: float, label: str, *,
               observed: bool = True, collider: bool = False,
               deconfounded: bool = False, facecolor: Optional[str] = None,
               edgecolor: Optional[str] = None) -> None:
    """Draw a rectangle (observed) or ellipse (unobserved) node."""
    fc = facecolor or ("#FFD700" if collider else "#E8E8E8" if not observed else "#B3D9FF")
    ec = edgecolor or ("#2E8B57" if deconfounded else "#B8860B" if collider
                       else "#999999" if not observed else "#336699")
    lw, ls = (2.5 if (collider or deconfounded) else 1.5,
              "dashed" if not observed else "solid")
    if observed:
        ax.add_patch(mpatches.FancyBboxPatch(
            (x - _NW/2, y - _NH/2), _NW, _NH, boxstyle="round,pad=0.05",
            facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=3))
    else:
        ax.add_patch(mpatches.Ellipse(
            (x, y), _EW, _EH*2, facecolor=fc, edgecolor=ec,
            linewidth=lw, linestyle=ls, zorder=3))
    ax.text(x, y, label, ha="center", va="center", fontsize=12, fontweight="bold", zorder=4)

def _arrow(ax: plt.Axes, src: tuple[float, float], tgt: tuple[float, float],
           *, dashed: bool = False, color: Optional[str] = None,
           crossed: bool = False) -> None:
    """Draw directed arrow; optionally crossed out with a red X."""
    c = color or ("#999999" if dashed else "#333333")
    ax.annotate("", xy=tgt, xytext=src, arrowprops=dict(
        arrowstyle="-|>", color=c, linewidth=1.5,
        linestyle="--" if dashed else "-", shrinkA=0, shrinkB=0), zorder=2)
    if crossed:
        mx, my, d = (src[0]+tgt[0])/2, (src[1]+tgt[1])/2, 0.18
        ax.plot([mx-d, mx+d], [my-d, my+d], color="#CC0000", lw=2.5, zorder=6)
        ax.plot([mx-d, mx+d], [my+d, my-d], color="#CC0000", lw=2.5, zorder=6)

def _edge_pt(cx: float, cy: float, tx: float, ty: float,
             observed: bool) -> tuple[float, float]:
    """Point on node boundary facing *(tx, ty)*."""
    dx, dy = tx - cx, ty - cy
    dist = np.sqrt(dx**2 + dy**2)
    if dist < 1e-6:
        return (cx, cy)
    hw = _NW/2 + 0.06 if observed else _EW/2 + 0.06
    hh = _NH/2 + 0.06 if observed else _EH + 0.06
    if observed:
        s = min(hw/abs(dx) if abs(dx) > 1e-6 else 1e6,
                hh/abs(dy) if abs(dy) > 1e-6 else 1e6)
    else:
        ang = np.arctan2(dy, dx)
        s = (1.0 / np.sqrt((np.cos(ang)/hw)**2 + (np.sin(ang)/hh)**2)) / dist
    return (cx + dx*s, cy + dy*s)

# Node positions: key -> (x, y, observed)
_DX_COL, _COL_GAP = 2.2, 6.5
_LONG_POS = {
    "U_t": (1.0+_DX_COL/2, 3.5, False), "L_t": (1.0, 2.0, True),
    "A_t": (1.0+_DX_COL, 2.0, True),     "Y_t": (1.0+_DX_COL/2, 0.5, True),
    "U_t1": (1.0+_COL_GAP+_DX_COL/2, 3.5, False), "L_t1": (1.0+_COL_GAP, 2.0, True),
    "A_t1": (1.0+_COL_GAP+_DX_COL, 2.0, True), "Y_t1": (1.0+_COL_GAP+_DX_COL/2, 0.5, True),
}
_LONG_EDGES: list[tuple[str, str, bool]] = [  # (source, target, dashed?)
    ("L_t","A_t",False), ("U_t","A_t",True), ("U_t","Y_t",True),
    ("A_t","Y_t",False), ("L_t","Y_t",False),
    ("A_t","L_t1",False), ("U_t","U_t1",True), ("L_t","L_t1",False),
    ("L_t1","A_t1",False), ("U_t1","A_t1",True), ("U_t1","Y_t1",True),
    ("A_t1","Y_t1",False), ("L_t1","Y_t1",False),
]
_LONG_LABELS = {"U_t": r"$U_t$", "L_t": r"$L_t$", "A_t": r"$A_t$", "Y_t": r"$Y_t$",
                "U_t1": r"$U_{t+1}$", "L_t1": r"$L_{t+1}$",
                "A_t1": r"$A_{t+1}$", "Y_t1": r"$Y_{t+1}$"}
_LONG_SUBS = {"U_t": "Latent Fitness", "L_t": "Covariates/Load",
              "A_t": "Play / Rest", "Y_t": "Injury",
              "U_t1": "Latent Fitness", "L_t1": "Covariates/Load",
              "A_t1": "Play / Rest", "Y_t1": "Injury"}

def _setup_long_axes() -> tuple[plt.Figure, plt.Axes, dict]:
    """Create figure, axes, and positions for longitudinal DAGs."""
    fig, ax = plt.subplots(figsize=(14, 7))
    ax.set_xlim(-0.5, 12.0)
    ax.set_ylim(-0.8, 5.0)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax, dict(_LONG_POS)

def _draw_long_nodes(ax: plt.Axes, pos: dict, *,
                     collider_keys: set[str] | None = None,
                     deconf_keys: set[str] | None = None) -> None:
    """Draw all 8 longitudinal nodes with subtitles."""
    coll, deconf = collider_keys or set(), deconf_keys or set()
    for key, (x, y, obs) in pos.items():
        _draw_node(ax, x, y, _LONG_LABELS[key], observed=obs,
                   collider=(key in coll), deconfounded=(key in deconf),
                   facecolor="#B3D9FF" if key in deconf else None)
        sub_y = y - (_NH/2 + 0.18) if obs else y - (_EH + 0.18)
        ax.text(x, sub_y, _LONG_SUBS[key], ha="center", va="top", fontsize=9, color="#555555")

def _draw_long_edges(ax: plt.Axes, pos: dict, *,
                     broken: set[tuple[str, str]] | None = None) -> None:
    """Draw all 13 edges; *broken* edges are greyed-out and crossed."""
    brk = broken or set()
    for sk, tk, dash in _LONG_EDGES:
        p0 = _edge_pt(*pos[sk][:2], *pos[tk][:2], pos[sk][2])
        p1 = _edge_pt(*pos[tk][:2], *pos[sk][:2], pos[tk][2])
        if (sk, tk) in brk:
            _arrow(ax, p0, p1, dashed=True, color="#CCCCCC", crossed=True)
        else:
            _arrow(ax, p0, p1, dashed=dash)

def _draw_time_labels(ax: plt.Axes, pos: dict) -> None:
    """Add 'Time t' / 'Time t+1' column headers."""
    ax.text(pos["L_t"][0]+1.1, 4.6, "Time  $t$",
            ha="center", fontsize=14, fontweight="bold", color="#336699")
    ax.text(pos["L_t1"][0]+1.1, 4.6, "Time  $t+1$",
            ha="center", fontsize=14, fontweight="bold", color="#336699")


def plot_longitudinal_dag(save_path: Optional[str] = None) -> plt.Figure:
    """Plot time-indexed DAG with colliders A_t, A_{t+1} and conditioning box."""
    if save_path is None:
        save_path = f"{DEFAULT_FIG_DIR}/fig_longitudinal_dag"
    fig, ax, pos = _setup_long_axes()
    # Conditioning box around A_t and A_{t+1}
    a_xs = [pos["A_t"][0], pos["A_t1"][0]]
    bx, by = min(a_xs) - _NW/2 - 0.4, pos["A_t"][1] - _NH/2 - 0.35
    bw, bh = max(a_xs) - min(a_xs) + _NW + 0.8, _NH + 0.7
    ax.add_patch(mpatches.FancyBboxPatch(
        (bx, by), bw, bh, boxstyle="round,pad=0.15", facecolor="none",
        edgecolor="#B8860B", linewidth=2.0, linestyle="dashed", zorder=1))
    ax.text(bx + bw/2, by - 0.15, "Conditioning: observed data  $S=1$",
            ha="center", va="top", fontsize=11, color="#B8860B", fontstyle="italic")
    _draw_long_nodes(ax, pos, collider_keys={"A_t", "A_t1"})
    _draw_long_edges(ax, pos)
    _draw_time_labels(ax, pos)
    ax.text(5.75, -0.55,
            r"Conditioning on $S_t = 1$ (game participation) opens "
            r"non-causal path  $U_t \to A_t \leftarrow L_t$",
            ha="center", va="top", fontsize=11,
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#FFF3CD", edgecolor="#FFC107"))
    ax.legend(handles=[
        mpatches.Patch(facecolor="#B3D9FF", edgecolor="#336699", label="Observed"),
        mpatches.Patch(facecolor="#E8E8E8", edgecolor="#999999",
                       linestyle="dashed", label=r"Unobserved ($U$)"),
        mpatches.Patch(facecolor="#FFD700", edgecolor="#B8860B", label=r"Collider ($A$)"),
    ], loc="upper right", fontsize=11, framealpha=0.9)
    ax.set_title("Longitudinal DAG: Time-Varying Confounding and Selection Bias",
                 fontsize=15, fontweight="bold", pad=15)
    plt.tight_layout()
    _savefig(fig, save_path)
    logger.info("Longitudinal DAG plotted with %d edges.", len(_LONG_EDGES))
    return fig


def plot_msm_identification_dag(save_path: Optional[str] = None) -> plt.Figure:
    """Plot DAG showing IPW deconfounding (no conditioning box, broken U->A edges)."""
    if save_path is None:
        save_path = f"{DEFAULT_FIG_DIR}/fig_msm_identification_dag"
    fig, ax, pos = _setup_long_axes()
    ax.text(5.75, 4.8, "IPW Pseudo-Population", ha="center", va="top",
            fontsize=15, fontweight="bold", color="#2E8B57",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#E8F5E9",
                      edgecolor="#2E8B57", linewidth=1.5))
    _draw_long_nodes(ax, pos, deconf_keys={"A_t", "A_t1"})
    _draw_long_edges(ax, pos, broken={("U_t", "A_t"), ("U_t1", "A_t1")})
    _draw_time_labels(ax, pos)
    ax.text(5.75, -0.55,
            r"IPW weights create pseudo-population where "
            r"$A_t \perp\!\!\!\perp U_t \mid \bar{L}_t$",
            ha="center", va="top", fontsize=11,
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#E8F5E9", edgecolor="#2E8B57"))
    ax.legend(handles=[
        mpatches.Patch(facecolor="#B3D9FF", edgecolor="#336699", label="Observed"),
        mpatches.Patch(facecolor="#E8E8E8", edgecolor="#999999",
                       linestyle="dashed", label=r"Unobserved ($U$)"),
        mpatches.Patch(facecolor="#B3D9FF", edgecolor="#2E8B57", label=r"Deconfounded ($A$)"),
    ], loc="upper right", fontsize=11, framealpha=0.9)
    ax.set_title("MSM Identification: IPW Removes Selection Conditioning",
                 fontsize=15, fontweight="bold", pad=15)
    plt.tight_layout()
    _savefig(fig, save_path)
    logger.info("MSM identification DAG plotted (IPW deconfounding).")
    return fig
