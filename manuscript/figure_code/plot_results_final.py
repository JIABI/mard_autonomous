#!/usr/bin/env python3
"""Create final manuscript figures from frozen OPAL result tables.

The script is read-only with respect to the experiment outputs.  It writes
publication PDFs to ``fig2`` and compact source-data CSV files to
``figure_source_data``.  Any analysis added after outcome opening is labelled
as retrospective and descriptive in both the source data and manuscript.
"""

from __future__ import annotations

from math import comb
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle
from scipy.stats import beta


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "fig2"
SOURCE = HERE / "figure_source_data"
OUT.mkdir(parents=True, exist_ok=True)
SOURCE.mkdir(parents=True, exist_ok=True)

D2 = ROOT / "OPAL_G3/outputs/opal_g3_d2_adoption_v4_development_HREF1000"
S1 = ROOT / "OPAL_G3/outputs/d2_v4_selector_frontier_stage1_v2_corrected"
S2 = ROOT / "OPAL_G3/outputs/opal_s2_d4_internal_validation"
D6C = ROOT / "OPAL_G3/outputs/opal_frontier_g3_d6_calibration_v1"
D6V = ROOT / "OPAL_G3/outputs/opal_frontier_g3_d6_independent_validation_v1"
S2_CERT = ROOT / "OPAL_G3/reports/s2_d4_full_three_class_certificate_v1"


# Colour-blind-aware, low-saturation palette used throughout the manuscript.
NAVY = "#244A64"
TEAL = "#2A7F7F"
BLUE = "#4E79A7"
GOLD = "#D39B2A"
RUST = "#C65D43"
PURPLE = "#7562A8"
GRAY = "#6B747C"
DARK = "#263238"
LIGHT = "#E9EFF2"
PALE_TEAL = "#DDEDEA"
PALE_GOLD = "#F5E9C9"
PALE_RUST = "#F3DCD6"
WHITE = "#FFFFFF"

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 9.6,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.8,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "legend.fontsize": 8.4,
        "axes.linewidth": 0.85,
        "axes.edgecolor": DARK,
        "axes.labelcolor": DARK,
        "text.color": DARK,
        "xtick.color": DARK,
        "ytick.color": DARK,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,
    }
)


def clean_axis(ax, grid: str | None = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid:
        ax.grid(axis=grid, color="#D8E0E4", lw=0.55, alpha=0.8, zorder=0)
    ax.set_axisbelow(True)


def panel(ax, letter: str) -> None:
    ax.text(
        -0.13,
        1.08,
        letter,
        transform=ax.transAxes,
        fontsize=14,
        fontweight="bold",
        va="top",
        ha="left",
        color="#111111",
    )


def save(fig: plt.Figure, stem: str) -> None:
    fig.savefig(OUT / f"{stem}.pdf", dpi=600)
    fig.savefig(OUT / f"{stem}.png", dpi=300)
    plt.close(fig)


def cp_upper_zero(n: int, alpha: float) -> float:
    return 1.0 - alpha ** (1.0 / n)


def cp_interval(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    lo = 0.0 if k == 0 else beta.ppf(alpha / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - alpha / 2, k + 1, n - k)
    return float(lo), float(hi)


def figure_1_framework_vector_trace() -> None:
    # Preserve the author's original asymmetric 1152 x 928 composition:
    # the physical/certification panels are wider than the bound/adoption panels.
    fig = plt.figure(figsize=(7.2, 5.80))
    gs = fig.add_gridspec(
        2, 2, width_ratios=[1.92, 1.0], hspace=0.40, wspace=0.18
    )

    # a | A scientific campaign in which useful evidence arrives after commitment.
    ax = fig.add_subplot(gs[0, 0])
    panel(ax, "a")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("Evidence arrives after commitment", loc="left", fontweight="bold")

    # Sample bank: a compact microplate with individually coloured wells.
    ax.add_patch(Polygon(
        [[0.015, 0.48], [0.275, 0.48], [0.245, 0.69], [0.045, 0.69]],
        closed=True, facecolor="#E7ECEF", edgecolor="#7E98A7", linewidth=1.0,
    ))
    well_cols = [TEAL, "#6C9E9B", BLUE, GOLD, TEAL, BLUE, GOLD, "#A8B6BA"]
    for idx, col in enumerate(well_cols):
        rr, cc = divmod(idx, 4)
        x0 = 0.050 + 0.053 * cc + 0.010 * rr
        y0 = 0.610 - 0.079 * rr
        ax.add_patch(FancyBboxPatch(
            (x0, y0), 0.042, 0.051,
            boxstyle="round,pad=0.004,rounding_size=0.010",
            facecolor=col, edgecolor=NAVY, linewidth=0.55,
        ))
    ax.text(0.145, 0.42, "sample bank", ha="center", va="top",
            fontsize=7.7, color=DARK)

    # Early evidence passes to a recognisable measurement stage.
    ax.annotate("", xy=(0.385, 0.575), xytext=(0.290, 0.575),
                arrowprops={"arrowstyle": "-|>", "color": NAVY, "lw": 1.5})
    ax.text(0.336, 0.655, "early evidence\n$X$", ha="center", va="bottom",
            fontsize=7.7, color=DARK, linespacing=1.0)
    ax.add_patch(Polygon(
        [[0.39, 0.45], [0.61, 0.45], [0.58, 0.58], [0.42, 0.58]],
        closed=True, facecolor="#A7B7C0", edgecolor=NAVY, linewidth=1.0,
    ))
    ax.add_patch(Rectangle((0.438, 0.495), 0.103, 0.045,
                           facecolor=WHITE, edgecolor=NAVY, linewidth=0.8))
    ax.add_patch(Rectangle((0.456, 0.512), 0.068, 0.016,
                           facecolor=PALE_GOLD, edgecolor=GOLD, linewidth=0.6))
    # Vertical probe and angled detector.
    ax.add_patch(FancyBboxPatch(
        (0.463, 0.69), 0.028, 0.125,
        boxstyle="round,pad=0.003,rounding_size=0.012",
        facecolor="#B8C6CC", edgecolor=NAVY, linewidth=0.9,
    ))
    ax.plot([0.477, 0.477], [0.69, 0.552], color=GOLD, lw=1.5)
    ax.add_patch(Polygon(
        [[0.550, 0.713], [0.609, 0.768], [0.646, 0.701], [0.584, 0.648]],
        closed=True, facecolor="#7F949F", edgecolor=NAVY, linewidth=0.9,
    ))
    ax.annotate("", xy=(0.560, 0.635), xytext=(0.515, 0.555),
                arrowprops={"arrowstyle": "-|>", "color": "#7F949F", "lw": 1.0})

    deadline = 0.66
    ax.axvline(deadline, ymin=0.16, ymax=0.87, color=RUST, lw=1.15, ls="--")
    ax.text(deadline, 0.88, "commitment", ha="center", va="bottom",
            fontsize=7.3, color=RUST, fontweight="bold")

    # Capacity choices are actions available at the deadline; K0 is not K=0.
    box_specs = [
        (0.682, 0.530, 0.108, r"baseline" + "\n" + r"$K_0$", WHITE, NAVY, DARK),
        (0.800, 0.530, 0.090, "lower\ncapacity", BLUE, BLUE, WHITE),
        (0.900, 0.530, 0.090, "higher\ncapacity", TEAL, TEAL, WHITE),
    ]
    for x0, y0, width, text, fc, ec, tc in box_specs:
        ax.add_patch(FancyBboxPatch(
            (x0, y0), width, 0.155,
            boxstyle="round,pad=0.008,rounding_size=0.020",
            facecolor=fc, edgecolor=ec, linewidth=1.0,
        ))
        ax.text(x0 + width / 2, y0 + 0.078, text, ha="center", va="center",
                fontsize=6.1, color=tc, linespacing=0.95)

    # Late evidence crosses the commitment boundary but is not a capacity input.
    ax.plot([0.477, 0.477, 0.935], [0.445, 0.285, 0.285],
            color=GOLD, lw=2.4, solid_capstyle="round")
    ax.annotate("", xy=(0.955, 0.285), xytext=(0.925, 0.285),
                arrowprops={"arrowstyle": "-|>", "color": GOLD, "lw": 1.8})
    ax.text(0.300, 0.205, r"late evidence $Z_q$", ha="center",
            fontsize=7.7, color=DARK)
    ax.text(0.815, 0.205, "arrives after commitment", ha="center",
            fontsize=6.5, color=DARK)

    # b | Information-indexed opportunity is a conceptual ordering, not data.
    ax = fig.add_subplot(gs[0, 1])
    panel(ax, "b")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("Information bounds\nadaptive opportunity", loc="left",
                 fontweight="bold", pad=8, linespacing=0.95)
    ax.text(0.50, 0.84, r"$0\leq G_X\leq G_{XZ}\leq G_M$",
            ha="center", va="center", fontsize=10.0, color=DARK)
    xbase = 0.145
    ybase = 0.18
    ax.plot([xbase, xbase], [ybase, 0.76], color=NAVY, lw=1.2)
    ax.plot([xbase, 0.97], [ybase, ybase], color=NAVY, lw=1.2)
    levels = [
        (0.31, 0.31, BLUE, r"$G_X$", "survey"),
        (0.49, 0.45, "#4190A5", r"$G_{XZ}$", "survey + probe"),
        (0.67, 0.76, NAVY, r"$G_M$", "full state,\nevaluation-only oracle"),
    ]
    for yy, width, col, glab, desc in levels:
        ax.add_patch(Rectangle((xbase, yy - 0.065), width, 0.13,
                               facecolor=col, edgecolor=col, linewidth=0))
        ax.text(xbase - 0.025, yy, glab, ha="right", va="center",
                fontsize=9.1, color=DARK)
        if glab == r"$G_M$":
            ax.text(xbase + width - 0.018, yy, desc, ha="right", va="center",
                    fontsize=6.5, color=WHITE, linespacing=0.94)
        else:
            ax.text(xbase + width + 0.020, yy, desc, ha="left", va="center",
                    fontsize=7.1, color=DARK)
    for xx in [0.31, 0.48, 0.65, 0.82]:
        ax.plot([xx, xx], [ybase, ybase - 0.025], color=NAVY, lw=0.9)
    ax.text(0.57, 0.075, "information-indexed opportunity", ha="center",
            fontsize=7.5, color=DARK)

    # c | The pilot is the sole observed input; the complement is the target.
    ax = fig.add_subplot(gs[1, 0])
    panel(ax, "c")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("Certification targets the unobserved population", loc="left",
                 fontweight="bold")

    ax.text(0.190, 0.82, r"observed pilot $P_q$", ha="center",
            fontsize=7.6, color=DARK)
    ax.add_patch(FancyBboxPatch(
        (0.015, 0.555), 0.350, 0.205,
        boxstyle="round,pad=0.010,rounding_size=0.025",
        facecolor=PALE_GOLD, edgecolor=GOLD, linewidth=1.0,
    ))
    pilot_cols = [TEAL, TEAL, BLUE, GOLD]
    for j, col in enumerate(pilot_cols):
        x0 = 0.035 + 0.082 * j
        ax.add_patch(FancyBboxPatch(
            (x0, 0.590), 0.062, 0.125,
            boxstyle="round,pad=0.005,rounding_size=0.012",
            facecolor=col, edgecolor=NAVY, linewidth=0.75,
        ))
        check_col = WHITE if col == GOLD else GOLD
        ax.plot([x0 + 0.014, x0 + 0.027, x0 + 0.050],
                [0.647, 0.628, 0.675], color=check_col, lw=1.5,
                solid_capstyle="round")

    cert_x, cert_y, cert_w, cert_h = 0.445, 0.470, 0.260, 0.305
    ax.annotate("", xy=(cert_x, 0.655), xytext=(0.375, 0.655),
                arrowprops={"arrowstyle": "-|>", "color": NAVY, "lw": 1.25})
    ax.add_patch(FancyBboxPatch(
        (cert_x, cert_y), cert_w, cert_h,
        boxstyle="round,pad=0.012,rounding_size=0.024",
        facecolor="#F1F5F6", edgecolor=NAVY, linewidth=1.05,
    ))
    ax.text(cert_x + cert_w / 2, cert_y + cert_h / 2,
            "exact finite-\npopulation\ncertificate\nfor deployment-\ncomplement value",
            ha="center", va="center", fontsize=6.4, color=DARK,
            fontweight="bold", linespacing=0.98)

    # The complement is explicitly an inference target, not an observed input.
    ax.text(0.190, 0.405, r"deployment complement $D_q$", ha="center",
            fontsize=7.4, color=DARK)
    ax.add_patch(FancyBboxPatch(
        (0.015, 0.105), 0.350, 0.255,
        boxstyle="round,pad=0.010,rounding_size=0.025",
        facecolor=LIGHT, edgecolor="#78909C", linewidth=1.0,
    ))
    for j in range(8):
        rr, cc = divmod(j, 4)
        x0 = 0.035 + 0.082 * cc
        y0 = 0.235 - 0.105 * rr
        ax.add_patch(FancyBboxPatch(
            (x0, y0), 0.062, 0.080,
            boxstyle="round,pad=0.004,rounding_size=0.010",
            facecolor="#DCE5E8", edgecolor=NAVY, linewidth=0.65,
        ))
        ax.text(x0 + 0.031, y0 + 0.040, "?", ha="center", va="center",
                fontsize=7.6, color=NAVY, fontweight="bold")
    ax.annotate("", xy=(0.372, 0.235), xytext=(cert_x + 0.035, cert_y),
                arrowprops={"arrowstyle": "-|>", "color": TEAL, "lw": 1.0,
                            "linestyle": "--", "connectionstyle": "arc3,rad=0.12"})
    ax.text(0.425, 0.350, "targets", ha="center", va="center",
            fontsize=6.6, color=TEAL, fontweight="bold")

    # Certificate pass/fallback branches.
    ax.annotate("", xy=(0.770, 0.665), xytext=(cert_x + cert_w, 0.665),
                arrowprops={"arrowstyle": "-|>", "color": TEAL, "lw": 1.2})
    ax.add_patch(FancyBboxPatch(
        (0.770, 0.575), 0.215, 0.175,
        boxstyle="round,pad=0.010,rounding_size=0.025",
        facecolor=PALE_TEAL, edgecolor=TEAL, linewidth=1.0,
    ))
    ax.text(0.878, 0.662, "activate\nlearned $\\widehat K$",
            ha="center", va="center", fontsize=7.0, color=DARK, linespacing=0.96)
    ax.text(0.878, 0.790, "certificate passes", ha="center",
            fontsize=6.7, color=TEAL, fontweight="bold")

    ax.annotate("", xy=(0.770, 0.390), xytext=(cert_x + cert_w, 0.520),
                arrowprops={"arrowstyle": "-|>", "color": GRAY, "lw": 1.05,
                            "connectionstyle": "arc3,rad=-0.14"})
    ax.add_patch(FancyBboxPatch(
        (0.770, 0.305), 0.215, 0.160,
        boxstyle="round,pad=0.010,rounding_size=0.025",
        facecolor="#E2E7E9", edgecolor="#7D909B", linewidth=1.0,
    ))
    ax.text(0.878, 0.385, "fallback\nto $K_0$",
            ha="center", va="center", fontsize=7.0, color=DARK, linespacing=0.96)
    ax.text(0.738, 0.245, r"no certificate $\Rightarrow$ no adaptive switch",
            ha="center", fontsize=6.7, color=RUST, fontweight="bold")

    # d | Risk, value and reuse define a two-dimensional adoption boundary.
    ax = fig.add_subplot(gs[1, 1])
    panel(ax, "d")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("Risk, value and reuse\ndetermine adoption", loc="left",
                 fontweight="bold", linespacing=0.95)

    gate_y = 0.82
    gate_x = [0.16, 0.50, 0.84]
    gate_names = ["risk", "executed\nvalue", "reuse"]
    for idx, (x0, name) in enumerate(zip(gate_x, gate_names), start=1):
        ax.add_patch(Circle((x0, gate_y), 0.038, facecolor=WHITE,
                            edgecolor=NAVY, linewidth=1.0))
        ax.text(x0, gate_y, str(idx), ha="center", va="center",
                fontsize=7.7, color=NAVY, fontweight="bold")
        ax.text(x0 + 0.050, gate_y, name, ha="left", va="center",
                fontsize=6.8, color=DARK, linespacing=0.93)
        if idx < 3:
            ax.annotate("", xy=(gate_x[idx] - 0.065, gate_y),
                        xytext=(x0 + 0.120, gate_y),
                        arrowprops={"arrowstyle": "-|>", "color": NAVY, "lw": 1.0})
    ax.text(0.50, 0.700, "certification is necessary, not sufficient",
            ha="center", fontsize=6.7, color=GRAY)

    map_ax = ax.inset_axes([0.12, 0.10, 0.84, 0.54])
    delta = np.linspace(0.08, 1.0, 500)
    boundary = 0.22 / delta
    clipped = np.minimum(boundary, 1.08)
    map_ax.fill_between(delta, clipped, 1.08, where=(clipped < 1.08),
                        color=PALE_TEAL, alpha=1.0)
    map_ax.fill_between(delta, 0, clipped, color=PALE_RUST, alpha=0.92)
    visible = boundary <= 1.08
    map_ax.plot(delta[visible], boundary[visible], color=RUST, lw=1.8)
    map_ax.set_xlim(0.08, 1.0)
    map_ax.set_ylim(0, 1.08)
    map_ax.set_xticks([])
    map_ax.set_yticks([])
    map_ax.spines["top"].set_visible(False)
    map_ax.spines["right"].set_visible(False)
    map_ax.spines["left"].set_color(NAVY)
    map_ax.spines["bottom"].set_color(NAVY)
    map_ax.spines["left"].set_linewidth(1.0)
    map_ax.spines["bottom"].set_linewidth(1.0)
    map_ax.set_xlabel(r"executed operational gain $\Delta_{\rm op}$",
                      fontsize=7.0, labelpad=3)
    map_ax.set_ylabel(r"reuse population $H$", fontsize=7.0, labelpad=3)
    map_ax.text(0.72, 0.78, "adopt", color=TEAL, fontsize=8.0,
                fontweight="bold")
    map_ax.text(0.18, 0.18, "do not\nadopt", color=RUST, fontsize=7.5,
                fontweight="bold", linespacing=0.95)
    map_ax.text(0.58, 0.49, "adoption boundary", color=RUST, fontsize=6.4,
                rotation=-30, ha="center", va="center", fontweight="bold")
    map_ax.text(
        0.78, 0.38, r"$H^\star=\dfrac{C_{\rm inc}}{\Delta_{\rm op}}$",
        ha="center", va="center", fontsize=7.8, color=NAVY,
        bbox=dict(boxstyle="round,pad=0.24", fc=WHITE, ec="#8FA4AF", lw=0.7),
    )

    save(fig, "main_fig1_framework")


LAMBDA_ORDER = [
    ("greedy", 0.0, "0"),
    ("legacy_lambda_0p25", 0.25, "0.25"),
    ("lambda_alpha_0p20", 0.8416212336, "0.84"),
    ("lambda_alpha_0p10", 1.2815515655, "1.28"),
    ("lambda_alpha_0p05", 1.6448536270, "1.64"),
    ("lambda_alpha_0p003", 2.7477813854, "2.75"),
]


def load_frontier() -> pd.DataFrame:
    fam = pd.read_csv(S1 / "summaries/09_simultaneous_inference_family.csv")
    rows = fam[
        (fam["estimand"] == "E2_EXECUTED")
        & (fam["cost_scenario"] == "vs_factorial_fixed_K2")
        & fam["policy"].isin([x[0] for x in LAMBDA_ORDER])
    ].copy()
    mapping = {name: (lam, lab) for name, lam, lab in LAMBDA_ORDER}
    rows["lambda"] = rows["policy"].map(lambda x: mapping[x][0])
    rows["lambda_label"] = rows["policy"].map(lambda x: mapping[x][1])
    return rows.sort_values("lambda")


def figure_2_selector_and_option() -> None:
    frontier = load_frontier()
    decomp = pd.read_csv(S1 / "summaries/06_offline_vs_executed_gap_decomposition.csv")
    factorial = pd.read_csv(D2 / "summaries/30_factorial_ablation.csv")
    probe = pd.read_csv(D2 / "summaries/31_probe_option_value.csv")
    probe = probe[probe["bank_id"] != "SUMMARY"].copy()
    for c in ["gross_option_value", "net_option_value"]:
        probe[c] = pd.to_numeric(probe[c], errors="coerce")

    fig = plt.figure(figsize=(7.2, 6.55))
    gs = fig.add_gridspec(2, 2, hspace=0.58, wspace=0.42)

    # a: executed lambda frontier
    ax = fig.add_subplot(gs[0, 0])
    panel(ax, "a")
    x = np.arange(len(frontier))
    y = frontier["point"].to_numpy()
    lo = frontier["simultaneous_lcb"].to_numpy()
    hi = frontier["simultaneous_ucb"].to_numpy()
    ax.axhline(0, color=DARK, lw=0.9)
    ax.errorbar(
        x,
        y,
        yerr=np.vstack([y - lo, hi - y]),
        fmt="o-",
        color=TEAL,
        mfc=WHITE,
        mec=TEAL,
        ms=5.5,
        lw=1.7,
        capsize=3,
        zorder=3,
    )
    ax.fill_between(x, lo, hi, color=TEAL, alpha=0.10)
    ax.set_xticks(x, frontier["lambda_label"])
    ax.set_xlabel("selector threshold $\\lambda$")
    ax.set_ylabel("$\\Delta$ executed value vs fixed $K=2$")
    ax.set_title("Executed selector frontier", loc="left", fontweight="bold")
    ax.text(
        0.97,
        0.96,
        "single score family; shared max-$t$ band",
        transform=ax.transAxes,
        color=GRAY,
        fontsize=7.8,
        ha="right",
        va="top",
        bbox=dict(boxstyle="round,pad=0.20", fc=WHITE, ec="#D7DEE2", lw=0.6, alpha=0.96),
    )
    clean_axis(ax)

    # b: estimand reconciliation waterfall
    ax = fig.add_subplot(gs[0, 1])
    panel(ax, "b")
    start = 0.005548969907407399
    changes = [0.006397238136573871, 0.000100996817129637, -0.012861575520833175]
    labels = ["E1\nsurrogate", "+ value\nsource", "+ policy\nrule", "baseline\n$K=1\\to2$", "E2\nexecuted"]
    tick_labels = ["E1", "value\nsource", "policy\nrule", "baseline\n$1\\to2$", "E2"]
    cumulative = [start]
    for c in changes:
        cumulative.append(cumulative[-1] + c)
    final = cumulative[-1]
    ax.bar(0, start, color=BLUE, width=0.65)
    prev = start
    for j, change in enumerate(changes, start=1):
        bottom = min(prev, prev + change)
        ax.bar(j, abs(change), bottom=bottom, color=TEAL if change >= 0 else RUST, width=0.65)
        prev += change
    ax.bar(4, final, color=NAVY, width=0.65)
    connector_levels = [start, cumulative[1], cumulative[2], final]
    for j, level in enumerate(connector_levels):
        ax.plot([j + 0.325, j + 1 - 0.325], [level, level], color=GRAY, lw=0.75)
    ax.axhline(0, color=DARK, lw=0.9)
    ax.set_xticks(range(5), tick_labels, rotation=0)
    ax.set_ylabel("value contrast")
    ax.set_title("Baseline alignment reverses the sign", loc="left", fontweight="bold")
    ax.set_ylim(-0.0030, 0.0145)
    ax.margins(x=0.08)
    ax.tick_params(axis="x", pad=5)
    ax.text(0, start + 0.00045, f"{start:+.4f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.text(
        0.88,
        cumulative[1] + 0.00038,
        f"{changes[0]:+.4f}",
        ha="center",
        va="bottom",
        fontsize=8.0,
        fontweight="bold",
    )
    ax.text(2.12, cumulative[2] + 0.00040, f"{changes[1]:+.4f}",
            ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.text(
        3,
        final - 0.00045,
        f"{changes[2]:+.4f}",
        ha="center",
        va="top",
        fontsize=8.0,
        fontweight="bold",
        color=DARK,
    )
    ax.text(4, final - 0.00025, f"{final:+.4f}", ha="center", va="top",
            fontsize=8.0, fontweight="bold")
    clean_axis(ax)

    # c: executed factorial ablation
    ax = fig.add_subplot(gs[1, 0])
    panel(ax, "c")
    row_order = ["global_fixed_K", "global_learned_K", "soft_experts_learned_K"]
    col_order = ["no_probe_survey", "active_decision_probe", "full_panel_probe"]
    matrix = (
        factorial.pivot(index="value_component", columns="information_component", values="equal_resource_contrast_vs_baseline")
        .reindex(index=row_order, columns=col_order)
        .to_numpy()
    )
    cmap = LinearSegmentedColormap.from_list("opal_div", [RUST, WHITE, TEAL])
    vmax = max(abs(matrix.min()), abs(matrix.max()))
    im = ax.pcolormesh(
        np.arange(matrix.shape[1] + 1) - 0.5,
        np.arange(matrix.shape[0] + 1) - 0.5,
        matrix,
        cmap=cmap,
        vmin=-vmax,
        vmax=vmax,
        shading="flat",
    )
    ax.set_ylim(matrix.shape[0] - 0.5, -0.5)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = matrix[i, j]
            ax.text(j, i, f"{value:+.4f}", ha="center", va="center", fontsize=8.0, fontweight="bold")
    ax.set_xticks(range(3), ["no probe", "decision probe", "full panel"], rotation=18, ha="right")
    ax.set_yticks(range(3), ["fixed $K$", "learned $K$", "soft experts"])
    ax.set_title("Executed component ablation", loc="left", fontweight="bold")
    ax.text(
        0.02,
        -0.39,
        "cells report $\\Delta$ vs fixed $K$, no probe; full-panel cells saturate the colour scale",
        transform=ax.transAxes,
        fontsize=7.4,
        color=GRAY,
    )

    # d: gross/net option values
    ax = fig.add_subplot(gs[1, 1])
    panel(ax, "d")
    parts = [probe["gross_option_value"].dropna(), probe["net_option_value"].dropna()]
    vp = ax.violinplot(
        parts, positions=[0, 1], widths=0.70,
        showmeans=False, showmedians=False, showextrema=False,
    )
    for body, col in zip(vp["bodies"], [GOLD, RUST]):
        body.set_facecolor(col)
        body.set_edgecolor(col)
        body.set_alpha(0.42)
    bp = ax.boxplot(
        parts, positions=[0, 1], widths=0.20, showfliers=False,
        patch_artist=True,
        boxprops={"facecolor": WHITE, "edgecolor": NAVY, "linewidth": 1.0},
        medianprops={"color": NAVY, "linewidth": 1.4},
        whiskerprops={"color": NAVY, "linewidth": 0.9},
        capprops={"color": NAVY, "linewidth": 0.9},
    )
    rng = np.random.default_rng(421)
    for j, values in enumerate(parts):
        take = values.sample(min(180, len(values)), random_state=47 + j).to_numpy()
        ax.scatter(
            j + rng.normal(0, 0.050, len(take)), take,
            s=5, color=[GOLD, RUST][j], alpha=0.24, lw=0,
        )
    medians = [float(values.median()) for values in parts]
    ax.annotate(
        "probe and latency cost",
        xy=(1, medians[1]), xytext=(0.48, 0.115),
        ha="center", va="bottom", fontsize=7.7, color=NAVY,
        arrowprops={"arrowstyle": "->", "color": NAVY, "lw": 1.0,
                    "connectionstyle": "arc3,rad=-0.16"},
        bbox=dict(boxstyle="round,pad=0.10", fc=WHITE, ec="none", alpha=0.90),
    )
    ax.axhline(0, color=DARK, lw=0.9)
    ax.set_xticks([0, 1], ["gross $\\Omega_q$", "net $\\Omega_q$"])
    ax.set_ylabel("option value per bank")
    ax.set_title("Probe cost erases option value", loc="left", fontweight="bold")
    ax.text(
        0.50, 0.97,
        "10/810 purchased; 2/810 changed $K$\nmean realized gain $=-5.86\\times10^{-4}$",
        transform=ax.transAxes,
        fontsize=7.8,
        va="top",
        ha="center",
        bbox=dict(boxstyle="round,pad=0.25", fc=WHITE, ec="#C8D2D8", alpha=0.96),
    )
    clean_axis(ax)

    frontier.to_csv(SOURCE / "main_fig2a_frontier.csv", index=False)
    pd.DataFrame(
        {
            "stage": labels,
            "display_value": [start, *changes, final],
            "cumulative_value": [start, *cumulative[1:], final],
        }
    ).to_csv(SOURCE / "main_fig2b_reconciliation.csv", index=False)
    factorial.to_csv(SOURCE / "main_fig2c_factorial.csv", index=False)
    probe.to_csv(SOURCE / "main_fig2d_probe.csv", index=False)
    save(fig, "main_fig2_selector_frontier")


def figure_3_finite_campaign() -> None:
    oc = pd.read_csv(S2 / "summaries/02_diagnostic_operating_characteristics.csv")
    net = pd.read_csv(S2 / "summaries/03_net_value_by_q.csv")
    truth = pd.read_csv(S2 / "summaries/10_fixture_truth_curve.csv")
    envelope = pd.read_csv(S2_CERT / "certification_envelope.csv")

    qvals = np.arange(2, 15, 2)

    fig = plt.figure(figsize=(7.2, 6.80))
    gs = fig.add_gridspec(2, 2, hspace=0.58, wspace=0.43)

    # a: exhaustive full three-class certification envelope.  The channel
    # curves are nearly coincident, so their registered range is shown instead
    # of three redundant traces.
    ax = fig.add_subplot(gs[0, 0])
    panel(ax, "a")
    env_range = (
        envelope.groupby("q")["max_delta_lcb"]
        .agg(lower="min", upper="max", best="max")
        .reset_index()
        .sort_values("q")
    )
    ax.fill_between(
        env_range["q"].to_numpy(),
        env_range["lower"].to_numpy(),
        env_range["upper"].to_numpy(),
        color=PURPLE,
        alpha=0.28,
        label="range across registered channels",
    )
    ax.plot(
        env_range["q"],
        env_range["best"],
        marker="o",
        color=NAVY,
        lw=1.8,
        ms=5.2,
        mfc=WHITE,
        label="best attainable lower bound",
    )
    ax.axhline(
        0,
        color=DARK,
        lw=1.1,
        ls=":",
        label="uncosted gain envelope $B_{q,p}=0$",
    )
    ax.fill_between(
        env_range["q"].to_numpy(),
        env_range["best"].to_numpy(),
        np.zeros(len(env_range)),
        color=PALE_RUST,
        alpha=0.62,
        label="information-bill gap",
    )
    ax.set_ylim(-0.49, 0.035)
    ax.set_xticks(qvals)
    ax.set_xlabel("pilot size $q$")
    ax.set_ylabel("maximum lower bound over all\nthree-class observations")
    ax.set_title("No observation certifies a switch", loc="left", fontweight="bold")
    ax.text(
        0.03,
        0.08,
        "1,113 observations;\nall INDETERMINATE",
        transform=ax.transAxes,
        fontsize=8.0,
        color=RUST,
        va="bottom",
    )
    a_handles, a_labels = ax.get_legend_handles_labels()
    clean_axis(ax)

    # b: simultaneous upper activation/error bounds.  This transformation
    # separates endpoints that otherwise overlap at empirical rates zero/one.
    ax = fig.add_subplot(gs[0, 1])
    panel(ax, "b")
    specs = [
        ("H1_actionable_sensitivity", RUST, "actionable sensitivity UCB", "o"),
        ("H2_null_safe_specificity", TEAL, "NULL activation UCB", "s"),
        ("H3_nonactionable_safe_abstention", NAVY, "nonactionable activation UCB", "^"),
    ]
    max_h1_ucb = 0.0
    for endpoint, colour, label, marker in specs:
        d = oc[oc["endpoint"] == endpoint].sort_values("q")
        if endpoint.startswith("H1"):
            bound_values = 1 - np.power(
                d["alpha_per_endpoint_q"].to_numpy(), 1 / d["n"].to_numpy()
            )
            max_h1_ucb = float(np.max(bound_values))
        else:
            bound_values = 1 - d["simultaneous_one_sided_lcb"].to_numpy()
        (line,) = ax.plot(
            d["q"],
            bound_values,
            marker=marker,
            color=colour,
            lw=1.65,
            ms=5.0,
            mfc=WHITE,
            label=label,
        )
        ax.text(
            14.25,
            float(bound_values[-1]),
            label.replace(" UCB", ""),
            color=colour,
            va="center",
            ha="left",
            fontsize=7.8,
        )
    ax.set_xticks(qvals)
    ax.set_xlim(1.4, 19.2)
    ax.set_ylim(0, 0.0062)
    ax.set_xlabel("pilot size $q$")
    ax.set_ylabel("simultaneous upper probability bound")
    ax.set_title("The exact rule never activates", loc="left", fontweight="bold")
    ax.text(
        0.97,
        0.08,
        f"observed actionable sensitivity = 0\nmaximum exact UCB = {max_h1_ucb:.4f}",
        transform=ax.transAxes,
        color=RUST,
        fontsize=7.7,
        ha="right",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.22", fc=WHITE, ec="#D7DEE2"),
    )
    clean_axis(ax)

    # c: the two mathematically equal quantities are displayed side by side
    # rather than as coincident traces.
    ax = fig.add_subplot(gs[1, 0])
    panel(ax, "c")
    expected_cost = (0.1 + 0.5 * net["q"].to_numpy()) / 16
    observed_loss = -net["equal_weight_mean_delta_campaign"].to_numpy()
    xpos = np.arange(len(net))
    width = 0.36
    ax.bar(
        xpos - width / 2, observed_loss, width=width,
        color=RUST, alpha=0.78, label="observed fallback loss",
    )
    ax.bar(
        xpos + width / 2, expected_cost, width=width,
        facecolor=WHITE, edgecolor=GOLD, linewidth=1.3,
        label="registered information bill",
    )
    ax.set_xticks(xpos, net["q"].astype(int))
    ax.set_xlabel("pilot size $q$")
    ax.set_ylabel("cost per original campaign")
    ax.set_ylim(0, max(expected_cost) * 1.16)
    ax.set_title("Fallback loss equals the billed information", loc="left", fontweight="bold")
    ax.text(
        0.98, 0.93, "paired difference = 0 at every $q$",
        transform=ax.transAxes, ha="right", va="top",
        fontsize=7.8, color=NAVY,
        bbox=dict(boxstyle="round,pad=0.18", fc=WHITE, ec="#D7DEE2", lw=0.6),
    )
    c_handles, c_labels = ax.get_legend_handles_labels()
    clean_axis(ax)

    # d: paired full-state and deployable opportunity by fixture.
    ax = fig.add_subplot(gs[1, 1])
    panel(ax, "d")
    colours = {
        "F_NULL": GRAY,
        "F_WEAK": BLUE,
        "F_NONACTIONABLE": GOLD,
        "F_TRANSITION": PURPLE,
        "F_ACTIONABLE": TEAL,
    }
    fixture_order = ["F_NULL", "F_WEAK", "F_NONACTIONABLE", "F_TRANSITION", "F_ACTIONABLE"]
    x_pos = np.arange(len(fixture_order))
    for x0, fixture in zip(x_pos, fixture_order):
        d = truth[truth["fixture_id"] == fixture].sort_values("q")
        gm = float(d["G_M_D_expected"].iloc[0])
        ga = float(d["G_A_D_expected"].max())
        ax.plot([x0, x0], [ga, gm], color="#C8D2D8", lw=2.0, zorder=1)
        ax.scatter(
            x0, gm, s=52, marker="o", facecolor=WHITE,
            edgecolor=colours[fixture], linewidth=1.5, zorder=3,
        )
        ax.scatter(
            x0, ga, s=52, marker="D", facecolor=colours[fixture],
            edgecolor=WHITE, linewidth=0.7, zorder=4,
        )
    ax.set_xticks(
        x_pos,
        ["NULL", "weak", "positive,\nunobservable", "transition", "actionable"],
        rotation=18,
        ha="right",
    )
    ax.set_ylabel("opportunity")
    ax.set_title("Opportunity need not be deployable", loc="left", fontweight="bold")
    ax.set_ylim(-0.003, 0.055)
    ax.scatter([], [], s=48, marker="o", facecolor=WHITE, edgecolor=NAVY,
               linewidth=1.4, label="full-state $G_M$")
    ax.scatter([], [], s=48, marker="D", facecolor=NAVY, edgecolor=WHITE,
               linewidth=0.7, label="maximum deployable $G_{A,D}$")
    d_handles, d_labels = ax.get_legend_handles_labels()
    clean_axis(ax)
    legend_handles = a_handles + c_handles + d_handles
    legend_labels = a_labels + c_labels + d_labels
    fig.legend(
        legend_handles,
        legend_labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.012),
        ncol=4,
        frameon=False,
        fontsize=7.0,
        columnspacing=0.85,
        handlelength=1.7,
        handletextpad=0.4,
    )
    fig.subplots_adjust(bottom=0.15)
    envelope.to_csv(SOURCE / "main_fig3a_full_three_class_envelope.csv", index=False)
    oc.to_csv(SOURCE / "main_fig3b_operating_characteristics.csv", index=False)
    net.to_csv(SOURCE / "main_fig3c_net_value.csv", index=False)
    truth.to_csv(SOURCE / "main_fig3d_truth_curve.csv", index=False)
    save(fig, "main_fig3_finite_campaign")


def load_d6_scores() -> pd.DataFrame:
    cal_t = pd.read_csv(D6C / "raw/tuning_score_ledger.csv")[["fixture_id", "diagnostic_score"]]
    cal_t["partition"] = "NULL tuning"
    cal_l = pd.read_csv(D6C / "raw/risk_lock_ledger.csv")[["fixture_id", "diagnostic_score"]]
    cal_l["partition"] = "NULL risk lock"
    val = pd.read_csv(D6V / "raw/campaign_diagnostic_score_ledger.csv")[
        ["fixture_id", "partition", "diagnostic_score"]
    ].copy()
    val["partition"] = val["partition"].replace(
        {"NULL_VALIDATION": "NULL validation", "POSITIVE_VALIDATION": "positive validation"}
    )
    return pd.concat([cal_t, cal_l, val], ignore_index=True)


def figure_4_constrained_risk() -> None:
    tau = 0.01808060981095313
    scores = load_d6_scores()
    fixtures = pd.read_csv(D6V / "raw/fixture_registry.csv")
    val_scores = pd.read_csv(D6V / "raw/campaign_diagnostic_score_ledger.csv")
    merged = fixtures.merge(val_scores[["fixture_id", "diagnostic_score"]], on="fixture_id", how="inner")

    positive_scores = merged.loc[
        merged["partition"].eq("POSITIVE_VALIDATION"), "diagnostic_score"
    ].to_numpy()
    positive_active = positive_scores > tau

    # Retrospective descriptive value decomposition.  The evaluation score is
    # the fixture-level paired policy contrast, so these quantities diagnose
    # the frozen simulator rule but are not deployment-time estimands.
    value_groups = {
        "gated policy\n(all positive)": np.where(
            positive_active, positive_scores, 0.0
        ),
        "activated\nfixtures": positive_scores[positive_active],
        "fallback\nfixtures": np.zeros((~positive_active).sum()),
        "force activate\n(all positive)": positive_scores,
    }
    rng = np.random.default_rng(20260728)
    value_rows = []
    for group, values in value_groups.items():
        values = np.asarray(values, dtype=float)
        draws = np.empty(10000)
        for b in range(len(draws)):
            draws[b] = rng.choice(values, size=len(values), replace=True).mean()
        value_rows.append(
            {
                "policy_summary": group.replace("\n", " "),
                "n_fixtures": len(values),
                "mean_paired_value": float(values.mean()),
                "bootstrap_95_lo": float(np.quantile(draws, 0.025)),
                "bootstrap_95_hi": float(np.quantile(draws, 0.975)),
                "fraction_negative": float(np.mean(values < 0)),
                "analysis_role": "RETROSPECTIVE_DESCRIPTIVE_EVALUATION_ONLY",
            }
        )
    value_summary = pd.DataFrame(value_rows)

    fig = plt.figure(figsize=(7.2, 6.55))
    gs = fig.add_gridspec(2, 2, hspace=0.66, wspace=0.58)

    # a: empirical score CDFs across disjoint partitions
    ax = fig.add_subplot(gs[0, 0])
    panel(ax, "a")
    partition_colours = {
        "NULL tuning": GRAY,
        "NULL risk lock": BLUE,
        "NULL validation": NAVY,
        "positive validation": TEAL,
    }
    for part in ["NULL tuning", "NULL risk lock", "NULL validation", "positive validation"]:
        d = np.sort(scores.loc[scores["partition"] == part, "diagnostic_score"].to_numpy())
        y = np.arange(1, len(d) + 1) / len(d)
        ax.step(d, y, where="post", color=partition_colours[part], lw=1.55, label=f"{part} ($n={len(d)}$)")
    ax.axvline(tau, color=RUST, lw=1.5, ls="--", label=f"frozen $\\tau={tau:.4f}$")
    ax.set_xlabel("evaluation score $S^{eval}$")
    ax.set_ylabel("empirical cumulative probability")
    ax.set_title("Frozen threshold separates NULL tails", loc="left", fontweight="bold")
    ax.legend(
        frameon=False,
        fontsize=7.3,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.21),
        ncol=2,
        columnspacing=0.8,
        handlelength=1.5,
        handletextpad=0.4,
    )
    clean_axis(ax, "both")

    # b: continuous population scatter
    ax = fig.add_subplot(gs[0, 1])
    panel(ax, "b")
    for part, col, label in [
        ("NULL_VALIDATION", NAVY, "NULL"),
        ("POSITIVE_VALIDATION", TEAL, "positive actionable"),
    ]:
        d = merged[merged["partition"] == part]
        ax.scatter(
            d["G_M_eval_only"],
            d["diagnostic_score"],
            s=13,
            alpha=0.58,
            color=col,
            edgecolors="none",
            label=f"{label} ($n={len(d)}$)",
        )
    ax.axhline(tau, color=RUST, lw=1.4, ls="--")
    ax.text(0.99, tau + 0.004, "activate", transform=ax.get_yaxis_transform(), ha="right", color=RUST)
    ax.set_xlabel("full-state opportunity $G_M$ (evaluation only)")
    ax.set_ylabel("evaluation score $S^{eval}$")
    ax.set_title("Independent continuous fixtures", loc="left", fontweight="bold")
    ax.legend(
        frameon=True,
        facecolor=WHITE,
        edgecolor="none",
        framealpha=0.90,
        loc="upper left",
    )
    clean_axis(ax)

    # c: one-sided exact risk bounds
    ax = fig.add_subplot(gs[1, 0])
    panel(ax, "c")
    labels = ["risk lock\n0/500", "NULL validation\n0/400"]
    upper = [0.010540688188675817, 0.013158453946896936]
    xx = np.arange(2)
    ax.errorbar(xx, [0, 0], yerr=np.array([np.zeros(2), upper]), fmt="o", color=NAVY, mfc=WHITE, ms=6, capsize=4)
    ax.axhline(0.05, color=RUST, lw=1.5, ls="--")
    for x, u in zip(xx, upper):
        ax.text(
            x, u + 0.0045, f"UCB {u:.3f}",
            ha="center", va="bottom", fontweight="bold", fontsize=8.2,
            bbox=dict(boxstyle="round,pad=0.12", fc=WHITE, ec="none", alpha=0.94),
        )
    ax.set_xticks(xx, labels)
    ax.set_xlim(-0.22, 1.22)
    ax.set_ylabel("false-activation risk")
    ax.set_ylim(-0.003, 0.070)
    ax.set_title("Exact risk control passes twice", loc="left", fontweight="bold")
    ax.text(
        0.98, 0.94, "registered limit 0.05",
        transform=ax.transAxes, ha="right", va="top",
        fontsize=7.8, color=RUST,
    )
    clean_axis(ax)

    # d: value decomposition with a forced-activation comparator
    ax = fig.add_subplot(gs[1, 1])
    panel(ax, "d")
    xx = np.arange(len(value_summary))
    means = value_summary["mean_paired_value"].to_numpy()
    lo = value_summary["bootstrap_95_lo"].to_numpy()
    hi = value_summary["bootstrap_95_hi"].to_numpy()
    ax.bar(
        xx,
        means,
        color=[TEAL, BLUE, GRAY, GOLD],
        width=0.67,
        zorder=2,
    )
    ax.errorbar(
        xx,
        means,
        yerr=np.vstack([means - lo, hi - means]),
        fmt="none",
        color=DARK,
        capsize=3,
        lw=1.0,
        zorder=3,
    )
    ax.axhline(0, color=DARK, lw=0.8)
    ax.set_xticks(xx, list(value_groups))
    ax.tick_params(axis="x", labelsize=7.1)
    ax.set_ylabel("paired value vs $K_0$")
    ax.set_title("Evaluation-only activation value", loc="left", fontweight="bold")
    ax.text(
        0.02,
        0.97,
        "342/500 activated; $S^{eval}$ uses potential outcomes",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7.5,
        color=NAVY,
        bbox=dict(boxstyle="round,pad=0.14", fc=WHITE, ec="none", alpha=0.94),
    )
    clean_axis(ax)

    scores.to_csv(SOURCE / "main_fig5a_scores.csv", index=False)
    merged.to_csv(SOURCE / "main_fig5b_continuous_population.csv", index=False)
    pd.DataFrame(
        {"partition": ["risk_lock", "null_validation"], "events": [0, 0], "n": [500, 400], "ucb_99p5": upper}
    ).to_csv(SOURCE / "main_fig5c_risk.csv", index=False)
    pd.DataFrame(
        [[400, 0], [158, 342]],
        index=["NULL", "positive"],
        columns=["abstain", "activate"],
    ).to_csv(SOURCE / "main_fig5d_confusion.csv")
    value_summary.to_csv(SOURCE / "main_fig5d_value_decomposition.csv", index=False)
    save(fig, "main_fig5_simulator_risk")


def extended_figure_1_estimand_audit() -> None:
    fam = pd.read_csv(S1 / "summaries/09_simultaneous_inference_family.csv")
    e1 = fam[(fam["estimand"] == "E1_K_ONLY") & fam["policy"].isin([x[0] for x in LAMBDA_ORDER])].copy()
    e2 = fam[
        (fam["estimand"] == "E2_EXECUTED")
        & (fam["cost_scenario"] == "vs_factorial_fixed_K2")
        & fam["policy"].isin([x[0] for x in LAMBDA_ORDER])
    ].copy()
    order = {name: i for i, (name, _, _) in enumerate(LAMBDA_ORDER)}
    e1["order"] = e1["policy"].map(order)
    e2["order"] = e2["policy"].map(order)
    e1 = e1.sort_values("order")
    e2 = e2.sort_values("order")
    gaps = pd.read_csv(S1 / "summaries/07_gap_by_fold_and_cell.csv")

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.75), gridspec_kw={"wspace": 0.58})
    for ax, letter in zip(axes, "abc"):
        panel(ax, letter)

    ax = axes[0]
    xx = np.arange(6)
    ax.plot(xx, e1["point"], "o-", color=GOLD, label="E1 K-only surrogate")
    ax.plot(xx, e2["point"], "o-", color=TEAL, label="E2 executed")
    ax.axhline(0, color=DARK, lw=0.8)
    ax.set_xticks(xx, [x[2] for x in LAMBDA_ORDER], rotation=30)
    ax.set_xlabel("$\\lambda$")
    ax.set_ylabel("value contrast")
    ax.set_title("Two estimands", loc="left", fontweight="bold")
    ax.legend(frameon=False, fontsize=7.3)
    clean_axis(ax)

    ax = axes[1]
    values = [0.005549, 0.011946, 0.012047, -0.000814]
    labels = ["E1 / fold-$K_0$", "greedy / fold-$K_0$",
              "selector / fold-$K_0$", "selector / fixed $K=2$"]
    cols = [GOLD, BLUE, TEAL, RUST]
    ypos = np.arange(4)
    ax.barh(ypos, values, color=cols, height=0.62)
    ax.axvline(0, color=DARK, lw=0.8)
    ax.set_yticks(ypos, labels)
    ax.invert_yaxis()
    ax.tick_params(axis="y", labelsize=7.3, pad=2)
    ax.set_xlabel("value contrast")
    ax.set_title("Baseline reversal", loc="left", fontweight="bold")
    clean_axis(ax, "x")

    ax = axes[2]
    numeric = gaps.select_dtypes(include=[np.number])
    candidate = [c for c in numeric.columns if c not in {"fold", "cell_id"}]
    if candidate:
        vals = numeric[candidate[0]].dropna().to_numpy()
    else:
        vals = np.array([0])
    ax.hist(vals, bins=18, color=BLUE, alpha=0.72, edgecolor=WHITE)
    ax.axvline(np.mean(vals), color=NAVY, lw=1.5)
    ax.set_xlabel(candidate[0].replace("_", " ") if candidate else "cell-level gap")
    ax.set_ylabel("fold/cell count")
    ax.set_title("Exact cell reconciliation", loc="left", fontweight="bold")
    clean_axis(ax)
    pd.concat(
        [
            e1.assign(display_estimand="E1_K_ONLY"),
            e2.assign(display_estimand="E2_EXECUTED"),
        ],
        ignore_index=True,
    ).to_csv(SOURCE / "extended_data_fig1a_estimands.csv", index=False)
    pd.DataFrame({"stage": labels, "contrast": values}).to_csv(
        SOURCE / "extended_data_fig1b_baselines.csv", index=False
    )
    gaps.to_csv(SOURCE / "extended_data_fig1c_reconciliation.csv", index=False)
    save(fig, "extended_data_fig1_estimand_audit")


def extended_figure_2_architecture() -> None:
    soft = pd.read_csv(D2 / "raw/soft_expert_fold_diagnostics.csv")
    conf = pd.read_csv(D2 / "summaries/10c_k_confusion_matrix.csv")
    probe = pd.read_csv(D2 / "summaries/31_probe_option_value.csv")
    probe = probe[probe["bank_id"] != "SUMMARY"].copy()
    for c in ["gross_option_value", "net_option_value", "realized_gain_crn_net"]:
        probe[c] = pd.to_numeric(probe[c], errors="coerce")

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.65), gridspec_kw={"wspace": 0.42})
    for ax, letter in zip(axes, "abc"):
        panel(ax, letter)

    ax = axes[0]
    folds = soft["outer_fold"].astype(int).to_numpy()
    candidate_e = np.arange(7)
    for row, fold in enumerate(folds):
        ax.scatter(
            candidate_e, np.full_like(candidate_e, row),
            s=26, facecolor=WHITE, edgecolor="#C7D0D5", linewidth=0.8,
            zorder=1,
        )
        ax.scatter(
            0, row, s=86, marker="D", facecolor=TEAL,
            edgecolor=WHITE, linewidth=0.8, zorder=3,
        )
        ax.text(0, row, "0", ha="center", va="center",
                color=WHITE, fontsize=7.2, fontweight="bold", zorder=4)
    ax.axvspan(-0.45, 0.45, color=PALE_TEAL, alpha=0.70, zorder=0)
    ax.set_xticks(candidate_e)
    ax.set_yticks(np.arange(len(folds)), [f"fold {i + 1}" for i in range(len(folds))])
    ax.invert_yaxis()
    ax.set_xlim(-0.55, 6.55)
    ax.set_xlabel("number of residual experts $E$")
    ax.set_title("Nested CV selects the global model in every fold",
                 loc="left", fontweight="bold")
    ax.text(
        0.98, 0.04, "filled diamond = selected $E$",
        transform=ax.transAxes, ha="right", va="bottom",
        fontsize=7.2, color=GRAY,
    )
    clean_axis(ax, "x")

    ax = axes[1]
    mat = (
        conf.pivot(index="opal_K", columns="oracle_K", values="count")
        .reindex(index=[0, 1, 2], columns=[0, 1, 2])
        .fillna(0)
        .to_numpy()
    )
    ax.pcolormesh(
        np.arange(mat.shape[1] + 1) - 0.5,
        np.arange(mat.shape[0] + 1) - 0.5,
        mat,
        cmap=LinearSegmentedColormap.from_list("blue", [WHITE, BLUE]),
        shading="flat",
    )
    ax.set_aspect("equal")
    ax.set_ylim(mat.shape[0] - 0.5, -0.5)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, str(int(mat[i, j])), ha="center", va="center", color=WHITE if mat[i, j] > 220 else DARK, fontweight="bold")
    ax.set_xticks([0, 1, 2])
    ax.set_yticks([0, 1, 2])
    ax.set_xlabel("oracle $K$")
    ax.set_ylabel("selected $K$")
    ax.set_title("K-selection confusion", loc="left", fontweight="bold")

    ax = axes[2]
    classes = ["no\nprobe", "probe;\nsame $K$", "probe;\nchanged $K$"]
    purchased = probe["probe_purchased"].astype(str).str.lower().eq("true")
    changed = probe["action_changed"].astype(str).str.lower().eq("true")
    counts = [(~purchased).sum(), (purchased & ~changed).sum(), changed.sum()]
    ax.bar(classes, counts, color=[GRAY, GOLD, RUST])
    ax.set_yscale("symlog", linthresh=2)
    ax.set_ylabel("banks (symlog scale)")
    ax.set_title("Probe layer is rarely exercised", loc="left", fontweight="bold")
    ax.tick_params(axis="x", labelsize=7.5)
    for i, c in enumerate(counts):
        ax.text(i, c + max(1, c * 0.1), str(c), ha="center", fontweight="bold")
    clean_axis(ax)
    soft.to_csv(SOURCE / "extended_data_fig2a_soft_experts.csv", index=False)
    conf.to_csv(SOURCE / "extended_data_fig2b_k_confusion.csv", index=False)
    pd.DataFrame({"outcome": classes, "count": counts}).to_csv(
        SOURCE / "extended_data_fig2c_probe_outcomes.csv", index=False
    )
    save(fig, "extended_data_fig2_architecture_diagnostics")


def extended_figure_3_exact_coverage() -> None:
    cov = pd.read_csv(S2 / "summaries/01_exact_pair_coverage_audit.csv")
    oc = pd.read_csv(S2 / "summaries/02_diagnostic_operating_characteristics.csv")
    qvals = sorted(cov["q"].unique())
    pvals = sorted(cov["channel_p"].unique())
    mat = (
        cov.pivot(index="channel_p", columns="q", values="empirical_coverage")
        .reindex(index=pvals, columns=qvals)
        .to_numpy()
    )

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.75), gridspec_kw={"wspace": 0.62})
    for ax, letter in zip(axes, "ab"):
        panel(ax, letter)

    ax = axes[0]
    line_cols = [BLUE, TEAL, GOLD]
    markers = ["o", "s", "^"]
    for row, pval, col, marker in zip(mat, pvals, line_cols, markers):
        ax.plot(
            qvals, 1000 * (1 - row), marker=marker, color=col,
            lw=1.5, ms=4.8, mfc=WHITE, label=f"channel accuracy {pval:g}",
        )
    registered_shortfall = 1000 * (1 - 0.99714)
    ax.axhline(
        registered_shortfall, color=RUST, ls="--", lw=1.0,
        label="registered maximum shortfall",
    )
    ax.set_xticks(qvals)
    ax.set_xlabel("pilot size $q$")
    ax.set_ylabel("coverage shortfall per 1,000")
    ax.set_title("Exact-pair coverage remains above target", loc="left", fontweight="bold")
    ax.legend(frameon=False, fontsize=7.1, loc="upper left")
    clean_axis(ax)

    ax = axes[1]
    endpoints = ["H1_actionable_sensitivity", "H2_null_safe_specificity", "H3_nonactionable_safe_abstention"]
    labels = ["H1 sensitivity", "H2 NULL specificity", "H3 abstention"]
    cols = [RUST, TEAL, NAVY]
    for endpoint, label, col in zip(endpoints, labels, cols):
        d = oc[oc["endpoint"] == endpoint].sort_values("q")
        ax.plot(d["q"], d["n"], "o-", color=col, label=label)
    ax.set_xticks(qvals)
    ax.set_xlabel("pilot size $q$")
    ax.set_ylabel("evaluated campaigns")
    ax.set_title("Independent counts behind each endpoint", loc="left", fontweight="bold")
    ax.legend(frameon=False)
    clean_axis(ax)
    cov.to_csv(SOURCE / "extended_data_fig3a_exact_coverage.csv", index=False)
    oc.to_csv(SOURCE / "extended_data_fig3b_endpoint_counts.csv", index=False)
    save(fig, "extended_data_fig3_exact_coverage")


def extended_figure_4_finite_economics() -> None:
    life = pd.read_csv(S2 / "summaries/05_lifecycle_H_scenarios.csv")
    net = pd.read_csv(S2 / "summaries/03_net_value_by_q.csv")
    hvals = [250, 1000, 3000, 10000, 100000]
    qvals = sorted(life["q"].unique())
    mat = life.pivot(index="q", columns="H", values="delta_lifecycle").reindex(index=qvals, columns=hvals).to_numpy()

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.75), gridspec_kw={"wspace": 0.56})
    for ax, letter in zip(axes, "ab"):
        panel(ax, letter)
    ax = axes[0]
    best = np.max(mat, axis=0)
    worst = np.min(mat, axis=0)
    h_array = np.asarray(hvals, dtype=float)
    ax.fill_between(
        h_array, worst, best, color=PALE_RUST, alpha=0.9,
        label="range over registered pilot sizes",
    )
    ax.plot(
        h_array, best, "o-", color=RUST, mfc=WHITE, lw=1.7,
        label="best lifecycle contrast",
    )
    ax.axhline(0, color=DARK, lw=0.9)
    ax.set_xscale("log")
    ax.set_xticks(hvals, ["250", "1k", "3k", "10k", "100k"])
    ax.set_xlabel("reuse population $H$")
    ax.set_ylabel("lifecycle value contrast")
    ax.set_title("No registered pilot becomes adoptable", loc="left", fontweight="bold")
    ax.legend(frameon=False, fontsize=7.2, loc="lower right")
    clean_axis(ax)

    ax = axes[1]
    ax.bar(net["q"].astype(str), -net["equal_weight_mean_delta_campaign"], color=GOLD)
    ax.set_xlabel("pilot size $q$")
    ax.set_ylabel("information bill per original campaign")
    ax.set_title("Cost of a non-certifying pilot", loc="left", fontweight="bold")
    clean_axis(ax)
    life.to_csv(SOURCE / "extended_data_fig4a_lifecycle.csv", index=False)
    net.to_csv(SOURCE / "extended_data_fig4b_information_bill.csv", index=False)
    save(fig, "extended_data_fig4_finite_economics")


def extended_figure_5_d6_calibration_heterogeneity() -> None:
    tune = pd.read_csv(D6C / "raw/tuning_score_ledger.csv")["diagnostic_score"].sort_values().to_numpy()
    lock = pd.read_csv(D6C / "raw/risk_lock_ledger.csv")["diagnostic_score"].to_numpy()
    alpha = 0.005
    candidates = np.r_[[-np.inf], tune, [np.inf]]
    rows = []
    for tau in candidates[1:-1]:
        k = int(np.sum(tune > tau))
        n = len(tune)
        ucb = beta.ppf(1 - alpha, k + 1, n - k) if k < n else 1.0
        rows.append((tau, k, ucb))
    d = pd.DataFrame(rows, columns=["tau", "false_activations", "cp_ucb"])
    tau_frozen = 0.01808060981095313

    fixtures = pd.read_csv(D6V / "raw/fixture_registry.csv")
    scores = pd.read_csv(D6V / "raw/campaign_diagnostic_score_ledger.csv")[
        ["fixture_id", "diagnostic_score"]
    ]
    positive = fixtures.merge(scores, on="fixture_id", how="inner")
    positive = positive[positive["partition"] == "POSITIVE_VALIDATION"].copy()
    positive["activated"] = positive["diagnostic_score"] > tau_frozen
    axes_vars = [
        ("G_M_eval_only", "$G_M$"),
        ("signal_p", "survey separability"),
        ("routing_cost_multiplier", "routing-cost multiplier"),
    ]
    records = []
    for variable, label in axes_vars:
        positive[f"{variable}_quartile"] = pd.qcut(
            positive[variable], 4, labels=False, duplicates="drop"
        )
        for quartile, grp in positive.groupby(f"{variable}_quartile"):
            k = int(grp["activated"].sum())
            n = len(grp)
            lo, hi = cp_interval(k, n)
            records.append(
                {
                    "variable": label,
                    "quartile": int(quartile) + 1,
                    "k": k,
                    "n": n,
                    "sensitivity": k / n,
                    "ci_lo": lo,
                    "ci_hi": hi,
                }
            )
    h = pd.DataFrame(records)

    fig = plt.figure(figsize=(7.2, 5.75))
    outer = fig.add_gridspec(2, 1, height_ratios=[1, 1.02], hspace=0.66)
    top = outer[0].subgridspec(1, 2, wspace=0.42)
    bottom = outer[1].subgridspec(1, 3, wspace=0.56)
    top_axes = [fig.add_subplot(top[0, i]) for i in range(2)]
    bottom_axes = [fig.add_subplot(bottom[0, i]) for i in range(3)]
    axes = top_axes + bottom_axes
    for ax, letter in zip(top_axes, "ab"):
        ax.text(
            -0.13,
            1.15,
            letter,
            transform=ax.transAxes,
            fontsize=14,
            fontweight="bold",
            va="top",
            ha="left",
            color="#111111",
        )
    for ax, letter in zip(bottom_axes, "cde"):
        ax.text(
            -0.13,
            1.16,
            letter,
            transform=ax.transAxes,
            fontsize=14,
            fontweight="bold",
            va="top",
            ha="left",
            color="#111111",
        )

    ax = top_axes[0]
    ax.plot(d["tau"], d["cp_ucb"], color=NAVY, lw=1.5)
    ax.axhline(0.05, color=RUST, ls="--", lw=1.3)
    ax.axvline(tau_frozen, color=TEAL, ls="--", lw=1.3)
    ax.scatter([tau_frozen], [d.iloc[-1]["cp_ucb"]], color=TEAL, zorder=3)
    ax.set_xlabel("candidate threshold $\\tau$")
    ax.set_ylabel("one-sided 99.5% CP UCB")
    ax.set_title("NULL-only threshold tuning", loc="left", fontweight="bold", fontsize=9.7, pad=8)
    clean_axis(ax)

    ax = top_axes[1]
    for vals, y, col, lab in [(tune, 1, GRAY, "tuning"), (lock, 0, BLUE, "risk lock")]:
        ax.scatter(vals, np.full(len(vals), y) + np.random.default_rng(31 + y).normal(0, 0.035, len(vals)), s=7, color=col, alpha=0.45, lw=0)
    ax.axvline(tau_frozen, color=RUST, ls="--", lw=1.4)
    ax.set_yticks([0, 1], ["risk lock\n($n=500$)", "tuning\n($n=140$)"])
    ax.set_xlabel("NULL evaluation score")
    ax.set_title(
        "Frozen threshold passes independent lock",
        loc="left",
        fontweight="bold",
        fontsize=9.7,
        pad=8,
    )
    clean_axis(ax, "x")
    display_titles = {
        "$G_M$": "full-state opportunity",
        "survey separability": "survey separability",
        "routing-cost multiplier": "routing-cost multiplier",
    }
    for ax, (variable, label) in zip(bottom_axes, axes_vars):
        s = h[h["variable"] == label]
        x = s["quartile"].to_numpy()
        y = s["sensitivity"].to_numpy()
        ax.errorbar(
            x,
            y,
            yerr=np.vstack([y - s["ci_lo"].to_numpy(), s["ci_hi"].to_numpy() - y]),
            fmt="o-",
            color=TEAL,
            mfc=WHITE,
            capsize=3,
        )
        ax.axhline(0.684, color=GRAY, ls=":", lw=1)
        ax.set_xticks([1, 2, 3, 4])
        ax.set_xlabel("quartile")
        ax.set_ylim(0, 1)
        if ax is bottom_axes[0]:
            ax.set_ylabel("descriptive sensitivity")
        ax.set_title(
            display_titles[label], loc="left",
            fontweight="bold", fontsize=9.3, pad=13,
        )
        clean_axis(ax)
    bottom_axes[-1].text(
        0.98, 0.98, "overall sensitivity 0.684",
        transform=bottom_axes[-1].transAxes, ha="right", va="top",
        fontsize=7.8, color=GRAY,
    )
    d.to_csv(SOURCE / "extended_data_fig5a_calibration_candidates.csv", index=False)
    pd.DataFrame(
        {
            "partition": np.repeat(["NULL tuning", "NULL risk lock"], [len(tune), len(lock)]),
            "diagnostic_score": np.concatenate([tune, lock]),
            "frozen_threshold": tau_frozen,
        }
    ).to_csv(SOURCE / "extended_data_fig5b_null_scores.csv", index=False)
    h.to_csv(SOURCE / "extended_data_fig5cde_heterogeneity.csv", index=False)
    save(fig, "extended_data_fig5_d6_calibration_heterogeneity")


def figure_1_framework() -> None:
    """Preserve the author's supplied artwork and correct only three errors.

    The source PNG remains pixel-identical outside the three masked regions:
    (1) the duplicated ``commitment`` label is removed;
    (2) the lower panel-c arrow is reversed because the deployment complement
        is the inference target, not an observed input;
    (3) the panel-d adoption map is replaced by the mathematically compatible
        H-versus-Delta_op hyperbolic boundary.

    Text, icons, panel geometry, colours and typography elsewhere are inherited
    directly from the author-supplied master image.
    """
    source = HERE / "figure_assets" / "opal_figure1_author_original.png"
    image = plt.imread(source)
    height, width = image.shape[:2]

    # A 100-dpi canvas makes one plotting unit equal to one source pixel.
    fig = plt.figure(figsize=(width / 100, height / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(image, extent=[0, width, height, 0], interpolation="none")
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.axis("off")

    # Error 1: remove the accidental second commitment label only.
    ax.add_patch(Rectangle(
        (365, 392), 170, 40, facecolor=WHITE, edgecolor="none", zorder=5
    ))

    # Error 2: preserve the panel-c geometry but reverse the lower arrow.
    # P_q remains the observed input; D_q is the unobserved inference target.
    ax.add_patch(Rectangle(
        (247, 782), 56, 50, facecolor=WHITE, edgecolor="none", zorder=5
    ))
    ax.annotate(
        "",
        xy=(248, 807),
        xytext=(302, 807),
        arrowprops={
            "arrowstyle": "-|>",
            "color": "#123F5B",
            "lw": 2.8,
            "mutation_scale": 18,
            "shrinkA": 0,
            "shrinkB": 0,
        },
        zorder=6,
    )

    # Error 3: redraw only the adoption-map rectangle.  The surrounding title,
    # risk/value/reuse sequence, panel label and palette remain untouched.
    ax.add_patch(Rectangle(
        (796, 651), 356, 277, facecolor=WHITE, edgecolor="none", zorder=5
    ))
    x_left, x_right = 805.0, 1148.0
    y_top, y_bottom = 660.0, 893.0
    navy = "#123F5B"
    pale_rust = "#F3DCD6"
    pale_teal = "#DDEDEA"
    rust = "#C65D43"
    teal = "#2A7F7F"

    # The full map is initially the non-adoption region.
    ax.add_patch(Rectangle(
        (x_left, y_top), x_right - x_left, y_bottom - y_top,
        facecolor=pale_rust, edgecolor="none", zorder=6,
    ))

    delta = np.linspace(0.08, 1.0, 500)
    x_curve = x_left + (delta - 0.08) / 0.92 * (x_right - x_left)
    h_boundary = 0.18 / delta
    visible = h_boundary <= 1.0
    x_vis = x_curve[visible]
    y_vis = y_bottom - h_boundary[visible] * (y_bottom - y_top)

    # Above H*=Cinc/Deltaop is the adoption region.
    adopt_vertices = (
        [(float(x_vis[0]), y_top), (x_right, y_top), (x_right, float(y_vis[-1]))]
        + [(float(x), float(y)) for x, y in zip(x_vis[::-1], y_vis[::-1])]
    )
    ax.add_patch(Polygon(
        adopt_vertices, closed=True, facecolor=pale_teal,
        edgecolor="none", zorder=7,
    ))
    ax.plot(x_vis, y_vis, color=rust, lw=4.0, zorder=8)

    # Axes and labels retain the author's compact lower-right composition.
    ax.annotate(
        "", xy=(x_right + 4, y_bottom), xytext=(x_left, y_bottom),
        arrowprops={"arrowstyle": "-|>", "color": navy, "lw": 2.3,
                    "mutation_scale": 15, "shrinkA": 0, "shrinkB": 0},
        zorder=9,
    )
    ax.annotate(
        "", xy=(x_left, y_top - 4), xytext=(x_left, y_bottom),
        arrowprops={"arrowstyle": "-|>", "color": navy, "lw": 2.3,
                    "mutation_scale": 15, "shrinkA": 0, "shrinkB": 0},
        zorder=9,
    )
    ax.text(
        787, (y_top + y_bottom) / 2, r"reuse population $H$",
        rotation=90, ha="center", va="center", fontsize=17,
        color=DARK, zorder=10,
    )
    ax.text(
        (x_left + x_right) / 2, 918,
        r"executed operational gain $\Delta_{\rm op}$",
        ha="center", va="center", fontsize=17, color=DARK, zorder=10,
    )
    ax.text(
        850, 815, "do not\nadopt", ha="center", va="center",
        fontsize=17, color=rust, linespacing=0.90, zorder=10,
    )
    ax.text(
        1080, 735, "adopt", ha="center", va="center",
        fontsize=17, color=teal, fontweight="bold", zorder=10,
    )
    ax.text(
        950, 748, "adoption boundary", ha="center", va="center",
        fontsize=15, color=rust, rotation=-30, zorder=10,
    )
    ax.text(
        1070, 792, r"$H^\star=\dfrac{C_{\rm inc}}{\Delta_{\rm op}}$",
        ha="center", va="center", fontsize=17, color="#111111", zorder=11,
        bbox=dict(
            boxstyle="round,pad=0.35", facecolor=WHITE,
            edgecolor="#8FA4AF", linewidth=1.0,
        ),
    )

    # Do not use tight cropping: the output dimensions must match the supplied
    # 1152 x 928 master exactly.
    with mpl.rc_context({"savefig.bbox": None, "savefig.pad_inches": 0}):
        fig.savefig(
            OUT / "main_fig1_framework.pdf", bbox_inches=None, pad_inches=0
        )
        fig.savefig(
            OUT / "main_fig1_framework.png", dpi=100,
            bbox_inches=None, pad_inches=0,
        )
    plt.close(fig)


def main() -> None:
    figure_1_framework()
    figure_2_selector_and_option()
    figure_3_finite_campaign()
    figure_4_constrained_risk()
    extended_figure_1_estimand_audit()
    extended_figure_2_architecture()
    extended_figure_3_exact_coverage()
    extended_figure_4_finite_economics()
    extended_figure_5_d6_calibration_heterogeneity()
    print(f"Wrote 9 figure PDFs to {OUT}")


if __name__ == "__main__":
    main()
