#!/usr/bin/env python3
"""Rebuild the six OPAL main figures for Science Advances.

The program changes presentation only. It reads frozen figure-source tables and
the archived Cell Painting image assets already used by the manuscript. It does
not retrain, reselect, recompute inferential endpoints or write outside this
submission directory.
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle
from PIL import Image, ImageEnhance


ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parents[1]
SOURCE = ROOT / "figure_source_data"
FIGS = ROOT / "figs_v2"
ASSETS = ROOT / "figure_assets" / "licensed_photos"
IMAGE_BUILD = ROOT / "working" / "fig2_image_quant_candidate"
LEGACY_SOURCE = (
    WORKSPACE
    / "PAPER_ARCHIVE_BEFORE_SUBMISSION_CLEANUP_20260730"
    / "current_final"
    / "figure_source_data"
)
QA_DIR = ROOT / "working" / "nc_figure_redesign"

FINAL_WIDTH_MM = 182.88
WIDTH_IN = FINAL_WIDTH_MM / 25.4
CONTENT_SCALE = 0.96
PANEL_LABEL_PT = 10.0
BODY_TEXT_FLOOR_PT = 7.5
TEAL = "#2F7C76"
NAVY = "#315D82"
BLUE = "#6B97B5"
GOLD = "#B48743"
RUST = "#A84A44"
PURPLE = "#746A89"
GREY = "#6E767B"
DARK = "#292A33"
LIGHT = "#DDE5E8"
PALE_TEAL = "#E7F1F0"
PALE_BLUE = "#E8EFF3"
PALE_GOLD = "#F4EEE3"
PALE_RUST = "#F4E8E6"
WHITE = "#FFFFFF"


LEGACY_TABLES = [
    "main_fig2a_frontier.csv",
    "main_fig2b_reconciliation.csv",
    "main_fig2c_factorial.csv",
    "main_fig2d_probe.csv",
    "main_fig3a_full_three_class_envelope.csv",
    "main_fig3b_operating_characteristics.csv",
    "main_fig3c_net_value.csv",
    "main_fig3d_truth_curve.csv",
    "main_fig5a_scores.csv",
    "main_fig5b_continuous_population.csv",
    "main_fig5c_risk.csv",
    "main_fig5d_value_decomposition.csv",
]

CURRENT_UNIT_TABLES = [
    "main_table1_cpg_contract_and_block_sensitivity.csv",
    "main_fig3_unit_level_campaigns.csv.gz",
    "main_fig3_exact_observation_states.csv",
    "main_fig3_campaign_values.csv.gz",
    "main_fig5_positive_fixture_values.csv",
]


def style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 9.0,
            "axes.labelsize": 9.2,
            "axes.titlesize": 10.2,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.3,
            "axes.linewidth": 0.72,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": DARK,
            "axes.labelcolor": DARK,
            "text.color": DARK,
            "xtick.color": DARK,
            "ytick.color": DARK,
            "xtick.major.width": 0.65,
            "ytick.major.width": 0.65,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.facecolor": WHITE,
            "savefig.bbox": None,
        }
    )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def stage_source_tables() -> None:
    """Stage the already deposited legacy source tables beside current ones."""
    SOURCE.mkdir(parents=True, exist_ok=True)
    for name in LEGACY_TABLES:
        source = LEGACY_SOURCE / name
        target = SOURCE / name
        if not source.exists():
            raise FileNotFoundError(f"Frozen figure-source table is missing: {source}")
        if target.exists() and sha256(target) != sha256(source):
            raise RuntimeError(f"Current and frozen source tables disagree: {name}")
        if not target.exists():
            shutil.copy2(source, target)


def clean(ax: plt.Axes, grid: str | None = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid:
        ax.grid(axis=grid, color=LIGHT, linewidth=0.48, alpha=0.72, zorder=0)
    ax.set_axisbelow(True)


def figure_box(
    left: float,
    right: float,
    bottom: float,
    top: float,
    scale: float = CONTENT_SCALE,
) -> tuple[float, float, float, float]:
    """Shrink figure content around its centre while retaining the full-width canvas."""
    x_mid = 0.5 * (left + right)
    y_mid = 0.5 * (bottom + top)
    x_half = 0.5 * (right - left) * scale
    y_half = 0.5 * (top - bottom) * scale
    return x_mid - x_half, x_mid + x_half, y_mid - y_half, y_mid + y_half


def letter(ax: plt.Axes, label: str, x: float = -0.075, y: float = 1.06) -> None:
    ax.text(
        x,
        y,
        label.upper(),
        transform=ax.transAxes,
        fontsize=PANEL_LABEL_PT,
        fontweight="bold",
        ha="left",
        va="top",
        clip_on=False,
        color=DARK,
    )


def export(fig: plt.Figure, stem: str, dpi: int = 450) -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    base = FIGS / stem
    # An explicit export resolution keeps raster microscopy panels at
    # publication resolution inside otherwise vector PDF/SVG artwork.
    fig.savefig(base.with_suffix(".pdf"), dpi=dpi, facecolor=WHITE)
    fig.savefig(base.with_suffix(".svg"), dpi=dpi, facecolor=WHITE)
    fig.savefig(base.with_suffix(".png"), dpi=dpi, facecolor=WHITE)
    with Image.open(base.with_suffix(".png")).convert("L") as image:
        image.save(FIGS / f"{stem}_grayscale.png", dpi=(dpi, dpi))
    plt.close(fig)


def crop_photo(path: Path, box: tuple[int, int, int, int], saturation: float = 0.86) -> Image.Image:
    image = Image.open(path).convert("RGB").crop(box)
    image = ImageEnhance.Color(image).enhance(saturation)
    return ImageEnhance.Contrast(image).enhance(1.04)


def rounded_label(ax: plt.Axes, xy: tuple[float, float], text: str, fc: str, ec: str, tc: str = DARK) -> None:
    x, y = xy
    ax.add_patch(
        FancyBboxPatch(
            (x - 0.072, y - 0.047),
            0.144,
            0.094,
            boxstyle="round,pad=0.008,rounding_size=0.018",
            facecolor=fc,
            edgecolor=ec,
            linewidth=0.9,
        )
    )
    ax.text(x, y, text, ha="center", va="center", fontsize=8.5, color=tc, linespacing=0.95)


def figure1_legacy() -> None:
    """Framework figure led by the already locked cpg0012 archive example.

    The microscopy is the same deterministic exemplar and display transform
    used in Fig. 2.  The panel shows when each archived role was opened during
    the outcome-unopened evaluation; it does not depict prospective actuation.
    """
    exemplar = "BRD-K62307953-001-02-2"
    microscopy_roles = [
        ("DECISION_TIME_BASE", "base profile X", "available at decision time"),
        ("AUTHORIZED_INCREMENT_1", "additional profile 1 of 2", "released after assignment"),
        ("HELDOUT_VERIFIER", "held-out verifier", "opened for evaluation"),
    ]
    for role, _, _ in microscopy_roles:
        path = IMAGE_BUILD / "derived_composites" / f"{exemplar}__{role}.png"
        if not path.exists():
            raise FileNotFoundError(
                "The locked cpg0012 microscopy exemplar is missing; "
                "no replacement exemplar may be selected during figure rendering."
            )

    # 182.88 x 149.86 mm canvas. The content box is inset by 4% so the figure
    # reads slightly smaller in manuscript while preserving final-size type.
    fig = plt.figure(figsize=(WIDTH_IN, 5.90), facecolor=WHITE)
    left, right, bottom, top = figure_box(0.045, 0.985, 0.060, 0.965)
    gs = fig.add_gridspec(
        2,
        3,
        left=left,
        right=right,
        bottom=bottom,
        top=top,
        height_ratios=[1.24, 1.0],
        width_ratios=[0.96, 1.05, 1.08],
        hspace=0.265,
        wspace=0.30,
    )
    axa = fig.add_subplot(gs[0, :])
    axb = fig.add_subplot(gs[1, 0])
    axc = fig.add_subplot(gs[1, 1])
    axd = fig.add_subplot(gs[1, 2])

    letter(axa, "a", x=-0.025, y=1.02)
    axa.set_title("Evidence arrives after commitment", loc="left", fontweight="bold", pad=3)
    axa.set_xlim(0, 1)
    axa.set_ylim(0, 1)
    axa.axis("off")

    axa.text(
        0.985,
        0.975,
        "archive-based, outcome-unopened evaluation",
        ha="right",
        va="top",
        fontsize=8.5,
        color=TEAL,
        fontweight="bold",
    )
    tile_x = [0.025, 0.270, 0.515]
    tile_width = 0.165
    tile_bottom = 0.355
    tile_height = 0.305
    for x0, (role, role_label, availability) in zip(tile_x, microscopy_roles):
        image_path = IMAGE_BUILD / "derived_composites" / f"{exemplar}__{role}.png"
        child = axa.inset_axes([x0, tile_bottom, tile_width, tile_height])
        child.imshow(Image.open(image_path).convert("RGB"), interpolation="lanczos")
        child.set_facecolor("black")
        child.set_xticks([])
        child.set_yticks([])
        for spine in child.spines.values():
            spine.set_visible(True)
            spine.set_color("#AAB6BA")
            spine.set_linewidth(0.65)
        axa.text(
            x0 + tile_width / 2,
            0.720,
            role_label,
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color=DARK,
        )
        axa.text(
            x0 + tile_width / 2,
            0.305,
            availability,
            ha="center",
            va="top",
            fontsize=8.5,
            color=GREY,
        )

    timeline_y = tile_bottom + tile_height / 2
    axa.annotate(
        "",
        xy=(0.258, timeline_y),
        xytext=(tile_x[0] + tile_width + 0.010, timeline_y),
        arrowprops={"arrowstyle": "-|>", "lw": 1.1, "color": NAVY},
    )
    axa.annotate(
        "",
        xy=(0.503, timeline_y),
        xytext=(tile_x[1] + tile_width + 0.010, timeline_y),
        arrowprops={"arrowstyle": "-|>", "lw": 1.1, "color": NAVY},
    )
    lock_x = 0.230
    axa.plot([lock_x, lock_x], [0.235, 0.790], color=RUST, linewidth=1.15, linestyle=(0, (3, 2)))
    axa.text(
        lock_x,
        0.805,
        "assignment frozen",
        ha="center",
        va="bottom",
        fontsize=8.5,
        color=RUST,
        fontweight="bold",
    )
    axa.text(
        0.025,
        0.215,
        f"locked cpg0012 exemplar · {exemplar} · site 1\nfixed W1–W5 display transform",
        ha="left",
        va="top",
        fontsize=8.5,
        color=GREY,
        linespacing=1.10,
    )

    # Generic capacity choices are intentionally flat and subordinate to the
    # archived evidence chain; they denote reserved branches, not apparatus.
    axa.plot([0.725, 0.725], [0.355, 0.685], color=NAVY, linewidth=0.9)
    axa.text(
        0.845,
        0.770,
        "capacity reserved from X",
        ha="center",
        va="bottom",
        fontsize=8.5,
        color=NAVY,
        fontweight="bold",
    )
    branch_specs = [
        (0.635, "fixed plan  K$_0$", WHITE, NAVY),
        (0.515, "lower capacity", PALE_BLUE, NAVY),
        (0.395, "higher capacity", PALE_TEAL, TEAL),
    ]
    for yy, label_name, face, edge in branch_specs:
        axa.plot([0.725, 0.755], [yy, yy], color=NAVY, linewidth=0.9)
        axa.add_patch(
            FancyBboxPatch(
                (0.755, yy - 0.043),
                0.205,
                0.086,
                boxstyle="round,pad=0.006,rounding_size=0.014",
                facecolor=face,
                edgecolor=edge,
                linewidth=0.85,
            )
        )
        axa.text(0.858, yy, label_name, ha="center", va="center", fontsize=8.5, color=DARK)
    axa.text(
        0.858,
        0.285,
        "late evidence can evaluate only\na branch that was reserved",
        ha="center",
        va="top",
        fontsize=8.5,
        color=GREY,
        linespacing=1.15,
    )

    letter(axb, "b", x=-0.115, y=1.075)
    axb.set_title("Information bounds\nadaptive opportunity", loc="left", fontweight="bold", linespacing=0.98, pad=3)
    axb.set_xlim(0, 1)
    axb.set_ylim(0, 1)
    axb.axis("off")
    envelopes = [
        ((0.045, 0.175), 0.91, 0.605, PALE_BLUE, NAVY, "full state  $M$", (0.50, 0.705)),
        ((0.145, 0.270), 0.71, 0.405, PALE_TEAL, TEAL, "survey + probe  $X, Z_r$", (0.50, 0.605)),
        ((0.285, 0.365), 0.43, 0.205, WHITE, GOLD, "survey  $X$", (0.50, 0.465)),
    ]
    for (x0, y0), width, height, face, edge, label_name, label_xy in envelopes:
        axb.add_patch(
            FancyBboxPatch(
                (x0, y0),
                width,
                height,
                boxstyle="round,pad=0.008,rounding_size=0.018",
                facecolor=face,
                edgecolor=edge,
                linewidth=0.9,
            )
        )
        axb.text(*label_xy, label_name, ha="center", va="center", fontsize=8.5, fontweight="bold", color=edge)
    axb.text(
        0.50,
        0.125,
        "0 ≤ G$_X$ ≤ G$_{XZ}$ ≤ G$_M$",
        ha="center",
        va="center",
        fontsize=8.5,
        fontweight="bold",
        color=DARK,
    )
    axb.text(0.50, 0.005, "nested information sets", ha="center", va="bottom", fontsize=8.5, color=GREY)
    for spine in axb.spines.values():
        spine.set_visible(False)

    letter(axc, "c", x=-0.120, y=1.075)
    axc.set_title("Certification targets the\nspecific complement", loc="left", fontweight="bold", linespacing=0.98, pad=3)
    axc.set_xlim(0, 1)
    axc.set_ylim(0, 1)
    axc.axis("off")
    bar_y = 0.660
    bar_h = 0.175
    axc.add_patch(Rectangle((0.045, bar_y), 0.300, bar_h, facecolor=TEAL, edgecolor=TEAL, linewidth=0.8))
    axc.add_patch(Rectangle((0.345, bar_y), 0.610, bar_h, facecolor=PALE_BLUE, edgecolor=NAVY, linewidth=0.8))
    axc.text(
        0.195,
        bar_y + bar_h / 2,
        "pilot\n$P_q$",
        ha="center",
        va="center",
        fontsize=8.2,
        linespacing=0.90,
        fontweight="bold",
        color=WHITE,
    )
    axc.text(
        0.650,
        bar_y + bar_h / 2,
        "specific complement\n$D_q$",
        ha="center",
        va="center",
        fontsize=7.8,
        linespacing=0.88,
        fontweight="bold",
        color=NAVY,
    )
    axc.text(0.500, 0.865, "finite campaign  $N$", ha="center", va="center", fontsize=8.5, color=GREY)
    axc.annotate(
        "",
        xy=(0.50, 0.555),
        xytext=(0.50, bar_y - 0.025),
        arrowprops={"arrowstyle": "-|>", "lw": 1.0, "color": NAVY},
    )
    axc.add_patch(
        FancyBboxPatch(
            (0.045, 0.390),
            0.910,
            0.170,
            boxstyle="round,pad=0.008,rounding_size=0.018",
            facecolor=WHITE,
            edgecolor=NAVY,
            linewidth=0.9,
        )
    )
    axc.text(0.50, 0.500, "exact finite-population bound", ha="center", va="center", fontsize=8.0, fontweight="bold", color=NAVY)
    axc.text(0.50, 0.435, "$h(N,q,\\rho) \\leq \\alpha$", ha="center", va="center", fontsize=8.5, color=DARK)
    axc.annotate(
        "",
        xy=(0.50, 0.335),
        xytext=(0.50, 0.385),
        arrowprops={"arrowstyle": "-|>", "lw": 1.0, "color": NAVY},
    )
    outcomes = [
        (0.045, "bound met\ncontinue", PALE_TEAL, TEAL),
        (0.535, "not met\nretain K$_0$", PALE_RUST, RUST),
    ]
    for x0, label_name, face, edge in outcomes:
        axc.add_patch(
            FancyBboxPatch(
                (x0, 0.125),
                0.420,
                0.175,
                boxstyle="round,pad=0.007,rounding_size=0.016",
                facecolor=face,
                edgecolor=edge,
                linewidth=0.85,
            )
        )
        axc.text(x0 + 0.210, 0.212, label_name, ha="center", va="center", fontsize=8.5, color=edge, fontweight="bold", linespacing=1.1)
    axc.text(0.50, 0.035, "the estimand is $D_q$, not a superpopulation mean", ha="center", va="bottom", fontsize=8.5, color=GREY)

    letter(axd, "d", x=-0.115, y=1.075)
    axd.set_title("Risk, value and reuse\ndetermine authorization", loc="left", fontweight="bold", linespacing=0.98, pad=3)
    axd.set_xlim(0, 1)
    axd.set_ylim(0, 1)
    axd.axis("off")
    evidence_rows = [
        (0.750, "RISK", "false activation\nfalse discovery", PALE_RUST, RUST),
        (0.545, "VALUE", "activation · sensitivity\nnet value", PALE_TEAL, TEAL),
        (0.340, "REUSE", "$H \\geq C_{\\mathrm{inc}} / \\Delta_{\\mathrm{op}}$", PALE_BLUE, NAVY),
    ]
    for yy, heading, detail, face, edge in evidence_rows:
        axd.add_patch(
            FancyBboxPatch(
                (0.035, yy - 0.080),
                0.705,
                0.160,
                boxstyle="round,pad=0.006,rounding_size=0.015",
                facecolor=face,
                edgecolor=edge,
                linewidth=0.85,
            )
        )
        axd.text(0.065, yy + 0.047, heading, ha="left", va="center", fontsize=8.5, fontweight="bold", color=edge)
        axd.text(0.390, yy - 0.030, detail, ha="center", va="center", fontsize=8.5, color=DARK, linespacing=0.92)
        axd.plot([0.740, 0.900], [yy, yy], color=GREY, linewidth=0.85)
    axd.plot([0.900, 0.900], [0.340, 0.750], color=GREY, linewidth=0.85)
    axd.add_patch(Circle((0.900, 0.545), 0.058, facecolor=WHITE, edgecolor=NAVY, linewidth=1.0))
    axd.text(0.900, 0.545, "AND", ha="center", va="center", fontsize=8.5, fontweight="bold", color=NAVY)
    axd.annotate(
        "",
        xy=(0.900, 0.245),
        xytext=(0.900, 0.485),
        arrowprops={"arrowstyle": "-|>", "lw": 1.0, "color": NAVY},
    )
    decision_boxes = [
        (0.035, "all met\nreplace fixed plan", PALE_TEAL, TEAL),
        (0.525, "any unmet\nretain K$_0$", PALE_RUST, RUST),
    ]
    for x0, label_name, face, edge in decision_boxes:
        axd.add_patch(
            FancyBboxPatch(
                (x0, 0.070),
                0.440,
                0.145,
                boxstyle="round,pad=0.007,rounding_size=0.016",
                facecolor=face,
                edgecolor=edge,
                linewidth=0.85,
            )
        )
        axd.text(x0 + 0.220, 0.142, label_name, ha="center", va="center", fontsize=8.5, fontweight="bold", color=edge, linespacing=1.1)
    axd.text(0.50, 0.005, "no certificate → no adaptive switch", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=RUST)
    export(fig, "main_fig1_framework")


def figure1() -> None:
    """Build the editorial Fig. 1 from its independently audited script."""
    from build_nc_fig1_editorial import build

    build()


def draw_contract(ax: plt.Axes) -> None:
    contract = pd.read_csv(SOURCE / "main_fig6c_cpg0012_final_contract.csv")
    rows = contract[contract["metric"].ne("Executed value")].copy()
    ypos = np.arange(len(rows))[::-1]
    for yy, row in zip(ypos, rows.itertuples()):
        point = 100 * row.point_estimate
        bound = 100 * row.one_sided_bound
        criterion = 100 * row.criterion
        colour = TEAL if row.status == "pass" else RUST
        ax.plot([point, bound], [yy, yy], color=colour, linewidth=2.0, zorder=2)
        ax.scatter(point, yy, s=28, color=colour, edgecolor=WHITE, linewidth=0.5, zorder=3)
        ax.scatter(bound, yy, s=38, marker="^" if row.direction == "upper" else "v", color=colour, edgecolor=WHITE, linewidth=0.5, zorder=3)
        ax.vlines(criterion, yy - 0.23, yy + 0.23, color=DARK, linewidth=1.0)
    ax.set_yticks(ypos, ["False\nactivation", "False\ndiscovery", "Positive\nsensitivity"])
    ax.set_xlim(0, 48.0)
    ax.set_ylim(-0.88, 2.58)
    ax.set_xlabel("rate (%)")
    ax.annotate(
        "FDP 34.62%\n95% UCB 37.97%",
        xy=(37.966, 1.0),
        xytext=(47.3, 1.48),
        ha="right",
        va="center",
        color=RUST,
        fontsize=8.5,
        fontweight="bold",
        arrowprops={"arrowstyle": "-", "color": RUST, "lw": 0.8},
    )
    ax.text(
        0.99,
        0.015,
        "value mean 1.948 × $10^{-3}$\n95% BCa LCB 1.229 × $10^{-3}$",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        color=TEAL,
        fontsize=8.5,
        fontweight="bold",
    )
    ax.text(
        0.99,
        0.975,
        "● point    ▲/▼ one-sided 95% bound    | criterion",
        transform=ax.transAxes,
        ha="right",
        va="top",
        color=GREY,
        fontsize=8.5,
    )
    ax.set_title("False discovery remains binding", loc="left", fontweight="bold", pad=1)
    clean(ax)


def draw_value_risk_frontier(ax: plt.Axes) -> None:
    data = pd.read_csv(SOURCE / "main_fig6d_cpg0012_comparators.csv")
    names = {
        "Always fallback": "Fallback",
        "Forced activation": "Forced",
        "Simple uncertainty": "Uncertainty",
        "Expected net benefit": "ENB",
        "Risk-only gate": "Risk-only",
        "Opal final gate": "OPAL",
    }
    colours = {"Fallback": GREY, "Forced": RUST, "Uncertainty": BLUE, "ENB": GOLD, "Risk-only": NAVY, "OPAL": TEAL}
    markers = {"Fallback": "x", "Forced": "^", "Uncertainty": "s", "ENB": "D", "Risk-only": "P", "OPAL": "o"}
    max_wells = float(data["additional_wells_authorized"].max())
    ax.axvspan(0, 7.5, color=PALE_TEAL, zorder=0)
    ax.axvline(7.5, color=TEAL, linestyle=(0, (3, 2)), linewidth=1.0)
    ax.axhline(0, color=GREY, linewidth=0.7)
    for row in data.itertuples():
        name = names[row.method]
        x = 100 * row.false_activation_95_ucb
        y = 1000 * row.executed_value_95_bca_lcb
        if name == "Fallback":
            ax.scatter(x, y, s=25, marker="x", color=GREY, linewidth=1.1, zorder=3)
        else:
            ax.scatter(x, y, s=250 * row.additional_wells_authorized / max_wells, marker=markers[name], color=colours[name], edgecolor=WHITE, linewidth=0.55, zorder=3)
    labels = {
        "Risk-only": (31.0, 4.4, "Risk-only\n8,748 wells", "right"),
        "Uncertainty": (79.5, 13.6, "Uncertainty\n18,442 wells", "right"),
        "Forced": (101.2, 2.7, "Forced\n22,530 wells", "right"),
        "ENB": (93.0, 5.2, "ENB · 21,630 wells\nFA UCB 97.14%\nvalue LCB 14.83", "right"),
    }
    for name, (x, y, text, ha) in labels.items():
        ax.text(
            x,
            y,
            text,
            ha=ha,
            va="bottom",
            color=colours[name] if name in {"ENB"} else DARK,
            fontsize=8.5,
            fontweight="bold" if name == "ENB" else "normal",
        )
    fallback_row = data.loc[data["method"].eq("Always fallback")].iloc[0]
    fallback_x = 100 * float(fallback_row["false_activation_95_ucb"])
    fallback_y = 1000 * float(fallback_row["executed_value_95_bca_lcb"])
    ax.annotate(
        "Fallback",
        xy=(fallback_x, fallback_y),
        xytext=(6.0, 0.82),
        ha="right",
        va="bottom",
        color=GREY,
        fontsize=8.5,
        arrowprops={"arrowstyle": "-", "color": GREY, "lw": 0.55, "shrinkA": 2, "shrinkB": 3},
    )
    ax.text(
        8.75,
        0.48,
        "7.5% limit",
        ha="left",
        va="bottom",
        rotation=90,
        rotation_mode="anchor",
        color=TEAL,
        fontsize=8.5,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.08", "fc": WHITE, "ec": "none", "alpha": 1.0},
    )
    ax.set_xlim(-1.5, 104)
    ax.set_ylim(-0.55, 16.6)
    ax.set_xlabel("false-activation one-sided 95% UCB (%)")
    ax.set_ylabel("executed-value 95% BCa LCB ($\\times 10^{-3}$)")
    ax.set_title("Value and risk select different rules", loc="left", fontweight="bold", pad=1)
    # The magnified low-risk region sits in an otherwise empty part of the
    # frontier, leaving the Risk-only point and its direct label unobstructed.
    inset = ax.inset_axes([0.40, 0.53, 0.25, 0.42])
    inset.axvspan(0, 7.5, color=PALE_TEAL)
    inset.axvline(7.5, color=TEAL, linestyle=(0, (3, 2)), linewidth=0.8)
    inset.axhline(0, color=GREY, linewidth=0.6)
    for target in ["Always fallback", "Opal final gate"]:
        row = data.loc[data["method"].eq(target)].iloc[0]
        name = names[target]
        x = 100 * row["false_activation_95_ucb"]
        y = 1000 * row["executed_value_95_bca_lcb"]
        if name == "Fallback":
            inset.scatter(x, y, s=24, marker="x", color=GREY, linewidth=0.9)
        else:
            inset.scatter(x, y, s=42, marker="o", color=TEAL, edgecolor=WHITE, linewidth=0.55)
    opal_row = data.loc[data["method"].eq("Opal final gate")].iloc[0]
    opal_x = 100 * float(opal_row["false_activation_95_ucb"])
    opal_y = 1000 * float(opal_row["executed_value_95_bca_lcb"])
    inset.annotate(
        "OPAL · 1,190 wells\nFA UCB 5.18%\nvalue LCB 1.229 × $10^{-3}$",
        xy=(opal_x, opal_y),
        xytext=(-0.08, 2.60),
        ha="left",
        va="top",
        color=TEAL,
        fontsize=7.5,
        fontweight="bold",
        linespacing=0.95,
        bbox={"boxstyle": "round,pad=0.04", "fc": WHITE, "ec": "none", "alpha": 0.94},
        arrowprops={"arrowstyle": "-", "color": TEAL, "lw": 0.65, "shrinkA": 2, "shrinkB": 4},
    )
    inset.set_xlim(-0.2, 8.3)
    inset.set_ylim(-0.15, 2.72)
    inset.set_xticks([0, 4, 8])
    inset.set_yticks([0, 1, 2])
    inset.tick_params(labelsize=7.5, pad=1)
    for spine in inset.spines.values():
        spine.set_visible(True)
        spine.set_color("#AAB4B7")
        spine.set_linewidth(0.5)
    clean(ax)


def image_row(ax: plt.Axes, group: str, label_name: str) -> None:
    selection = pd.read_csv(IMAGE_BUILD / "selection_summary.csv")
    row = selection.loc[selection["display_group"].eq(group)].iloc[0]
    unit = row["unit_id"]
    colour = TEAL if group == "active POSITIVE" else RUST
    ax.axis("off")
    letter(ax, label_name, x=-0.035, y=1.02)
    title = "Active POSITIVE example" if group == "active POSITIVE" else "Active measured-NULL example"
    ax.set_title(title, loc="left", fontsize=10.0, fontweight="bold", pad=2)
    ax.text(0.245, 0.86, unit, transform=ax.transAxes, color=colour, fontsize=8.7, fontweight="bold", ha="left", va="top")
    ax.text(1.0, 0.86, "archived site 1 · fixed W1–W5 transform", transform=ax.transAxes, color=GREY, ha="right", va="top", fontsize=8.5)
    ax.text(0.245, 0.790, f"gain {row['gain']:+.3f}; group median {row['group_gain_median']:+.3f}", transform=ax.transAxes, color=GREY, fontsize=8.5, ha="left", va="top")
    roles = [
        ("DECISION_TIME_BASE", "base"),
        ("AUTHORIZED_INCREMENT_1", "additional 1"),
        ("AUTHORIZED_INCREMENT_2", "additional 2"),
        ("HELDOUT_VERIFIER", "verifier"),
    ]
    structure = Image.open(IMAGE_BUILD / "raw_tiff" / "structures" / f"{unit}.png").convert("RGBA")
    arr = np.asarray(structure)
    mask = np.any(arr[..., :3] < 245, axis=2)
    if mask.any():
        yy, xx = np.where(mask)
        structure = structure.crop((max(0, int(xx.min()) - 4), max(0, int(yy.min()) - 4), min(arr.shape[1], int(xx.max()) + 5), min(arr.shape[0], int(yy.max()) + 5)))
    structure_ax = ax.inset_axes([0.0, 0.735, 0.22, 0.15])
    structure_ax.imshow(np.asarray(structure), interpolation="lanczos")
    structure_ax.set_title("structure", fontsize=8.5, pad=1.0)
    structure_ax.set_axis_off()

    image_width = 0.242
    for index, (role, role_label) in enumerate(roles):
        x0 = index * 0.2525
        ax.text(
            x0 + image_width / 2,
            0.630,
            role_label,
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
        image = np.asarray(Image.open(IMAGE_BUILD / "derived_composites" / f"{unit}__{role}.png").convert("RGB"))
        child = ax.inset_axes([x0, 0.0, image_width, 0.600])
        child.imshow(image, interpolation="lanczos")
        child.set_axis_off()


def figure2() -> None:
    required = [IMAGE_BUILD / "selection_summary.csv", IMAGE_BUILD / "derived_composites"]
    if any(not path.exists() for path in required):
        raise FileNotFoundError("The archived Fig. 2 image build is missing; no synthetic substitute is allowed.")
    fig = plt.figure(figsize=(WIDTH_IN, 7.85), facecolor=WHITE)
    left, right, bottom, top = figure_box(0.085, 0.985, 0.025, 0.955)
    gs = fig.add_gridspec(
        4,
        12,
        left=left,
        right=right,
        bottom=bottom,
        top=top,
        height_ratios=[0.78, 1.15, 1.30, 1.30],
        hspace=0.42,
        wspace=0.72,
    )
    axa = fig.add_subplot(gs[0, :])
    axb = fig.add_subplot(gs[1, :])
    axc = fig.add_subplot(gs[2, :])
    axd = fig.add_subplot(gs[3, :])
    letter(axa, "a", x=-0.040, y=1.035)
    letter(axb, "b", x=-0.040, y=1.035)
    draw_contract(axa)
    draw_value_risk_frontier(axb)
    for axis in (axa, axb):
        axis.tick_params(labelsize=8.5)
        axis.xaxis.label.set_size(9.2)
        axis.yaxis.label.set_size(9.2)
        axis.title.set_size(10.2)
    image_row(axc, "active POSITIVE", "c")
    image_row(axd, "active measured NULL", "d")
    export(fig, "main_fig2_cell_painting_authorization")


def figure3() -> None:
    phase = pd.read_csv(SOURCE / "main_fig4a_n_alpha_phase_map.csv")
    boundary = pd.read_csv(SOURCE / "main_fig4b_selected_alpha_boundaries.csv")
    exact_slice = pd.read_csv(SOURCE / "main_fig4c_n16_exact_slice.csv").sort_values("q")
    fig = plt.figure(figsize=(WIDTH_IN, 6.78), facecolor=WHITE)
    left, right, bottom, top = figure_box(0.090, 0.930, 0.090, 0.940)
    gs = fig.add_gridspec(
        2,
        12,
        left=left,
        right=right,
        bottom=bottom,
        top=top,
        height_ratios=[1.46, 1.0],
        hspace=0.48,
        wspace=1.05,
    )
    axa = fig.add_subplot(gs[0, :])
    axb = fig.add_subplot(gs[1, :6])
    axc = fig.add_subplot(gs[1, 6:])

    letter(axa, "a", x=-0.060, y=1.080)
    n_values = np.sort(phase["N"].unique())
    alphas = np.sort(phase["alpha"].unique())
    if np.any(alphas <= 0):
        raise ValueError("Exact-feasibility alpha values must be strictly positive before log10 display.")
    qfrac = phase.pivot(index="alpha", columns="N", values="minimum_feasible_q_fraction").reindex(index=alphas, columns=n_values).to_numpy()
    phase_levels = np.array([0.00, 0.10, 0.20, 0.30, 0.40, 0.55, 0.75])
    cmap = ListedColormap(["#EAF1F3", "#D5E5EA", "#B7D4DC", "#86B9C4", "#4F8F9A", NAVY], name="exact_qfrac")
    cmap.set_bad(PALE_GOLD)
    norm = BoundaryNorm(phase_levels, cmap.N, clip=True)
    log_alpha = np.log10(alphas)
    x_edges = np.arange(n_values[0] - 0.5, n_values[-1] + 1.5)
    y_edges = np.r_[[log_alpha[0] - (log_alpha[1] - log_alpha[0]) / 2], (log_alpha[:-1] + log_alpha[1:]) / 2, [log_alpha[-1] + (log_alpha[-1] - log_alpha[-2]) / 2]]
    mesh = axa.pcolormesh(
        x_edges,
        y_edges,
        np.ma.masked_invalid(qfrac),
        cmap=cmap,
        norm=norm,
        shading="flat",
        antialiased=False,
    )
    feasible_phase = phase.loc[phase["feasible"].astype(bool)]
    first_feasible = feasible_phase.groupby("N", as_index=False)["alpha"].min()
    visible_boundary = first_feasible.loc[first_feasible["alpha"].gt(alphas.min())]
    axa.step(
        visible_boundary["N"],
        np.log10(visible_boundary["alpha"]),
        where="mid",
        color=DARK,
        linewidth=1.05,
        zorder=3,
    )
    registered = 0.02 / 7
    axa.scatter([16], [math.log10(registered)], s=42, color=GOLD, edgecolor=WHITE, linewidth=0.8, zorder=4)
    axa.annotate(
        "registered N=16, α=0.02/7",
        (16, math.log10(registered)),
        xytext=(30, math.log10(0.0065)),
        fontsize=8.5,
        color=GREY,
        arrowprops={"arrowstyle": "->", "color": GREY, "lw": 0.8},
    )
    axa.text(
        20,
        math.log10(5.0e-4),
        "no qualifying q",
        ha="center",
        va="center",
        fontsize=8.5,
        color=GREY,
        fontweight="bold",
    )
    axa.text(
        93,
        math.log10(2.3e-2),
        "qualifying q exists",
        ha="center",
        va="center",
        fontsize=8.5,
        color=NAVY,
        fontweight="bold",
    )
    axa.set_xlim(8, 128)
    axa.set_xticks([16, 32, 64, 96, 128])
    axa.set_xlabel("campaign size N", fontsize=8.7)
    axa.set_ylabel("one-sided test size α", fontsize=8.7, labelpad=2)
    ticks = [1e-4, 1e-3, 1e-2, 1e-1]
    axa.set_yticks(np.log10(ticks), [r"$10^{-4}$", r"$10^{-3}$", r"$10^{-2}$", r"$10^{-1}$"])
    axa.set_title("Exact phase map for complement certification", loc="left", fontsize=10.0, fontweight="bold")
    cbar = fig.colorbar(mesh, ax=axa, pad=0.012, fraction=0.025)
    cbar.set_ticks(phase_levels[1:])
    cbar.set_label("minimum qualifying fraction q†/N", fontsize=8.5)
    cbar.ax.tick_params(labelsize=8.0)
    cbar.outline.set_linewidth(0.55)
    clean(axa, None)

    letter(axb, "b", x=-0.115, y=1.080)
    q_slice = exact_slice["q"].to_numpy(dtype=int)
    probability = exact_slice["boundary_null_probability"].to_numpy(dtype=float)
    minimum_index = int(np.argmin(probability))
    axb.plot(q_slice, probability, color=NAVY, linewidth=1.55, zorder=2)
    axb.scatter(q_slice, probability, s=26, facecolor=WHITE, edgecolor=NAVY, linewidth=1.0, zorder=3)
    axb.scatter(
        [q_slice[minimum_index]],
        [probability[minimum_index]],
        s=44,
        facecolor=GOLD,
        edgecolor=WHITE,
        linewidth=0.8,
        zorder=4,
    )
    axb.axhline(registered, color=RUST, linewidth=1.15, linestyle=(0, (3, 2)))
    axb.text(
        0.98,
        0.95,
        f"lowest h={probability[minimum_index]:.4f}\n{probability[minimum_index] / registered:.2f}× registered α",
        transform=axb.transAxes,
        ha="right",
        va="top",
        fontsize=8.5,
        color=RUST,
        fontweight="bold",
    )
    axb.set_yscale("log")
    axb.set_xlim(0.5, 15.5)
    axb.set_ylim(0.0021, 0.65)
    axb.set_xticks([1, 3, 5, 7, 9, 11, 13, 15])
    axb.set_yticks([registered, 0.01, 0.03, 0.1, 0.3], ["0.00286", "0.01", "0.03", "0.1", "0.3"])
    axb.set_xlabel("pilot size q at N=16", fontsize=8.7)
    axb.set_ylabel("boundary-null probability h", fontsize=8.7, labelpad=2)
    axb.set_title("No q qualifies at registered N=16", loc="left", fontsize=10.0, fontweight="bold")
    clean(axb, "both")

    letter(axc, "c", x=-0.115, y=1.080)
    alpha_order = [0.001, registered, 0.01, 0.05]
    colours = [NAVY, GOLD, TEAL, PURPLE]
    line_styles = ["-", "--", "-.", ":"]
    labels = ["α=0.001", "α=0.02/7", "α=0.01", "α=0.05"]
    for alpha, colour, line_style, label_name in zip(alpha_order, colours, line_styles, labels):
        candidates = boundary["alpha"].unique()
        chosen = candidates[np.argmin(np.abs(candidates - alpha))]
        frame = boundary[np.isclose(boundary["alpha"], chosen)].sort_values("N")
        axc.plot(frame["N"], frame["minimum_feasible_q"], color=colour, linestyle=line_style, linewidth=1.55, label=label_name)
    axc.scatter([25], [14], s=32, color=GOLD, edgecolor=WHITE, linewidth=0.7, zorder=4)
    axc.annotate(
        "registered α:\nfirst feasible N=25, q†=14",
        (25, 14),
        xytext=(47, 20.0),
        fontsize=8.5,
        color=GREY,
        arrowprops={"arrowstyle": "->", "color": GREY, "lw": 0.8},
    )
    axc.set_xlim(8, 128)
    axc.set_ylim(0, 25)
    axc.set_xlabel("campaign size N", fontsize=8.7)
    axc.set_ylabel("minimum qualifying pilot q†", fontsize=8.7, labelpad=2)
    axc.set_title("Integer boundaries are sawtoothed", loc="left", fontsize=10.0, fontweight="bold")
    axc.legend(
        loc="lower right",
        ncol=2,
        columnspacing=0.8,
        handlelength=1.4,
        fontsize=8.5,
        frameon=True,
        facecolor=WHITE,
        edgecolor="none",
        framealpha=0.92,
    )
    clean(axc)
    for axis in (axa, axb, axc):
        axis.tick_params(labelsize=8.5)
    export(fig, "main_fig4_certifiability_boundary")


def figure4() -> None:
    frontier = pd.read_csv(SOURCE / "main_fig2a_frontier.csv").sort_values("lambda")
    probe = pd.read_csv(SOURCE / "main_fig2d_probe.csv")
    ledger_path = (
        WORKSPACE
        / "CODE_AND_RESULTS"
        / "OPAL_G3"
        / "outputs"
        / "d2_v4_selector_frontier_stage1_v2_corrected"
        / "raw"
        / "offline_executed_bank_reconciliation.csv"
    )
    if not ledger_path.exists():
        raise FileNotFoundError(f"Corrected 720-bank reconciliation ledger is missing: {ledger_path}")
    ledger = pd.read_csv(ledger_path)
    required = {
        "bank_id",
        "mechanism_cell_id",
        "outer_fold",
        "Uexec_selK",
        "Uexec_fixedK2",
        "executed_gain_selector_vs_fixed2",
    }
    missing = required.difference(ledger.columns)
    if missing:
        raise ValueError(f"Corrected reconciliation ledger lacks fields: {sorted(missing)}")
    if len(ledger) != 720 or ledger["bank_id"].nunique() != 720:
        raise ValueError("Corrected reconciliation ledger must contain exactly 720 unique banks.")
    paired_difference = ledger["Uexec_selK"].to_numpy() - ledger["Uexec_fixedK2"].to_numpy()
    reported_difference = ledger["executed_gain_selector_vs_fixed2"].to_numpy()
    if not np.allclose(paired_difference, reported_difference, atol=5e-13, rtol=0):
        raise ValueError("Executed bank-level differences do not reconcile with the authoritative ledger.")
    equal = np.isclose(paired_difference, 0.0, atol=5e-13, rtol=0)
    positive = paired_difference > 5e-13
    negative = paired_difference < -5e-13
    counts = (int(equal.sum()), int(positive.sum()), int(negative.sum()))
    if counts != (487, 74, 159) or not np.isclose(paired_difference.mean(), -0.0008143706597222677, atol=5e-15):
        raise ValueError(f"Authoritative paired-result counts or mean changed unexpectedly: {counts}")

    fig = plt.figure(figsize=(WIDTH_IN, 6.72), facecolor=WHITE)
    gs = fig.add_gridspec(
        2,
        12,
        left=0.085,
        right=0.980,
        bottom=0.090,
        top=0.965,
        height_ratios=[1.52, 1.0],
        hspace=0.50,
        wspace=1.05,
    )
    axa = fig.add_subplot(gs[0, :8])
    axb = fig.add_subplot(gs[0, 8:])
    axc = fig.add_subplot(gs[1, :6])
    axd = fig.add_subplot(gs[1, 6:])

    letter(axa, "a", x=-0.055, y=1.055)
    x_fixed = ledger["Uexec_fixedK2"].to_numpy()
    y_selector = ledger["Uexec_selK"].to_numpy()
    lower = float(min(x_fixed.min(), y_selector.min())) - 0.012
    upper = float(max(x_fixed.max(), y_selector.max())) + 0.012
    axa.plot([lower, upper], [lower, upper], color=GREY, linewidth=0.9, linestyle=(0, (3, 2)), zorder=1)
    axa.scatter(x_fixed[equal], y_selector[equal], s=10, marker="o", color="#A7B0B4", alpha=0.42, linewidth=0, rasterized=True, label=f"equal ({counts[0]})", zorder=2)
    axa.scatter(x_fixed[positive], y_selector[positive], s=22, marker="^", facecolor=TEAL, edgecolor=WHITE, linewidth=0.35, alpha=0.82, rasterized=True, label=f"selector higher ({counts[1]})", zorder=3)
    axa.scatter(x_fixed[negative], y_selector[negative], s=22, marker="v", facecolor=RUST, edgecolor=WHITE, linewidth=0.35, alpha=0.82, rasterized=True, label=f"selector lower ({counts[2]})", zorder=3)
    axa.set_xlim(lower, upper)
    axa.set_ylim(lower, upper)
    axa.set_aspect("equal", adjustable="box")
    axa.set_xlabel("executed utility under fixed K=2", fontsize=8.7)
    axa.set_ylabel("executed utility under frozen selector", fontsize=8.7)
    axa.set_title("Executed selector versus fixed K=2", loc="left", fontsize=10.0, fontweight="bold")
    axa.text(
        0.02,
        0.96,
        "720 banks · 45 mechanism cells · 5 outer folds",
        transform=axa.transAxes,
        ha="left",
        va="top",
        fontsize=8.5,
        color=GREY,
    )
    axa.legend(
        loc="lower right",
        ncol=1,
        fontsize=8.5,
        handletextpad=0.45,
        borderaxespad=0.3,
        frameon=True,
        facecolor=WHITE,
        edgecolor="none",
        framealpha=0.94,
    )
    clean(axa, "both")

    letter(axb, "b", x=-0.165, y=1.055)
    difference_scaled = paired_difference * 1_000
    bins = np.linspace(-95, 55, 31)
    axb.hist(difference_scaled, bins=bins, color=NAVY, alpha=0.66, edgecolor=WHITE, linewidth=0.35)
    axb.axvline(0, color=DARK, linewidth=0.85)
    axb.axvline(difference_scaled.mean(), color=RUST, linewidth=1.2, linestyle=(0, (3, 2)))
    axb.text(
        0.96,
        0.95,
        "487 equal\n74 higher\n159 lower",
        transform=axb.transAxes,
        ha="right",
        va="top",
        fontsize=8.5,
        color=NAVY,
        fontweight="bold",
    )
    axb.text(
        0.96,
        0.69,
        r"mean $-0.814 \times 10^{-3}$",
        transform=axb.transAxes,
        ha="right",
        va="top",
        fontsize=8.5,
        color=RUST,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.16", "fc": WHITE, "ec": "none", "alpha": 1.0},
    )
    axb.set_xlabel(
        "paired $\\Delta$ (selector $-$ fixed K=2)\n(units $\\times 10^{-3}$)",
        fontsize=8.5,
        labelpad=2,
    )
    axb.set_ylabel("banks", fontsize=8.5, labelpad=2)
    axb.set_title("Paired executed difference", loc="left", fontsize=10.0, fontweight="bold")
    clean(axb)

    letter(axc, "c", x=-0.105, y=1.075)
    y_pos = np.arange(len(frontier))[::-1]
    point = frontier["point"].to_numpy() * 1_000
    pointwise = frontier["pointwise_lcb"].to_numpy() * 1_000
    sim_lo = frontier["simultaneous_lcb"].to_numpy() * 1_000
    sim_hi = frontier["simultaneous_ucb"].to_numpy() * 1_000
    axc.axvline(0, color=DARK, linewidth=0.9, zorder=1)
    for ypos, centre, lo_i, hi_i, pw_i in zip(y_pos, point, sim_lo, sim_hi, pointwise):
        axc.hlines(ypos, lo_i, hi_i, color=BLUE, linewidth=3.0, alpha=0.82, zorder=2)
        axc.plot([lo_i, hi_i], [ypos, ypos], "|", color=NAVY, markersize=7, markeredgewidth=0.9, zorder=3)
        axc.scatter(centre, ypos, s=28, facecolor=WHITE, edgecolor=TEAL, linewidth=1.2, zorder=4)
        axc.scatter(pw_i, ypos, s=24, marker="<", facecolor=GOLD, edgecolor=WHITE, linewidth=0.35, zorder=4)
    axc.set_yticks(y_pos, [f"λ={value:g}" for value in frontier["lambda_label"]])
    axc.set_xlabel(r"executed value $Δ$ ($× 10^{-3}$)", fontsize=8.7)
    axc.set_title("Simultaneous evidence stays below zero", loc="left", fontsize=10.0, fontweight="bold")
    axc.legend(
        handles=[
            Line2D([0], [0], color=BLUE, linewidth=3.0, label="simultaneous interval"),
            Line2D([0], [0], marker="o", color="none", markerfacecolor=WHITE, markeredgecolor=TEAL, markersize=5, label="point"),
            Line2D([0], [0], marker="<", color="none", markerfacecolor=GOLD, markeredgecolor=WHITE, markersize=5, label="pointwise LCB"),
        ],
        loc="lower right",
        bbox_to_anchor=(0.70, 0.015),
        fontsize=7.8,
        handlelength=1.2,
        borderaxespad=0.15,
        frameon=True,
        facecolor=WHITE,
        edgecolor="none",
        framealpha=0.95,
    )
    clean(axc, "x")

    letter(axd, "d", x=-0.105, y=1.075)
    gross = pd.to_numeric(probe["gross_option_value"], errors="coerce").to_numpy()
    net_values = pd.to_numeric(probe["net_option_value"], errors="coerce").to_numpy()
    if np.isnan(gross).any() or np.isnan(net_values).any():
        raise ValueError("Probe option-value columns contain missing or non-numeric values")
    purchased = probe["probe_purchased"].astype(bool).to_numpy()
    changed = probe["action_changed"].astype(bool).to_numpy()
    x_pairs = np.vstack([np.zeros(len(probe)), np.ones(len(probe))])
    y_pairs = np.vstack([gross, net_values])
    axd.plot(x_pairs, y_pairs, color=GREY, alpha=0.045, linewidth=0.45, zorder=1)
    axd.scatter(np.zeros(len(probe)), gross, s=7, color=GOLD, alpha=0.16, linewidth=0, rasterized=True, zorder=2)
    axd.scatter(np.ones(len(probe)), net_values, s=7, color=RUST, alpha=0.16, linewidth=0, rasterized=True, zorder=2)
    for index in np.flatnonzero(purchased):
        colour = RUST if changed[index] else NAVY
        axd.plot([0, 1], [gross[index], net_values[index]], color=colour, linewidth=1.15, alpha=0.9, zorder=4)
        axd.scatter([0, 1], [gross[index], net_values[index]], s=24, facecolor=WHITE, edgecolor=colour, linewidth=0.9, zorder=5)
    axd.scatter(
        np.ones(int(changed.sum())),
        net_values[changed],
        s=46,
        marker="D",
        facecolor=RUST,
        edgecolor=WHITE,
        linewidth=0.7,
        zorder=6,
    )
    axd.axhline(0, color=DARK, linewidth=0.85)
    axd.set_xlim(-0.25, 1.25)
    axd.set_ylim(min(-0.132, float(net_values.min()) - 0.008), max(0.222, float(gross.max()) + 0.008))
    axd.set_xticks([0, 1], ["gross Ωq", "net Ωq\nafter cost"])
    axd.set_ylabel("bank-level option value", fontsize=8.7, labelpad=2)
    axd.set_title("Cost shifts bank-level option value", loc="left", fontsize=10.0, fontweight="bold")
    axd.text(0.98, 0.96, "10/810 purchased\n2/810 changed K", transform=axd.transAxes, ha="right", va="top", fontsize=8.5, color=NAVY, fontweight="bold")
    axd.text(0.02, 0.04, r"realized mean $-0.586\times10^{-3}$", transform=axd.transAxes, ha="left", va="bottom", fontsize=7.8, color=RUST)
    clean(axd)
    for axis in (axa, axb, axc, axd):
        axis.tick_params(labelsize=8.5)
    export(fig, "main_fig2_selector_frontier")


def figure5() -> None:
    observations = pd.read_csv(SOURCE / "main_fig3_exact_observation_states.csv")
    campaigns = pd.read_csv(SOURCE / "main_fig3_unit_level_campaigns.csv.gz")
    values = pd.read_csv(SOURCE / "main_fig3_campaign_values.csv.gz")
    expected_q = {2, 4, 6, 8, 10, 12, 14}
    expected_p = {0.70, 0.80, 0.92}
    if len(observations) != 1_113 or set(observations["q"].unique()) != expected_q:
        raise ValueError("The exact observation ledger must contain 1,113 states at seven registered looks.")
    if set(observations["channel_identity_mixture_p"].unique()) != expected_p:
        raise ValueError("The exact observation ledger has unexpected identity-mixture settings.")
    if observations["selected_action"].value_counts().sort_index().to_dict() != {0: 214, 1: 1, 2: 898}:
        raise ValueError("The nominal-action counts no longer match the frozen exact ledger.")
    if observations["deployed_action"].nunique() != 1 or int(observations["deployed_action"].iloc[0]) != 2:
        raise ValueError("The exact certificate must deploy the fallback action throughout.")
    if (
        observations["active"].astype(bool).any()
        or set(observations["state"].unique()) != {"INDETERMINATE"}
        or (observations["delta_lcb"] >= 0).any()
    ):
        raise ValueError("The exact observation ledger no longer matches the frozen certificate.")
    if int(observations["n_pairs"].min()) != 31 or int(observations["n_pairs"].max()) != 1_649:
        raise ValueError("The exact-state pair-count range no longer matches the frozen ledger.")
    if abs(float(observations["delta_lcb"].max()) + 0.06875) > 1e-12:
        raise ValueError("The best exact-state lower bound no longer matches the frozen ledger.")
    if len(campaigns) != 52_094 or campaigns["campaign_id"].nunique() != 7_442:
        raise ValueError("The sequential ledger must contain 7,442 campaigns at seven looks.")
    if set(campaigns["q"].unique()) != expected_q or not campaigns.groupby("q").size().eq(7_442).all():
        raise ValueError("Every registered look must contain all 7,442 campaigns.")
    if (campaigns["delta_lcb"] >= 0).any():
        raise ValueError("The sequential lower bound unexpectedly crosses zero.")
    if len(values) != 52_094 or values["campaign_id"].nunique() != 7_442:
        raise ValueError("The campaign-value ledger must match all campaigns and looks.")
    if set(values["q"].unique()) != expected_q or not values.groupby("q").size().eq(7_442).all():
        raise ValueError("Every registered look must contain all campaign-level value records.")
    if float(values["gross_gain_oracle_realized"].max()) > 0.050000000001:
        raise ValueError("Oracle gain exceeds the frozen simulator scale.")

    fig = plt.figure(figsize=(WIDTH_IN, 7.08), facecolor=WHITE)
    gs = fig.add_gridspec(
        2,
        2,
        left=0.105,
        right=0.962,
        bottom=0.078,
        top=0.925,
        width_ratios=[1.12, 1.0],
        height_ratios=[1.0, 1.0],
        hspace=0.47,
        wspace=0.34,
    )
    axa = fig.add_subplot(gs[0, 0])
    axb_frame = fig.add_subplot(gs[0, 1])
    axc = fig.add_subplot(gs[1, 0])
    axd = fig.add_subplot(gs[1, 1])

    letter(axa, "a", x=-0.13, y=1.14)
    fixture_order = ["F_NULL", "F_WEAK", "F_NONACTIONABLE", "F_TRANSITION", "F_ACTIONABLE"]
    ordered = campaigns.assign(
        fixture_id=pd.Categorical(campaigns["fixture_id"], fixture_order, ordered=True)
    ).sort_values(["fixture_id", "campaign_id", "q"], kind="mergesort")
    matrix = ordered.pivot(index="campaign_id", columns="q", values="delta_lcb")
    campaign_fixture = ordered.drop_duplicates("campaign_id").set_index("campaign_id")["fixture_id"]
    matrix = matrix.loc[campaign_fixture.index]
    if matrix.shape != (7_442, 7) or matrix.isna().any().any():
        raise ValueError("The sequential path matrix must be complete (7,442 by 7).")
    cmap = LinearSegmentedColormap.from_list(
        "finite_evidence",
        ["#3D2E4F", "#705D7B", "#A68FA4", "#D7C8B6", "#F5EACD"],
    )
    image = axa.imshow(
        matrix.to_numpy(),
        aspect="auto",
        cmap=cmap,
        vmin=-0.49,
        vmax=-0.06,
        interpolation="nearest",
        rasterized=True,
    )
    q_values = matrix.columns.to_numpy()
    axa.set_xticks(np.arange(len(q_values)), q_values)
    axa.set_xlabel("registered pilot size q", fontsize=8.7)
    axa.set_title(
        "All 52,094 campaign looks remain below zero",
        loc="left",
        fontsize=10.0,
        fontweight="bold",
        y=1.08,
        pad=0,
    )
    counts = campaign_fixture.value_counts().reindex(fixture_order)
    cumulative = counts.cumsum().to_numpy()
    for boundary in cumulative[:-1]:
        axa.axhline(boundary - 0.5, color=WHITE, linewidth=0.8)
    starts = np.r_[0, cumulative[:-1]]
    centres = (starts + cumulative) / 2
    labels = [
        "NULL\n1,678",
        "weak\n365",
        "positive but\nunobservable\n1,678",
        "transition\n365",
        "actionable\n3,356",
    ]
    strip_colours = ["#AAB1B5", BLUE, GOLD, PURPLE, TEAL]
    for start, stop, colour in zip(starts, cumulative, strip_colours):
        axa.add_patch(
            Rectangle(
                (-0.47, start - 0.5),
                0.12,
                stop - start,
                facecolor=colour,
                edgecolor="none",
                clip_on=False,
                zorder=4,
            )
        )
    axa.set_xlim(-0.62, 7.35)
    axa.set_yticks(centres - 0.5, labels)
    axa.tick_params(axis="y", length=0, pad=3, labelsize=7.5)
    cax = axa.inset_axes([0.945, 0.06, 0.025, 0.38])
    colourbar = fig.colorbar(image, cax=cax, orientation="vertical")
    colourbar.set_ticks([-0.45, -0.25, -0.07])
    colourbar.ax.tick_params(labelsize=7.5, length=2, pad=1)
    colourbar.outline.set_linewidth(0.5)
    colourbar.ax.set_title(r"$\delta_{\rm LCB}$", fontsize=8.1, pad=2)
    for spine in axa.spines.values():
        spine.set_visible(False)

    axb_frame.set_axis_off()
    letter(axb_frame, "b", x=-0.14, y=1.14)
    axb_frame.text(
        0.0,
        1.08,
        "Every exact state retains fallback",
        transform=axb_frame.transAxes,
        ha="left",
        va="bottom",
        fontsize=10.0,
        fontweight="bold",
    )
    q_palette = ListedColormap(plt.get_cmap("cividis")(np.linspace(0.14, 0.90, 7)))
    q_norm = BoundaryNorm(np.arange(1, 16, 2), q_palette.N)
    q_colours = {q: q_palette(q_norm(q)) for q in sorted(expected_q)}
    action_markers = {0: "o", 1: "D", 2: "s"}
    for index, p_value in enumerate(sorted(expected_p)):
        ax = axb_frame.inset_axes([0.005 + 0.31 * index, 0.22, 0.285, 0.61])
        frame = observations.loc[observations["channel_identity_mixture_p"].eq(p_value)]
        for action, marker in action_markers.items():
            action_frame = frame.loc[frame["selected_action"].eq(action)]
            if action_frame.empty:
                continue
            ax.scatter(
                action_frame["n_pairs"],
                action_frame["delta_lcb"],
                s=23 if action == 1 else 10,
                marker=marker,
                c=[q_colours[int(q)] for q in action_frame["q"]],
                alpha=0.52,
                linewidth=0.32 if action == 1 else 0,
                edgecolor=WHITE if action == 1 else "none",
                rasterized=True,
                zorder=3,
            )
        ax.axhline(0, color=DARK, linewidth=0.8, linestyle=":", zorder=1)
        ax.set_xscale("log")
        ax.set_xlim(25, 1_850)
        ax.set_ylim(-0.505, 0.022)
        ax.set_xticks([50, 200, 800], ["50", "200", "800"])
        ax.set_title(f"p = {p_value:.2f}", fontsize=8.2, fontweight="bold", pad=3)
        if index == 0:
            ax.set_yticks([-0.4, -0.2, 0.0])
            ax.set_ylabel(r"$\delta_{\mathrm{LCB}}$", fontsize=8.5, labelpad=1)
        else:
            ax.set_yticks([-0.4, -0.2, 0.0], [])
        ax.tick_params(labelsize=7.5, length=2.5, pad=1.5)
        clean(ax)
    axb_frame.text(
        0.5,
        0.135,
        r"compatible confidence pairs $n_{\mathrm{pairs}}$",
        transform=axb_frame.transAxes,
        ha="center",
        va="center",
        fontsize=8.3,
    )
    q_scalar = mpl.cm.ScalarMappable(norm=q_norm, cmap=q_palette)
    q_scalar.set_array([])
    q_cax = axb_frame.inset_axes([0.955, 0.29, 0.025, 0.47])
    q_bar = fig.colorbar(q_scalar, cax=q_cax, orientation="vertical", ticks=sorted(expected_q))
    q_bar.ax.tick_params(labelsize=7.5, length=2, pad=1)
    q_bar.outline.set_linewidth(0.5)
    q_bar.ax.set_title("q", fontsize=7.5, pad=2)
    action_handles = [
        Line2D(
            [0],
            [0],
            marker=action_markers[action],
            linestyle="none",
            markersize=5.2,
            markerfacecolor=DARK,
            markeredgecolor=DARK,
            label=f"nominal a={action}",
        )
        for action in (0, 1, 2)
    ]
    axb_frame.legend(
        handles=action_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.005),
        ncol=3,
        fontsize=7.5,
        handletextpad=0.25,
        columnspacing=0.65,
        frameon=False,
    )

    letter(axc, "c", x=-0.13, y=1.08)
    qs = np.array(sorted(values["q"].unique()))
    information_bill = values.groupby("q")["C_info_total"].first().reindex(qs).to_numpy() / 16.0
    if not np.allclose(information_bill, np.array([0.06875, 0.13125, 0.19375, 0.25625, 0.31875, 0.38125, 0.44375])):
        raise ValueError("The information-cost path no longer matches the frozen ledger.")
    for q in qs:
        frame = values.loc[values["q"].eq(q)].sort_values("campaign_id", kind="mergesort")
        rank = np.arange(len(frame), dtype=float)
        jitter = ((rank % 101.0) / 100.0 - 0.5) * 0.12
        axc.scatter(
            np.full(len(frame), q - 0.16) + jitter,
            frame["gross_gain_selected_realized"],
            s=3.0,
            color=TEAL,
            alpha=0.12,
            linewidth=0,
            rasterized=True,
            zorder=2,
        )
        axc.scatter(
            np.full(len(frame), q + 0.16) + jitter,
            frame["gross_gain_oracle_realized"],
            s=3.0,
            marker="s",
            color=GOLD,
            alpha=0.12,
            linewidth=0,
            rasterized=True,
            zorder=3,
        )
    axc.plot(qs, information_bill, color=RUST, linewidth=2.0, marker="D", markersize=4.0, markerfacecolor=WHITE, label="Information cost/N")
    axc.set_xticks(qs)
    axc.set_xlabel("pilot size q", fontsize=8.7)
    axc.set_ylabel("campaign-scale value", fontsize=8.7, labelpad=2)
    axc.set_xlim(1.2, 14.8)
    axc.set_ylim(-0.51, 0.49)
    axc.set_title("104,188 campaign values expose the cost gap", loc="left", fontsize=10.0, fontweight="bold")
    raw_handles = [
        Line2D([0], [0], marker="o", linestyle="none", markerfacecolor=TEAL, markeredgecolor="none", markersize=5.2, label="selected gain"),
        Line2D([0], [0], marker="s", linestyle="none", markerfacecolor=GOLD, markeredgecolor="none", markersize=5.0, label="oracle gain"),
        Line2D([0], [0], marker="D", color=RUST, markerfacecolor=WHITE, markersize=4.5, linewidth=1.5, label="Information cost/N"),
    ]
    axc.legend(
        handles=raw_handles,
        loc="lower left",
        ncol=1,
        fontsize=7.7,
        frameon=True,
        facecolor=WHITE,
        framealpha=0.94,
        edgecolor="none",
        handlelength=1.2,
        borderpad=0.25,
        labelspacing=0.3,
    )
    clean(axc)

    letter(axd, "d", x=-0.14, y=1.14)
    final = campaigns.loc[campaigns["q"].eq(14)].copy()
    final["fixture_id"] = pd.Categorical(final["fixture_id"], fixture_order, ordered=True)
    final = final.sort_values(
        ["fixture_id", "G_M_D_true", "G_A_D_true", "campaign_id"], kind="mergesort"
    )
    if len(final) != 7_442 or final["campaign_id"].nunique() != 7_442:
        raise ValueError("The q=14 raster must contain every campaign exactly once.")
    full_positive = int((final["G_M_D_true"] > 0).sum())
    deployable_positive = int((final["G_A_D_true"] > 0).sum())
    opportunity_gap = int(((final["G_M_D_true"] > 0) & (final["G_A_D_true"] <= 0)).sum())
    if (full_positive, deployable_positive, opportunity_gap) != (5_310, 3_664, 1_646):
        raise ValueError("The q=14 opportunity counts no longer match the frozen ledger.")
    opportunity_matrix = final[["G_M_D_true", "G_A_D_true"]].to_numpy()
    opportunity_cmap = LinearSegmentedColormap.from_list(
        "opportunity", ["#F7F7F4", "#DCEBE8", "#8AB8AE", TEAL]
    )
    opportunity_image = axd.imshow(
        opportunity_matrix,
        aspect="auto",
        interpolation="nearest",
        cmap=opportunity_cmap,
        vmin=0,
        vmax=0.05,
        rasterized=True,
    )
    final_counts = final["fixture_id"].value_counts().reindex(fixture_order)
    final_cumulative = final_counts.cumsum().to_numpy()
    final_starts = np.r_[0, final_cumulative[:-1]]
    final_centres = (final_starts + final_cumulative) / 2 - 0.5
    for boundary in final_cumulative[:-1]:
        axd.axhline(boundary - 0.5, color=WHITE, linewidth=0.8)
    for start, stop, colour in zip(final_starts, final_cumulative, strip_colours):
        axd.add_patch(
            Rectangle(
                (-0.64, start - 0.5),
                0.10,
                stop - start,
                facecolor=colour,
                edgecolor="none",
                clip_on=False,
                zorder=4,
            )
        )
    axd.set_xlim(-0.70, 1.80)
    axd.set_xticks([0, 1], [r"full state $G_M$", "deployable\n$G_{A,D}$"])
    axd.set_yticks(
        final_centres,
        ["NULL\n1,678", "weak\n365", "positive but\nunobservable\n1,678", "transition\n365", "actionable\n3,356"],
    )
    axd.tick_params(axis="y", length=0, pad=3, labelsize=7.5)
    axd.set_title(
        "1,646 opportunities are not deployable",
        loc="left",
        fontsize=10.0,
        fontweight="bold",
        y=1.08,
        pad=0,
    )
    axd.text(
        0.0,
        1.01,
        "q=14: 5,310 full-state positive; 3,664 deployable",
        transform=axd.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.7,
        color=GREY,
    )
    opportunity_cax = axd.inset_axes([0.94, 0.06, 0.028, 0.38])
    opportunity_bar = fig.colorbar(opportunity_image, cax=opportunity_cax, orientation="vertical")
    opportunity_bar.set_ticks([0, 0.025, 0.05])
    opportunity_bar.set_ticklabels(["0", "0.025", "0.05"])
    opportunity_bar.ax.tick_params(labelsize=7.5, length=2, pad=1)
    opportunity_bar.outline.set_linewidth(0.5)
    opportunity_bar.ax.set_title("gain", fontsize=7.5, pad=2)
    for spine in axd.spines.values():
        spine.set_visible(False)
    for axis in (axa, axc, axd):
        axis.tick_params(labelsize=8.2)
    export(fig, "main_fig3_finite_campaign")


def figure6() -> None:
    scores = pd.read_csv(SOURCE / "main_fig5a_scores.csv")
    fixtures = pd.read_csv(SOURCE / "main_fig5b_continuous_population.csv")
    risk = pd.read_csv(SOURCE / "main_fig5c_risk.csv")
    fixture_values = pd.read_csv(SOURCE / "main_fig5_positive_fixture_values.csv")
    tau = 0.01808060981095313

    if len(scores) != 1540 or len(fixtures) != 900 or len(fixture_values) != 500:
        raise RuntimeError("D6 compact source tables have unexpected row counts")
    if set(risk["partition"]) != {"risk_lock", "null_validation"}:
        raise RuntimeError("D6 risk rows do not match the frozen contract")
    if int(fixture_values["active"].sum()) != 342:
        raise RuntimeError("D6 positive sensitivity no longer reproduces 342/500")
    expected_active = fixture_values["diagnostic_score"].gt(tau)
    if not np.array_equal(fixture_values["active"].astype(bool).to_numpy(), expected_active.to_numpy()):
        raise RuntimeError("D6 compact source must implement the frozen strict score > tau rule")
    fallback_mask = ~fixture_values["active"].astype(bool)
    harm_removed_mask = fallback_mask & fixture_values["greedy_delta"].lt(0)
    gain_declined_mask = fallback_mask & fixture_values["greedy_delta"].gt(0)
    unchanged_mask = fixture_values["active"].astype(bool)
    if (int(harm_removed_mask.sum()), int(gain_declined_mask.sum()), int(unchanged_mask.sum())) != (68, 90, 342):
        raise RuntimeError("D6 tail decomposition no longer reproduces 68/90/342")
    if not np.allclose(
        fixture_values.loc[unchanged_mask, "greedy_delta"],
        fixture_values.loc[unchanged_mask, "gated_delta"],
        atol=1e-14,
        rtol=0,
    ):
        raise RuntimeError("Activated D6 fixtures must retain their forced value")
    if not np.allclose(fixture_values.loc[fallback_mask, "gated_delta"], 0.0, atol=1e-14, rtol=0):
        raise RuntimeError("Fallback D6 fixtures must return zero relative value")

    fig = plt.figure(figsize=(WIDTH_IN, 7.05), facecolor=WHITE)
    gs = fig.add_gridspec(
        2,
        2,
        left=0.105,
        right=0.985,
        bottom=0.075,
        top=0.955,
        hspace=0.40,
        wspace=0.34,
    )
    axa = fig.add_subplot(gs[0, 0])
    axb = fig.add_subplot(gs[0, 1])
    axc = fig.add_subplot(gs[1, 0])
    axd = fig.add_subplot(gs[1, 1])

    letter(axa, "a", x=-0.13)
    colours = {"NULL tuning": GREY, "NULL risk lock": BLUE, "NULL validation": NAVY, "positive validation": TEAL}
    line_styles = {
        "NULL tuning": (0, (5, 2)),
        "NULL risk lock": (0, (4, 1, 1, 1)),
        "NULL validation": "-",
        "positive validation": "-",
    }
    for part in ["NULL tuning", "NULL risk lock", "NULL validation", "positive validation"]:
        data = np.sort(scores.loc[scores["partition"].eq(part), "diagnostic_score"].to_numpy())
        y = np.arange(1, len(data) + 1) / len(data)
        axa.step(
            data,
            y,
            where="post",
            color=colours[part],
            linestyle=line_styles[part],
            linewidth=1.45,
            label=f"{part} (n={len(data)})",
        )
    axa.axvline(tau, color=RUST, linewidth=1.2, linestyle=(0, (3, 2)), label=f"frozen τ={tau:.4f}")
    axa.set_xlabel("evaluation score")
    axa.set_ylabel("empirical cumulative probability")
    axa.set_title("A frozen threshold separates\nNULL and positive score tails", loc="left", fontweight="bold", linespacing=0.96)
    axa.legend(loc="lower right", ncol=1, columnspacing=0.9, handlelength=1.4, frameon=True, facecolor=WHITE, framealpha=0.92, edgecolor="none")
    clean(axa, "both")

    letter(axb, "b", x=-0.13)
    for part, colour, label_name in [("NULL_VALIDATION", NAVY, "NULL (n=400)"), ("POSITIVE_VALIDATION", TEAL, "positive (n=500)")]:
        frame = fixtures.loc[fixtures["partition"].eq(part)]
        axb.scatter(frame["G_M_eval_only"], frame["diagnostic_score"], s=8, color=colour, alpha=0.48, edgecolor="none", rasterized=True, label=label_name)
    axb.axhline(tau, color=RUST, linewidth=1.1, linestyle=(0, (3, 2)))
    axb.text(0.98, tau + 0.003, "activate", transform=axb.get_yaxis_transform(), ha="right", color=RUST, fontweight="bold")
    axb.set_xlabel("full-state opportunity (evaluation only)")
    axb.set_ylabel("evaluation score")
    axb.set_title("The held-out active branch\nis non-trivial", loc="left", fontweight="bold", linespacing=0.96)
    axb.legend(loc="upper left", frameon=True, facecolor=WHITE, framealpha=0.92, edgecolor="none")
    clean(axb)

    letter(axc, "c", x=-0.13)
    axc.set_axis_off()
    axc.text(
        0,
        1.035,
        "Independent risk control preserves\na substantial active branch",
        transform=axc.transAxes,
        ha="left",
        va="bottom",
        fontsize=10.2,
        fontweight="bold",
        linespacing=0.96,
    )
    risk_ax = axc.inset_axes([0.10, 0.49, 0.90, 0.36])
    risk_rows = risk.set_index("partition").loc[["risk_lock", "null_validation"]]
    risk_y = np.array([1.0, 0.0])
    risk_upper = risk_rows["ucb_99p5"].to_numpy(dtype=float)
    risk_ax.errorbar(
        np.zeros(2),
        risk_y,
        xerr=np.vstack([np.zeros(2), risk_upper]),
        fmt="o",
        color=NAVY,
        markerfacecolor=WHITE,
        markeredgewidth=1.1,
        markersize=5.4,
        capsize=3.0,
        linewidth=1.2,
        zorder=3,
    )
    risk_ax.axvline(0.05, color=RUST, linewidth=1.1, linestyle=(0, (3, 2)))
    for yy, value in zip(risk_y, risk_upper):
        risk_ax.text(value + 0.0015, yy, f"UCB {100 * value:.2f}%", ha="left", va="center", fontsize=7.7, fontweight="bold")
    risk_ax.text(0.049, 1.27, "5% limit", ha="right", va="bottom", color=RUST, fontsize=7.5, fontweight="bold")
    risk_ax.set_yticks(risk_y, ["lock\n0/500", "validation\n0/400"])
    risk_ax.set_xlim(-0.001, 0.057)
    risk_ax.set_ylim(-0.42, 1.38)
    risk_ax.set_xticks([0.00, 0.025, 0.05], ["0", "2.5", "5.0"])
    risk_ax.set_xlabel("false-activation risk (%)", fontsize=8.0, labelpad=1.5)
    risk_ax.tick_params(labelsize=7.6)
    clean(risk_ax, "x")

    sens_ax = axc.inset_axes([0.10, 0.06, 0.90, 0.25])
    sens_point = 342 / 500
    sens_lo = 0.6412492396559966
    sens_hi = 0.7245585280148439
    sens_ax.errorbar(
        [sens_point],
        [0],
        xerr=np.array([[sens_point - sens_lo], [sens_hi - sens_point]]),
        fmt="o",
        color=TEAL,
        markerfacecolor=TEAL,
        markersize=5.6,
        capsize=3.0,
        linewidth=1.3,
        zorder=3,
    )
    sens_ax.set_yticks([0], ["positive\n342/500"])
    sens_ax.set_xlim(0.60, 0.76)
    sens_ax.set_ylim(-0.48, 0.56)
    sens_ax.set_xticks([0.60, 0.68, 0.76], ["60", "68", "76"])
    sens_ax.set_xlabel("sensitivity (%)", fontsize=8.0, labelpad=1.5)
    sens_ax.text(0.603, 0.34, "95% exact interval 64.1–72.5% · estimation only", ha="left", va="center", fontsize=7.4, color=GREY)
    sens_ax.tick_params(labelsize=7.6)
    clean(sens_ax, "x")

    letter(axd, "d", x=-0.13)
    group_specs = [
        (unchanged_mask, TEAL, 0.13, 0.45, "unchanged active (n=342)"),
        (gain_declined_mask, GOLD, 0.43, 0.75, "small gains declined (n=90)"),
        (harm_removed_mask, RUST, 0.52, 0.85, "harms removed (n=68)"),
    ]
    for mask, colour, alpha, width, _ in group_specs:
        subset = fixture_values.loc[mask]
        forced = subset["greedy_delta"].to_numpy(dtype=float)
        gated = subset["gated_delta"].to_numpy(dtype=float)
        segments = np.stack(
            [
                np.column_stack([np.zeros(len(subset)), forced]),
                np.column_stack([np.ones(len(subset)), gated]),
            ],
            axis=1,
        )
        axd.add_collection(LineCollection(segments, colors=colour, linewidths=width, alpha=alpha, zorder=1))
        axd.scatter(np.zeros(len(subset)), forced, s=7.5, color=colour, alpha=min(alpha + 0.10, 0.72), edgecolor="none", zorder=2)
        axd.scatter(np.ones(len(subset)), gated, s=7.5, color=colour, alpha=min(alpha + 0.10, 0.72), edgecolor="none", zorder=2)
    axd.axhline(0, color=DARK, linewidth=0.85, zorder=0)
    axd.set_xlim(-0.25, 1.25)
    axd.set_ylim(-0.085, 0.225)
    axd.set_xticks([0, 1], ["forced active", "frozen gate"])
    axd.set_ylabel("fixture-level value relative to $K_0$")
    axd.set_title("Gating removes harm but\ndeclines some small gains", loc="left", fontweight="bold", linespacing=0.96)
    for xx, text_label, colour in [
        (0.14, "unchanged\nn=342", TEAL),
        (0.50, "gains declined\nn=90", GOLD),
        (0.86, "harm removed\nn=68", RUST),
    ]:
        axd.text(xx, 0.98, text_label, transform=axd.transAxes, ha="center", va="top", fontsize=7.1, color=colour, fontweight="bold", linespacing=0.90)
    clean(axd, "y")
    export(fig, "main_fig5_simulator_risk")


def write_build_record() -> None:
    record = {
        "backend": "Python/matplotlib",
        "final_width_mm": FINAL_WIDTH_MM,
        "content_scale": CONTENT_SCALE,
        "panel_label_pt": PANEL_LABEL_PT,
        "body_text_floor_pt": BODY_TEXT_FLOOR_PT,
        "figures": {},
        "source_tables": {
            name: sha256(SOURCE / name)
            for name in [*LEGACY_TABLES, *CURRENT_UNIT_TABLES]
        },
        "image_assets": {
            "selection_summary": sha256(IMAGE_BUILD / "selection_summary.csv"),
            "display_transform": sha256(IMAGE_BUILD / "display_transform.json"),
        },
        "data_changes": "none",
        "exclusions": "none; all observations enter each distribution or aggregate",
    }
    for stem in [
        "main_fig1_framework",
        "main_fig2_cell_painting_authorization",
        "main_fig4_certifiability_boundary",
        "main_fig2_selector_frontier",
        "main_fig3_finite_campaign",
        "main_fig5_simulator_risk",
        "main_fig6_ctrp_measured_outcomes",
    ]:
        record["figures"][stem] = {
            "pdf_sha256": sha256(FIGS / f"{stem}.pdf"),
            "svg_sha256": sha256(FIGS / f"{stem}.svg"),
            "png_sha256": sha256(FIGS / f"{stem}.png"),
        }
    QA_DIR.mkdir(parents=True, exist_ok=True)
    (QA_DIR / "nc_main_figure_build_record.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    style()
    stage_source_tables()
    figure1()
    figure2()
    figure3()
    figure4()
    figure5()
    figure6()
    write_build_record()


if __name__ == "__main__":
    main()
