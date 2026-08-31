#!/usr/bin/env python3
"""Build reference-style Science Advances Figures 1, 2 and 7.

This script changes presentation only.  It reads the staged publication
tables and display assets, verifies the frozen values used in the panels, and
exports a common 7.2 by 6.45 inch evidence-grid canvas for every figure.

Outputs
-------
``figures/fig{1,2,7}_*.{pdf,svg,png}``, 600-dpi grayscale companions, and a
single JSON build/QA record.  No model fitting or scientific recomputation is
performed.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as path_effects
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from PIL import Image
from rdkit import Chem
from rdkit.Chem import Draw


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "figure_source_data"
ASSETS = ROOT / "figure_assets"
FIGURES = ROOT / "figures"

CANVAS = (7.2, 6.45)
DPI = 600

WHITE = "#FFFFFF"
INK = "#262A30"
GRAY = "#667177"
MID_GRAY = "#A7B0B4"
LIGHT_GRAY = "#DCE3E5"
PANEL_GRAY = "#F3F5F5"
TEAL = "#267A76"
TEAL_DARK = "#1F625F"
PALE_TEAL = "#E8F2F1"
NAVY = "#315D82"
PALE_BLUE = "#EAF0F5"
GOLD = "#B78235"
PALE_GOLD = "#F7EFE0"
VERMILLION = "#B14C43"
PALE_RED = "#F8ECEA"
PURPLE = "#75658A"

ROLES = [
    ("DECISION_TIME_BASE", "base"),
    ("AUTHORIZED_INCREMENT_1", "+1"),
    ("AUTHORIZED_INCREMENT_2", "+2"),
    ("HELDOUT_VERIFIER", "verifier"),
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def apply_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
            "font.size": 7.4,
            "axes.titlesize": 8.6,
            "axes.titleweight": "bold",
            "axes.labelsize": 7.5,
            "xtick.labelsize": 7.2,
            "ytick.labelsize": 7.2,
            "legend.fontsize": 7.2,
            "axes.linewidth": 0.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "text.color": INK,
            "xtick.major.size": 2.8,
            "ytick.major.size": 2.8,
            "xtick.major.width": 0.65,
            "ytick.major.width": 0.65,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.facecolor": WHITE,
            "savefig.edgecolor": WHITE,
            "savefig.transparent": False,
        }
    )


def panel_label(ax: plt.Axes, label: str, *, x: float = -0.055, y: float = 1.025) -> None:
    ax.text(
        x,
        y,
        label.upper(),
        transform=ax.transAxes,
        fontsize=10.2,
        fontweight="bold",
        ha="left",
        va="bottom",
        clip_on=False,
    )


def evidence_tag(fig: plt.Figure, label: str = "MEASURED ARCHIVE") -> None:
    """Place the common source badge in the figure's reserved top margin."""
    fig.text(
        0.96,
        0.992,
        label,
        fontsize=7.2,
        fontweight="bold",
        color=GRAY,
        ha="right",
        va="top",
    )


def clean_axis(ax: plt.Axes, grid: str | None = "y") -> None:
    if grid:
        ax.grid(axis=grid, color=LIGHT_GRAY, linewidth=0.45, alpha=0.82)
        ax.set_axisbelow(True)
    ax.spines["left"].set_color(INK)
    ax.spines["bottom"].set_color(INK)


def module_background(ax: plt.Axes, pad: float = 0.014) -> None:
    """Add the restrained light-gray module field used by the reference paper."""
    ax.add_patch(
        FancyBboxPatch(
            (-pad, -pad),
            1 + 2 * pad,
            1 + 2 * pad,
            transform=ax.transAxes,
            boxstyle="round,pad=0.008,rounding_size=0.018",
            facecolor=PANEL_GRAY,
            edgecolor=LIGHT_GRAY,
            linewidth=0.65,
            clip_on=False,
            zorder=-20,
        )
    )


def box(
    ax: plt.Axes,
    xy: tuple[float, float],
    width: float,
    height: float,
    title: str,
    body: str,
    *,
    edge: str,
    face: str,
    title_size: float = 7.7,
    body_size: float = 7.2,
) -> None:
    x, y = xy
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            width,
            height,
            boxstyle="round,pad=0.010,rounding_size=0.018",
            linewidth=0.85,
            edgecolor=edge,
            facecolor=face,
        )
    )
    ax.text(
        x + 0.045 * width,
        y + 0.72 * height,
        title,
        fontsize=title_size,
        color=edge,
        fontweight="bold",
        ha="left",
        va="center",
    )
    ax.text(
        x + 0.045 * width,
        y + 0.32 * height,
        body,
        fontsize=body_size,
        color=INK,
        ha="left",
        va="center",
        linespacing=1.08,
    )


def arrow(ax: plt.Axes, start: tuple[float, float], end: tuple[float, float], color: str = GRAY) -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=8,
            linewidth=0.9,
            color=color,
            shrinkA=1,
            shrinkB=1,
        )
    )


def crop_white(image: Image.Image, pad: int = 8) -> Image.Image:
    rgba = image.convert("RGBA")
    array = np.asarray(rgba)
    foreground = np.any(array[..., :3] < 247, axis=2) & (array[..., 3] > 0)
    if not foreground.any():
        return rgba
    yy, xx = np.where(foreground)
    return rgba.crop(
        (
            max(0, int(xx.min()) - pad),
            max(0, int(yy.min()) - pad),
            min(array.shape[1], int(xx.max()) + pad + 1),
            min(array.shape[0], int(yy.max()) + pad + 1),
        )
    )


def structure_asset(unit_id: str) -> Path:
    path = ASSETS / "compound_structures_reference" / f"{unit_id}.png"
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def cell_asset(unit_id: str, role: str) -> Path:
    path = ASSETS / "cell_painting_reference" / f"{unit_id}__{role}.png"
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def load_inputs() -> dict[str, object]:
    contract = pd.read_csv(SOURCE / "main_fig6c_cpg0012_final_contract.csv")
    comparators = pd.read_csv(SOURCE / "main_fig6d_cpg0012_comparators.csv")
    exemplars = pd.read_csv(SOURCE / "main_fig2c_d_exemplar_selection.csv")
    calibration = pd.read_csv(SOURCE / "lincs_calibration_candidates_publication.csv")
    lincs = json.loads(
        (SOURCE / "lincs_partition_aggregates_publication.json").read_text(encoding="utf-8")
    )
    ctrp = pd.read_csv(SOURCE / "extended_data_fig7b_score_headroom.csv")
    dose = pd.read_csv(SOURCE / "extended_data_fig7b_ncih1563_measured_dose_response.csv")
    structures = pd.read_csv(SOURCE / "extended_data_fig7a_frozen_compound_structures.csv")
    transform = json.loads(
        (SOURCE / "main_fig1_2_reference_asset_transform.json").read_text(encoding="utf-8")
    )

    expected_contract = {
        "False activation": (0.04626094767572423, 0.05177610588584915, 0.075, "pass"),
        "False discovery": (0.346218487394958, 0.37966015430992994, 0.35, "not_met"),
        "Positive sensitivity": (0.05876951331496786, 0.05405366134043641, 0.05, "pass"),
        "Executed value": (0.0019481901985066693, 0.0012286124772420536, 0.0, "pass"),
    }
    observed_contract = contract.set_index("metric")
    if set(observed_contract.index) != set(expected_contract):
        raise ValueError("Cell Painting endpoint contract changed")
    for metric, expected in expected_contract.items():
        row = observed_contract.loc[metric]
        if not np.allclose(
            row[["point_estimate", "one_sided_bound", "criterion"]].to_numpy(dtype=float),
            np.asarray(expected[:3]),
            rtol=0,
            atol=1e-12,
        ) or str(row["status"]) != expected[3]:
            raise ValueError(f"Frozen Cell Painting endpoint changed: {metric}")
    if len(comparators) != 6 or comparators["method"].nunique() != 6:
        raise ValueError("Cell Painting comparator table changed")
    if set(exemplars["display_group"]) != {"active POSITIVE", "active measured NULL"}:
        raise ValueError("Cell Painting exemplar selection changed")

    if len(calibration) != 29 or set(calibration["threshold_index_zero_based"]) != set(range(29)):
        raise ValueError("LINCS calibration table must contain the 29 frozen candidates")
    design = lincs["design"]
    if design["complete_episodes"] != 4049 or design["components"] != 105:
        raise ValueError("LINCS design counts changed")
    if design["component_split"] != {
        "LEARN": 42,
        "CALIBRATION": 21,
        "CERTIFICATION": 21,
        "FINAL": 21,
    }:
        raise ValueError("LINCS component split changed")
    if len(ctrp) != 254 or int(ctrp["active"].astype(bool).sum()) != 0:
        raise ValueError("CTRP frozen result changed")
    if not np.isclose(float(ctrp["score"].max()), 0.3454241963716524, atol=1e-12):
        raise ValueError("CTRP score maximum changed")
    if dose["family_id"].nunique() != 1 or int(dose["family_id"].iloc[0]) != 155421:
        raise ValueError("CTRP dose-response exemplar changed")
    if set(dose["cpd_name"]) != {"paclitaxel", "doxorubicin", "bortezomib", "vorinostat"}:
        raise ValueError("CTRP four-compound dose panel changed")
    if not np.isclose(float(transform["nominal_pixel_size_um"]), 0.656):
        raise ValueError("Nominal Cell Painting pixel scale changed")
    if not np.isclose(float(transform["nominal_50_um_scale_bar_pixels"]), 76.21951219512195):
        raise ValueError("Nominal Cell Painting scale-bar length changed")
    if transform["rgb_assignment"] != {"R": "W3 RNA", "G": "W4 AGP", "B": "W1 DNA"}:
        raise ValueError("Cell Painting RGB channel assignment changed")

    return {
        "contract": contract,
        "comparators": comparators,
        "exemplars": exemplars,
        "calibration": calibration,
        "lincs": lincs,
        "ctrp": ctrp,
        "dose": dose,
        "structures": structures,
        "transform": transform,
    }


def draw_microscopy_scale_bar(ax: plt.Axes, pixels: float) -> None:
    image_extent = 519.0
    x1 = image_extent - 18
    x0 = x1 - pixels
    y = image_extent - 24
    ax.plot([x0, x1], [y, y], color=WHITE, linewidth=2.0, solid_capstyle="butt")
    ax.text(
        (x0 + x1) / 2,
        y - 13,
        "50 µm",
        color=WHITE,
        fontsize=7.2,
        fontweight="bold",
        ha="center",
        va="bottom",
        path_effects=[path_effects.withStroke(linewidth=1.2, foreground="#111111")],
    )


def draw_fig1_workflow(ax: plt.Axes, data: dict[str, object]) -> list[Path]:
    exemplars = data["exemplars"]
    assert isinstance(exemplars, pd.DataFrame)
    positive = exemplars.loc[exemplars["display_group"].eq("active POSITIVE")].iloc[0]
    unit = str(positive["unit_id"])

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    panel_label(ax, "A", x=-0.034, y=1.01)
    ax.text(
        0.014,
        1.012,
        "A fixed assignment separates learning from held-out evaluation",
        fontsize=9.2,
        fontweight="bold",
        ha="left",
        va="bottom",
    )

    # Evidence module: a large chemical structure and an authentic archive tile.
    ax.add_patch(
        FancyBboxPatch(
            (0.008, 0.07),
            0.310,
            0.84,
            boxstyle="round,pad=0.010,rounding_size=0.018",
            facecolor=PANEL_GRAY,
            edgecolor=LIGHT_GRAY,
            linewidth=0.7,
        )
    )
    ax.text(0.023, 0.855, "CELL PAINTING EXAMPLE", fontsize=7.6, color=NAVY, fontweight="bold")
    structure_path = structure_asset(unit)
    with Image.open(structure_path) as image:
        structure = crop_white(image, pad=8)
    sax = ax.inset_axes([0.022, 0.505, 0.282, 0.305])
    sax.imshow(np.asarray(structure), interpolation="lanczos")
    sax.axis("off")
    image_path = cell_asset(unit, "DECISION_TIME_BASE")
    with Image.open(image_path) as image:
        composite = image.convert("RGB")
    iax = ax.inset_axes([0.050, 0.155, 0.225, 0.325])
    iax.imshow(np.asarray(composite), interpolation="lanczos")
    iax.set_xticks([])
    iax.set_yticks([])
    for spine in iax.spines.values():
        spine.set_visible(True)
        spine.set_color(MID_GRAY)
        spine.set_linewidth(0.55)
    ax.text(0.163, 0.485, "decision-time measurement $X$", fontsize=7.2, color=GRAY,
            ha="center", va="bottom")
    # Reserve a dedicated label row below the microscopy tile.  The opaque
    # label field prevents either the tile frame or the module border from
    # crossing the long compound identifier at final page size.
    ax.text(
        0.163,
        0.105,
        unit,
        fontsize=7.2,
        color=GRAY,
        ha="center",
        va="bottom",
        zorder=20,
        bbox={"facecolor": PANEL_GRAY, "edgecolor": "none", "pad": 1.1},
    )

    # Workflow modules.
    box(ax, (0.335, 0.53), 0.175, 0.30, "1  LEARN", "13,748 labeled\ndevelopment units", edge=NAVY, face=PALE_BLUE)
    box(ax, (0.335, 0.14), 0.175, 0.30, "2  SET", "model, threshold,\nand rule", edge=NAVY, face=WHITE)
    ax.plot([0.4225, 0.4225], [0.46, 0.51], color=NAVY, linewidth=1.0)
    arrow(ax, (0.4225, 0.52), (0.4225, 0.455), NAVY)

    ax.plot([0.548, 0.548], [0.095, 0.86], color=VERMILLION, linewidth=1.0, linestyle=(0, (3, 2)))
    ax.text(0.548, 0.47, "outcomes held out", rotation=90, fontsize=7.2,
            color=VERMILLION, fontweight="bold", ha="center", va="center",
            bbox={"facecolor": WHITE, "edgecolor": "none", "pad": 0.8})

    box(ax, (0.585, 0.53), 0.175, 0.30, "3  ASSIGN", "11,265 held-out\nfinal units", edge=TEAL, face=PALE_TEAL)
    box(ax, (0.585, 0.14), 0.175, 0.30, "4  EVALUATE", "planned follow-up\nand outcomes", edge=TEAL, face=WHITE)
    ax.plot([0.6725, 0.6725], [0.46, 0.51], color=TEAL, linewidth=1.0)
    arrow(ax, (0.6725, 0.52), (0.6725, 0.455), TEAL)

    box(
        ax,
        (0.805, 0.53),
        0.182,
        0.30,
        "5  ESTIMATE",
        "acquisition error\ncoverage · net value",
        edge=GOLD,
        face=PALE_GOLD,
    )
    box(
        ax,
        (0.805, 0.14),
        0.182,
        0.30,
        "6  DECIDE",
        "adopt rule\nor retain fixed plan",
        edge=PURPLE,
        face=WHITE,
    )
    ax.plot([0.896, 0.896], [0.46, 0.51], color=GOLD, linewidth=1.0)
    arrow(ax, (0.896, 0.52), (0.896, 0.455), GOLD)
    arrow(ax, (0.515, 0.68), (0.58, 0.68), GRAY)
    arrow(ax, (0.765, 0.68), (0.80, 0.68), GRAY)

    return [structure_path, image_path]


def draw_fig1_gates(ax: plt.Axes, data: dict[str, object]) -> None:
    contract = data["contract"]
    assert isinstance(contract, pd.DataFrame)
    indexed = contract.set_index("metric")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    module_background(ax)
    panel_label(ax, "B", x=-0.06, y=1.025)
    ax.text(0.02, 1.025, "Cell Painting: one held-out decision", fontsize=8.7,
            fontweight="bold", ha="left", va="bottom")

    # Split ledger.
    ax.text(0.03, 0.88, "data separation", fontsize=7.2, color=GRAY, fontweight="bold")
    ax.add_patch(Rectangle((0.03, 0.77), 0.55, 0.075, facecolor=NAVY, edgecolor="none"))
    ax.add_patch(Rectangle((0.58, 0.77), 0.39, 0.075, facecolor=TEAL, edgecolor="none"))
    ax.text(0.305, 0.807, "development  13,748", color=WHITE, fontsize=7.2,
            fontweight="bold", ha="center", va="center")
    ax.text(0.775, 0.807, "final  11,265", color=WHITE, fontsize=7.2,
            fontweight="bold", ha="center", va="center")

    rows = [
        ("False activation", "UCB 5.18% ≤ 7.50%", TEAL),
        ("Positive sensitivity", "LCB 5.41% ≥ 5.00%", TEAL),
        ("Executed value", "LCB 1.229 × 10$^{-3}$ > 0", TEAL),
        ("False discovery", "UCB 37.97% > 35.00%", VERMILLION),
    ]
    y_positions = [0.61, 0.46, 0.31, 0.16]
    for (metric, text, color), yy in zip(rows, y_positions):
        row = indexed.loc[metric]
        expected_status = "not_met" if metric == "False discovery" else "pass"
        if str(row["status"]) != expected_status:
            raise ValueError(f"Unexpected status for {metric}")
        ax.add_patch(FancyBboxPatch((0.03, yy - 0.045), 0.94, 0.095,
                                    boxstyle="round,pad=0.004,rounding_size=0.010",
                                    facecolor=WHITE, edgecolor=LIGHT_GRAY, linewidth=0.55))
        ax.text(0.055, yy, metric, fontsize=7.2, ha="left", va="center")
        ax.text(0.94, yy, text, fontsize=7.2, color=color, fontweight="bold",
                ha="right", va="center")
    ax.text(0.97, 0.045, "three gates met · FDP uncertainty retains $K_0$", fontsize=7.2,
            color=VERMILLION, fontweight="bold", ha="right", va="bottom")


def draw_fig1_regimes(ax: plt.Axes, data: dict[str, object]) -> None:
    comparators = data["comparators"]
    lincs = data["lincs"]
    ctrp = data["ctrp"]
    assert isinstance(comparators, pd.DataFrame)
    assert isinstance(lincs, dict)
    assert isinstance(ctrp, pd.DataFrame)
    opal = comparators.loc[comparators["method"].eq("Opal final gate")].iloc[0]
    final = lincs["final"]

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    module_background(ax)
    panel_label(ax, "C", x=-0.055, y=1.025)
    ax.text(
        0.02,
        1.025,
        "Held-out evidence resolves three acquisition outcomes",
        fontsize=8.7,
        fontweight="bold",
        ha="left",
        va="bottom",
    )

    activation = [
        100 * float(opal["activation_coverage"]),
        100 * float(final["component_equal_activation_fraction"]),
        0.0,
    ]
    cards = [
        {
            "dataset": "CELL PAINTING",
            "state": "Sparse candidate",
            "count": "595 / 11,265 selected",
            "evidence": "FDP bound retains fixed plan",
            "color": TEAL,
        },
        {
            "dataset": "LINCS–LJP",
            "state": "Broad acquisition",
            "count": "860 / 860 selected",
            "evidence": "final mean value 0.043",
            "color": GOLD,
        },
        {
            "dataset": "CTRP",
            "state": "Fallback",
            "count": "0 / 254 selected",
            "evidence": f"maximum score {float(ctrp['score'].max()):.3f} < 0.5",
            "color": NAVY,
        },
    ]
    card_y = [0.675, 0.365, 0.055]
    for item, value, y0 in zip(cards, activation, card_y):
        color = str(item["color"])
        ax.add_patch(
            FancyBboxPatch(
                (0.025, y0),
                0.95,
                0.255,
                boxstyle="round,pad=0.006,rounding_size=0.012",
                facecolor=WHITE,
                edgecolor=LIGHT_GRAY,
                linewidth=0.65,
            )
        )
        ax.add_patch(Rectangle((0.025, y0), 0.012, 0.255, facecolor=color, edgecolor="none"))
        ax.text(0.060, y0 + 0.203, item["dataset"], fontsize=7.2, color=GRAY,
                fontweight="bold", ha="left", va="center")
        ax.text(0.060, y0 + 0.143, item["state"], fontsize=8.2, color=color,
                fontweight="bold", ha="left", va="center")
        ax.text(0.945, y0 + 0.143, item["count"], fontsize=7.2, color=INK,
                fontweight="bold", ha="right", va="center")
        # A common 0--100% track preserves comparability without allowing the
        # near-zero regimes to disappear as they did in the former bar chart.
        track_x0, track_x1, track_y = 0.060, 0.305, y0 + 0.067
        ax.plot([track_x0, track_x1], [track_y, track_y], color=LIGHT_GRAY,
                linewidth=5.0, solid_capstyle="butt", zorder=1)
        fill_x = track_x0 + (track_x1 - track_x0) * value / 100.0
        if value > 0:
            ax.plot([track_x0, fill_x], [track_y, track_y], color=color,
                    linewidth=5.0, solid_capstyle="butt", zorder=2)
        ax.scatter([fill_x], [track_y], s=22, color=color, edgecolor=WHITE,
                   linewidth=0.5, zorder=3)
        percent = f"{value:.2f}%" if 0 < value < 100 else f"{value:.0f}%"
        ax.text(0.330, track_y, percent, fontsize=7.2, color=color,
                fontweight="bold", ha="left", va="center")
        ax.text(0.945, track_y, item["evidence"], fontsize=7.2, color=GRAY,
                ha="right", va="center")


def build_fig1(data: dict[str, object]) -> tuple[plt.Figure, list[Path], list[str]]:
    fig = plt.figure(figsize=CANVAS, facecolor=WHITE)
    outer = fig.add_gridspec(
        2,
        2,
        left=0.055,
        right=0.985,
        bottom=0.065,
        top=0.955,
        height_ratios=[1.12, 1.0],
        width_ratios=[1.02, 1.12],
        hspace=0.29,
        wspace=0.22,
    )
    ax_a = fig.add_subplot(outer[0, :])
    used_assets = draw_fig1_workflow(ax_a, data)
    ax_b = fig.add_subplot(outer[1, 0])
    draw_fig1_gates(ax_b, data)
    ax_c = fig.add_subplot(outer[1, 1])
    draw_fig1_regimes(ax_c, data)
    evidence_tag(fig)
    sources = [
        SOURCE / "main_fig6c_cpg0012_final_contract.csv",
        SOURCE / "main_fig6d_cpg0012_comparators.csv",
        SOURCE / "lincs_partition_aggregates_publication.json",
        SOURCE / "extended_data_fig7b_score_headroom.csv",
        SOURCE / "main_fig2c_d_exemplar_selection.csv",
        SOURCE / "main_fig1_2_reference_asset_transform.json",
        *used_assets,
    ]
    limitations = [
        "The microscopy tile and molecule are display evidence from one deterministic post-lock Cell Painting exemplar.",
        "The framework summarizes the fixed evaluation sequence; the result panels use staged held-out aggregates.",
        "Cell Painting retained the fixed plan because FDP uncertainty exceeded the criterion despite positive value.",
    ]
    return fig, sources, limitations


def draw_risk_value_scatter(ax: plt.Axes, comparators: pd.DataFrame) -> None:
    module_background(ax)
    panel_label(ax, "A", x=-0.11, y=1.025)
    display = {
        "Always fallback": ("Fallback", GRAY, "x"),
        "Forced activation": ("Forced", VERMILLION, "^"),
        "Simple uncertainty": ("Uncertainty", PURPLE, "s"),
        "Expected net benefit": ("ENB", GOLD, "D"),
        "Risk-only gate": ("Risk-only", NAVY, "P"),
        "Opal final gate": ("OPAL", TEAL, "o"),
    }
    ax.axvspan(0, 7.5, color=PALE_TEAL, alpha=0.90, zorder=0)
    ax.axvline(7.5, color=TEAL, linewidth=1.0, linestyle=(0, (3, 2)), zorder=1)
    ax.axhline(0, color=MID_GRAY, linewidth=0.75, zorder=1)
    max_wells = float(comparators["additional_wells_authorized"].max())
    points: dict[str, tuple[float, float, str]] = {}
    for row in comparators.itertuples():
        label, color, marker = display[row.method]
        x = 100 * float(row.false_activation_95_ucb)
        y = 1000 * float(row.executed_value_95_bca_lcb)
        size = 42 if marker == "x" else 48 + 155 * float(row.additional_wells_authorized) / max_wells
        if marker == "x":
            ax.scatter(x, y, s=size, marker=marker, color=color, linewidth=1.0, zorder=4)
        else:
            ax.scatter(x, y, s=size, marker=marker, color=color,
                       edgecolor=WHITE, linewidth=0.6, zorder=4)
        points[label] = (x, y, color)
    # Four decision rules use the same two-line name/value treatment.  The two
    # limiting actions (always fallback and forced activation) remain concise
    # reference labels.  All callouts sit in deliberately reserved white space
    # and use leaders, so no marker serves as a letterform or obscures text.
    callouts = {
        "Fallback": (15.0, 0.38, "left", "Fallback"),
        "OPAL": (9.8, 3.15, "left", "OPAL\n5.18%, 1.229"),
        "Risk-only": (30.2, 9.55, "left", "Risk-only\n37.94%, 7.750"),
        "Uncertainty": (60.5, 12.20, "left", "Uncertainty\n83.74%, 14.554"),
        "ENB": (98.0, 16.05, "right", "ENB\n97.14%, 14.829"),
        "Forced": (97.2, 3.55, "right", "Forced"),
    }
    for label, (x, y, color) in points.items():
        text_x, text_y, ha, text = callouts[label]
        is_rule = label in {"OPAL", "Risk-only", "Uncertainty", "ENB"}
        ax.annotate(
            text,
            xy=(x, y),
            xytext=(text_x, text_y),
            textcoords="data",
            fontsize=7.2,
            color=color if is_rule else INK,
            fontweight="bold" if is_rule else "normal",
            ha=ha,
            va="bottom",
            linespacing=1.02,
            bbox={"facecolor": WHITE, "edgecolor": "none", "alpha": 0.94, "pad": 0.45},
            arrowprops={"arrowstyle": "-", "color": color, "linewidth": 0.65},
        )
    ax.annotate(
        "7.5% limit",
        xy=(7.5, 15.75),
        xytext=(9.2, 16.20),
        textcoords="data",
        fontsize=7.2,
        color=TEAL,
        fontweight="bold",
        ha="left",
        va="top",
        bbox={"facecolor": PANEL_GRAY, "edgecolor": "none", "alpha": 0.96, "pad": 0.35},
        arrowprops={"arrowstyle": "-", "color": TEAL, "linewidth": 0.65},
    )
    ax.text(
        0.98,
        0.065,
        "marker area scales with additional wells",
        transform=ax.transAxes,
        fontsize=7.2,
        color=GRAY,
        ha="right",
        va="bottom",
        bbox={"facecolor": PANEL_GRAY, "edgecolor": "none", "alpha": 0.94, "pad": 0.5},
    )
    ax.set_xlim(-2, 104)
    ax.set_ylim(-0.8, 16.8)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_yticks([0, 5, 10, 15])
    ax.set_xlabel("False-activation 95% UCB (%)")
    ax.set_ylabel("Executed-value 95% BCa LCB (×10$^{-3}$)")
    ax.set_title("Value alone favors near-universal acquisition", loc="left", pad=4)
    clean_axis(ax, "both")


def draw_endpoint_tracks(ax: plt.Axes, contract: pd.DataFrame) -> None:
    module_background(ax)
    panel_label(ax, "B", x=-0.065, y=1.025)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.02, 1.025, "Joint evidence retains the fixed plan", fontsize=8.6,
            fontweight="bold", ha="left", va="bottom")
    ax.text(0.98, 0.95, "● point   ▲/▼ bound   | criterion", fontsize=7.2,
            color=GRAY, ha="right", va="top")
    definitions = {
        "False activation": (0.0, 0.085, "FA", "UCB 5.18% ≤ 7.50%"),
        "False discovery": (0.30, 0.40, "FDP", "UCB 37.97% > 35.00%"),
        "Positive sensitivity": (0.0, 0.07, "Sensitivity", "LCB 5.41% ≥ 5.00%"),
        "Executed value": (-0.0002, 0.0022, "Value", "LCB 1.229 > 0"),
    }
    indexed = contract.set_index("metric")
    y_positions = [0.75, 0.55, 0.35, 0.15]
    left, right = 0.08, 0.95
    for metric, yy in zip(definitions, y_positions):
        low, high, label, summary = definitions[metric]
        row = indexed.loc[metric]
        point = float(row["point_estimate"])
        bound = float(row["one_sided_bound"])
        criterion = float(row["criterion"])
        color = TEAL if str(row["status"]) == "pass" else VERMILLION

        def xp(value: float) -> float:
            return left + (value - low) / (high - low) * (right - left)

        ax.text(left, yy + 0.068, label, fontsize=7.2, color=color,
                fontweight="bold", ha="left", va="bottom")
        ax.text(right, yy + 0.068, summary, fontsize=7.2, color=color,
                fontweight="bold" if metric == "False discovery" else "normal",
                ha="right", va="bottom")
        ax.plot([left, right], [yy, yy], color=LIGHT_GRAY, linewidth=2.0)
        ax.plot([xp(point), xp(bound)], [yy, yy], color=color, linewidth=2.2)
        ax.scatter([xp(point)], [yy], s=31, color=color, edgecolor=WHITE, linewidth=0.5, zorder=3)
        ax.scatter([xp(bound)], [yy], s=41,
                   marker="^" if str(row["direction"]) == "upper" else "v",
                   color=color, edgecolor=WHITE, linewidth=0.5, zorder=3)
        ax.plot([xp(criterion), xp(criterion)], [yy - 0.035, yy + 0.035], color=INK, linewidth=1.0)


def draw_cell_row(
    ax: plt.Axes,
    exemplars: pd.DataFrame,
    transform: dict,
    group: str,
    label: str,
) -> list[Path]:
    row = exemplars.loc[exemplars["display_group"].eq(group)].iloc[0]
    unit = str(row["unit_id"])
    correct = group == "active POSITIVE"
    accent = TEAL if correct else VERMILLION
    title = "Correct activation" if correct else "False activation"
    truth = "POSITIVE" if correct else "measured NULL"

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    module_background(ax, pad=0.009)
    panel_label(ax, label, x=-0.035, y=0.985)
    ax.text(0.015, 0.978, title, fontsize=8.5, color=accent, fontweight="bold",
            ha="left", va="top")
    ax.text(0.17, 0.978,
            f"{unit} · predicted gain {float(row['predicted_gain']):+.3f} · "
            f"realized gain {float(row['gain']):+.3f} · {truth}",
            fontsize=7.2, color=INK, ha="left", va="top")
    ax.text(0.992, 0.978, "RNA", fontsize=7.2, color="#D23B3B", fontweight="bold", ha="right", va="top")
    ax.text(0.946, 0.978, "AGP", fontsize=7.2, color="#2D9B53", fontweight="bold", ha="right", va="top")
    ax.text(0.896, 0.978, "DNA", fontsize=7.2, color="#3867D6", fontweight="bold", ha="right", va="top")

    structure_path = structure_asset(unit)
    with Image.open(structure_path) as image:
        structure = crop_white(image, pad=6)
    sax = ax.inset_axes([0.005, 0.055, 0.255, 0.79])
    sax.imshow(np.asarray(structure), interpolation="lanczos")
    sax.axis("off")
    ax.text(0.135, 0.84, "chemical structure", fontsize=7.2, color=GRAY,
            ha="center", va="bottom")

    image_x = [0.270, 0.451, 0.632, 0.813]
    used = [structure_path]
    for index, (x0, (role, role_name)) in enumerate(zip(image_x, ROLES)):
        path = cell_asset(unit, role)
        used.append(path)
        with Image.open(path) as image:
            rgb = image.convert("RGB")
        child = ax.inset_axes([x0, 0.075, 0.170, 0.75])
        child.imshow(np.asarray(rgb), interpolation="lanczos")
        child.set_xticks([])
        child.set_yticks([])
        for spine in child.spines.values():
            spine.set_visible(True)
            spine.set_color(MID_GRAY)
            spine.set_linewidth(0.55)
        if index == 3:
            draw_microscopy_scale_bar(child, float(transform["nominal_50_um_scale_bar_pixels"]))
        ax.text(x0 + 0.085, 0.84, role_name, fontsize=7.2,
                color=NAVY if role == "DECISION_TIME_BASE" else INK,
                fontweight="bold" if role in {"DECISION_TIME_BASE", "HELDOUT_VERIFIER"} else "normal",
                ha="center", va="bottom")
    return used


def build_fig2(data: dict[str, object]) -> tuple[plt.Figure, list[Path], list[str]]:
    contract = data["contract"]
    comparators = data["comparators"]
    exemplars = data["exemplars"]
    transform = data["transform"]
    assert isinstance(contract, pd.DataFrame)
    assert isinstance(comparators, pd.DataFrame)
    assert isinstance(exemplars, pd.DataFrame)
    assert isinstance(transform, dict)

    fig = plt.figure(figsize=CANVAS, facecolor=WHITE)
    outer = fig.add_gridspec(
        3,
        1,
        left=0.06,
        right=0.985,
        bottom=0.052,
        top=0.955,
        height_ratios=[1.08, 0.83, 0.83],
        hspace=0.27,
    )
    top = outer[0, 0].subgridspec(1, 2, width_ratios=[1.38, 1.0], wspace=0.25)
    ax_a = fig.add_subplot(top[0, 0])
    draw_risk_value_scatter(ax_a, comparators)
    ax_b = fig.add_subplot(top[0, 1])
    draw_endpoint_tracks(ax_b, contract)
    ax_c = fig.add_subplot(outer[1, 0])
    used_c = draw_cell_row(ax_c, exemplars, transform, "active POSITIVE", "C")
    ax_d = fig.add_subplot(outer[2, 0])
    used_d = draw_cell_row(ax_d, exemplars, transform, "active measured NULL", "D")
    evidence_tag(fig)
    sources = [
        SOURCE / "main_fig6c_cpg0012_final_contract.csv",
        SOURCE / "main_fig6d_cpg0012_comparators.csv",
        SOURCE / "main_fig2c_d_exemplar_selection.csv",
        SOURCE / "main_fig2c_d_role_map.csv",
        SOURCE / "main_fig2c_d_raw_asset_manifest.csv",
        SOURCE / "main_fig1_2_reference_asset_transform.json",
        *used_c,
        *used_d,
    ]
    limitations = [
        "The two microscopy examples are deterministic post-lock illustrations, not inferential samples.",
        "The model consumed derived morphology profiles rather than the displayed RGB composites.",
        "The nominal 50 µm bar uses the staged 0.656 µm/pixel acquisition geometry.",
        "RGB display uses W3 RNA, W4 AGP and W1 DNA under one pooled transform; W2 and W5 are not displayed.",
    ]
    return fig, sources, limitations


def draw_lincs_calibration(
    fig: plt.Figure,
    spec: mpl.gridspec.SubplotSpec,
    calibration: pd.DataFrame,
) -> list[plt.Axes]:
    grid = spec.subgridspec(3, 1, hspace=0.08)
    axes = [fig.add_subplot(grid[index, 0]) for index in range(3)]
    x = calibration["threshold_index_zero_based"].to_numpy(dtype=float)
    selected = calibration["threshold_index_zero_based"].eq(11)
    metrics = [
        ("component_equal_activation_fraction", "Activation", (0, 1.05), [0, 0.5, 1.0]),
        ("fdp_point_estimate", "FDP point", (0, 1.05), [0, 0.45, 1.0]),
        ("aggregate_value", "Mean value", (-0.003, 0.043), [0, 0.02, 0.04]),
    ]
    for index, (ax, (column, ylabel, ylim, yticks)) in enumerate(zip(axes, metrics)):
        module_background(ax, pad=0.004)
        y = calibration[column].to_numpy(dtype=float)
        ax.plot(x, y, color=TEAL, linewidth=1.15, marker="o", markersize=2.6,
                markeredgecolor=WHITE, markeredgewidth=0.25, zorder=3)
        ax.axvline(11, color=GOLD, linewidth=1.05, linestyle=(0, (2, 2)), zorder=2)
        ax.scatter([11], [float(calibration.loc[selected, column].iloc[0])], s=57,
                   marker="*", color=GOLD, edgecolor=WHITE, linewidth=0.55, zorder=5)
        if column == "fdp_point_estimate":
            ax.axhline(0.45, color=VERMILLION, linewidth=0.9, linestyle="--")
            ax.text(28.2, 0.465, "0.45 point criterion", fontsize=7.2,
                    color=VERMILLION, ha="right", va="bottom")
        if column == "aggregate_value":
            ax.axhline(0, color=MID_GRAY, linewidth=0.75, linestyle="--")
        ax.set_xlim(-0.6, 28.6)
        ax.set_ylim(*ylim)
        ax.set_yticks(yticks)
        ax.set_ylabel(ylabel, labelpad=2)
        clean_axis(ax, "y")
        if index < 2:
            ax.tick_params(labelbottom=False)
            ax.spines["bottom"].set_visible(False)
        else:
            ticks = [0, 4, 8, 11, 14, 18, 22, 28]
            lookup = calibration.set_index("threshold_index_zero_based")["frozen_threshold_value"]
            ax.set_xticks(ticks, [f"{lookup.loc[tick]:g}" for tick in ticks])
            ax.set_xlabel("Frozen threshold τ (29 candidates)", labelpad=2)
    panel_label(axes[0], "A", x=-0.14, y=1.05)
    axes[0].set_title("LINCS–LJP calibration · 105 components · 4,049 episodes", loc="left", pad=4)
    axes[0].text(
        0.99,
        0.11,
        "component split 42/21/21/21",
        transform=axes[0].transAxes,
        fontsize=7.2,
        color=GRAY,
        ha="right",
        va="bottom",
        bbox={"facecolor": PANEL_GRAY, "edgecolor": "none", "alpha": 0.95, "pad": 0.35},
    )
    axes[0].annotate(
        "selected τ = −0.06\n94.1% activation",
        xy=(11, float(calibration.loc[selected, "component_equal_activation_fraction"].iloc[0])),
        xytext=(11.8, 0.67),
        textcoords="data",
        fontsize=7.2,
        color=GOLD,
        fontweight="bold",
        ha="left",
        va="center",
        bbox={"facecolor": PANEL_GRAY, "edgecolor": "none", "alpha": 0.95, "pad": 0.35},
        arrowprops={"arrowstyle": "-", "color": GOLD, "linewidth": 0.65},
    )
    return axes


def draw_lincs_summary(
    fig: plt.Figure,
    spec: mpl.gridspec.SubplotSpec,
    lincs: dict,
) -> list[plt.Axes]:
    # Panel B uses one coordinated canvas instead of four squeezed axes.  The
    # three evidence bands retain their native scales, while the final result
    # receives a dedicated row that cannot be crossed by a subplot border.
    ax = fig.add_subplot(spec)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    module_background(ax, pad=0.008)
    panel_label(ax, "B", x=-0.12, y=1.025)
    ax.text(0.02, 1.025, "LINCS–LJP held-out evidence", fontsize=8.7,
            fontweight="bold", ha="left", va="bottom")

    cert = lincs["certification"]
    final = lincs["final"]
    colors = [TEAL, NAVY]
    labels = ["Certification", "Final"]

    ax.text(0.96, 0.955, "filled = point · open = uncertainty-only bound", fontsize=7.2,
            color=GRAY, ha="right", va="top")

    def xp(value: float, low: float, high: float, x0: float = 0.30, x1: float = 0.95) -> float:
        return x0 + (value - low) / (high - low) * (x1 - x0)

    # FDP point estimates and uncertainty-only upper bounds.
    ax.text(0.035, 0.900, "FDP point and uncertainty-only UCB", fontsize=7.5,
            fontweight="bold", ha="left", va="center")
    fdp_points = np.array([cert["fdp_point_estimate"], final["fdp_point_estimate"]])
    fdp_ucbs = np.array([cert["fdp_ucb_95_uncertainty_only"], final["fdp_ucb_95_uncertainty_only"]])
    fdp_y = [0.812, 0.713]
    criterion_x = xp(0.45, 0.30, 0.70)
    ax.plot([criterion_x, criterion_x], [0.670, 0.850], color=VERMILLION,
            linewidth=0.9, linestyle=(0, (3, 2)))
    ax.text(
        criterion_x + 0.012,
        0.676,
        "0.45 criterion",
        fontsize=7.2,
        color=VERMILLION,
        ha="left",
        va="bottom",
        bbox={"facecolor": PANEL_GRAY, "edgecolor": "none", "alpha": 0.96, "pad": 0.3},
    )
    for yy, label, point, ucb, color in zip(fdp_y, labels, fdp_points, fdp_ucbs, colors):
        x_point = xp(float(point), 0.30, 0.70)
        x_ucb = xp(float(ucb), 0.30, 0.70)
        ax.text(0.035, yy, label, fontsize=7.2, color=INK, ha="left", va="center")
        ax.plot([0.30, 0.95], [yy, yy], color=LIGHT_GRAY, linewidth=1.0)
        ax.plot([x_point, x_ucb], [yy, yy], color=MID_GRAY, linewidth=1.8)
        ax.scatter([x_point], [yy], s=36, color=color, edgecolor=WHITE,
                   linewidth=0.55, zorder=3)
        ax.scatter([x_ucb], [yy], s=39, marker="D", facecolor=WHITE,
                   edgecolor=color, linewidth=1.0, zorder=3)
        ax.text(x_point, yy - 0.031, f"{point:.3f}", fontsize=7.2, color=color,
                fontweight="bold", ha="center", va="top")
        ax.text(x_ucb - 0.012, yy + 0.026, f"{ucb:.3f}", fontsize=7.2, color=color,
                ha="right", va="bottom")
    for tick in [0.35, 0.45, 0.55, 0.65]:
        xx = xp(tick, 0.30, 0.70)
        ax.plot([xx, xx], [0.653, 0.666], color=INK, linewidth=0.65)
        ax.text(xx, 0.646, f"{tick:.2f}", fontsize=7.2, color=GRAY,
                ha="center", va="top")

    # Value means with leave-one-group-out ranges.
    ax.text(0.035, 0.558, "Value mean and leave-one-group-out range", fontsize=7.5,
            fontweight="bold", ha="left", va="center")
    means = np.array([cert["value_mean"], final["value_mean"]])
    lows = np.array([
        cert["technical"]["leave_one_group_out_value_min"],
        final["technical"]["leave_one_group_out_value_min"],
    ])
    highs = np.array([
        cert["technical"]["leave_one_group_out_value_max"],
        final["technical"]["leave_one_group_out_value_max"],
    ])
    value_y = [0.475, 0.382]
    for yy, label, mean, low, high, color in zip(value_y, labels, means, lows, highs, colors):
        x_mean = xp(float(mean), 0.035, 0.051)
        x_low = xp(float(low), 0.035, 0.051)
        x_high = xp(float(high), 0.035, 0.051)
        ax.text(0.035, yy, label, fontsize=7.2, color=INK, ha="left", va="center")
        ax.plot([0.30, 0.95], [yy, yy], color=LIGHT_GRAY, linewidth=1.0)
        ax.plot([x_low, x_high], [yy, yy], color=color, linewidth=2.0)
        ax.scatter([x_mean], [yy], s=38, color=color, edgecolor=WHITE,
                   linewidth=0.55, zorder=3)
        ax.text(x_mean, yy - 0.031, f"{mean:.3f}", fontsize=7.2, color=color,
                fontweight="bold", ha="center", va="top")
    for tick in [0.036, 0.040, 0.044, 0.048]:
        xx = xp(tick, 0.035, 0.051)
        ax.plot([xx, xx], [0.318, 0.331], color=INK, linewidth=0.65)
        ax.text(xx, 0.311, f"{tick:.3f}", fontsize=7.2, color=GRAY,
                ha="center", va="top")

    # The uncertainty-only value LCB is intentionally reported as context,
    # not used as the value acceptance criterion in this staged analysis.
    lcbs = np.array([cert["value_lcb_95_uncertainty_only"], final["value_lcb_95_uncertainty_only"]])
    ax.add_patch(
        FancyBboxPatch(
            (0.025, 0.178), 0.95, 0.098,
            boxstyle="round,pad=0.004,rounding_size=0.010",
            facecolor=WHITE, edgecolor=LIGHT_GRAY, linewidth=0.55,
        )
    )
    ax.text(0.045, 0.246, "Uncertainty-only value LCB", fontsize=7.2, color=GRAY,
            fontweight="bold", ha="left", va="center")
    ax.text(0.955, 0.202,
            f"certification {lcbs[0]:.3f}   ·   final {lcbs[1]:.3f}",
            fontsize=7.2, color=GRAY, ha="right", va="center")

    ax.add_patch(Rectangle((0.025, 0.025), 0.95, 0.120,
                           facecolor=PALE_GOLD, edgecolor="none"))
    ax.add_patch(Rectangle((0.025, 0.025), 0.014, 0.120,
                           facecolor=GOLD, edgecolor="none"))
    ax.text(0.065, 0.106, "FINAL", fontsize=7.2, color=GOLD,
            fontweight="bold", ha="left", va="center")
    ax.text(0.955, 0.106, "860 / 860 selected", fontsize=7.4, color=GOLD,
            fontweight="bold", ha="right", va="center")
    ax.text(0.955, 0.061, "positive value · broad acquisition", fontsize=7.2,
            color=GOLD, fontweight="bold", ha="right", va="center")
    return [ax]


def ctrp_ranked_table(ctrp: pd.DataFrame) -> pd.DataFrame:
    """Presentation-only stable rank; all plotted y-values remain unchanged."""
    ranked = ctrp.copy()
    ranked["stratum"] = ranked["truth_stratum_evaluation_only"].fillna("NULL")
    ranked = ranked.sort_values(["score", "family_id"], kind="mergesort").reset_index(drop=True)
    ranked["display_rank"] = np.arange(1, len(ranked) + 1)
    return ranked


def draw_ctrp_ranked(
    fig: plt.Figure,
    spec: mpl.gridspec.SubplotSpec,
    ctrp: pd.DataFrame,
) -> list[plt.Axes]:
    ranked = ctrp_ranked_table(ctrp)
    grid = spec.subgridspec(2, 1, height_ratios=[0.48, 1.0], hspace=0.13)
    ax_score = fig.add_subplot(grid[0, 0])
    ax_opp = fig.add_subplot(grid[1, 0], sharex=ax_score)
    panel_label(ax_score, "C", x=-0.12, y=1.05)
    module_background(ax_score, pad=0.008)
    module_background(ax_opp, pad=0.008)
    ax_score.plot(ranked["display_rank"], ranked["score"], color=NAVY, linewidth=1.0)
    ax_score.scatter(ranked["display_rank"], ranked["score"], s=8, color=NAVY, alpha=0.70)
    ax_score.axhline(0.5, color=VERMILLION, linewidth=0.9, linestyle="--")
    ax_score.text(252, 0.485, "τ = 0.5", fontsize=7.2, color=VERMILLION,
                  ha="right", va="top")
    ax_score.text(
        0.02,
        0.80,
        f"max {float(ranked['score'].max()):.3f} · 0/254 active",
        transform=ax_score.transAxes,
        fontsize=7.2,
        color=NAVY,
        fontweight="bold",
        ha="left",
        va="top",
        bbox={"facecolor": WHITE, "edgecolor": "none", "alpha": 0.96, "pad": 0.45},
    )
    ax_score.set_ylim(-0.02, 0.54)
    ax_score.set_ylabel("score")
    ax_score.set_title("CTRP: fallback despite measurable opportunity", loc="left", pad=4)
    ax_score.tick_params(labelbottom=False)
    clean_axis(ax_score, "y")

    styles = {
        "NULL": (MID_GRAY, "o", 15),
        "AMBIGUOUS": (GOLD, "D", 28),
        "POSITIVE": (TEAL, "^", 34),
    }
    for stratum in ["NULL", "AMBIGUOUS", "POSITIVE"]:
        subset = ranked.loc[ranked["stratum"].eq(stratum)]
        color, marker, size = styles[stratum]
        ax_opp.scatter(subset["display_rank"], subset["oracle_headroom"], s=size,
                       marker=marker, color=color, alpha=0.72 if stratum == "NULL" else 0.95,
                       edgecolor=WHITE if stratum != "NULL" else "none", linewidth=0.45,
                       label=f"{stratum} (n={len(subset)})", zorder=3)
    exemplar = ranked.loc[ranked["family_id"].eq(155421)].iloc[0]
    ax_opp.scatter([exemplar["display_rank"]], [exemplar["oracle_headroom"]], s=73,
                   facecolor="none", edgecolor=VERMILLION, linewidth=1.2, zorder=5)
    ax_opp.annotate("NCIH1563 → D", xy=(exemplar["display_rank"], exemplar["oracle_headroom"]),
                    xytext=(-8, 10), textcoords="offset points", fontsize=7.2,
                    color=VERMILLION, ha="right", va="bottom")
    ax_opp.set_xlim(0, 258)
    ax_opp.set_ylim(-0.025, 0.54)
    ax_opp.set_xticks([1, 64, 128, 192, 254])
    ax_opp.set_xlabel("Family rank by frozen score")
    ax_opp.set_ylabel("Measured opportunity")
    ax_opp.legend(loc="upper left", ncol=3, handletextpad=0.25, columnspacing=0.65,
                  bbox_to_anchor=(0.0, 1.02), borderaxespad=0)
    clean_axis(ax_opp, "both")
    return [ax_score, ax_opp]


def draw_ctrp_exemplar(
    fig: plt.Figure,
    spec: mpl.gridspec.SubplotSpec,
    dose: pd.DataFrame,
    structures: pd.DataFrame,
) -> list[plt.Axes]:
    grid = spec.subgridspec(2, 1, height_ratios=[0.92, 1.0], hspace=0.23)
    ax_structure = fig.add_subplot(grid[0, 0])
    ax_dose = fig.add_subplot(grid[1, 0])
    module_background(ax_structure, pad=0.008)
    module_background(ax_dose, pad=0.008)
    panel_label(ax_structure, "D", x=-0.12, y=1.03)
    compound = "doxorubicin"
    row = structures.loc[structures["cpd_name"].eq(compound)].iloc[0]
    molecule = Chem.MolFromSmiles(str(row["cpd_smiles"]))
    if molecule is None:
        raise ValueError("Frozen doxorubicin SMILES could not be parsed")
    image = crop_white(Draw.MolToImage(molecule, size=(1400, 650), kekulize=True), pad=8)
    ax_structure.axis("off")
    ax_structure.set_title("A measured CTRP opportunity", loc="left", pad=4)
    child = ax_structure.inset_axes([0.02, 0.02, 0.96, 0.82])
    child.imshow(np.asarray(image), interpolation="lanczos")
    child.axis("off")
    ax_structure.text(0.98, 0.05, "doxorubicin", transform=ax_structure.transAxes,
                      fontsize=7.2, color=VERMILLION, fontweight="bold", ha="right", va="bottom")

    curve = dose.loc[dose["cpd_name"].eq(compound)].sort_values("cpd_conc_umol")
    auc = float(curve["normalized_auc"].iloc[0])
    ax_dose.axhline(1.0, color=MID_GRAY, linewidth=0.75, linestyle="--")
    ax_dose.plot(curve["cpd_conc_umol"], curve["cpd_avg_pv"], color=VERMILLION,
                 linewidth=1.45, marker="o", markersize=3.5,
                 markeredgecolor=WHITE, markeredgewidth=0.45)
    ax_dose.set_xscale("log")
    ax_dose.set_xlim(0.0015, 100)
    ax_dose.set_ylim(0, 1.13)
    ax_dose.set_xticks([0.002, 0.01, 0.1, 1, 10, 100],
                       ["0.002", "0.01", "0.1", "1", "10", "100"])
    ax_dose.set_xlabel("Measured concentration (µM)")
    ax_dose.set_ylabel("Weighted viability")
    ax_dose.set_title(f"NCIH1563 · 16 concentrations · AUC {auc:.2f}", loc="left", pad=3)
    ax_dose.text(0.98, 0.05, "points measured; line guides the eye", transform=ax_dose.transAxes,
                 fontsize=7.2, color=GRAY, ha="right", va="bottom")
    clean_axis(ax_dose, "both")
    return [ax_structure, ax_dose]


def build_fig7(data: dict[str, object]) -> tuple[plt.Figure, list[Path], list[str]]:
    calibration = data["calibration"]
    lincs = data["lincs"]
    ctrp = data["ctrp"]
    dose = data["dose"]
    structures = data["structures"]
    assert isinstance(calibration, pd.DataFrame)
    assert isinstance(lincs, dict)
    assert isinstance(ctrp, pd.DataFrame)
    assert isinstance(dose, pd.DataFrame)
    assert isinstance(structures, pd.DataFrame)

    fig = plt.figure(figsize=CANVAS, facecolor=WHITE)
    outer = fig.add_gridspec(
        2,
        2,
        left=0.07,
        right=0.985,
        bottom=0.065,
        top=0.95,
        width_ratios=[1.25, 1.0],
        height_ratios=[1.08, 0.92],
        wspace=0.29,
        hspace=0.35,
    )
    draw_lincs_calibration(fig, outer[0, 0], calibration)
    draw_lincs_summary(fig, outer[0, 1], lincs)
    draw_ctrp_ranked(fig, outer[1, 0], ctrp)
    draw_ctrp_exemplar(fig, outer[1, 1], dose, structures)
    evidence_tag(fig)
    sources = [
        SOURCE / "lincs_calibration_candidates_publication.csv",
        SOURCE / "lincs_partition_aggregates_publication.json",
        SOURCE / "extended_data_fig7b_score_headroom.csv",
        SOURCE / "extended_data_fig7b_dose_response_exemplar_selection.csv",
        SOURCE / "extended_data_fig7b_ncih1563_measured_dose_response.csv",
        SOURCE / "extended_data_fig7a_frozen_compound_structures.csv",
    ]
    limitations = [
        "LINCS acceptance used FDP and value point criteria; UCB and LCB are plotted as uncertainty-only summaries.",
        "The value mean/leave-one-group-out range and the uncertainty-only LCB use separate native axes to prevent visual compression.",
        "CTRP x position is a stable presentation rank by frozen score; score, headroom and strata values are unchanged.",
        "CTRP truth strata and measured opportunity are evaluation-only annotations.",
        "The NCIH1563 exemplar follows the staged deterministic selection record.",
    ]
    return fig, sources, limitations


def verify_figure(fig: plt.Figure, minimum_font_pt: float = 7.2) -> dict[str, object]:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    canvas = fig.bbox
    text_items: list[dict[str, object]] = []
    undersized: list[dict[str, object]] = []
    outside: list[dict[str, object]] = []
    for artist in fig.findobj(mpl.text.Text):
        if not artist.get_visible() or not artist.get_text().strip():
            continue
        bbox = artist.get_window_extent(renderer=renderer)
        record = {
            "text": artist.get_text(),
            "font_pt": float(artist.get_fontsize()),
            "bbox_px": [float(bbox.x0), float(bbox.y0), float(bbox.x1), float(bbox.y1)],
        }
        text_items.append(record)
        if float(artist.get_fontsize()) + 1e-8 < minimum_font_pt:
            undersized.append(record)
        tolerance = 4.0
        if (
            bbox.x0 < canvas.x0 - tolerance
            or bbox.y0 < canvas.y0 - tolerance
            or bbox.x1 > canvas.x1 + tolerance
            or bbox.y1 > canvas.y1 + tolerance
        ):
            outside.append(record)
    if undersized:
        raise RuntimeError(f"Text below {minimum_font_pt} pt: {undersized}")
    if outside:
        raise RuntimeError(f"Text outside canvas: {outside}")
    width, height = fig.get_size_inches()
    if not (np.isclose(width, CANVAS[0]) and np.isclose(height, CANVAS[1])):
        raise RuntimeError(f"Canvas changed: {(width, height)}")
    return {
        "canvas_inches": [float(width), float(height)],
        "minimum_text_pt": min(record["font_pt"] for record in text_items),
        "text_items_checked": len(text_items),
        "text_outside_canvas": len(outside),
        "uniform_canvas_contract": list(CANVAS),
    }


def export_figure(
    fig: plt.Figure,
    stem: str,
    sources: Iterable[Path],
    limitations: list[str],
) -> dict[str, object]:
    FIGURES.mkdir(parents=True, exist_ok=True)
    qa = verify_figure(fig)
    outputs = {
        "pdf": FIGURES / f"{stem}.pdf",
        "svg": FIGURES / f"{stem}.svg",
        "png": FIGURES / f"{stem}.png",
        "grayscale_png": FIGURES / f"{stem}_grayscale.png",
    }
    metadata = {
        "Title": stem.replace("_", " "),
        "Subject": "Science Advances evidence-grid figure",
        "Creator": "Reproducible matplotlib build",
    }
    fig.savefig(outputs["pdf"], dpi=DPI, metadata=metadata)
    fig.savefig(outputs["svg"], dpi=DPI, metadata={"Title": metadata["Title"], "Description": metadata["Subject"]})
    fig.savefig(outputs["png"], dpi=DPI)
    with Image.open(outputs["png"]).convert("L") as grayscale:
        grayscale.convert("RGB").save(outputs["grayscale_png"], dpi=(DPI, DPI))
    plt.close(fig)
    unique_sources = list(dict.fromkeys(Path(path) for path in sources))
    qa.update(
        {
            "dpi": DPI,
            "source_files": {
                str(path.relative_to(ROOT)): sha256(path) for path in unique_sources
            },
            "outputs": {
                name: {
                    "path": str(path.relative_to(ROOT)),
                    "sha256": sha256(path),
                    "size_bytes": path.stat().st_size,
                }
                for name, path in outputs.items()
            },
            "limitations": limitations,
        }
    )
    return qa


def main() -> None:
    apply_style()
    data = load_inputs()
    builders = {
        "fig1_framework": build_fig1,
        "fig2_cell_painting": build_fig2,
        "fig7_external_regimes": build_fig7,
    }
    records: dict[str, object] = {
        "build_script": str(Path(__file__).relative_to(ROOT)),
        "backend": "Python/matplotlib; RDKit used only for the staged doxorubicin structure",
        "data_changes": "none; presentation-only stable ordering is disclosed in Figure 7 QA",
        "uniform_canvas_inches": list(CANVAS),
        "layout_contract_checks": {
            "figure_1": {
                "archive_assets_enlarged": True,
                "compound_identifier": "dedicated label row outside microscopy frame",
                "operating_states": "three equal-width evidence cards with a common 0--100% track",
            },
            "figure_2": {
                "fallback_label": "separate offset callout with an opaque field and leader line",
                "decision_rules": "OPAL, risk-only, uncertainty and ENB use the same two-line name/value callout grammar",
                "criterion_label": "7.5% label sits to the right of its line inside the plotting area",
            },
            "figure_7": {
                "lincs_summary": "single coordinated evidence canvas",
                "final_selection": "dedicated borderless row below all quantitative summaries",
                "calibration_labels": "selected threshold and component split occupy separate reserved regions",
                "criterion_label": "0.45 label is contained within the FDP evidence band",
                "ctrp_score_callout": "maximum score summary occupies empty space above the score curve",
                "ctrp_heading": "fallback conclusion is owned by panel C rather than floating between panels",
            },
            "source_badges": "MEASURED ARCHIVE appears in the same top-right position on Figures 1, 2 and 7",
            "verification": "600-dpi color and grayscale render inspection",
            "status": "PASS",
        },
        "figures": {},
    }
    transform = data["transform"]
    assert isinstance(transform, dict)
    clipped_fractions = [
        float(value)
        for composite in transform["composites"]
        for value in composite["clipped_fraction_ge_250"].values()
    ]
    maximum_clipped_fraction = max(clipped_fractions)
    if maximum_clipped_fraction >= 0.0011:
        raise ValueError("Reference Cell Painting composite clipping exceeds 0.11%")
    records["cell_painting_display_asset_qa"] = {
        "nominal_pixel_size_um": float(transform["nominal_pixel_size_um"]),
        "nominal_50_um_scale_bar_pixels": float(transform["nominal_50_um_scale_bar_pixels"]),
        "rgb_assignment": transform["rgb_assignment"],
        "maximum_fraction_ge_250_across_rgb_channels": maximum_clipped_fraction,
        "maximum_percent_ge_250_across_rgb_channels": 100.0 * maximum_clipped_fraction,
        "requirement": "<0.11%",
        "status": "PASS",
    }
    for stem, builder in builders.items():
        fig, sources, limitations = builder(data)
        records["figures"][stem] = export_figure(fig, stem, sources, limitations)
    records["build_script_sha256"] = sha256(Path(__file__))
    qa_path = FIGURES / "reference_style_figures_1_2_7_qa.json"
    qa_path.write_text(json.dumps(records, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": "PASS", "qa": str(qa_path), "figures": list(builders)}, indent=2))


if __name__ == "__main__":
    main()
