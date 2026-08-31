#!/usr/bin/env python3
"""Build redesigned Science Advances main Figures 1, 2 and 7.

The build is presentation-only.  Every plotted value is read from the staged
publication tables, every Cell Painting tile is a staged archive-derived
composite, and the CTRP chemical structure is rendered directly from the
staged frozen SMILES string.  The script writes PDF, SVG, 600-dpi colour PNG,
600-dpi grayscale PNG and a hash/provenance/QA record.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image
from rdkit import Chem
from rdkit.Chem import Draw


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "figure_source_data"
ASSETS = ROOT / "figure_assets"
FIGURES = ROOT / "figures"

DPI = 600
WHITE = "#FFFFFF"
INK = "#292C35"
GRAY = "#6E777C"
MID_GRAY = "#A5ADB0"
LIGHT_GRAY = "#DDE4E6"
PALE_GRAY = "#F4F6F6"
TEAL = "#2C817D"
PALE_TEAL = "#E8F2F1"
NAVY = "#315F87"
PALE_BLUE = "#E9F0F5"
BLUE = "#6D98B5"
GOLD = "#BE8A38"
PALE_GOLD = "#F7F0E2"
VERMILLION = "#B34B42"
PALE_RED = "#F8ECEA"
PURPLE = "#74658A"

ROLES = [
    ("DECISION_TIME_BASE", "base"),
    ("AUTHORIZED_INCREMENT_1", "additional 1"),
    ("AUTHORIZED_INCREMENT_2", "additional 2"),
    ("HELDOUT_VERIFIER", "verifier"),
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def apply_style(base_font: float = 8.0) -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
            "font.size": base_font,
            "axes.titlesize": base_font + 1.6,
            "axes.titleweight": "bold",
            "axes.labelsize": base_font,
            "xtick.labelsize": base_font - 0.2,
            "ytick.labelsize": base_font - 0.2,
            "legend.fontsize": base_font - 0.2,
            "axes.linewidth": 0.75,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "xtick.major.size": 3.2,
            "ytick.major.size": 3.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "text.color": INK,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.transparent": False,
        }
    )


def panel_label(ax: plt.Axes, label: str, x: float = -0.075, y: float = 1.04, size: float = 11.0) -> None:
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=size,
        fontweight="bold",
        clip_on=False,
    )


def clean(ax: plt.Axes, grid: str | None = "y") -> None:
    if grid:
        ax.grid(axis=grid, color=LIGHT_GRAY, linewidth=0.45, alpha=0.75)
        ax.set_axisbelow(True)
    ax.spines["left"].set_color(INK)
    ax.spines["bottom"].set_color(INK)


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


def rounded_box(
    ax: plt.Axes,
    xy: tuple[float, float],
    width: float,
    height: float,
    title: str,
    body: str,
    edge: str,
    face: str,
    title_size: float = 8.2,
    body_size: float = 7.5,
) -> None:
    x, y = xy
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        linewidth=0.9,
        edgecolor=edge,
        facecolor=face,
    )
    ax.add_patch(patch)
    ax.text(x + 0.04 * width, y + 0.74 * height, title, color=edge, fontsize=title_size,
            fontweight="bold", ha="left", va="center")
    ax.text(x + 0.04 * width, y + 0.35 * height, body, color=INK, fontsize=body_size,
            ha="left", va="center", linespacing=1.05)


def draw_arrow(ax: plt.Axes, start: tuple[float, float], end: tuple[float, float], color: str = GRAY) -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=9,
            linewidth=0.9,
            color=color,
            shrinkA=1,
            shrinkB=1,
        )
    )


def verify_figure(fig: plt.Figure, minimum_font_pt: float) -> dict[str, object]:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    canvas = fig.bbox
    texts: list[dict[str, object]] = []
    undersized: list[dict[str, object]] = []
    outside: list[dict[str, object]] = []
    for artist in fig.findobj(mpl.text.Text):
        if not artist.get_visible() or not artist.get_text().strip():
            continue
        size = float(artist.get_fontsize())
        bbox = artist.get_window_extent(renderer=renderer)
        record = {
            "text": artist.get_text(),
            "font_pt": size,
            "bbox_px": [float(bbox.x0), float(bbox.y0), float(bbox.x1), float(bbox.y1)],
        }
        texts.append(record)
        if size + 1e-8 < minimum_font_pt:
            undersized.append(record)
        tolerance = 3.0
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
    return {
        "canvas_inches": [float(fig.get_figwidth()), float(fig.get_figheight())],
        "minimum_text_pt": min(record["font_pt"] for record in texts),
        "text_items_checked": len(texts),
        "text_outside_canvas": len(outside),
    }


def export_figure(
    fig: plt.Figure,
    stem: str,
    minimum_font_pt: float,
    source_paths: Iterable[Path],
    limitations: list[str],
) -> dict[str, object]:
    FIGURES.mkdir(parents=True, exist_ok=True)
    qa = verify_figure(fig, minimum_font_pt)
    outputs = {
        "pdf": FIGURES / f"{stem}.pdf",
        "svg": FIGURES / f"{stem}.svg",
        "png": FIGURES / f"{stem}.png",
        "grayscale_png": FIGURES / f"{stem}_grayscale.png",
    }
    fig.savefig(outputs["pdf"], dpi=DPI, facecolor=WHITE)
    fig.savefig(outputs["svg"], dpi=DPI, facecolor=WHITE)
    fig.savefig(outputs["png"], dpi=DPI, facecolor=WHITE)
    with Image.open(outputs["png"]).convert("L") as gray:
        gray.save(outputs["grayscale_png"], dpi=(DPI, DPI))
    plt.close(fig)
    qa.update(
        {
            "dpi": DPI,
            "source_files": {
                str(path.relative_to(ROOT)): sha256(path) for path in source_paths
            },
            "outputs": {
                name: {"path": str(path.relative_to(ROOT)), "sha256": sha256(path)}
                for name, path in outputs.items()
            },
            "limitations": limitations,
        }
    )
    return qa


def load_cell_painting() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    contract = pd.read_csv(SOURCE / "main_fig6c_cpg0012_final_contract.csv")
    comparators = pd.read_csv(SOURCE / "main_fig6d_cpg0012_comparators.csv")
    selection = pd.read_csv(SOURCE / "main_fig2c_d_exemplar_selection.csv")
    if len(contract) != 4 or set(contract["metric"]) != {
        "False activation", "False discovery", "Positive sensitivity", "Executed value"
    }:
        raise ValueError("Cell Painting contract table is not the frozen four-endpoint table")
    if len(comparators) != 6 or comparators["method"].nunique() != 6:
        raise ValueError("Cell Painting comparator table must contain six unique rules")
    if set(selection["display_group"]) != {"active POSITIVE", "active measured NULL"}:
        raise ValueError("Cell Painting exemplar selection must contain the two frozen display groups")
    expected = {
        "False activation": (0.04626094767572423, 0.05177610588584915, 0.075),
        "False discovery": (0.346218487394958, 0.37966015430992994, 0.35),
        "Positive sensitivity": (0.05876951331496786, 0.05405366134043641, 0.05),
        "Executed value": (0.0019481901985066693, 0.0012286124772420536, 0.0),
    }
    indexed = contract.set_index("metric")
    for metric, values in expected.items():
        observed = indexed.loc[metric, ["point_estimate", "one_sided_bound", "criterion"]].to_numpy(dtype=float)
        if not np.allclose(observed, np.array(values), rtol=0, atol=1e-12):
            raise ValueError(f"Frozen Cell Painting endpoint changed: {metric}")
    return contract, comparators, selection


def cell_asset(unit: str, role: str) -> Path:
    path = ASSETS / "cell_painting_composites" / f"{unit}__{role}.png"
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def structure_asset(unit: str) -> Path:
    path = ASSETS / "compound_structures" / f"{unit}.png"
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def build_fig1() -> dict[str, object]:
    apply_style(7.8)
    _, _, selection = load_cell_painting()
    row = selection.loc[selection["display_group"].eq("active POSITIVE")].iloc[0]
    unit = str(row["unit_id"])

    fig = plt.figure(figsize=(7.2, 4.45), facecolor=WHITE)
    gs = fig.add_gridspec(
        2, 12, left=0.055, right=0.985, bottom=0.075, top=0.945,
        height_ratios=[1.35, 0.95], hspace=0.32, wspace=0.78,
    )
    axa = fig.add_subplot(gs[0, :])
    axb = fig.add_subplot(gs[1, :5])
    axc = fig.add_subplot(gs[1, 5:])

    # A — the authentic archive sequence is the visual anchor.
    axa.set_xlim(0, 1)
    axa.set_ylim(0, 1)
    axa.axis("off")
    panel_label(axa, "A", x=-0.025, y=1.01)
    axa.text(0.04, 1.015, "Assignments are fixed before held-out evidence is opened",
             transform=axa.transAxes, fontsize=10.2, fontweight="bold", ha="left", va="bottom")
    axa.text(0.04, 0.91, "available at assignment", color=NAVY, fontsize=7.8,
             fontweight="bold", ha="left", va="top")
    axa.text(0.405, 0.91, "opened only after assignment", color=TEAL, fontsize=7.8,
             fontweight="bold", ha="left", va="top")

    structure = crop_white(Image.open(structure_asset(unit)))
    structure_ax = axa.inset_axes([0.005, 0.28, 0.125, 0.43])
    structure_ax.imshow(np.asarray(structure), interpolation="lanczos")
    structure_ax.set_axis_off()
    axa.text(0.067, 0.225, "compound", fontsize=7.5, fontweight="bold", ha="center", va="top")

    xs = [0.15, 0.365, 0.58, 0.795]
    width = 0.185
    for x0, (role, label) in zip(xs, ROLES):
        image = Image.open(cell_asset(unit, role)).convert("RGB")
        child = axa.inset_axes([x0, 0.25, width, 0.48])
        child.imshow(np.asarray(image), interpolation="lanczos")
        child.set_xticks([])
        child.set_yticks([])
        for spine in child.spines.values():
            spine.set_visible(True)
            spine.set_color(MID_GRAY)
            spine.set_linewidth(0.55)
        axa.text(x0 + width / 2, 0.195, label, fontsize=7.6,
                 color=NAVY if role == "DECISION_TIME_BASE" else INK,
                 fontweight="bold" if role in {"DECISION_TIME_BASE", "HELDOUT_VERIFIER"} else "normal",
                 ha="center", va="top")
    commit_x = 0.352
    axa.plot([commit_x, commit_x], [0.15, 0.82], color=VERMILLION, linewidth=1.0,
             linestyle=(0, (3, 2)))
    axa.text(commit_x, 0.515, "assignment fixed", color=VERMILLION, fontsize=7.3,
             fontweight="bold", rotation=90, ha="center", va="center",
             bbox={"facecolor": WHITE, "edgecolor": "none", "pad": 0.7})
    axa.text(0.005, 0.015, f"{unit} · archived Cell Painting site 1 · fixed W1–W5 display transform",
             fontsize=7.3, color=GRAY, ha="left", va="bottom")
    axa.text(0.995, 0.015, "replicate roles; not a biological time course",
             fontsize=7.3, color=GRAY, ha="right", va="bottom")

    # B — concept only; no result duplication.
    axb.set_xlim(0, 1)
    axb.set_ylim(0, 1)
    axb.axis("off")
    panel_label(axb, "B", x=-0.06, y=1.02)
    axb.text(0.03, 1.02, "Two questions, one frozen assignment", fontsize=9.2,
             fontweight="bold", ha="left", va="bottom")
    rounded_box(axb, (0.03, 0.56), 0.40, 0.29, "VALUE", "Which rule has\nthe largest benefit?", GOLD, PALE_GOLD)
    rounded_box(axb, (0.56, 0.56), 0.40, 0.29, "EVIDENCE", "Is replacement of\n$K_0$ supported?", TEAL, PALE_TEAL)
    draw_arrow(axb, (0.44, 0.705), (0.55, 0.705), GRAY)
    rounded_box(axb, (0.205, 0.08), 0.59, 0.27, "EXECUTION", "Authorize the rule, or retain $K_0$", NAVY, PALE_BLUE)
    draw_arrow(axb, (0.765, 0.55), (0.60, 0.36), GRAY)

    # C — the three empirical operating states, without endpoint numbers.
    axc.set_xlim(0, 1)
    axc.set_ylim(0, 1)
    axc.axis("off")
    panel_label(axc, "C", x=-0.045, y=1.02)
    axc.text(0.02, 1.02, "Evidence resolves distinct operating states", fontsize=9.2,
             fontweight="bold", ha="left", va="bottom")
    boxes = [
        (0.02, "Sparse candidate", "Promising subset;\njoint evidence incomplete", TEAL, PALE_TEAL),
        (0.345, "Broad acquisition", "Positive value;\nmost units acquired", GOLD, PALE_GOLD),
        (0.67, "Fallback", "No supported change\nfrom the fixed plan", NAVY, PALE_BLUE),
    ]
    for x0, title, body, edge, face in boxes:
        rounded_box(axc, (x0, 0.18), 0.295, 0.58, title, body, edge, face, 7.9, 7.3)

    sources = [
        SOURCE / "main_fig2c_d_exemplar_selection.csv",
        SOURCE / "main_fig2c_d_role_map.csv",
        SOURCE / "main_fig2c_d_display_transform.json",
        structure_asset(unit),
        *[cell_asset(unit, role) for role, _ in ROLES],
    ]
    return export_figure(
        fig,
        "fig1_framework",
        7.2,
        sources,
        [
            "The displayed Cell Painting example is a deterministic post-lock visualization, not an inferential sample.",
            "The model consumed derived profiles rather than the displayed RGB composites.",
            "Physical pixel calibration was not established; no scale bar is asserted.",
        ],
    )


def draw_risk_value_scatter(ax: plt.Axes, comparators: pd.DataFrame) -> None:
    display = {
        "Always fallback": ("Fallback", GRAY, "x"),
        "Forced activation": ("Forced", VERMILLION, "^"),
        "Simple uncertainty": ("Uncertainty", BLUE, "s"),
        "Expected net benefit": ("ENB", GOLD, "D"),
        "Risk-only gate": ("Risk-only", NAVY, "P"),
        "Opal final gate": ("OPAL", TEAL, "o"),
    }
    max_wells = float(comparators["additional_wells_authorized"].max())
    ax.axvspan(0, 7.5, color=PALE_TEAL, alpha=0.95, zorder=0)
    ax.axvline(7.5, color=TEAL, linewidth=1.0, linestyle=(0, (3, 2)), zorder=1)
    ax.axhline(0, color=MID_GRAY, linewidth=0.75, zorder=1)
    points: dict[str, tuple[float, float]] = {}
    for row in comparators.itertuples():
        name, color, marker = display[row.method]
        x = 100 * float(row.false_activation_95_ucb)
        y = 1000 * float(row.executed_value_95_bca_lcb)
        points[name] = (x, y)
        if marker == "x":
            ax.scatter(x, y, s=46, marker=marker, color=color, linewidth=1.25, zorder=4)
        else:
            size = 52 + 185 * float(row.additional_wells_authorized) / max_wells
            ax.scatter(x, y, s=size, marker=marker, color=color, edgecolor=WHITE,
                       linewidth=0.65, zorder=4)

    labels = {
        "Fallback": (1.6, 0.58, "Fallback", "left"),
        "OPAL": (13.0, 2.35, "OPAL · 1,190 wells\nFA UCB 5.18% · value LCB 1.23", "left"),
        "Risk-only": (31.5, 8.65, "Risk-only", "right"),
        "Uncertainty": (80.0, 12.25, "Uncertainty", "right"),
        "ENB": (75.0, 16.35, "ENB · 21,630 wells\nFA UCB 97.14% · value LCB 14.83", "right"),
        "Forced": (100.0, 3.18, "Forced", "right"),
    }
    for name, (tx, ty, label, ha) in labels.items():
        px, py = points[name]
        color = display[[key for key, value in display.items() if value[0] == name][0]][1]
        ax.annotate(
            label,
            xy=(px, py),
            xytext=(tx, ty),
            ha=ha,
            # Keep the high-value ENB annotation inside the plot rather than
            # letting its two lines rise into the compact panel title.
            va="top" if name == "ENB" else "bottom",
            fontsize=7.4,
            color=color if name in {"OPAL", "ENB"} else INK,
            fontweight="bold" if name in {"OPAL", "ENB"} else "normal",
            linespacing=1.04,
            arrowprops={"arrowstyle": "-", "color": color, "lw": 0.65, "shrinkA": 2, "shrinkB": 3},
        )
    ax.text(7.15, 16.25, "7.5% limit", color=TEAL, fontsize=7.3,
            fontweight="bold", ha="right", va="top")
    ax.text(0.99, 0.035, "marker area scales with added wells", transform=ax.transAxes,
            color=GRAY, fontsize=7.3, ha="right", va="bottom")
    ax.set_xlim(-1.5, 104)
    ax.set_ylim(-0.65, 16.9)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_yticks([0, 5, 10, 15])
    ax.set_xlabel("False-activation one-sided 95% UCB (%)")
    ax.set_ylabel("Executed-value 95% BCa LCB (×10$^{-3}$)")
    ax.set_title("Value and risk select different rules", loc="left", pad=3)
    clean(ax, "both")


def draw_contract_mini(ax: plt.Axes, row: pd.Series, panel_first: bool = False) -> None:
    metric = str(row.name)
    point = float(row["point_estimate"])
    bound = float(row["one_sided_bound"])
    criterion = float(row["criterion"])
    status = str(row["status"])
    color = TEAL if status == "pass" else VERMILLION
    definitions = {
        "False activation": (0.0, 0.085, 100.0, "FA", "UCB 5.18% ≤ 7.50%"),
        "False discovery": (0.30, 0.40, 100.0, "FDP", "UCB 37.97% > 35.00%"),
        "Positive sensitivity": (0.0, 0.07, 100.0, "Sensitivity", "LCB 5.41% ≥ 5.00%"),
        "Executed value": (-0.0002, 0.0022, 1000.0, "Value", "BCa LCB 1.229 > 0"),
    }
    low, high, scale, title, summary = definitions[metric]
    ax.hlines(0, low, high, color=LIGHT_GRAY, linewidth=2.0, zorder=1)
    ax.hlines(0, point, bound, color=color, linewidth=2.4, zorder=2)
    ax.scatter(point, 0, s=35, color=color, edgecolor=WHITE, linewidth=0.55, zorder=3)
    ax.scatter(bound, 0, s=46, marker="^" if str(row["direction"]) == "upper" else "v",
               color=color, edgecolor=WHITE, linewidth=0.55, zorder=3)
    ax.vlines(criterion, -0.24, 0.18, color=INK, linewidth=1.15, zorder=3)
    ax.set_xlim(low, high)
    ax.set_ylim(-0.60, 0.60)
    ax.set_yticks([])
    ax.set_xticks([low, high])
    if scale == 100:
        labels = [f"{100*low:g}%", f"{100*high:g}%"]
    else:
        labels = [f"{1000*low:g}", f"{1000*high:g}"]
    ax.set_xticklabels(labels, fontsize=7.2, color=GRAY)
    ax.tick_params(axis="x", length=0, pad=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(title, loc="left", fontsize=8.0, color=color, fontweight="bold", pad=2)
    ax.text(0.5, -0.50, summary, transform=ax.transAxes, ha="center", va="top",
            color=color, fontsize=7.2, fontweight="bold" if status != "pass" else "normal")
    if panel_first:
        panel_label(ax, "B", x=-0.24, y=1.08, size=10.5)


def draw_contract_stack(ax: plt.Axes, contract: pd.DataFrame) -> None:
    """Draw four native-scale endpoint forests in one compact panel."""
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    panel_label(ax, "B", x=-0.075, y=1.025, size=10.5)
    ax.text(0.02, 1.025, "Joint evidence retains $K_0$", fontsize=9.0,
            fontweight="bold", ha="left", va="bottom")
    ax.text(0.99, 0.94, "● point   ▲/▼ bound   | criterion", fontsize=7.2,
            color=GRAY, ha="right", va="top")

    definitions = {
        "False activation": (0.0, 0.085, "FA", "UCB 5.18% ≤ 7.50%"),
        "False discovery": (0.30, 0.40, "FDP", "UCB 37.97% > 35.00%"),
        "Positive sensitivity": (0.0, 0.07, "Sensitivity", "LCB 5.41% ≥ 5.00%"),
        "Executed value": (-0.0002, 0.0022, "Value", "BCa LCB 1.229 > 0"),
    }
    indexed = contract.set_index("metric")
    rows = ["False activation", "False discovery", "Positive sensitivity", "Executed value"]
    y_positions = [0.76, 0.55, 0.34, 0.13]
    track_left, track_right = 0.08, 0.94
    for metric, yy in zip(rows, y_positions):
        row = indexed.loc[metric]
        low, high, label, summary = definitions[metric]
        point = float(row["point_estimate"])
        bound = float(row["one_sided_bound"])
        criterion = float(row["criterion"])
        color = TEAL if str(row["status"]) == "pass" else VERMILLION

        def xpos(value: float) -> float:
            return track_left + (value - low) / (high - low) * (track_right - track_left)

        point_x = xpos(point)
        bound_x = xpos(bound)
        criterion_x = xpos(criterion)
        ax.text(track_left, yy + 0.075, label, fontsize=7.6, color=color,
                fontweight="bold", ha="left", va="bottom")
        ax.text(track_right, yy + 0.075, summary, fontsize=7.2, color=color,
                fontweight="bold" if metric == "False discovery" else "normal",
                ha="right", va="bottom")
        ax.plot([track_left, track_right], [yy, yy], color=LIGHT_GRAY, linewidth=1.8, zorder=1)
        ax.plot([point_x, bound_x], [yy, yy], color=color, linewidth=2.2, zorder=2)
        ax.scatter(point_x, yy, s=32, color=color, edgecolor=WHITE, linewidth=0.5, zorder=3)
        ax.scatter(bound_x, yy, s=42, marker="^" if str(row["direction"]) == "upper" else "v",
                   color=color, edgecolor=WHITE, linewidth=0.5, zorder=3)
        ax.plot([criterion_x, criterion_x], [yy - 0.035, yy + 0.035], color=INK,
                linewidth=1.05, zorder=3)
        if metric == "Executed value":
            endpoints = ("−0.2", "2.2")
        else:
            endpoints = (f"{100 * low:g}%", f"{100 * high:g}%")
        ax.text(track_left, yy - 0.052, endpoints[0], fontsize=7.2, color=GRAY,
                ha="left", va="top")
        ax.text(track_right, yy - 0.052, endpoints[1], fontsize=7.2, color=GRAY,
                ha="right", va="top")


def draw_cell_image_row(ax: plt.Axes, selection: pd.DataFrame, group: str, label: str) -> list[Path]:
    row = selection.loc[selection["display_group"].eq(group)].iloc[0]
    unit = str(row["unit_id"])
    color = TEAL if group == "active POSITIVE" else VERMILLION
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    panel_label(ax, label, x=-0.055, y=0.985, size=10.5)
    title = "Active POSITIVE example" if group == "active POSITIVE" else "Active measured-NULL example"
    ax.text(0.0, 0.98, title, fontsize=9.0, fontweight="bold", ha="left", va="top")
    ax.text(0.995, 0.98, f"{unit} · gain {float(row['gain']):+.3f}", fontsize=7.5,
            fontweight="bold", color=color, ha="right", va="top")

    structure = crop_white(Image.open(structure_asset(unit)), pad=5)
    structure_ax = ax.inset_axes([0.002, 0.15, 0.185, 0.64])
    structure_ax.imshow(np.asarray(structure), interpolation="lanczos")
    structure_ax.set_axis_off()
    ax.text(0.095, 0.84, "structure", fontsize=7.4, ha="center", va="bottom")

    x_positions = [0.205, 0.407, 0.609, 0.811]
    used = [structure_asset(unit)]
    for x0, (role, role_label) in zip(x_positions, ROLES):
        path = cell_asset(unit, role)
        used.append(path)
        child = ax.inset_axes([x0, 0.06, 0.185, 0.72])
        child.imshow(np.asarray(Image.open(path).convert("RGB")), interpolation="lanczos")
        child.set_xticks([])
        child.set_yticks([])
        for spine in child.spines.values():
            spine.set_visible(True)
            spine.set_color(MID_GRAY)
            spine.set_linewidth(0.55)
        ax.text(x0 + 0.0925, 0.84, role_label, fontsize=7.4,
                fontweight="bold" if role in {"DECISION_TIME_BASE", "HELDOUT_VERIFIER"} else "normal",
                color=NAVY if role == "DECISION_TIME_BASE" else INK,
                ha="center", va="bottom")
    ax.text(0.995, 0.005, "archived site 1 · identical fixed W1–W5 display transform",
            fontsize=7.2, color=GRAY, ha="right", va="bottom")
    return used


def build_fig2() -> dict[str, object]:
    apply_style(7.7)
    contract, comparators, selection = load_cell_painting()
    fig = plt.figure(figsize=(7.2, 6.45), facecolor=WHITE)
    outer = fig.add_gridspec(
        3, 1, left=0.065, right=0.985, bottom=0.045, top=0.955,
        height_ratios=[1.55, 1.0, 1.0], hspace=0.38,
    )
    top = outer[0, 0].subgridspec(1, 2, width_ratios=[1.52, 1.0], wspace=0.33)
    axa = fig.add_subplot(top[0, 0])
    draw_risk_value_scatter(axa, comparators)
    panel_label(axa, "A", x=-0.105, y=1.025, size=10.5)
    axb = fig.add_subplot(top[0, 1])
    draw_contract_stack(axb, contract)

    axc = fig.add_subplot(outer[1, 0])
    axd = fig.add_subplot(outer[2, 0])
    used_c = draw_cell_image_row(axc, selection, "active POSITIVE", "C")
    used_d = draw_cell_image_row(axd, selection, "active measured NULL", "D")

    sources = [
        SOURCE / "main_fig6c_cpg0012_final_contract.csv",
        SOURCE / "main_fig6d_cpg0012_comparators.csv",
        SOURCE / "main_fig2c_d_exemplar_selection.csv",
        SOURCE / "main_fig2c_d_role_map.csv",
        SOURCE / "main_fig2c_d_raw_asset_manifest.csv",
        SOURCE / "main_fig2c_d_display_transform.json",
        *used_c,
        *used_d,
    ]
    return export_figure(
        fig,
        "fig2_cell_painting",
        7.2,
        sources,
        [
            "The microscopy examples were deterministically selected post-lock within outcome groups and are illustrative, not inferential samples.",
            "The model consumed derived profiles, not the RGB composites.",
            "Only archived site 1 is displayed under one fixed channel transform.",
            "No scale bar is shown because physical pixel calibration was not established.",
        ],
    )


def load_external() -> tuple[pd.DataFrame, dict, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    calibration = pd.read_csv(SOURCE / "lincs_calibration_candidates_publication.csv")
    aggregate = json.loads((SOURCE / "lincs_partition_aggregates_publication.json").read_text(encoding="utf-8"))
    ctrp = pd.read_csv(SOURCE / "extended_data_fig7b_score_headroom.csv")
    dose = pd.read_csv(SOURCE / "extended_data_fig7b_ncih1563_measured_dose_response.csv")
    structures = pd.read_csv(SOURCE / "extended_data_fig7a_frozen_compound_structures.csv")
    if len(calibration) != 29 or set(calibration["threshold_index_zero_based"]) != set(range(29)):
        raise ValueError("LINCS calibration table must contain the 29 ordered candidates")
    if aggregate["design"]["complete_episodes"] != 4049 or aggregate["design"]["components"] != 105:
        raise ValueError("LINCS design counts changed")
    if aggregate["design"]["component_split"] != {"LEARN": 42, "CALIBRATION": 21, "CERTIFICATION": 21, "FINAL": 21}:
        raise ValueError("LINCS component-disjoint split changed")
    if len(ctrp) != 254 or int(ctrp["active"].astype(bool).sum()) != 0:
        raise ValueError("CTRP locked table must contain 254 fallback families")
    if dose["family_id"].nunique() != 1 or int(dose["family_id"].iloc[0]) != 155421:
        raise ValueError("CTRP dose-response source is not the locked NCIH1563 exemplar")
    if set(dose["cpd_name"]) != {"paclitaxel", "doxorubicin", "bortezomib", "vorinostat"}:
        raise ValueError("CTRP frozen four-compound panel changed")
    return calibration, aggregate, ctrp, dose, structures


def draw_lincs_calibration(fig: plt.Figure, spec: mpl.gridspec.SubplotSpec, calibration: pd.DataFrame) -> list[plt.Axes]:
    grid = spec.subgridspec(3, 1, hspace=0.10)
    axes = [fig.add_subplot(grid[i, 0]) for i in range(3)]
    x = calibration["threshold_index_zero_based"].to_numpy(dtype=float)
    selected_mask = np.isclose(
        calibration["frozen_threshold_value"].to_numpy(dtype=float), -0.06, rtol=0, atol=1e-12
    )
    if int(selected_mask.sum()) != 1:
        raise ValueError("LINCS selected threshold -0.06 is missing or duplicated")
    selected_index = int(calibration.loc[selected_mask, "threshold_index_zero_based"].iloc[0])
    metrics = [
        ("component_equal_activation_fraction", "Activation", (0, 1.05), [0, 0.5, 1.0]),
        ("fdp_point_estimate", "FDP point", (0, 1.05), [0, 0.45, 1.0]),
        ("aggregate_value", "Mean value", (-0.003, 0.043), [0, 0.02, 0.04]),
    ]
    for row_index, (ax, (column, ylabel, ylim, yticks)) in enumerate(zip(axes, metrics)):
        y = calibration[column].to_numpy(dtype=float)
        ax.plot(x, y, color=TEAL, linewidth=1.25, marker="o", markersize=3.0, zorder=3)
        ax.axvline(selected_index, color=GOLD, linewidth=1.1, linestyle=(0, (2, 2)), zorder=2)
        selected_value = float(y[selected_index])
        ax.scatter(selected_index, selected_value, marker="*", s=82, color=GOLD,
                   edgecolor=WHITE, linewidth=0.7, zorder=5)
        if column == "fdp_point_estimate":
            ax.axhline(0.45, color=VERMILLION, linewidth=0.9, linestyle="--", zorder=1)
            ax.text(28.25, 0.465, "0.45 point criterion", color=VERMILLION,
                    fontsize=7.3, ha="right", va="bottom")
        if column == "aggregate_value":
            ax.axhline(0, color=MID_GRAY, linewidth=0.8, linestyle="--")
        ax.set_xlim(-0.6, 28.6)
        ax.set_ylim(*ylim)
        ax.set_yticks(yticks)
        ax.set_ylabel(ylabel, labelpad=2)
        ax.grid(axis="y", color=LIGHT_GRAY, linewidth=0.45, alpha=0.75)
        ax.set_axisbelow(True)
        if row_index < 2:
            ax.tick_params(labelbottom=False)
            ax.spines["bottom"].set_visible(False)
        else:
            ticks = [0, 4, 8, 11, 14, 18, 22, 28]
            thresholds = calibration.set_index("threshold_index_zero_based")["frozen_threshold_value"]
            ax.set_xticks(ticks, [f"{thresholds.loc[i]:g}" for i in ticks])
            ax.set_xlabel(r"Ordered candidate (tick labels show frozen $\tau$)", labelpad=2)
    axes[0].set_title("LINCS–LJP calibration spans acquisition regimes", loc="left", pad=3)
    axes[0].text(0.0, 1.17, "105 components · 4,049 episodes · 42/21/21/21 component-disjoint split",
                 transform=axes[0].transAxes, color=GRAY, fontsize=7.4, ha="left", va="bottom")
    axes[0].text(selected_index + 0.7, 0.72, r"selected $\tau=-0.06$" "\n94.1% activation",
                 fontsize=7.3, color=GOLD, fontweight="bold", ha="left", va="center")
    axes[1].text(selected_index + 0.7, 0.36, "FDP 0.427", fontsize=7.3,
                 color=GOLD, fontweight="bold")
    axes[2].text(selected_index + 0.7, 0.0375, "value 0.037", fontsize=7.3,
                 color=GOLD, fontweight="bold")
    panel_label(axes[0], "A", x=-0.13, y=1.05, size=11.0)
    return axes


def draw_lincs_summary(fig: plt.Figure, spec: mpl.gridspec.SubplotSpec, aggregate: dict) -> list[plt.Axes]:
    grid = spec.subgridspec(2, 1, hspace=0.52)
    ax_fdp = fig.add_subplot(grid[0, 0])
    ax_value = fig.add_subplot(grid[1, 0])
    certification = aggregate["certification"]
    final = aggregate["final"]
    labels = ["Certification", "Final"]
    y = np.array([1, 0])
    colors = [TEAL, NAVY]

    # FDP: point and uncertainty UCB are both explicit.
    points = np.array([certification["fdp_point_estimate"], final["fdp_point_estimate"]])
    ucbs = np.array([certification["fdp_ucb_95_uncertainty_only"], final["fdp_ucb_95_uncertainty_only"]])
    for yy, point, ucb, color in zip(y, points, ucbs, colors):
        ax_fdp.hlines(yy, point, ucb, color=MID_GRAY, linewidth=1.8, zorder=1)
        ax_fdp.scatter(point, yy, s=50, color=color, edgecolor=WHITE, linewidth=0.65, zorder=3)
        ax_fdp.scatter(ucb, yy, s=50, marker="D", facecolor=WHITE, edgecolor=color,
                       linewidth=1.1, zorder=3)
        ax_fdp.text(point, yy - 0.22, f"point {point:.3f}", color=color, fontsize=7.3,
                    fontweight="bold", ha="center", va="top")
        ax_fdp.text(ucb, yy + 0.18, f"UCB {ucb:.3f}", color=color, fontsize=7.3,
                    ha="center", va="bottom")
    ax_fdp.axvline(0.45, color=VERMILLION, linewidth=1.0, linestyle="--")
    ax_fdp.text(0.455, 1.40, "0.45 point criterion", color=VERMILLION,
                fontsize=7.3, ha="left", va="bottom")
    ax_fdp.set_xlim(0.30, 0.70)
    ax_fdp.set_ylim(-0.55, 1.55)
    ax_fdp.set_yticks(y, labels)
    ax_fdp.set_xlabel("Component-equal FDP")
    ax_fdp.set_title("LINCS certification and final evidence", loc="left", pad=3)
    clean(ax_fdp, "x")
    panel_label(ax_fdp, "B", x=-0.25, y=1.05, size=11.0)

    # Value: the negative LCB is deliberately shown on the same native scale.
    means = np.array([certification["value_mean"], final["value_mean"]])
    lcbs = np.array([certification["value_lcb_95_uncertainty_only"], final["value_lcb_95_uncertainty_only"]])
    lows = np.array([
        certification["technical"]["leave_one_group_out_value_min"],
        final["technical"]["leave_one_group_out_value_min"],
    ])
    highs = np.array([
        certification["technical"]["leave_one_group_out_value_max"],
        final["technical"]["leave_one_group_out_value_max"],
    ])
    for yy, mean, lcb, low, high, color in zip(y, means, lcbs, lows, highs, colors):
        ax_value.hlines(yy, lcb, mean, color=MID_GRAY, linewidth=1.8, zorder=1)
        ax_value.scatter(lcb, yy, s=50, marker="D", facecolor=WHITE, edgecolor=color,
                         linewidth=1.1, zorder=3)
        ax_value.scatter(mean, yy, s=50, color=color, edgecolor=WHITE, linewidth=0.65, zorder=3)
        ax_value.text(lcb, yy + 0.17, f"95% LCB {lcb:.3f}", color=color, fontsize=7.3,
                      ha="left", va="bottom")
        ax_value.text(mean, yy - 0.21, f"mean {mean:.3f}", color=color, fontsize=7.3,
                      fontweight="bold", ha="right", va="top")
        ax_value.text(0.02, 0.62 if yy == 1 else 0.08,
                      f"leave-one-group-out {low:.3f}–{high:.3f}",
                      transform=ax_value.transAxes, color=GRAY, fontsize=7.2,
                      ha="left", va="center")
    ax_value.axvline(0, color=VERMILLION, linewidth=1.0, linestyle="--")
    ax_value.text(0.98, 0.98, "point criterion: mean > 0", transform=ax_value.transAxes,
                  color=VERMILLION, fontsize=7.3, ha="right", va="top")
    ax_value.set_xlim(-1.10, 0.08)
    ax_value.set_ylim(-0.55, 1.55)
    ax_value.set_xticks([-1.0, -0.5, 0.0])
    ax_value.set_yticks(y, labels)
    ax_value.set_xlabel("Component-equal net value")
    ax_value.set_title("Positive means coexist with\nbroad uncertainty", loc="left", pad=3)
    clean(ax_value, "x")
    return [ax_fdp, ax_value]


def draw_ctrp_scatter(ax: plt.Axes, ctrp: pd.DataFrame) -> None:
    strata = ctrp["truth_stratum_evaluation_only"].fillna("NULL")
    styles = {
        "NULL": (MID_GRAY, "o", 17),
        "AMBIGUOUS": (GOLD, "D", 34),
        "POSITIVE": (TEAL, "^", 40),
    }
    for stratum in ["NULL", "AMBIGUOUS", "POSITIVE"]:
        mask = strata.eq(stratum)
        color, marker, size = styles[stratum]
        ax.scatter(
            ctrp.loc[mask, "score"], ctrp.loc[mask, "oracle_headroom"],
            s=size, marker=marker, color=color, alpha=0.75 if stratum == "NULL" else 0.92,
            edgecolor=WHITE if stratum != "NULL" else "none", linewidth=0.45,
            label=f"{stratum} (n={int(mask.sum())})", zorder=2 if stratum == "NULL" else 4,
        )
    exemplar = ctrp.loc[ctrp["family_id"].eq(155421)].iloc[0]
    ax.scatter(float(exemplar["score"]), float(exemplar["oracle_headroom"]), s=88,
               marker="o", facecolor="none", edgecolor=VERMILLION, linewidth=1.2, zorder=5)
    ax.annotate("NCIH1563\nshown in D", xy=(float(exemplar["score"]), float(exemplar["oracle_headroom"])),
                xytext=(0.052, 0.205), fontsize=7.4, color=VERMILLION, ha="left", va="center",
                arrowprops={"arrowstyle": "-", "color": VERMILLION, "lw": 0.7})
    ax.axvline(0.5, color=VERMILLION, linewidth=1.0, linestyle="--")
    ax.text(0.495, 0.49, r"$\tau=0.5$", color=VERMILLION, fontsize=7.4,
            ha="right", va="top", rotation=90)
    ax.text(0.99, 0.04, f"max score {ctrp['score'].max():.3f} < 0.5 · 0/254 active",
            transform=ax.transAxes, color=NAVY, fontsize=7.5, fontweight="bold",
            ha="right", va="bottom")
    ax.set_xlim(-0.01, 0.53)
    ax.set_ylim(-0.025, 0.54)
    ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ax.set_xlabel("Frozen observable-only score")
    ax.set_ylabel("Measured full-state opportunity")
    ax.set_title("CTRP score misses measured target opportunity", loc="left", pad=3)
    ax.legend(loc="upper center", bbox_to_anchor=(0.52, 1.00), ncol=3,
              frameon=False, handletextpad=0.35, columnspacing=0.9, fontsize=7.2)
    clean(ax, "both")
    panel_label(ax, "C", x=-0.13, y=1.04, size=11.0)


def draw_ctrp_dose(
    fig: plt.Figure,
    spec: mpl.gridspec.SubplotSpec,
    dose: pd.DataFrame,
    structures: pd.DataFrame,
) -> list[plt.Axes]:
    grid = spec.subgridspec(2, 1, height_ratios=[0.62, 1.35], hspace=0.22)
    ax_structure = fig.add_subplot(grid[0, 0])
    ax_dose = fig.add_subplot(grid[1, 0])
    compound = "doxorubicin"
    structure_row = structures.loc[structures["cpd_name"].eq(compound)].iloc[0]
    molecule = Chem.MolFromSmiles(str(structure_row["cpd_smiles"]))
    if molecule is None:
        raise ValueError("Frozen doxorubicin SMILES could not be parsed")
    rendered = crop_white(Draw.MolToImage(molecule, size=(900, 440), kekulize=True), pad=6)
    ax_structure.set_axis_off()
    panel_label(ax_structure, "D", x=-0.14, y=1.00, size=11.0)
    ax_structure.text(0.02, 0.98, "CTRP measured response", transform=ax_structure.transAxes,
                      fontsize=9.2, fontweight="bold", ha="left", va="top")
    molecule_ax = ax_structure.inset_axes([0.46, 0.02, 0.52, 0.82])
    molecule_ax.imshow(np.asarray(rendered), interpolation="lanczos")
    molecule_ax.set_axis_off()
    ax_structure.text(0.02, 0.38, "doxorubicin\nstructure",
                      transform=ax_structure.transAxes, fontsize=7.3, color=GRAY,
                      ha="left", va="center", linespacing=1.05)

    curve = dose.loc[dose["cpd_name"].eq(compound)].sort_values("cpd_conc_umol")
    auc = float(curve["normalized_auc"].iloc[0])
    ax_dose.axhline(1.0, color=MID_GRAY, linewidth=0.8, linestyle="--")
    ax_dose.plot(curve["cpd_conc_umol"], curve["cpd_avg_pv"], color=VERMILLION,
                 linewidth=1.5, marker="o", markersize=3.8, markeredgecolor=WHITE,
                 markeredgewidth=0.45)
    ax_dose.set_xscale("log")
    ax_dose.set_xlim(0.0015, 100)
    ax_dose.set_xticks([0.002, 0.01, 0.1, 1, 10, 100],
                       ["0.002", "0.01", "0.1", "1", "10", "100"])
    ax_dose.set_ylim(0, 1.12)
    ax_dose.set_xlabel("Measured concentration (µM)")
    ax_dose.set_ylabel("Weighted viability")
    ax_dose.set_title(f"NCIH1563 · 16 concentrations · AUC {auc:.2f}",
                      loc="left", fontsize=7.8, pad=3)
    ax_dose.text(0.99, 0.05, "points measured; line guides the eye", transform=ax_dose.transAxes,
                 fontsize=7.2, color=GRAY, ha="right", va="bottom")
    clean(ax_dose, "both")
    return [ax_structure, ax_dose]


def build_fig7() -> dict[str, object]:
    apply_style(7.8)
    calibration, aggregate, ctrp, dose, structures = load_external()
    fig = plt.figure(figsize=(7.2, 7.0), facecolor=WHITE)
    outer = fig.add_gridspec(
        2, 2, left=0.075, right=0.985, bottom=0.075, top=0.94,
        width_ratios=[1.28, 1.0], height_ratios=[1.20, 1.0],
        wspace=0.36, hspace=0.40,
    )
    draw_lincs_calibration(fig, outer[0, 0], calibration)
    draw_lincs_summary(fig, outer[0, 1], aggregate)
    axc = fig.add_subplot(outer[1, 0])
    draw_ctrp_scatter(axc, ctrp)
    draw_ctrp_dose(fig, outer[1, 1], dose, structures)

    sources = [
        SOURCE / "lincs_calibration_candidates_publication.csv",
        SOURCE / "lincs_partition_aggregates_publication.json",
        SOURCE / "extended_data_fig7b_score_headroom.csv",
        SOURCE / "extended_data_fig7b_dose_response_exemplar_selection.csv",
        SOURCE / "extended_data_fig7b_ncih1563_measured_dose_response.csv",
        SOURCE / "extended_data_fig7a_frozen_compound_structures.csv",
    ]
    return export_figure(
        fig,
        "fig7_external_regimes",
        7.2,
        sources,
        [
            "LINCS acceptance used FDP and value point criteria; the plotted UCB and LCB are uncertainty summaries rather than acceptance statistics.",
            "LINCS selected every final episode, supporting broad acquisition rather than selective savings.",
            "Leave-one-observed-group-out ranges do not establish transport to unobserved cell lines or batches.",
            "CTRP truth strata and measured opportunity are evaluation-only annotations; the frozen score used observable metadata.",
            "The NCIH1563 dose-response exemplar was selected by the staged deterministic median-headroom rule.",
        ],
    )


def main() -> None:
    records = {
        "build_script": str(Path(__file__).relative_to(ROOT)),
        "build_script_sha256": sha256(Path(__file__)),
        "backend": "Python/matplotlib with RDKit structure rendering",
        "data_changes": "none",
        "figures": {
            "fig1_framework": build_fig1(),
            "fig2_cell_painting": build_fig2(),
            "fig7_external_regimes": build_fig7(),
        },
    }
    record_path = FIGURES / "redesigned_main_figures_build_record.json"
    record_path.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "PASS", "record": str(record_path), "figures": list(records["figures"])}, indent=2))


if __name__ == "__main__":
    main()
