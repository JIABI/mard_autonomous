#!/usr/bin/env python3
"""Shared visual grammar and export QA for the six-figure SA system.

Colour encodes scientific meaning rather than series identity.  Every main
figure uses the same 7.20 x 6.45 inch page, Type-42 fonts, direct labels and
source-bound export metadata.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Iterable

import matplotlib as mpl
import matplotlib.pyplot as plt
from PIL import Image


WIDTH_IN = 7.20
HEIGHT_IN = 6.45
DPI = 600
MINIMUM_FONT_PT = 7.0

WHITE = "#FFFFFF"
SURFACE = "#FCFCFB"
INK = "#16201E"
SECONDARY = "#4A5653"
GRID = "#D5DBD8"
PANEL = "#F5F7F6"

AUTHORIZED = "#00846B"
WITHHELD = "#A87508"
FALLBACK = "#2E6DB8"

# Outcome/polarity colours are deliberately disjoint from the three
# archive-decision colours above.  This keeps, for example, a POSITIVE truth
# label from silently acquiring the blue used for CTRP fallback.
POSITIVE = "#7A5195"
NEUTRAL = "#D5DBD8"
NEGATIVE = "#C0492F"
CRITERION = "#B3261E"
COMPARATOR = "#8B948F"

# Cross-figure semantic colours.  Archive-state colours above answer “what
# decision was reached?”, whereas these colours answer “what measured truth
# stratum is this?”  Keeping the two vocabularies explicit prevents a colour
# from silently changing meaning between the Cell Painting and CTRP figures.
TRUTH_NULL = "#687370"
TRUTH_AMBIGUOUS = "#1F1F1F"
PROVENANCE = "#00846B"

PALE_AUTHORIZED = "#E7F3F0"
PALE_WITHHELD = "#F7F0DE"
PALE_FALLBACK = "#EAF0F8"
PALE_NEGATIVE = "#F8ECE8"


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
            # Use one installed family for prose and math.  Explicitly routing
            # mathtext through Arial prevents Matplotlib from embedding its
            # default DejaVu math font for minus, multiplication and Greek
            # glyphs in otherwise Arial figures.
            "font.sans-serif": ["Arial"],
            "mathtext.fontset": "custom",
            "mathtext.rm": "Arial",
            "mathtext.it": "Arial:italic",
            "mathtext.bf": "Arial:bold",
            "mathtext.default": "regular",
            "font.size": 7.2,
            "axes.titlesize": 8.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 7.4,
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 7.0,
            "legend.fontsize": 7.0,
            "axes.linewidth": 0.68,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "text.color": INK,
            "xtick.major.size": 2.6,
            "ytick.major.size": 2.6,
            "xtick.major.width": 0.62,
            "ytick.major.width": 0.62,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.facecolor": WHITE,
            "savefig.edgecolor": WHITE,
            "savefig.transparent": False,
        }
    )


def panel_label(ax: plt.Axes, label: str, *, x: float = -0.095, y: float = 1.025) -> None:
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


def provenance_tag(fig: plt.Figure, label: str, colour: str) -> None:
    """Place one consistent evidence-source tag in reserved top margin."""
    fig.add_artist(
        plt.Line2D(
            [0.765, 0.785],
            [0.978, 0.978],
            transform=fig.transFigure,
            color=colour,
            linewidth=4.0,
            solid_capstyle="butt",
        )
    )
    fig.text(
        0.795,
        0.978,
        label.upper(),
        fontsize=7.0,
        fontweight="bold",
        color=SECONDARY,
        ha="left",
        va="center",
    )


def clean_axis(ax: plt.Axes, grid: str | None = None) -> None:
    ax.set_facecolor(SURFACE)
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=0.45, alpha=0.78)
        ax.set_axisbelow(True)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK)
        ax.spines[side].set_linewidth(0.68)


def card_axis(ax: plt.Axes, grid: str | None = None) -> None:
    ax.set_facecolor(PANEL)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_color(GRID if side in {"top", "right"} else INK)
        ax.spines[side].set_linewidth(0.62)
    if grid:
        ax.grid(axis=grid, color=WHITE, linewidth=0.62, alpha=0.95)
        ax.set_axisbelow(True)


def inspect_text_geometry(fig: plt.Figure) -> dict[str, object]:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    canvas = fig.bbox
    minimum = float("inf")
    checked = 0
    undersized: list[tuple[str, float]] = []
    outside: list[str] = []
    for artist in fig.findobj(mpl.text.Text):
        if not artist.get_visible() or not artist.get_text().strip():
            continue
        checked += 1
        size = float(artist.get_fontsize())
        minimum = min(minimum, size)
        if size + 1e-9 < MINIMUM_FONT_PT:
            undersized.append((artist.get_text(), size))
        bbox = artist.get_window_extent(renderer=renderer)
        tolerance = 3.0
        if (
            bbox.x0 < canvas.x0 - tolerance
            or bbox.y0 < canvas.y0 - tolerance
            or bbox.x1 > canvas.x1 + tolerance
            or bbox.y1 > canvas.y1 + tolerance
        ):
            outside.append(artist.get_text())
    if undersized:
        raise RuntimeError(f"Text below {MINIMUM_FONT_PT} pt: {undersized}")
    if outside:
        raise RuntimeError(f"Text outside figure canvas: {outside}")
    if not math.isclose(fig.get_figwidth(), WIDTH_IN):
        raise RuntimeError("Figure width is not 7.20 in")
    if not math.isclose(fig.get_figheight(), HEIGHT_IN):
        raise RuntimeError("Figure height is not 6.45 in")
    return {
        "canvas_inches": [float(fig.get_figwidth()), float(fig.get_figheight())],
        "minimum_text_pt": minimum,
        "text_items_checked": checked,
        "text_outside_canvas": 0,
    }


def export_figure(
    fig: plt.Figure,
    *,
    root: Path,
    stem: str,
    sources: Iterable[Path],
    panel_notes: dict[str, str],
    data_counts: dict[str, int | float | str],
) -> dict[str, object]:
    figures = root / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    geometry = inspect_text_geometry(fig)
    outputs = {
        "pdf": figures / f"{stem}.pdf",
        "svg": figures / f"{stem}.svg",
        "png": figures / f"{stem}.png",
        "grayscale_png": figures / f"{stem}_grayscale.png",
    }
    fig.savefig(outputs["pdf"], dpi=DPI, facecolor=WHITE)
    fig.savefig(outputs["svg"], dpi=DPI, facecolor=WHITE)
    fig.savefig(outputs["png"], dpi=DPI, facecolor=WHITE)
    with Image.open(outputs["png"]) as colour:
        colour.convert("L").save(outputs["grayscale_png"], dpi=(DPI, DPI), optimize=True)
        pixel_size = [int(colour.width), int(colour.height)]
        raster_dpi = colour.info.get("dpi", (DPI, DPI))
    plt.close(fig)
    qa: dict[str, object] = {
        "backend": "Python/matplotlib",
        "figure": stem,
        "source_data": {
            str(path.relative_to(root)): sha256(path)
            for path in sources
        },
        "panel_notes": panel_notes,
        "data_counts": data_counts,
        "outputs": {
            key: {
                "path": str(path.relative_to(root)),
                "sha256": sha256(path),
                "bytes": path.stat().st_size,
            }
            for key, path in outputs.items()
        },
        "raster_dpi": [float(raster_dpi[0]), float(raster_dpi[1])],
        "pixel_size": pixel_size,
        **geometry,
    }
    qa_path = figures / f"{stem}_qa.json"
    qa_path.write_text(json.dumps(qa, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    qa["qa_path"] = str(qa_path.relative_to(root))
    return qa
