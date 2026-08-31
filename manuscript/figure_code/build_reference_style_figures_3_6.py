#!/usr/bin/env python3
"""Build the reference-style OPAL main Figures 3--6.

This is a presentation-only rebuild.  It reads the staged publication tables,
checks their registered record counts and key values, and changes only visual
encoding and page composition.  It does not refit, resample, or synthesize any
scientific result.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Iterable

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "figure_source_data"
FIGURES = ROOT / "figures"

WIDTH_IN = 7.20
HEIGHT_IN = 6.45
DPI = 600
MINIMUM_FONT_PT = 7.2

WHITE = "#FFFFFF"
INK = "#283038"
GRAY = "#70787D"
MID_GRAY = "#A7AFB3"
LIGHT_GRAY = "#DDE3E5"
PALE_GRAY = "#F3F5F5"
NAVY = "#315F87"
BLUE = "#6D98B5"
PALE_BLUE = "#E8F0F5"
TEAL = "#2C817D"
PALE_TEAL = "#E6F1EF"
GOLD = "#BE8A38"
PALE_GOLD = "#F7F0E2"
VERMILLION = "#B34B42"
PALE_VERMILLION = "#F6E9E6"
PURPLE = "#74658A"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def apply_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 7.6,
            "axes.titlesize": 8.8,
            "axes.titleweight": "bold",
            "axes.labelsize": 7.7,
            "xtick.labelsize": 7.2,
            "ytick.labelsize": 7.2,
            "legend.fontsize": 7.2,
            "axes.linewidth": 0.7,
            "xtick.major.width": 0.65,
            "ytick.major.width": 0.65,
            "xtick.major.size": 2.8,
            "ytick.major.size": 2.8,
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


def panel_label(ax: plt.Axes, label: str, x: float = -0.095, y: float = 1.025) -> None:
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        fontsize=10.3,
        fontweight="bold",
        ha="left",
        va="bottom",
        clip_on=False,
    )


def evidence_tag(fig: plt.Figure, label: str) -> None:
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


def card(ax: plt.Axes, grid: str | None = None) -> None:
    """Use the restrained light-gray evidence module used across Figs. 3--6."""
    ax.set_facecolor(PALE_GRAY)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_color(LIGHT_GRAY if side in {"top", "right"} else INK)
        ax.spines[side].set_linewidth(0.65)
    if grid is not None:
        ax.grid(axis=grid, color=WHITE, linewidth=0.65, alpha=0.95)
        ax.set_axisbelow(True)


def source_record(paths: Iterable[Path]) -> dict[str, str]:
    return {str(path.relative_to(ROOT)): sha256(path) for path in paths}


def inspect_text_geometry(fig: plt.Figure) -> dict[str, object]:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    canvas = fig.bbox
    minimum = float("inf")
    checked = 0
    outside: list[str] = []
    undersized: list[tuple[str, float]] = []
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
            outside.append(
                f"{artist.get_text()!r}@"
                f"({bbox.x0:.1f},{bbox.y0:.1f},{bbox.x1:.1f},{bbox.y1:.1f})"
            )
    require(not undersized, f"Text below {MINIMUM_FONT_PT} pt: {undersized}")
    require(not outside, f"Text outside figure canvas: {outside}")
    require(math.isclose(fig.get_figwidth(), WIDTH_IN), "Figure width is not 7.20 in")
    require(math.isclose(fig.get_figheight(), HEIGHT_IN), "Figure height is not 6.45 in")
    return {
        "canvas_inches": [float(fig.get_figwidth()), float(fig.get_figheight())],
        "minimum_text_pt": minimum,
        "text_items_checked": checked,
        "text_outside_canvas": 0,
    }


def export_figure(
    fig: plt.Figure,
    stem: str,
    sources: Iterable[Path],
    panel_notes: dict[str, str],
    data_counts: dict[str, int | float | str],
) -> dict[str, object]:
    FIGURES.mkdir(parents=True, exist_ok=True)
    geometry = inspect_text_geometry(fig)
    outputs = {
        "pdf": FIGURES / f"{stem}.pdf",
        "svg": FIGURES / f"{stem}.svg",
        "png": FIGURES / f"{stem}.png",
        "grayscale_png": FIGURES / f"{stem}_grayscale.png",
    }
    fig.savefig(outputs["pdf"], dpi=DPI, facecolor=WHITE)
    fig.savefig(outputs["svg"], dpi=DPI, facecolor=WHITE)
    fig.savefig(outputs["png"], dpi=DPI, facecolor=WHITE)
    with Image.open(outputs["png"]) as colour:
        colour.convert("L").save(outputs["grayscale_png"], dpi=(DPI, DPI), optimize=True)
    plt.close(fig)

    with Image.open(outputs["png"]) as raster:
        pixel_size = [int(raster.width), int(raster.height)]
        raster_dpi = raster.info.get("dpi", (DPI, DPI))
    qa: dict[str, object] = {
        "backend": "Python/matplotlib",
        "figure": stem,
        "canvas_inches": [WIDTH_IN, HEIGHT_IN],
        "final_width_mm": WIDTH_IN * 25.4,
        "raster_dpi": [float(raster_dpi[0]), float(raster_dpi[1])],
        "pixel_size": pixel_size,
        "source_data": source_record(sources),
        "panel_notes": panel_notes,
        "data_counts": data_counts,
        "exclusions": "None. Every staged observation required by the panel contract is used.",
        "simulated_data_labeling": (
            "Figures 4--6 are author-generated mechanism/simulation analyses; "
            "Figure 3 is an exact deterministic calculation."
        ),
        "outputs": {
            key: {
                "path": str(path.relative_to(ROOT)),
                "sha256": sha256(path),
                "bytes": path.stat().st_size,
            }
            for key, path in outputs.items()
        },
        **geometry,
    }
    qa_path = FIGURES / f"{stem}_qa.json"
    qa_path.write_text(json.dumps(qa, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    qa["qa_path"] = str(qa_path.relative_to(ROOT))
    return qa


def build_figure3() -> dict[str, object]:
    phase_path = SOURCE / "main_fig4a_n_alpha_phase_map.csv"
    boundary_path = SOURCE / "main_fig4b_selected_alpha_boundaries.csv"
    slice_path = SOURCE / "main_fig4c_n16_exact_slice.csv"
    phase = pd.read_csv(phase_path)
    boundary = pd.read_csv(boundary_path)
    exact_slice = pd.read_csv(slice_path).sort_values("q")

    require(len(phase) == 21_901, "Figure 3 phase map must contain 21,901 exact cells")
    require(phase["N"].nunique() == 121 and phase["alpha"].nunique() == 181, "Figure 3 phase grid changed")
    require(len(boundary) == 484, "Figure 3 boundary table must contain 484 rows")
    require(len(exact_slice) == 15 and set(exact_slice["q"]) == set(range(1, 16)), "Figure 3 N=16 slice changed")

    registered = 0.02 / 7.0
    q_slice = exact_slice["q"].to_numpy(dtype=int)
    probability = exact_slice["boundary_null_probability"].to_numpy(dtype=float)
    minimum_index = int(np.argmin(probability))
    require(int(q_slice[minimum_index]) == 11, "Figure 3 minimum q changed")
    require(math.isclose(float(probability[minimum_index]), 1.0 / 56.0, abs_tol=1e-14), "Figure 3 minimum probability changed")

    n_values = np.sort(phase["N"].unique())
    alphas = np.sort(phase["alpha"].unique())
    grid = (
        phase.pivot(index="alpha", columns="N", values="minimum_feasible_q_fraction")
        .reindex(index=alphas, columns=n_values)
        .to_numpy(dtype=float)
    )
    log_alpha = np.log10(alphas)

    fig = plt.figure(figsize=(WIDTH_IN, HEIGHT_IN), facecolor=WHITE)
    gs = fig.add_gridspec(
        2,
        12,
        left=0.085,
        right=0.925,
        bottom=0.085,
        top=0.935,
        height_ratios=[1.55, 1.0],
        hspace=0.38,
        wspace=1.28,
    )
    ax_a = fig.add_subplot(gs[0, :])
    ax_b = fig.add_subplot(gs[1, :5])
    # Keep a full grid column between the lower panels.  The previous layout
    # let panel C's vertical label enter panel B's plotting area at final size.
    ax_c = fig.add_subplot(gs[1, 6:])
    evidence_tag(fig, "EXACT CALCULATION")

    panel_label(ax_a, "A", x=-0.052)
    levels = np.array([0.03, 0.10, 0.20, 0.30, 0.45, 0.60, 0.75])
    cmap = ListedColormap(["#E5EFF1", "#CFE2E5", "#AFCFD4", "#83B5BC", "#578E99", NAVY])
    cmap.set_bad(PALE_VERMILLION)
    norm = BoundaryNorm(levels, cmap.N)
    # The contours are drawn from every exact cell; interpolation is visual only.
    field = ax_a.contourf(n_values, log_alpha, np.ma.masked_invalid(grid), levels=levels, cmap=cmap, norm=norm, antialiased=True)
    contour_levels = [0.10, 0.20, 0.30, 0.45, 0.60]
    lines = ax_a.contour(
        n_values,
        log_alpha,
        np.ma.masked_invalid(grid),
        levels=contour_levels,
        colors=WHITE,
        linewidths=0.75,
        alpha=0.95,
    )
    contour_labels = ax_a.clabel(
        lines,
        fmt=lambda value: f"q†/N={value:.2g}",
        fontsize=7.2,
        inline=True,
        inline_spacing=4,
        colors=INK,
    )
    # Exact boundary labels cross both pale and dark cells.  A small opaque
    # field makes the q†/N=0.45 label, and the other registered contours,
    # readable without changing the underlying exact landscape.
    for label in contour_labels:
        label.set_bbox(
            {
                "boxstyle": "round,pad=0.12",
                "facecolor": WHITE,
                "edgecolor": "none",
                "alpha": 0.88,
            }
        )
    feasible = phase.loc[phase["feasible"].astype(bool)]
    first_feasible = feasible.groupby("N", as_index=False)["alpha"].min()
    ax_a.plot(first_feasible["N"], np.log10(first_feasible["alpha"]), color=INK, linewidth=1.35, zorder=4)
    ax_a.fill_between(
        first_feasible["N"],
        np.log10(first_feasible["alpha"]),
        log_alpha.max(),
        color=WHITE,
        alpha=0.06,
        zorder=2,
    )
    ax_a.scatter([16], [math.log10(registered)], s=48, marker="D", color=GOLD, edgecolor=WHITE, linewidth=0.8, zorder=5)
    ax_a.annotate(
        "registered design\nN=16, α=0.02/7",
        xy=(16, math.log10(registered)),
        xytext=(27, math.log10(0.0065)),
        fontsize=7.4,
        arrowprops={"arrowstyle": "->", "color": GRAY, "lw": 0.75},
    )
    ax_a.text(13, math.log10(2.2e-4), "NO QUALIFYING PILOT", fontsize=7.5, color=VERMILLION, fontweight="bold")
    ax_a.text(92, math.log10(3.8e-2), "QUALIFYING q EXISTS", fontsize=7.5, color=NAVY, fontweight="bold", ha="center")
    ax_a.set_xlim(8, 128)
    ax_a.set_xticks([16, 32, 64, 96, 128])
    alpha_ticks = [1e-4, 1e-3, 1e-2, 1e-1]
    ax_a.set_yticks(np.log10(alpha_ticks), ["0.0001", "0.001", "0.01", "0.1"])
    ax_a.set_xlabel("campaign size N")
    ax_a.set_ylabel("one-sided test size α")
    ax_a.set_title("Exact certifiability landscape across 21,901 registered design cells", loc="left", pad=7)
    cbar = fig.colorbar(field, ax=ax_a, pad=0.012, fraction=0.026)
    cbar.set_ticks([0.10, 0.20, 0.30, 0.45, 0.60])
    cbar.set_label("minimum qualifying fraction q†/N", fontsize=7.3, labelpad=3)
    cbar.outline.set_linewidth(0.5)
    card(ax_a)

    panel_label(ax_b, "B", x=-0.17)
    ax_b.axhspan(8e-4, registered, color=PALE_TEAL, zorder=0)
    ax_b.plot(q_slice, probability, color=NAVY, linewidth=1.55, zorder=2)
    ax_b.scatter(q_slice, probability, s=25, facecolor=WHITE, edgecolor=NAVY, linewidth=0.9, zorder=3)
    ax_b.scatter([11], [probability[minimum_index]], s=48, marker="D", color=GOLD, edgecolor=WHITE, linewidth=0.75, zorder=4)
    ax_b.axhline(registered, color=VERMILLION, linewidth=1.05, linestyle=(0, (3, 2)))
    ax_b.text(0.04, 0.09, "acceptance region", transform=ax_b.transAxes, fontsize=7.2, color=TEAL, fontweight="bold")
    ax_b.annotate(
        "best q=11: 0.01786\n6.25× registered α",
        xy=(11, probability[minimum_index]),
        xytext=(4.2, 0.0065),
        fontsize=7.2,
        color=VERMILLION,
        arrowprops={"arrowstyle": "->", "color": GRAY, "lw": 0.7},
    )
    ax_b.set_yscale("log")
    ax_b.set_xlim(0.5, 15.5)
    ax_b.set_ylim(8e-4, 0.68)
    ax_b.set_xticks([1, 3, 5, 7, 9, 11, 13, 15])
    ax_b.set_yticks([registered, 0.01, 0.03, 0.1, 0.3], ["0.00286", "0.01", "0.03", "0.1", "0.3"])
    ax_b.set_xlabel("pilot size q at N=16")
    ax_b.set_ylabel("boundary-null probability")
    ax_b.set_title("N=16: no q reaches the boundary", loc="left", pad=7)
    card(ax_b, "both")

    panel_label(ax_c, "C", x=-0.13)
    alpha_order = [0.001, registered, 0.01, 0.05]
    alpha_labels = ["α=0.001", "registered α=0.02/7", "α=0.01", "α=0.05"]
    styles = [(0, (2, 2)), "-", (0, (5, 2)), (0, (1, 2))]
    candidates = boundary["alpha"].unique()
    registered_frame: pd.DataFrame | None = None
    for alpha, label, style in zip(alpha_order, alpha_labels, styles):
        chosen = candidates[np.argmin(np.abs(candidates - alpha))]
        frame = boundary.loc[np.isclose(boundary["alpha"], chosen)].sort_values("N")
        salient = math.isclose(alpha, registered, abs_tol=1e-12)
        ax_c.plot(
            frame["N"],
            frame["minimum_feasible_q"],
            color=GOLD if salient else MID_GRAY,
            linewidth=2.0 if salient else 1.0,
            linestyle=style,
            marker="o" if salient else None,
            markersize=2.2 if salient else 0,
            alpha=1.0 if salient else 0.72,
            label=label,
        )
        if salient:
            registered_frame = frame
    require(registered_frame is not None, "Registered boundary missing")
    first = registered_frame.loc[registered_frame["feasible"].astype(bool)].iloc[0]
    require(int(first["N"]) == 25 and int(first["minimum_feasible_q"]) == 14, "Registered first feasible point changed")
    ax_c.scatter([25], [14], s=46, marker="D", color=GOLD, edgecolor=WHITE, linewidth=0.75, zorder=4)
    ax_c.annotate(
        "first feasible\nN=25, q†=14",
        xy=(25, 14),
        xytext=(42, 17.0),
        fontsize=7.3,
        arrowprops={"arrowstyle": "->", "color": GRAY, "lw": 0.7},
    )
    ax_c.set_xlim(8, 128)
    ax_c.set_ylim(0, 20.5)
    ax_c.set_xticks([16, 32, 64, 96, 128])
    ax_c.set_xlabel("campaign size N")
    ax_c.set_ylabel("minimum qualifying pilot q†", labelpad=2)
    ax_c.set_title("Registered design becomes feasible at N=25", loc="left", pad=7)
    ax_c.legend(loc="lower right", ncol=2, handlelength=1.6, columnspacing=0.8)
    card(ax_c, "y")

    return export_figure(
        fig,
        "fig3_evidence_boundary",
        [phase_path, boundary_path, slice_path],
        {
            "A": "Contour/state landscape constructed from all 21,901 exact cells; no sampled or simulated cells.",
            "B": "All q=1,...,15 values for the registered N=16 design.",
            "C": "Registered alpha is emphasized; three alternative alpha values are contextual only.",
        },
        {
            "phase_cells": len(phase),
            "campaign_sizes": phase["N"].nunique(),
            "alpha_values": phase["alpha"].nunique(),
            "n16_q_values": len(exact_slice),
        },
    )


def build_figure4() -> dict[str, object]:
    ledger_path = SOURCE / "main_fig4_bank_reconciliation_compact.csv"
    provenance_path = SOURCE / "main_fig4_bank_reconciliation_compact.provenance.json"
    frontier_path = SOURCE / "main_fig2a_frontier.csv"
    reconciliation_path = SOURCE / "main_fig2b_reconciliation.csv"
    ledger = pd.read_csv(ledger_path)
    frontier = pd.read_csv(frontier_path).sort_values("lambda")
    reconciliation = pd.read_csv(reconciliation_path)
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))

    expected_columns = {
        "bank_id", "mechanism_cell_id", "outer_fold", "Uexec_selK",
        "Uexec_fixedK2", "executed_gain_selector_vs_fixed2",
    }
    require(set(ledger.columns) == expected_columns, "Figure 4 ledger columns changed")
    require(len(ledger) == 720 and ledger["bank_id"].nunique() == 720, "Figure 4 requires 720 unique banks")
    require(provenance["output_sha256"] == sha256(ledger_path), "Figure 4 provenance hash failed")
    require(len(frontier) == 6 and len(reconciliation) == 5, "Figure 4 staged record counts changed")

    paired = ledger["Uexec_selK"].to_numpy() - ledger["Uexec_fixedK2"].to_numpy()
    reported = ledger["executed_gain_selector_vs_fixed2"].to_numpy()
    require(bool(np.allclose(paired, reported, atol=5e-13, rtol=0)), "Figure 4 paired differences do not reconcile")
    equal = np.isclose(paired, 0.0, atol=5e-13, rtol=0)
    positive = paired > 5e-13
    negative = paired < -5e-13
    counts = (int(equal.sum()), int(positive.sum()), int(negative.sum()))
    require(counts == (487, 74, 159), f"Figure 4 sign counts changed: {counts}")
    require(math.isclose(float(paired.mean()), -0.0008143706597222677, abs_tol=5e-15), "Figure 4 paired mean changed")
    expected_reconciliation = np.array(
        [
            [0.005548969907407399, 0.005548969907407399],
            [0.006397238136573871, 0.01194620804398127],
            [0.000100996817129637, 0.012047204861110907],
            [-0.012861575520833175, -0.0008143706597222682],
            [-0.0008143706597222682, -0.0008143706597222682],
        ]
    )
    actual_reconciliation = reconciliation[["display_value", "cumulative_value"]].to_numpy(dtype=float)
    require(
        bool(np.allclose(actual_reconciliation, expected_reconciliation, atol=5e-15, rtol=0)),
        "Figure 4 execution decomposition changed",
    )

    fig = plt.figure(figsize=(WIDTH_IN, HEIGHT_IN), facecolor=WHITE)
    gs = fig.add_gridspec(
        2,
        12,
        left=0.085,
        right=0.945,
        bottom=0.085,
        top=0.93,
        hspace=0.38,
        wspace=1.0,
    )
    # The equality scatter is intentionally subordinate.  The interval panel
    # carries the inferential conclusion and therefore receives the widest
    # lower-row allocation.
    ax_a = fig.add_subplot(gs[0, :4])
    ax_b = fig.add_subplot(gs[0, 4:])
    ax_c = fig.add_subplot(gs[1, :7])
    ax_d = fig.add_subplot(gs[1, 7:])
    evidence_tag(fig, "MECHANISM SIMULATION")

    panel_label(ax_a, "A", x=-0.13)
    x_fixed = ledger["Uexec_fixedK2"].to_numpy(dtype=float)
    y_selector = ledger["Uexec_selK"].to_numpy(dtype=float)
    lower = float(min(x_fixed.min(), y_selector.min())) - 0.012
    upper = float(max(x_fixed.max(), y_selector.max())) + 0.012
    ax_a.plot([lower, upper], [lower, upper], color=GRAY, linewidth=0.9, linestyle=(0, (3, 2)), zorder=1)
    ax_a.scatter(x_fixed[equal], y_selector[equal], s=9, color=MID_GRAY, alpha=0.36, linewidth=0, rasterized=True, label=f"equal ({counts[0]})")
    ax_a.scatter(x_fixed[positive], y_selector[positive], s=20, marker="^", color=TEAL, alpha=0.8, edgecolor=WHITE, linewidth=0.3, rasterized=True, label=f"selector higher ({counts[1]})")
    ax_a.scatter(x_fixed[negative], y_selector[negative], s=20, marker="v", color=VERMILLION, alpha=0.8, edgecolor=WHITE, linewidth=0.3, rasterized=True, label=f"selector lower ({counts[2]})")
    ax_a.set_xlim(lower, upper)
    ax_a.set_ylim(lower, upper)
    ax_a.set_aspect("equal", adjustable="box")
    ax_a.set_xlabel("executed utility, fixed K=2")
    ax_a.set_ylabel("executed utility, frozen selector")
    ax_a.set_title("Paired execution values", loc="left", pad=7)
    ax_a.legend(
        loc="upper left",
        handletextpad=0.25,
        labelspacing=0.18,
        borderpad=0.28,
    )
    card(ax_a, "both")

    panel_label(ax_b, "B", x=-0.13)
    difference_scaled = paired * 1_000.0
    bins = np.linspace(-95, 55, 31)
    ax_b.hist(difference_scaled, bins=bins, color=NAVY, alpha=0.70, edgecolor=WHITE, linewidth=0.4)
    rug_y = -np.full(len(difference_scaled), 2.0)
    ax_b.scatter(difference_scaled, rug_y, marker="|", s=25, color=INK, alpha=0.16, linewidth=0.55, clip_on=False, rasterized=True)
    ax_b.axvline(0, color=INK, linewidth=0.85)
    ax_b.axvline(difference_scaled.mean(), color=VERMILLION, linewidth=1.2, linestyle=(0, (3, 2)))
    ax_b.set_xlim(-100, 60)
    ax_b.set_xticks([-100, -75, -50, -25, 0, 25, 50])
    ax_b.set_xlabel(r"paired Δ: selector − fixed K=2 ($\times 10^{-3}$)")
    ax_b.set_ylabel("banks")
    ax_b.set_title("Paired differences favor fixed K=2", loc="left", pad=7)
    ax_b.legend(
        handles=[
            Line2D([0], [0], color=INK, linewidth=0.9, label="zero"),
            Line2D([0], [0], color=VERMILLION, linestyle=(0, (3, 2)), linewidth=1.2, label="mean −0.814"),
        ],
        loc="upper left", ncol=2, handlelength=1.5, columnspacing=0.8,
    )
    card(ax_b, "y")

    panel_label(ax_c, "C", x=-0.13)
    y_positions = np.arange(len(frontier))[::-1]
    point = frontier["point"].to_numpy(dtype=float) * 1_000.0
    lo = frontier["simultaneous_lcb"].to_numpy(dtype=float) * 1_000.0
    hi = frontier["simultaneous_ucb"].to_numpy(dtype=float) * 1_000.0
    ax_c.axvline(0, color=INK, linewidth=0.9, zorder=1)
    for y, centre, lower_ci, upper_ci in zip(y_positions, point, lo, hi):
        ax_c.hlines(y, lower_ci, upper_ci, color=BLUE, linewidth=3.0, zorder=2)
        ax_c.plot([lower_ci, upper_ci], [y, y], "|", color=NAVY, markersize=7, markeredgewidth=0.9, zorder=3)
        ax_c.scatter(centre, y, s=31, facecolor=WHITE, edgecolor=TEAL, linewidth=1.1, zorder=4)
    ax_c.set_yticks(y_positions, [f"λ={value:g}" for value in frontier["lambda_label"]])
    ax_c.set_xlabel(r"executed value Δ ($\times 10^{-3}$)")
    ax_c.set_title("All simultaneous intervals include zero", loc="left", pad=7)
    ax_c.text(
        0.98,
        0.04,
        "2,000 cell-stratified\nbootstrap replicates",
        transform=ax_c.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.2,
        color=GRAY,
    )
    card(ax_c, "x")

    panel_label(ax_d, "D", x=-0.13)
    increments = reconciliation["display_value"].to_numpy(dtype=float)[:4] * 1_000.0
    cumulative_values = reconciliation["cumulative_value"].to_numpy(dtype=float)[:4] * 1_000.0
    executed_total = float(reconciliation.iloc[4]["display_value"]) * 1_000.0
    bottoms = np.r_[0.0, cumulative_values[:3]]
    waterfall_colours = [NAVY, TEAL, GOLD, VERMILLION]
    for index, (increment, bottom, colour) in enumerate(zip(increments, bottoms, waterfall_colours)):
        ax_d.bar(index, increment, width=0.58, bottom=bottom, color=colour, edgecolor=WHITE, linewidth=0.7, zorder=3)
        if index < 3:
            ax_d.plot(
                [index + 0.29, index + 0.71],
                [cumulative_values[index], cumulative_values[index]],
                color=GRAY,
                linewidth=0.8,
                linestyle=(0, (2, 2)),
                zorder=2,
            )
    ax_d.bar(4, executed_total, width=0.58, bottom=0, color=PURPLE, edgecolor=WHITE, linewidth=0.7, zorder=3)
    ax_d.axhline(0, color=INK, linewidth=0.85)
    labels = ["+5.549", "+6.397", "+0.101", "−12.862"]
    for index, (increment, bottom, label) in enumerate(zip(increments, bottoms, labels)):
        top = bottom + increment
        if abs(increment) < 0.8:
            text_y = max(bottom, top) + 0.65
            va = "bottom"
            text_colour = GOLD
        elif increment > 0:
            text_y = top + 0.48
            va = "bottom"
            text_colour = waterfall_colours[index]
        else:
            # The largest correction is wider than its narrow bar at final
            # print size.  Put the value in adjacent white space with a dark,
            # contrast-safe label rather than letting white glyphs overhang.
            text_y = bottom + increment / 2
            va = "center"
            text_colour = VERMILLION
        if increment < 0:
            ax_d.text(
                index + 0.36,
                text_y,
                label,
                ha="left",
                va=va,
                fontsize=7.2,
                fontweight="bold",
                color=text_colour,
                zorder=5,
                bbox={"facecolor": WHITE, "edgecolor": "none", "alpha": 0.96, "pad": 0.35},
            )
        else:
            ax_d.text(index, text_y, label, ha="center", va=va, fontsize=7.2, fontweight="bold", color=text_colour, zorder=5)
    ax_d.text(4, executed_total - 0.55, "−0.814", ha="center", va="top", fontsize=7.2, fontweight="bold", color=PURPLE)
    ax_d.set_xlim(-0.55, 4.55)
    ax_d.set_ylim(-3.0, 15.0)
    ax_d.set_xticks(
        range(5),
        ["surrogate", "value\nsource", "policy\nrule", "baseline\nK=1→2", "executed"],
    )
    ax_d.set_ylabel(r"value contrast ($\times 10^{-3}$)")
    ax_d.set_title("Execution reverses the surrogate gain", loc="left", pad=7)
    card(ax_d, "y")

    return export_figure(
        fig,
        "fig4_executed_value",
        [ledger_path, provenance_path, frontier_path, reconciliation_path],
        {
            "A": "All 720 paired executed bank values; marker shape retains the exact 487/74/159 sign categories.",
            "B": "Histogram and rug retain all 720 paired differences.",
            "C": "Six simultaneous max-t intervals from the staged frozen family table.",
            "D": "Exact five-stage reconciliation from the staged surrogate contrast through value-source, policy-rule and baseline corrections to the executed contrast; the -12.862 correction is labeled in adjacent white space for color/grayscale legibility.",
        },
        {
            "banks": len(ledger),
            "mechanism_cells": ledger["mechanism_cell_id"].nunique(),
            "outer_folds": ledger["outer_fold"].nunique(),
            "intervals": len(frontier),
            "reconciliation_stages": len(reconciliation),
        },
    )


def build_figure5() -> dict[str, object]:
    states_path = SOURCE / "main_fig3_exact_observation_states.csv"
    campaigns_path = SOURCE / "main_fig3_unit_level_campaigns.csv.gz"
    values_path = SOURCE / "main_fig3_campaign_values.csv.gz"
    states = pd.read_csv(states_path)
    campaigns = pd.read_csv(campaigns_path)
    values = pd.read_csv(values_path)

    expected_q = {2, 4, 6, 8, 10, 12, 14}
    require(len(states) == 1_113 and set(states["q"].unique()) == expected_q, "Figure 5 exact-state ledger changed")
    require(states["deployed_action"].eq(2).all() and states["state"].eq("INDETERMINATE").all(), "Figure 5 deployment states changed")
    require((states["delta_lcb"] < 0).all(), "Figure 5 exact-state LCB crossed zero")
    require(len(campaigns) == 52_094 and campaigns["campaign_id"].nunique() == 7_442, "Figure 5 campaign ledger changed")
    require(len(values) == 52_094 and values["campaign_id"].nunique() == 7_442, "Figure 5 value ledger changed")

    final = campaigns.loc[campaigns["q"].eq(14)].copy()
    full_positive = final["G_M_D_true"].gt(0)
    deployable_positive = final["G_A_D_true"].gt(0)
    final["opportunity_class"] = np.select(
        [full_positive & deployable_positive, full_positive & ~deployable_positive],
        [2, 1],
        default=0,
    )
    class_counts = final["opportunity_class"].value_counts().sort_index().to_dict()
    require(class_counts == {0: 2_132, 1: 1_646, 2: 3_664}, f"Figure 5 opportunity counts changed: {class_counts}")
    final = final.sort_values(["opportunity_class", "G_M_D_true", "campaign_id"], kind="mergesort")
    class_order = [0, 1, 2]
    counts = np.array([class_counts[value] for value in class_order])
    path_matrix = campaigns.pivot(index="campaign_id", columns="q", values="delta_lcb")
    path_matrix = path_matrix.reindex(index=final["campaign_id"], columns=sorted(expected_q))
    require(path_matrix.shape == (7_442, 7) and not path_matrix.isna().any().any(), "Figure 5 LCB matrix is incomplete")

    fig = plt.figure(figsize=(WIDTH_IN, HEIGHT_IN), facecolor=WHITE)
    gs = fig.add_gridspec(
        3,
        12,
        left=0.13,
        right=0.93,
        bottom=0.085,
        top=0.93,
        height_ratios=[0.42, 1.55, 1.1],
        hspace=0.43,
        wspace=0.9,
    )
    ax_a = fig.add_subplot(gs[0, :])
    ax_b = fig.add_subplot(gs[1, :])
    ax_c = fig.add_subplot(gs[2, :6])
    ax_d = fig.add_subplot(gs[2, 7:])
    evidence_tag(fig, "MECHANISM SIMULATION")

    panel_label(ax_a, "A", x=-0.052, y=1.0)
    strip_colours = [MID_GRAY, PURPLE, TEAL]
    strip_labels = ["nonpositive", "full-state only", "deployable"]
    left = 0
    for count, colour, label in zip(counts, strip_colours, strip_labels):
        ax_a.barh([0], [count], left=left, height=0.52, color=colour, edgecolor=WHITE, linewidth=0.8)
        ax_a.text(left + count / 2, 0, f"{label}\n{count:,}", ha="center", va="center", color=WHITE if colour != MID_GRAY else INK, fontsize=7.4, fontweight="bold")
        left += count
    ax_a.set_xlim(0, int(counts.sum()))
    ax_a.set_ylim(-0.45, 0.45)
    ax_a.set_yticks([])
    ax_a.set_xticks([0, 2_000, 4_000, 6_000, 7_442])
    ax_a.set_xlabel("q=14 campaigns")
    ax_a.set_title("Positive full-state opportunity is not always deployable", loc="left", pad=5)
    card(ax_a)

    panel_label(ax_b, "B", x=-0.055)
    q_values = np.array(sorted(expected_q), dtype=float)
    summary_specs = [
        (0, "nonpositive", MID_GRAY, "o", "-", -0.22),
        (1, "full-state only", PURPLE, "s", (0, (4, 2)), 0.00),
        (2, "deployable", TEAL, "D", (0, (1, 1)), 0.22),
    ]
    for class_id, class_label, colour, marker, line_style, offset in summary_specs:
        campaign_ids = final.loc[final["opportunity_class"].eq(class_id), "campaign_id"]
        class_matrix = path_matrix.reindex(campaign_ids)
        quantiles = np.quantile(class_matrix.to_numpy(dtype=float), [0.05, 0.25, 0.50, 0.75, 0.95], axis=0)
        x = q_values + offset
        ax_b.vlines(x, quantiles[0], quantiles[4], color=colour, linewidth=1.0, alpha=0.62, zorder=2)
        ax_b.vlines(x, quantiles[1], quantiles[3], color=colour, linewidth=4.2, alpha=0.78, zorder=3)
        ax_b.plot(x, quantiles[2], color=colour, linewidth=1.05, linestyle=line_style, alpha=0.85, zorder=3)
        ax_b.scatter(x, quantiles[2], s=30, marker=marker, facecolor=WHITE, edgecolor=colour, linewidth=1.05, zorder=4, label=f"{class_label} (n={len(campaign_ids):,})")
    ax_b.axhline(0, color=INK, linewidth=0.85, zorder=1)
    ax_b.text(
        0.99,
        0.96,
        "thin: 5–95%   thick: IQR   dot: median\nmaximum staged bound −0.0688",
        transform=ax_b.transAxes,
        ha="right",
        va="top",
        fontsize=7.2,
        color=GRAY,
        bbox={"boxstyle": "round,pad=0.22", "facecolor": WHITE, "edgecolor": LIGHT_GRAY},
    )
    ax_b.set_xlim(1.3, 14.7)
    ax_b.set_ylim(-0.515, 0.035)
    ax_b.set_xticks(q_values.astype(int))
    ax_b.set_yticks([-0.5, -0.4, -0.3, -0.2, -0.1, 0.0])
    ax_b.set_xlabel("registered pilot size q")
    ax_b.set_ylabel("costed lower bound")
    ax_b.set_title("Every one of 52,094 finite-evidence lower bounds remains below zero", loc="left", pad=7)
    ax_b.legend(loc="lower left", ncol=3, handletextpad=0.3, columnspacing=0.75)
    card(ax_b, "both")

    panel_label(ax_c, "C", x=-0.13)
    qs = np.array(sorted(expected_q))
    information_bill = values.groupby("q")["C_info_total"].first().reindex(qs).to_numpy(dtype=float) / 16.0
    expected_bill = np.array([0.06875, 0.13125, 0.19375, 0.25625, 0.31875, 0.38125, 0.44375])
    require(bool(np.allclose(information_bill, expected_bill)), "Figure 5 information-cost path changed")
    for q in qs:
        frame = values.loc[values["q"].eq(q)].sort_values("campaign_id", kind="mergesort")
        rank = np.arange(len(frame), dtype=float)
        jitter = ((rank % 101.0) / 100.0 - 0.5) * 0.10
        ax_c.scatter(np.full(len(frame), q - 0.14) + jitter, frame["gross_gain_selected_realized"], s=2.6, color=TEAL, alpha=0.11, linewidth=0, rasterized=True)
        ax_c.scatter(np.full(len(frame), q + 0.14) + jitter, frame["gross_gain_oracle_realized"], s=2.6, marker="s", color=GOLD, alpha=0.11, linewidth=0, rasterized=True)
    ax_c.plot(qs, information_bill, color=VERMILLION, linewidth=1.7, marker="D", markersize=3.4, markerfacecolor=WHITE)
    ax_c.axhline(0, color=INK, linewidth=0.75)
    ax_c.set_xlim(1.2, 14.8)
    # Reserve a narrow, data-free strip above the highest staged value for the key.
    ax_c.set_ylim(-0.51, 0.62)
    ax_c.set_xticks(qs)
    ax_c.set_xlabel("pilot size q")
    ax_c.set_ylabel("campaign-scale value")
    ax_c.set_title("Information cost dominates realized gain", loc="left", pad=7)
    ax_c.legend(
        handles=[
            Line2D([0], [0], marker="o", linestyle="none", color=TEAL, markersize=4.2, label="selected gain"),
            Line2D([0], [0], marker="s", linestyle="none", color=GOLD, markersize=4.2, label="oracle gain"),
            Line2D([0], [0], marker="D", color=VERMILLION, markerfacecolor=WHITE, linewidth=1.2, markersize=4.0, label="information cost/N"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=3,
        handlelength=1.0,
        handletextpad=0.25,
        columnspacing=0.65,
        frameon=True,
        facecolor=WHITE,
        edgecolor=LIGHT_GRAY,
    )
    card(ax_c, "y")

    panel_label(ax_d, "D", x=-0.11)
    q_values = sorted(expected_q)
    q_colours = ListedColormap(plt.get_cmap("Blues")(np.linspace(0.30, 0.92, len(q_values))))
    q_map = {q: q_colours(index) for index, q in enumerate(q_values)}
    markers = {0: "o", 1: "D", 2: "s"}
    for action, marker in markers.items():
        frame = states.loc[states["selected_action"].eq(action)]
        if frame.empty:
            continue
        ax_d.scatter(
            frame["n_pairs"], frame["delta_lcb"], s=24 if action == 1 else 10,
            marker=marker, c=[q_map[int(q)] for q in frame["q"]], alpha=0.56,
            edgecolor=WHITE if action == 1 else "none", linewidth=0.35 if action == 1 else 0,
            rasterized=True,
        )
    ax_d.axhline(0, color=INK, linewidth=0.8, linestyle=(0, (2, 2)))
    ax_d.set_xscale("log")
    ax_d.set_xlim(25, 1_850)
    ax_d.set_ylim(-0.505, 0.022)
    ax_d.set_xticks([50, 200, 800], ["50", "200", "800"])
    ax_d.set_yticks([-0.4, -0.2, 0.0])
    ax_d.set_xlabel("compatible confidence pairs")
    ax_d.set_ylabel("costed lower bound")
    ax_d.set_title("All exact states retain fallback K=2", loc="left", pad=7)
    ax_d.legend(
        handles=[Line2D([0], [0], marker=markers[action], linestyle="none", color=INK, markersize=4.4, label=f"nominal K={action}") for action in (0, 1, 2)],
        loc="upper left", ncol=3, handletextpad=0.2, columnspacing=0.45,
    )
    card(ax_d, "both")

    return export_figure(
        fig,
        "fig5_finite_campaign",
        [states_path, campaigns_path, values_path],
        {
            "A": "Compact composition strip retains all 7,442 q=14 campaigns and the exact 3,664/1,646/2,132 split.",
            "B": "Quantile summaries use all 52,094 staged lower bounds: 5th–95th percentile whiskers, interquartile bars and medians are grouped by q and opportunity class.",
            "C": "All 104,188 selected/oracle gain values and seven exact information bills.",
            "D": "All 1,113 exact states; marker encodes nominal action and color encodes q.",
        },
        {
            "campaigns": campaigns["campaign_id"].nunique(),
            "campaign_looks": len(campaigns),
            "gain_values": 2 * len(values),
            "exact_states": len(states),
            "deployable": class_counts[2],
            "full_state_only": class_counts[1],
            "nonpositive": class_counts[0],
        },
    )


def build_figure6() -> dict[str, object]:
    scores_path = SOURCE / "main_fig5a_scores.csv"
    fixtures_path = SOURCE / "main_fig5b_continuous_population.csv"
    risk_path = SOURCE / "main_fig5c_risk.csv"
    values_path = SOURCE / "main_fig5_positive_fixture_values.csv"
    scores = pd.read_csv(scores_path)
    fixtures = pd.read_csv(fixtures_path)
    risk = pd.read_csv(risk_path)
    fixture_values = pd.read_csv(values_path)
    tau = 0.01808060981095313

    require(len(scores) == 1_540 and len(fixtures) == 900 and len(fixture_values) == 500, "Figure 6 staged record counts changed")
    require(set(risk["partition"]) == {"risk_lock", "null_validation"}, "Figure 6 risk partitions changed")
    expected_active = fixture_values["diagnostic_score"].gt(tau)
    require(bool(np.array_equal(fixture_values["active"].astype(bool).to_numpy(), expected_active.to_numpy())), "Figure 6 threshold changed")
    active = fixture_values["active"].astype(bool)
    fallback = ~active
    harm_removed = fallback & fixture_values["greedy_delta"].lt(0)
    gain_declined = fallback & fixture_values["greedy_delta"].gt(0)
    require((int(active.sum()), int(gain_declined.sum()), int(harm_removed.sum())) == (342, 90, 68), "Figure 6 paired-value categories changed")
    require(bool(np.allclose(fixture_values.loc[active, "greedy_delta"], fixture_values.loc[active, "gated_delta"], atol=1e-14, rtol=0)), "Figure 6 active values changed")
    require(bool(np.allclose(fixture_values.loc[fallback, "gated_delta"], 0.0, atol=1e-14, rtol=0)), "Figure 6 fallback values changed")

    fig = plt.figure(figsize=(WIDTH_IN, HEIGHT_IN), facecolor=WHITE)
    gs = fig.add_gridspec(2, 2, left=0.085, right=0.94, bottom=0.085, top=0.93, hspace=0.36, wspace=0.42)
    a_cell = gs[0, 0].subgridspec(2, 1, height_ratios=[0.44, 1.0], hspace=0.02)
    ax_a_header = fig.add_subplot(a_cell[0])
    ax_a = fig.add_subplot(a_cell[1])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])
    evidence_tag(fig, "MECHANISM SIMULATION")

    ax_a_header.set_axis_off()
    ax_a_header.text(-0.13, 0.88, "A", transform=ax_a_header.transAxes, fontsize=10.3, fontweight="bold", ha="left", va="top", clip_on=False)
    ax_a_header.text(0.0, 0.88, "Frozen threshold separates held-out score tails", transform=ax_a_header.transAxes, fontsize=8.8, fontweight="bold", ha="left", va="top")
    partition_order = ["NULL tuning", "NULL risk lock", "NULL validation", "positive validation"]
    colours = {"NULL tuning": MID_GRAY, "NULL risk lock": BLUE, "NULL validation": NAVY, "positive validation": TEAL}
    styles = {"NULL tuning": (0, (5, 2)), "NULL risk lock": (0, (4, 1, 1, 1)), "NULL validation": "-", "positive validation": "-"}
    for partition in partition_order:
        data = np.sort(scores.loc[scores["partition"].eq(partition), "diagnostic_score"].to_numpy(dtype=float))
        y = np.arange(1, len(data) + 1, dtype=float) / len(data)
        ax_a.step(data, y, where="post", color=colours[partition], linestyle=styles[partition], linewidth=1.4, label=f"{partition} (n={len(data)})")
    ax_a.axvline(tau, color=VERMILLION, linewidth=1.1, linestyle=(0, (3, 2)), label=f"frozen τ={tau:.4f}")
    ax_a.set_xlabel("evaluation score")
    ax_a.set_ylabel("empirical cumulative probability")
    key_handles = [
        Line2D([0], [0], color=MID_GRAY, linestyle=(0, (5, 2)), linewidth=1.35, label="tuning NULL (140)"),
        Line2D([0], [0], color=BLUE, linestyle=(0, (4, 1, 1, 1)), linewidth=1.35, label="risk-lock NULL (500)"),
        Line2D([0], [0], color=NAVY, linewidth=1.35, label="validation NULL (400)"),
        Line2D([0], [0], color=TEAL, linewidth=1.35, label="positive (500)"),
        Line2D([0], [0], color=VERMILLION, linestyle=(0, (3, 2)), linewidth=1.35, label="frozen τ=0.0181"),
    ]
    ax_a_header.legend(
        handles=key_handles,
        loc="lower left",
        bbox_to_anchor=(0.0, -0.02, 1.0, 0.62),
        ncol=2,
        mode="expand",
        handlelength=1.35,
        handletextpad=0.25,
        columnspacing=0.55,
        frameon=True,
        facecolor=WHITE,
        edgecolor=LIGHT_GRAY,
    )
    card(ax_a, "both")

    panel_label(ax_b, "B", x=-0.13)
    for partition, colour, marker, label in [
        ("NULL_VALIDATION", NAVY, "o", "NULL (n=400)"),
        ("POSITIVE_VALIDATION", TEAL, "^", "positive (n=500)"),
    ]:
        frame = fixtures.loc[fixtures["partition"].eq(partition)]
        ax_b.scatter(frame["G_M_eval_only"], frame["diagnostic_score"], s=11, marker=marker, color=colour, alpha=0.52, edgecolor="none", rasterized=True, label=label)
    ax_b.axhline(tau, color=VERMILLION, linewidth=1.05, linestyle=(0, (3, 2)))
    ax_b.set_xlim(-0.01, 0.25)
    ax_b.set_xticks([0.00, 0.05, 0.10, 0.15, 0.20, 0.25])
    ax_b.set_xlabel("full-state opportunity (evaluation only)")
    ax_b.set_ylabel("evaluation score")
    ax_b.set_title("Measured opportunity is not the gating variable", loc="left", pad=7)
    ax_b.legend(loc="upper left", handletextpad=0.35)
    ax_b.text(0.98, 0.05, "activate above τ", transform=ax_b.transAxes, ha="right", va="bottom", fontsize=7.2, color=VERMILLION, fontweight="bold")
    card(ax_b, "both")

    panel_label(ax_c, "C", x=-0.13)
    ax_c.set_axis_off()
    ax_c.set_facecolor(PALE_GRAY)
    ax_c.add_patch(plt.Rectangle((0, 0), 1, 1, transform=ax_c.transAxes, facecolor=PALE_GRAY, edgecolor=LIGHT_GRAY, linewidth=0.65, zorder=-2))
    ax_c.text(0.03, 0.96, "Risk control and retained sensitivity", transform=ax_c.transAxes, ha="left", va="top", fontsize=8.8, fontweight="bold")
    risk_ax = ax_c.inset_axes([0.17, 0.53, 0.78, 0.28])
    risk_rows = risk.set_index("partition").loc[["risk_lock", "null_validation"]]
    risk_y = np.array([1.0, 0.0])
    risk_upper = risk_rows["ucb_99p5"].to_numpy(dtype=float) * 100.0
    risk_ax.errorbar(np.zeros(2), risk_y, xerr=np.vstack([np.zeros(2), risk_upper]), fmt="o", color=NAVY, markerfacecolor=WHITE, markeredgewidth=1.0, markersize=5.2, capsize=3.0, linewidth=1.2)
    risk_ax.axvline(5.0, color=VERMILLION, linewidth=1.0, linestyle=(0, (3, 2)))
    for y, value in zip(risk_y, risk_upper):
        risk_ax.text(value + 0.15, y, f"{value:.2f}%", ha="left", va="center", fontsize=7.2, fontweight="bold")
    risk_ax.set_yticks(risk_y, ["risk lock\n0/500", "validation\n0/400"])
    risk_ax.set_xlim(-0.1, 5.7)
    risk_ax.set_ylim(-0.42, 1.38)
    risk_ax.set_xticks([0, 2.5, 5.0])
    risk_ax.set_xlabel("99.5% upper risk bound (%)", labelpad=1.5)
    card(risk_ax, "x")

    sensitivity_ax = ax_c.inset_axes([0.17, 0.13, 0.78, 0.22])
    sensitivity_point = 342 / 500
    sensitivity_lo = 0.6412492396559966
    sensitivity_hi = 0.7245585280148439
    sensitivity_ax.errorbar(
        [100 * sensitivity_point], [0],
        xerr=np.array([[100 * (sensitivity_point - sensitivity_lo)], [100 * (sensitivity_hi - sensitivity_point)]]),
        fmt="o", color=TEAL, markerfacecolor=TEAL, markersize=5.5, capsize=3.0, linewidth=1.25,
    )
    sensitivity_ax.set_yticks([0], ["positive\n342/500"])
    sensitivity_ax.set_xlim(60, 76)
    sensitivity_ax.set_ylim(-0.48, 0.56)
    sensitivity_ax.set_xticks([60, 68, 76])
    sensitivity_ax.set_xlabel("sensitivity (95% exact interval), %", labelpad=1.5)
    card(sensitivity_ax, "x")

    panel_label(ax_d, "D", x=-0.13)
    category_specs = [
        (active, NAVY, "unchanged active", 2.0),
        (gain_declined, VERMILLION, "positive gain declined", 1.0),
        (harm_removed, TEAL, "harm removed", 0.0),
    ]
    gate_change = fixture_values["gated_delta"].to_numpy(dtype=float) - fixture_values["greedy_delta"].to_numpy(dtype=float)
    for mask, colour, label, y in category_specs:
        values_for_category = gate_change[mask.to_numpy()]
        ordered = np.sort(values_for_category, kind="mergesort")
        # Deterministic vertical offsets expose all observations without
        # implying an additional measured variable.
        offsets = ((np.arange(len(ordered)) % 19) / 18.0 - 0.5) * 0.34
        ax_d.scatter(
            ordered,
            np.full(len(ordered), y) + offsets,
            s=10,
            color=colour,
            alpha=0.30,
            linewidth=0,
            rasterized=True,
            zorder=2,
        )
        q0, q25, median, q75, q100 = np.quantile(ordered, [0.0, 0.25, 0.50, 0.75, 1.0])
        ax_d.hlines(y, q0, q100, color=colour, linewidth=1.1, zorder=3)
        ax_d.hlines(y, q25, q75, color=colour, linewidth=5.0, zorder=4)
        ax_d.plot([q0, q100], [y, y], "|", color=colour, markersize=7, markeredgewidth=0.9, zorder=4)
        ax_d.scatter(median, y, s=34, marker="D", facecolor=WHITE, edgecolor=colour, linewidth=1.0, zorder=5)
    ax_d.axvline(0, color=INK, linewidth=0.9, zorder=1)
    ax_d.set_xlim(-0.022, 0.080)
    ax_d.set_ylim(-0.55, 2.55)
    ax_d.set_yticks(
        [2, 1, 0],
        [
            f"unchanged\n(n={int(active.sum())})",
            f"gain declined\n(n={int(gain_declined.sum())})",
            f"harm removed\n(n={int(harm_removed.sum())})",
        ],
    )
    ax_d.set_xlabel("gate-induced value change (gated − forced active)")
    ax_d.set_title("The gate declines small gains and removes harms", loc="left", pad=7)
    ax_d.text(
        0.98,
        0.06,
        "line: range   bar: IQR   diamond: median",
        transform=ax_d.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.2,
        color=GRAY,
    )
    card(ax_d, "x")

    return export_figure(
        fig,
        "fig6_risk_validation",
        [scores_path, fixtures_path, risk_path, values_path],
        {
            "A": "All 1,540 scores from four disjoint partitions are shown as empirical distributions.",
            "B": "All 900 held-out score-opportunity records.",
            "C": "One-sided 99.5% risk bounds and the separate two-sided 95% sensitivity interval.",
            "D": "All 500 gate-induced paired differences are shown with deterministic display-only vertical offsets; range, IQR and median summarize the exact 342/90/68 categories.",
        },
        {
            "scores": len(scores),
            "score_opportunity_pairs": len(fixtures),
            "risk_partitions": len(risk),
            "paired_values": len(fixture_values),
            "unchanged_active": int(active.sum()),
            "positive_gain_declined": int(gain_declined.sum()),
            "harm_removed": int(harm_removed.sum()),
        },
    )


BUILDERS = {"3": build_figure3, "4": build_figure4, "5": build_figure5, "6": build_figure6}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figures", nargs="+", choices=sorted(BUILDERS), default=sorted(BUILDERS))
    args = parser.parse_args()
    apply_style()
    records: dict[str, object] = {}
    for number in args.figures:
        records[number] = BUILDERS[number]()
    record_path = FIGURES / "reference_style_figures_3_6_build_record.json"
    record = {
        "builder": str(Path(__file__).relative_to(ROOT)),
        "builder_sha256": sha256(Path(__file__)),
        "backend": "Python/matplotlib",
        "canvas_inches": [WIDTH_IN, HEIGHT_IN],
        "figures": records,
        "data_changes": "None. This is a presentation-only rebuild from staged values.",
        "no_fabrication": True,
    }
    record_path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"built": list(args.figures), "record": str(record_path.relative_to(ROOT))}, sort_keys=True))


if __name__ == "__main__":
    main()
