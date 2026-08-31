#!/usr/bin/env python3
"""Rebuild OPAL main Figures 3--6 from staged publication source data.

The script is presentation-only. It does not recompute experimental outcomes,
fit models, sample observations, or synthesize missing values. Every plotted
record is read from ``figure_source_data``. Large clouds are rasterized inside
otherwise editable PDF/SVG outputs, while all labels remain live text.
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
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "figure_source_data"
FIGURES = ROOT / "figures"

WIDTH_IN = 178.0 / 25.4
DPI = 600
MINIMUM_FONT_PT = 7.2

WHITE = "#FFFFFF"
INK = "#273038"
GRAY = "#6F787E"
MID_GRAY = "#A7AFB3"
LIGHT_GRAY = "#DDE3E5"
PALE_GRAY = "#F4F6F6"
NAVY = "#315F87"
BLUE = "#6D98B5"
PALE_BLUE = "#E8F0F5"
TEAL = "#2C817D"
PALE_TEAL = "#E6F1EF"
GOLD = "#BE8A38"
PALE_GOLD = "#F7F0E2"
VERMILLION = "#B34B42"
PURPLE = "#74658A"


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
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 7.6,
            "axes.titlesize": 9.1,
            "axes.titleweight": "bold",
            "axes.labelsize": 7.7,
            "xtick.labelsize": 7.3,
            "ytick.labelsize": 7.3,
            "legend.fontsize": 7.2,
            "axes.linewidth": 0.75,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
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


def panel_label(ax: plt.Axes, label: str, x: float = -0.10, y: float = 1.035) -> None:
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        fontsize=10.2,
        fontweight="bold",
        ha="left",
        va="bottom",
        clip_on=False,
    )


def evidence_tag(fig: plt.Figure, label: str, x: float) -> None:
    """Label the evidence regime without competing with a panel title."""
    fig.text(
        x,
        0.995,
        label,
        fontsize=7.2,
        fontweight="bold",
        color=GRAY,
        ha="right",
        va="top",
    )


def clean(ax: plt.Axes, grid: str | None = None) -> None:
    if grid is not None:
        ax.grid(axis=grid, color=LIGHT_GRAY, linewidth=0.45, alpha=0.72)
        ax.set_axisbelow(True)
    ax.spines["left"].set_color(INK)
    ax.spines["bottom"].set_color(INK)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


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
        grayscale = colour.convert("L")
        grayscale.save(outputs["grayscale_png"], dpi=(DPI, DPI), optimize=True)
    plt.close(fig)

    with Image.open(outputs["png"]) as raster:
        pixel_size = [int(raster.width), int(raster.height)]
        raster_dpi = raster.info.get("dpi", (DPI, DPI))
    qa: dict[str, object] = {
        "backend": "Python/matplotlib",
        "figure": stem,
        "final_width_mm": 178.0,
        "raster_dpi": [float(raster_dpi[0]), float(raster_dpi[1])],
        "pixel_size": pixel_size,
        "source_data": source_record(sources),
        "panel_notes": panel_notes,
        "data_counts": data_counts,
        "exclusions": "None. Every staged observation required by the panel contract is used.",
        "simulated_data_labeling": "Figures 4--6 are author-generated mechanism/simulation analyses; Figure 3 is an exact deterministic calculation.",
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
    require(phase["N"].nunique() == 121, "Figure 3 phase map must span 121 campaign sizes")
    require(phase["alpha"].nunique() == 181, "Figure 3 phase map must span 181 alpha values")
    require(len(boundary) == 484, "Figure 3 boundary table must contain 484 rows")
    require(len(exact_slice) == 15, "Figure 3 N=16 slice must contain q=1,...,15")
    require(set(exact_slice["q"]) == set(range(1, 16)), "Figure 3 exact q support changed")

    registered = 0.02 / 7.0
    probability = exact_slice["boundary_null_probability"].to_numpy(dtype=float)
    minimum_index = int(np.argmin(probability))
    require(int(exact_slice.iloc[minimum_index]["q"]) == 11, "Figure 3 minimum q changed")
    require(math.isclose(probability[minimum_index], 1.0 / 56.0, abs_tol=1e-14), "Figure 3 minimum exact probability changed")

    fig = plt.figure(figsize=(WIDTH_IN, 5.45), facecolor=WHITE)
    gs = fig.add_gridspec(
        2,
        12,
        left=0.095,
        right=0.965,
        bottom=0.105,
        top=0.94,
        height_ratios=[1.35, 1.0],
        hspace=0.48,
        wspace=1.05,
    )
    ax_a = fig.add_subplot(gs[0, :])
    ax_b = fig.add_subplot(gs[1, :5])
    ax_c = fig.add_subplot(gs[1, 5:])
    evidence_tag(fig, "EXACT CALCULATION", 0.965)

    panel_label(ax_a, "A", x=-0.055, y=1.035)
    n_values = np.sort(phase["N"].unique())
    alphas = np.sort(phase["alpha"].unique())
    require(bool(np.all(alphas > 0)), "Figure 3 alpha values must be positive")
    q_fraction = (
        phase.pivot(index="alpha", columns="N", values="minimum_feasible_q_fraction")
        .reindex(index=alphas, columns=n_values)
        .to_numpy()
    )
    levels = np.array([0.00, 0.10, 0.20, 0.30, 0.40, 0.55, 0.75])
    cmap = ListedColormap(
        ["#EAF1F3", "#D5E5EA", "#B7D4DC", "#86B9C4", "#4F8F9A", NAVY],
        name="minimum_q_fraction",
    )
    cmap.set_bad(PALE_GOLD)
    norm = BoundaryNorm(levels, cmap.N, clip=True)
    log_alpha = np.log10(alphas)
    x_edges = np.arange(n_values[0] - 0.5, n_values[-1] + 1.5)
    y_edges = np.r_[
        log_alpha[0] - (log_alpha[1] - log_alpha[0]) / 2,
        (log_alpha[:-1] + log_alpha[1:]) / 2,
        log_alpha[-1] + (log_alpha[-1] - log_alpha[-2]) / 2,
    ]
    mesh = ax_a.pcolormesh(
        x_edges,
        y_edges,
        np.ma.masked_invalid(q_fraction),
        cmap=cmap,
        norm=norm,
        shading="flat",
        antialiased=False,
        rasterized=True,
    )
    feasible = phase.loc[phase["feasible"].astype(bool)]
    first_feasible = feasible.groupby("N", as_index=False)["alpha"].min()
    visible = first_feasible.loc[first_feasible["alpha"].gt(alphas.min())]
    ax_a.step(
        visible["N"],
        np.log10(visible["alpha"]),
        where="mid",
        color=INK,
        linewidth=1.05,
        zorder=3,
    )
    ax_a.scatter(
        [16],
        [math.log10(registered)],
        s=43,
        marker="D",
        color=GOLD,
        edgecolor=WHITE,
        linewidth=0.8,
        zorder=4,
    )
    ax_a.annotate(
        "registered N=16, α=0.02/7",
        xy=(16, math.log10(registered)),
        xytext=(31, math.log10(0.0068)),
        fontsize=7.4,
        color=INK,
        arrowprops={"arrowstyle": "->", "color": GRAY, "lw": 0.75},
    )
    ax_a.text(20, math.log10(4.5e-4), "no qualifying q", fontsize=7.4, color=GRAY, fontweight="bold")
    ax_a.text(92, math.log10(2.2e-2), "qualifying q exists", fontsize=7.4, color=NAVY, fontweight="bold")
    ax_a.set_xlim(8, 128)
    ax_a.set_xticks([16, 32, 64, 96, 128])
    ax_a.set_xlabel("campaign size N")
    ax_a.set_ylabel("one-sided test size α")
    alpha_ticks = [1e-4, 1e-3, 1e-2, 1e-1]
    ax_a.set_yticks(np.log10(alpha_ticks), ["0.0001", "0.001", "0.01", "0.1"])
    ax_a.set_title("Exact phase map: the best possible pilot may still be too small", loc="left")
    cbar = fig.colorbar(mesh, ax=ax_a, pad=0.012, fraction=0.025)
    cbar.set_ticks(levels[1:])
    cbar.set_label("minimum q†/N", fontsize=7.4, labelpad=3)
    cbar.ax.yaxis.set_label_position("left")
    cbar.ax.tick_params(labelsize=7.2)
    cbar.outline.set_linewidth(0.55)
    clean(ax_a)

    panel_label(ax_b, "B", x=-0.14, y=1.045)
    q_slice = exact_slice["q"].to_numpy(dtype=int)
    ax_b.axhspan(8e-4, registered, color=PALE_TEAL, zorder=0)
    ax_b.plot(q_slice, probability, color=NAVY, linewidth=1.5, zorder=2)
    ax_b.scatter(q_slice, probability, s=24, facecolor=WHITE, edgecolor=NAVY, linewidth=0.9, zorder=3)
    ax_b.scatter(
        [q_slice[minimum_index]],
        [probability[minimum_index]],
        s=45,
        marker="D",
        color=GOLD,
        edgecolor=WHITE,
        linewidth=0.8,
        zorder=4,
    )
    ax_b.axhline(registered, color=VERMILLION, linewidth=1.1, linestyle=(0, (3, 2)))
    ax_b.annotate(
        "minimum 0.01786\n6.25× registered α",
        xy=(11, probability[minimum_index]),
        xytext=(5.2, 0.0060),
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
    ax_b.set_title("All 15 pilot sizes fail", loc="left")
    clean(ax_b, "both")

    panel_label(ax_c, "C", x=-0.10, y=1.045)
    alpha_order = [0.001, registered, 0.01, 0.05]
    alpha_labels = ["α=0.001", "registered α=0.02/7", "α=0.01", "α=0.05"]
    context_styles = [(0, (2, 2)), "-", (0, (5, 2)), (0, (1, 2))]
    candidate_alphas = boundary["alpha"].unique()
    registered_frame: pd.DataFrame | None = None
    for alpha, label, style in zip(alpha_order, alpha_labels, context_styles):
        chosen = candidate_alphas[np.argmin(np.abs(candidate_alphas - alpha))]
        frame = boundary.loc[np.isclose(boundary["alpha"], chosen)].sort_values("N")
        is_registered = math.isclose(alpha, registered, rel_tol=0, abs_tol=1e-12)
        ax_c.plot(
            frame["N"],
            frame["minimum_feasible_q"],
            color=GOLD if is_registered else MID_GRAY,
            linewidth=2.0 if is_registered else 0.9,
            linestyle=style,
            alpha=1.0 if is_registered else 0.55,
            marker="o" if is_registered else None,
            markersize=2.0 if is_registered else 0,
            label=label,
            zorder=3 if is_registered else 1,
        )
        if is_registered:
            registered_frame = frame
    require(registered_frame is not None, "Registered Figure 3 boundary was not selected")
    first = registered_frame.loc[registered_frame["feasible"].astype(bool)].iloc[0]
    require(int(first["N"]) == 25 and int(first["minimum_feasible_q"]) == 14, "Registered Figure 3 first feasible point changed")
    ax_c.scatter([25], [14], s=44, marker="D", color=GOLD, edgecolor=WHITE, linewidth=0.8, zorder=4)
    ax_c.annotate(
        "first feasible\nN=25, q†=14",
        xy=(25, 14),
        xytext=(42, 17.2),
        fontsize=7.3,
        color=INK,
        arrowprops={"arrowstyle": "->", "color": GRAY, "lw": 0.7},
    )
    ax_c.set_xlim(8, 128)
    ax_c.set_ylim(0, 20.5)
    ax_c.set_xticks([16, 32, 64, 96, 128])
    ax_c.set_xlabel("campaign size N")
    ax_c.set_ylabel("minimum qualifying pilot q†")
    ax_c.set_title("Registered boundary; other α shown as context", loc="left")
    ax_c.legend(loc="lower right", ncol=2, handlelength=1.6, columnspacing=0.8)
    clean(ax_c, "y")

    return export_figure(
        fig,
        "fig3_evidence_boundary",
        [phase_path, boundary_path, slice_path],
        {
            "A": "Exact deterministic phase map; 21,901 cells and no simulation.",
            "B": "All q=1,...,15 values at registered N=16; the shaded region is the acceptance region.",
            "C": "Registered alpha is the salient series; three alternative alpha values are contextual only.",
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
    probe_path = SOURCE / "main_fig2d_probe.csv"
    ledger = pd.read_csv(ledger_path)
    frontier = pd.read_csv(frontier_path).sort_values("lambda")
    probe = pd.read_csv(probe_path)
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))

    expected_columns = {
        "bank_id",
        "mechanism_cell_id",
        "outer_fold",
        "Uexec_selK",
        "Uexec_fixedK2",
        "executed_gain_selector_vs_fixed2",
    }
    require(expected_columns == set(ledger.columns), "Figure 4 compact ledger columns changed")
    require(len(ledger) == 720 and ledger["bank_id"].nunique() == 720, "Figure 4 must contain 720 unique banks")
    require(provenance["output_sha256"] == sha256(ledger_path), "Figure 4 compact-ledger provenance hash failed")
    require(len(frontier) == 6, "Figure 4 interval table must contain six family members")
    require(len(probe) == 810, "Figure 4 probe table must contain 810 banks")

    paired = ledger["Uexec_selK"].to_numpy() - ledger["Uexec_fixedK2"].to_numpy()
    reported = ledger["executed_gain_selector_vs_fixed2"].to_numpy()
    require(bool(np.allclose(paired, reported, atol=5e-13, rtol=0)), "Figure 4 paired differences do not reconcile")
    equal = np.isclose(paired, 0.0, atol=5e-13, rtol=0)
    positive = paired > 5e-13
    negative = paired < -5e-13
    counts = (int(equal.sum()), int(positive.sum()), int(negative.sum()))
    require(counts == (487, 74, 159), f"Figure 4 sign counts changed: {counts}")
    require(math.isclose(float(paired.mean()), -0.0008143706597222677, abs_tol=5e-15), "Figure 4 paired mean changed")
    require(int(probe["probe_purchased"].astype(bool).sum()) == 10, "Figure 4 purchased-probe count changed")
    require(int(probe["action_changed"].astype(bool).sum()) == 2, "Figure 4 action-change count changed")

    fig = plt.figure(figsize=(WIDTH_IN, 5.75), facecolor=WHITE)
    gs = fig.add_gridspec(
        2,
        12,
        left=0.09,
        right=0.92,
        bottom=0.095,
        top=0.93,
        height_ratios=[1.35, 1.0],
        hspace=0.47,
        wspace=1.1,
    )
    ax_a = fig.add_subplot(gs[0, :8])
    ax_b = fig.add_subplot(gs[0, 8:])
    ax_c = fig.add_subplot(gs[1, :6])
    ax_d = fig.add_subplot(gs[1, 6:])
    evidence_tag(fig, "MECHANISM SIMULATION", 0.92)

    panel_label(ax_a, "A", x=-0.07)
    x_fixed = ledger["Uexec_fixedK2"].to_numpy(dtype=float)
    y_selector = ledger["Uexec_selK"].to_numpy(dtype=float)
    lower = float(min(x_fixed.min(), y_selector.min())) - 0.012
    upper = float(max(x_fixed.max(), y_selector.max())) + 0.012
    ax_a.plot([lower, upper], [lower, upper], color=GRAY, linewidth=0.9, linestyle=(0, (3, 2)), zorder=1)
    ax_a.scatter(x_fixed[equal], y_selector[equal], s=8, color=MID_GRAY, alpha=0.34, linewidth=0, rasterized=True, label=f"equal ({counts[0]})", zorder=2)
    ax_a.scatter(x_fixed[positive], y_selector[positive], s=20, marker="^", color=TEAL, alpha=0.78, edgecolor=WHITE, linewidth=0.3, rasterized=True, label=f"selector higher ({counts[1]})", zorder=3)
    ax_a.scatter(x_fixed[negative], y_selector[negative], s=20, marker="v", color=VERMILLION, alpha=0.78, edgecolor=WHITE, linewidth=0.3, rasterized=True, label=f"selector lower ({counts[2]})", zorder=3)
    ax_a.set_xlim(lower, upper)
    ax_a.set_ylim(lower, upper)
    ax_a.set_aspect("equal", adjustable="box")
    ax_a.set_xlabel("executed utility under fixed K=2")
    ax_a.set_ylabel("executed utility under frozen selector")
    ax_a.set_title("Executed utility across all 720 banks", loc="left")
    ax_a.text(0.02, 0.96, "45 mechanism cells · 5 outer folds", transform=ax_a.transAxes, ha="left", va="top", fontsize=7.3, color=GRAY)
    ax_a.legend(loc="lower right", handletextpad=0.4, borderaxespad=0.3)
    clean(ax_a, "both")

    panel_label(ax_b, "B", x=-0.12)
    difference_scaled = paired * 1_000.0
    bins = np.linspace(-95, 55, 31)
    ax_b.hist(difference_scaled, bins=bins, color=NAVY, alpha=0.68, edgecolor=WHITE, linewidth=0.35)
    ax_b.plot(difference_scaled, np.zeros_like(difference_scaled), "|", color=INK, markersize=3.5, alpha=0.16, zorder=3)
    ax_b.axvline(0, color=INK, linewidth=0.85)
    ax_b.axvline(difference_scaled.mean(), color=VERMILLION, linewidth=1.2, linestyle=(0, (3, 2)))
    ax_b.text(0.96, 0.95, "487 equal\n74 higher\n159 lower", transform=ax_b.transAxes, ha="right", va="top", fontsize=7.4, color=NAVY, fontweight="bold")
    ax_b.text(0.96, 0.69, "mean −0.814 × 0.001", transform=ax_b.transAxes, ha="right", va="top", fontsize=7.3, color=VERMILLION, fontweight="bold")
    ax_b.set_xlabel("paired Δ: selector − fixed K=2 (×0.001)")
    ax_b.set_ylabel("banks")
    ax_b.set_title("Paired executed difference", loc="left")
    clean(ax_b, "y")

    panel_label(ax_c, "C", x=-0.12, y=1.045)
    y_positions = np.arange(len(frontier))[::-1]
    point = frontier["point"].to_numpy(dtype=float) * 1_000.0
    lo = frontier["simultaneous_lcb"].to_numpy(dtype=float) * 1_000.0
    hi = frontier["simultaneous_ucb"].to_numpy(dtype=float) * 1_000.0
    ax_c.axvline(0, color=INK, linewidth=0.9, zorder=1)
    for y, centre, lower_ci, upper_ci in zip(y_positions, point, lo, hi):
        ax_c.hlines(y, lower_ci, upper_ci, color=BLUE, linewidth=3.0, alpha=0.86, zorder=2)
        ax_c.plot([lower_ci, upper_ci], [y, y], "|", color=NAVY, markersize=7, markeredgewidth=0.9, zorder=3)
        ax_c.scatter(centre, y, s=29, facecolor=WHITE, edgecolor=TEAL, linewidth=1.15, zorder=4)
    ax_c.set_yticks(y_positions, [f"λ={value:g}" for value in frontier["lambda_label"]])
    ax_c.set_xlabel("executed value Δ (×0.001)")
    ax_c.set_title("Six simultaneous intervals; all LCBs ≤ 0", loc="left")
    ax_c.text(0.02, 0.04, "2,000 cell-stratified bootstrap replicates", transform=ax_c.transAxes, fontsize=7.2, color=GRAY, ha="left", va="bottom")
    clean(ax_c, "x")

    panel_label(ax_d, "D", x=-0.07, y=1.045)
    gross = pd.to_numeric(probe["gross_option_value"], errors="raise").to_numpy(dtype=float)
    net = pd.to_numeric(probe["net_option_value"], errors="raise").to_numpy(dtype=float)
    purchased = probe["probe_purchased"].astype(bool).to_numpy()
    changed = probe["action_changed"].astype(bool).to_numpy()
    segments = np.stack(
        [np.column_stack([np.zeros(len(probe)), gross]), np.column_stack([np.ones(len(probe)), net])],
        axis=1,
    )
    ax_d.add_collection(LineCollection(segments[~purchased], colors=MID_GRAY, linewidths=0.40, alpha=0.08, rasterized=True, zorder=1))
    ax_d.scatter(np.zeros(len(probe)), gross, s=6, color=GOLD, alpha=0.15, linewidth=0, rasterized=True, zorder=2)
    ax_d.scatter(np.ones(len(probe)), net, s=6, color=NAVY, alpha=0.15, linewidth=0, rasterized=True, zorder=2)
    for index in np.flatnonzero(purchased):
        colour = VERMILLION if changed[index] else TEAL
        ax_d.plot([0, 1], [gross[index], net[index]], color=colour, linewidth=1.15, alpha=0.9, zorder=4)
        ax_d.scatter([0, 1], [gross[index], net[index]], s=22, facecolor=WHITE, edgecolor=colour, linewidth=0.9, zorder=5)
    ax_d.scatter(np.ones(int(changed.sum())), net[changed], s=44, marker="D", color=VERMILLION, edgecolor=WHITE, linewidth=0.7, zorder=6)
    ax_d.axhline(0, color=INK, linewidth=0.85)
    ax_d.set_xlim(-0.25, 1.25)
    ax_d.set_ylim(min(-0.132, float(net.min()) - 0.008), max(0.222, float(gross.max()) + 0.008))
    ax_d.set_xticks([0, 1], ["gross option value", "net after cost"])
    ax_d.set_ylabel("option value")
    ax_d.set_title("All 810 probe trajectories", loc="left")
    ax_d.text(0.98, 0.96, "10 purchased · 2 change K", transform=ax_d.transAxes, ha="right", va="top", fontsize=7.4, color=TEAL, fontweight="bold")
    clean(ax_d, "y")

    return export_figure(
        fig,
        "fig4_executed_value",
        [ledger_path, provenance_path, frontier_path, probe_path],
        {
            "A": "All 720 paired executed bank values; no aggregation or sampling.",
            "B": "Histogram and rug use all 720 paired differences.",
            "C": "Six simultaneous max-t intervals from the staged frozen family table.",
            "D": "All 810 gross-to-net probe trajectories; purchased and action-changing probes are highlighted.",
        },
        {
            "banks": len(ledger),
            "mechanism_cells": ledger["mechanism_cell_id"].nunique(),
            "outer_folds": ledger["outer_fold"].nunique(),
            "intervals": len(frontier),
            "probe_trajectories": len(probe),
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
    require(len(states) == 1_113, "Figure 5 exact-state ledger must contain 1,113 rows")
    require(set(states["q"].unique()) == expected_q, "Figure 5 exact-state q support changed")
    require(states["deployed_action"].eq(2).all(), "Figure 5 exact states must all deploy fallback K=2")
    require(states["state"].eq("INDETERMINATE").all(), "Figure 5 exact states must all remain indeterminate")
    require((states["delta_lcb"] < 0).all(), "Figure 5 exact-state LCB unexpectedly crossed zero")
    require(len(campaigns) == 52_094 and campaigns["campaign_id"].nunique() == 7_442, "Figure 5 campaign-look ledger changed")
    require(len(values) == 52_094 and values["campaign_id"].nunique() == 7_442, "Figure 5 value ledger changed")
    require(set(campaigns["q"].unique()) == expected_q and set(values["q"].unique()) == expected_q, "Figure 5 q support changed")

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

    fig = plt.figure(figsize=(WIDTH_IN, 6.15), facecolor=WHITE)
    gs = fig.add_gridspec(
        2,
        12,
        left=0.095,
        right=0.975,
        bottom=0.085,
        top=0.94,
        height_ratios=[1.07, 1.0],
        width_ratios=[1.0] * 12,
        hspace=0.46,
        wspace=1.1,
    )
    ax_a = fig.add_subplot(gs[:, :4])
    ax_b = fig.add_subplot(gs[0, 4:])
    ax_c = fig.add_subplot(gs[1, 4:8])
    ax_d = fig.add_subplot(gs[1, 8:])
    evidence_tag(fig, "MECHANISM SIMULATION", 0.975)

    panel_label(ax_a, "A", x=-0.16, y=1.025)
    opportunity_matrix = final[["G_M_D_true", "G_A_D_true"]].to_numpy(dtype=float)
    opportunity_cmap = LinearSegmentedColormap.from_list("opportunity", ["#F7F7F4", "#DCEBE8", "#8AB8AE", TEAL])
    opportunity_image = ax_a.imshow(
        opportunity_matrix,
        aspect="auto",
        interpolation="nearest",
        cmap=opportunity_cmap,
        vmin=0,
        vmax=0.05,
        rasterized=True,
    )
    class_order = [0, 1, 2]
    counts = np.array([class_counts[value] for value in class_order])
    cumulative = counts.cumsum()
    starts = np.r_[0, cumulative[:-1]]
    centres = (starts + cumulative) / 2 - 0.5
    for boundary_value in cumulative[:-1]:
        ax_a.axhline(boundary_value - 0.5, color=WHITE, linewidth=1.0)
    ax_a.add_patch(Rectangle((-0.64, starts[1] - 0.5), 0.10, counts[1], facecolor=GOLD, edgecolor="none", clip_on=False, zorder=4))
    ax_a.set_xlim(-0.70, 1.72)
    ax_a.set_xticks([0, 1], ["full state", "deployable"])
    ax_a.set_yticks(
        centres,
        ["nonpositive\n2,132", "full-state only\n1,646", "deployable\n3,664"],
    )
    ax_a.tick_params(axis="y", length=0, pad=3)
    ax_a.set_title("Full-state versus\ndeployable gain", loc="left", pad=7)
    ax_a.text(0.02, 0.99, "q=14 · all 7,442 campaigns", transform=ax_a.transAxes, ha="left", va="top", fontsize=7.3, color=GRAY)
    cax_a = ax_a.inset_axes([0.84, 0.04, 0.035, 0.30])
    bar_a = fig.colorbar(opportunity_image, cax=cax_a, orientation="vertical")
    bar_a.set_ticks([0, 0.025, 0.05])
    bar_a.ax.yaxis.set_ticks_position("left")
    bar_a.ax.tick_params(labelsize=7.2, length=2, pad=1)
    bar_a.outline.set_linewidth(0.5)
    bar_a.ax.set_title("gain", fontsize=7.2, pad=2)
    for spine in ax_a.spines.values():
        spine.set_visible(False)

    panel_label(ax_b, "B", x=-0.06, y=1.04)
    path_matrix = campaigns.pivot(index="campaign_id", columns="q", values="delta_lcb")
    path_matrix = path_matrix.reindex(index=final["campaign_id"], columns=sorted(expected_q))
    require(path_matrix.shape == (7_442, 7) and not path_matrix.isna().any().any(), "Figure 5 LCB matrix is incomplete")
    lcb_cmap = LinearSegmentedColormap.from_list("costed_lcb", ["#3D2E4F", "#76617C", "#B79FA6", "#E7D7BD", PALE_GOLD])
    image_b = ax_b.imshow(path_matrix.to_numpy(), aspect="auto", cmap=lcb_cmap, vmin=-0.49, vmax=-0.06, interpolation="nearest", rasterized=True)
    for boundary_value in cumulative[:-1]:
        ax_b.axhline(boundary_value - 0.5, color=WHITE, linewidth=0.8)
    ax_b.set_xticks(np.arange(7), sorted(expected_q))
    ax_b.set_yticks(centres, ["nonpositive", "full-state only", "deployable"])
    ax_b.tick_params(axis="y", length=0, pad=3)
    ax_b.set_xlabel("registered pilot size q")
    ax_b.set_title("All 52,094 LCBs remain below zero", loc="left")
    cax_b = ax_b.inset_axes([0.90, 0.08, 0.02, 0.42])
    bar_b = fig.colorbar(image_b, cax=cax_b, orientation="vertical")
    bar_b.set_ticks([-0.45, -0.25, -0.07])
    bar_b.ax.tick_params(labelsize=7.2, length=2, pad=1)
    bar_b.outline.set_linewidth(0.5)
    bar_b.ax.set_title("LCB", fontsize=7.2, pad=2)
    for spine in ax_b.spines.values():
        spine.set_visible(False)

    panel_label(ax_c, "C", x=-0.14, y=1.055)
    qs = np.array(sorted(expected_q))
    information_bill = values.groupby("q")["C_info_total"].first().reindex(qs).to_numpy(dtype=float) / 16.0
    expected_bill = np.array([0.06875, 0.13125, 0.19375, 0.25625, 0.31875, 0.38125, 0.44375])
    require(bool(np.allclose(information_bill, expected_bill)), "Figure 5 information-cost path changed")
    for q in qs:
        frame = values.loc[values["q"].eq(q)].sort_values("campaign_id", kind="mergesort")
        rank = np.arange(len(frame), dtype=float)
        jitter = ((rank % 101.0) / 100.0 - 0.5) * 0.10
        ax_c.scatter(np.full(len(frame), q - 0.14) + jitter, frame["gross_gain_selected_realized"], s=2.7, color=TEAL, alpha=0.10, linewidth=0, rasterized=True, zorder=2)
        ax_c.scatter(np.full(len(frame), q + 0.14) + jitter, frame["gross_gain_oracle_realized"], s=2.7, marker="s", color=GOLD, alpha=0.10, linewidth=0, rasterized=True, zorder=3)
    ax_c.plot(qs, information_bill, color=VERMILLION, linewidth=1.8, marker="D", markersize=3.5, markerfacecolor=WHITE, zorder=5)
    ax_c.axhline(0, color=INK, linewidth=0.75)
    ax_c.set_xlim(1.2, 14.8)
    ax_c.set_ylim(-0.51, 0.49)
    ax_c.set_xticks(qs)
    ax_c.set_xlabel("pilot size q")
    ax_c.set_ylabel("campaign-scale value")
    ax_c.set_title("104,188 gains versus cost", loc="left")
    ax_c.legend(
        handles=[
            Line2D([0], [0], marker="o", linestyle="none", color=TEAL, markersize=4.5, label="selected gain"),
            Line2D([0], [0], marker="s", linestyle="none", color=GOLD, markersize=4.5, label="oracle gain"),
            Line2D([0], [0], marker="D", color=VERMILLION, markerfacecolor=WHITE, linewidth=1.4, markersize=4.0, label="information cost/N"),
        ],
        loc="upper left",
        bbox_to_anchor=(0.015, 0.985),
        handlelength=1.2,
        labelspacing=0.25,
        borderaxespad=0,
    )
    clean(ax_c, "y")

    panel_label(ax_d, "D", x=-0.09, y=1.055)
    q_values = sorted(expected_q)
    q_colours = ListedColormap(plt.get_cmap("Blues")(np.linspace(0.30, 0.92, len(q_values))))
    q_map = {q: q_colours(index) for index, q in enumerate(q_values)}
    markers = {0: "o", 1: "D", 2: "s"}
    for action, marker in markers.items():
        frame = states.loc[states["selected_action"].eq(action)]
        if frame.empty:
            continue
        ax_d.scatter(
            frame["n_pairs"],
            frame["delta_lcb"],
            s=25 if action == 1 else 10,
            marker=marker,
            c=[q_map[int(q)] for q in frame["q"]],
            alpha=0.50,
            edgecolor=WHITE if action == 1 else "none",
            linewidth=0.35 if action == 1 else 0,
            rasterized=True,
            zorder=3,
        )
    ax_d.axhline(0, color=INK, linewidth=0.8, linestyle=(0, (2, 2)))
    ax_d.set_xscale("log")
    ax_d.set_xlim(25, 1_850)
    ax_d.set_ylim(-0.505, 0.022)
    ax_d.set_xticks([50, 200, 800], ["50", "200", "800"])
    ax_d.set_yticks([-0.4, -0.2, 0.0])
    ax_d.set_xlabel("compatible confidence pairs")
    ax_d.set_ylabel("costed LCB")
    ax_d.set_title("1,113 exact states retain K=2", loc="left")
    ax_d.text(0.98, 0.06, "max LCB −0.0688", transform=ax_d.transAxes, ha="right", va="bottom", fontsize=7.2, color=VERMILLION, fontweight="bold")
    handles = [
        Line2D([0], [0], marker=markers[action], linestyle="none", color=INK, markersize=4.5, label=f"K={action}")
        for action in (0, 1, 2)
    ]
    require(float(states["delta_lcb"].max()) < -0.06, "Figure 5 top legend band is no longer data-free")
    ax_d.text(
        0.015,
        0.94,
        "nominal action",
        transform=ax_d.transAxes,
        ha="left",
        va="top",
        fontsize=7.2,
        color=GRAY,
    )
    ax_d.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.32, 0.95),
        ncol=3,
        handletextpad=0.18,
        columnspacing=0.35,
        borderaxespad=0,
    )
    clean(ax_d, "both")

    return export_figure(
        fig,
        "fig5_finite_campaign",
        [states_path, campaigns_path, values_path],
        {
            "A": "Hero panel uses all 7,442 q=14 campaigns and classifies the 1,646 full-state-only opportunities explicitly.",
            "B": "All 52,094 campaign-look lower bounds, ordered by the same final opportunity classes as panel A.",
            "C": "All 104,188 selected/oracle gain values plus the seven exact information bills; no subsampling.",
            "D": "All 1,113 exact states; colors encode q and markers encode nominal action, while deployment remains K=2 throughout.",
        },
        {
            "campaigns": campaigns["campaign_id"].nunique(),
            "campaign_looks": len(campaigns),
            "gain_values": 2 * len(values),
            "exact_states": len(states),
            "full_state_only_gap": class_counts[1],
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

    require(len(scores) == 1_540, "Figure 6 score table must contain 1,540 rows")
    require(len(fixtures) == 900, "Figure 6 score-opportunity table must contain 900 rows")
    require(len(fixture_values) == 500, "Figure 6 paired-value table must contain 500 rows")
    require(set(risk["partition"]) == {"risk_lock", "null_validation"}, "Figure 6 risk partitions changed")
    expected_active = fixture_values["diagnostic_score"].gt(tau)
    require(bool(np.array_equal(fixture_values["active"].astype(bool).to_numpy(), expected_active.to_numpy())), "Figure 6 strict score threshold changed")
    active = fixture_values["active"].astype(bool)
    fallback = ~active
    harm_removed = fallback & fixture_values["greedy_delta"].lt(0)
    gain_declined = fallback & fixture_values["greedy_delta"].gt(0)
    require((int(active.sum()), int(gain_declined.sum()), int(harm_removed.sum())) == (342, 90, 68), "Figure 6 paired-value categories changed")
    require(bool(np.allclose(fixture_values.loc[active, "greedy_delta"], fixture_values.loc[active, "gated_delta"], atol=1e-14, rtol=0)), "Figure 6 active values changed under gating")
    require(bool(np.allclose(fixture_values.loc[fallback, "gated_delta"], 0.0, atol=1e-14, rtol=0)), "Figure 6 fallback values must be zero")

    fig = plt.figure(figsize=(WIDTH_IN, 5.75), facecolor=WHITE)
    gs = fig.add_gridspec(
        2,
        2,
        left=0.095,
        right=0.90,
        bottom=0.095,
        top=0.94,
        hspace=0.45,
        wspace=0.34,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])
    evidence_tag(fig, "MECHANISM SIMULATION", 0.90)

    panel_label(ax_a, "A", x=-0.13)
    partition_order = ["NULL tuning", "NULL risk lock", "NULL validation", "positive validation"]
    colours = {"NULL tuning": MID_GRAY, "NULL risk lock": BLUE, "NULL validation": NAVY, "positive validation": TEAL}
    styles = {"NULL tuning": (0, (5, 2)), "NULL risk lock": (0, (4, 1, 1, 1)), "NULL validation": "-", "positive validation": "-"}
    for partition in partition_order:
        data = np.sort(scores.loc[scores["partition"].eq(partition), "diagnostic_score"].to_numpy(dtype=float))
        y = np.arange(1, len(data) + 1, dtype=float) / len(data)
        ax_a.step(data, y, where="post", color=colours[partition], linestyle=styles[partition], linewidth=1.45, label=f"{partition} (n={len(data)})")
    ax_a.axvline(tau, color=VERMILLION, linewidth=1.15, linestyle=(0, (3, 2)), label=f"frozen τ={tau:.4f}")
    ax_a.set_xlabel("evaluation score")
    ax_a.set_ylabel("empirical cumulative probability")
    ax_a.set_title("Full held-out score distributions", loc="left")
    ax_a.legend(loc="lower right", handlelength=1.5, labelspacing=0.25)
    clean(ax_a, "both")

    panel_label(ax_b, "B", x=-0.13)
    for partition, colour, marker, label in [
        ("NULL_VALIDATION", NAVY, "o", "NULL (n=400)"),
        ("POSITIVE_VALIDATION", TEAL, "^", "positive (n=500)"),
    ]:
        frame = fixtures.loc[fixtures["partition"].eq(partition)]
        ax_b.scatter(frame["G_M_eval_only"], frame["diagnostic_score"], s=10, marker=marker, color=colour, alpha=0.48, edgecolor="none", rasterized=True, label=label)
    ax_b.axhline(tau, color=VERMILLION, linewidth=1.1, linestyle=(0, (3, 2)))
    ax_b.text(0.98, tau + 0.003, "activate above τ", transform=ax_b.get_yaxis_transform(), ha="right", fontsize=7.2, color=VERMILLION, fontweight="bold")
    ax_b.set_xlabel("full-state opportunity (evaluation only)")
    ax_b.set_ylabel("evaluation score")
    ax_b.set_title("All 900 held-out score–opportunity pairs", loc="left")
    ax_b.legend(loc="upper left", handletextpad=0.4)
    clean(ax_b, "both")

    panel_label(ax_c, "C", x=-0.13)
    ax_c.set_axis_off()
    ax_c.text(0.0, 1.04, "Risk control and retained sensitivity", transform=ax_c.transAxes, ha="left", va="bottom", fontsize=9.1, fontweight="bold")
    risk_ax = ax_c.inset_axes([0.10, 0.52, 0.88, 0.34])
    risk_rows = risk.set_index("partition").loc[["risk_lock", "null_validation"]]
    risk_y = np.array([1.0, 0.0])
    risk_upper = risk_rows["ucb_99p5"].to_numpy(dtype=float) * 100.0
    risk_ax.errorbar(np.zeros(2), risk_y, xerr=np.vstack([np.zeros(2), risk_upper]), fmt="o", color=NAVY, markerfacecolor=WHITE, markeredgewidth=1.0, markersize=5.2, capsize=3.0, linewidth=1.2, zorder=3)
    risk_ax.axvline(5.0, color=VERMILLION, linewidth=1.05, linestyle=(0, (3, 2)))
    for y, value in zip(risk_y, risk_upper):
        risk_ax.text(value + 0.15, y, f"UCB {value:.2f}%", ha="left", va="center", fontsize=7.2, fontweight="bold")
    risk_ax.text(4.95, 1.30, "5% limit", ha="right", va="bottom", fontsize=7.2, color=VERMILLION, fontweight="bold")
    risk_ax.set_yticks(risk_y, ["risk lock\n0/500", "validation\n0/400"])
    risk_ax.set_xlim(-0.1, 5.7)
    risk_ax.set_ylim(-0.42, 1.38)
    risk_ax.set_xticks([0, 2.5, 5.0])
    risk_ax.set_xlabel("false-activation risk (%)", labelpad=1.5)
    clean(risk_ax, "x")

    sensitivity_ax = ax_c.inset_axes([0.10, 0.07, 0.88, 0.25])
    sensitivity_point = 342 / 500
    sensitivity_lo = 0.6412492396559966
    sensitivity_hi = 0.7245585280148439
    sensitivity_ax.errorbar(
        [100 * sensitivity_point],
        [0],
        xerr=np.array([[100 * (sensitivity_point - sensitivity_lo)], [100 * (sensitivity_hi - sensitivity_point)]]),
        fmt="o",
        color=TEAL,
        markerfacecolor=TEAL,
        markersize=5.5,
        capsize=3.0,
        linewidth=1.25,
        zorder=3,
    )
    sensitivity_ax.set_yticks([0], ["positive\n342/500"])
    sensitivity_ax.set_xlim(60, 76)
    sensitivity_ax.set_ylim(-0.48, 0.56)
    sensitivity_ax.set_xticks([60, 68, 76])
    sensitivity_ax.set_xlabel("sensitivity (%)", labelpad=1.5)
    sensitivity_ax.text(60.2, 0.34, "95% exact interval 64.1–72.5%", ha="left", va="center", fontsize=7.2, color=GRAY)
    clean(sensitivity_ax, "x")

    panel_label(ax_d, "D", x=-0.13)
    group_specs = [
        (active, TEAL, 0.14, 0.45, "unchanged active"),
        (gain_declined, GOLD, 0.42, 0.72, "small gains declined"),
        (harm_removed, VERMILLION, 0.52, 0.84, "harms removed"),
    ]
    for mask, colour, alpha, width, _ in group_specs:
        subset = fixture_values.loc[mask]
        forced = subset["greedy_delta"].to_numpy(dtype=float)
        gated = subset["gated_delta"].to_numpy(dtype=float)
        segments = np.stack([np.column_stack([np.zeros(len(subset)), forced]), np.column_stack([np.ones(len(subset)), gated])], axis=1)
        ax_d.add_collection(LineCollection(segments, colors=colour, linewidths=width, alpha=alpha, rasterized=True, zorder=1))
        ax_d.scatter(np.zeros(len(subset)), forced, s=7.0, color=colour, alpha=min(alpha + 0.10, 0.72), edgecolor="none", rasterized=True, zorder=2)
        ax_d.scatter(np.ones(len(subset)), gated, s=7.0, color=colour, alpha=min(alpha + 0.10, 0.72), edgecolor="none", rasterized=True, zorder=2)
    ax_d.axhline(0, color=INK, linewidth=0.85, zorder=0)
    ax_d.set_xlim(-0.25, 1.25)
    ax_d.set_ylim(-0.085, 0.225)
    ax_d.set_xticks([0, 1], ["forced active", "frozen gate"])
    ax_d.set_ylabel("fixture-level value relative to K=0")
    ax_d.set_title("All 500 paired positive-fixture values", loc="left")
    ax_d.text(0.04, 0.97, "unchanged\n342", transform=ax_d.transAxes, ha="left", va="top", fontsize=7.2, color=TEAL, fontweight="bold", linespacing=0.92)
    ax_d.text(0.50, 0.97, "declined\n90", transform=ax_d.transAxes, ha="center", va="top", fontsize=7.2, color=GOLD, fontweight="bold", linespacing=0.92)
    ax_d.text(0.96, 0.97, "harm removed\n68", transform=ax_d.transAxes, ha="right", va="top", fontsize=7.2, color=VERMILLION, fontweight="bold", linespacing=0.92)
    clean(ax_d, "y")

    return export_figure(
        fig,
        "fig6_risk_validation",
        [scores_path, fixtures_path, risk_path, values_path],
        {
            "A": "All 1,540 scores from four disjoint partitions, shown as ECDFs.",
            "B": "All 900 held-out score-opportunity records; marker shape and color encode partition.",
            "C": "One-sided 99.5% risk UCBs and the separate two-sided 95% sensitivity interval are not combined.",
            "D": "All 500 paired forced-active and gated values; category counts are exact.",
        },
        {
            "scores": len(scores),
            "score_opportunity_pairs": len(fixtures),
            "risk_partitions": len(risk),
            "paired_values": len(fixture_values),
        },
    )


BUILDERS = {
    "3": build_figure3,
    "4": build_figure4,
    "5": build_figure5,
    "6": build_figure6,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--figures",
        nargs="+",
        choices=sorted(BUILDERS),
        default=sorted(BUILDERS),
        help="Main figure numbers to rebuild (default: 3 4 5 6).",
    )
    args = parser.parse_args()
    apply_style()
    records: dict[str, object] = {}
    for number in args.figures:
        records[number] = BUILDERS[number]()
    build_record = {
        "builder": str(Path(__file__).relative_to(ROOT)),
        "builder_sha256": sha256(Path(__file__)),
        "backend": "Python/matplotlib",
        "figures": records,
        "data_changes": "One lossless six-column projection of the authoritative 720-bank reconciliation ledger was staged for Figure 4; no rows or values were changed.",
        "no_fabrication": True,
    }
    record_path = FIGURES / "main_figures_3_6_build_record.json"
    record_path.write_text(json.dumps(build_record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"built": list(args.figures), "record": str(record_path.relative_to(ROOT))}, sort_keys=True))


if __name__ == "__main__":
    main()
