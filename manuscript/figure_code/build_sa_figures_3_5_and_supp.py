#!/usr/bin/env python3
"""Build the exact/mechanism figures for the six-figure SA release.

This is a presentation-only rebuild from staged publication tables.  It does
not refit, resample, or synthesize any scientific result.  Main Figures 3--5
and two supplementary diagnostic figures share the visual grammar in
``sa_figstyle.py`` and retain deterministic source-data assertions.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D

from sa_figstyle import (
    AUTHORIZED,
    COMPARATOR,
    CRITERION,
    FALLBACK,
    GRID,
    HEIGHT_IN,
    INK,
    NEGATIVE,
    NEUTRAL,
    PANEL,
    PALE_AUTHORIZED,
    PALE_NEGATIVE,
    POSITIVE,
    SECONDARY,
    SURFACE,
    WHITE,
    WIDTH_IN,
    WITHHELD,
    apply_style,
    card_axis,
    export_figure,
    panel_label,
    provenance_tag,
    sha256,
)


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "figure_source_data"
FIGURES = ROOT / "figures"

PURPLE = "#77658A"
PALE_PURPLE = "#EFEAF3"
CONTEXT_BLUE = "#6C8EAD"
CONTEXT_PURPLE = "#8C6D8C"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def _source_paths(*names: str) -> list[Path]:
    paths = [SOURCE / name for name in names]
    for path in paths:
        require(path.is_file(), f"Missing source data: {path}")
    return paths


def build_figure3() -> dict[str, object]:
    phase_path, boundary_path, slice_path = _source_paths(
        "main_fig4a_n_alpha_phase_map.csv",
        "main_fig4b_selected_alpha_boundaries.csv",
        "main_fig4c_n16_exact_slice.csv",
    )
    phase = pd.read_csv(phase_path)
    boundary = pd.read_csv(boundary_path)
    exact_slice = pd.read_csv(slice_path).sort_values("q", kind="mergesort")

    require(len(phase) == 21_901, "Figure 3 requires 21,901 exact cells")
    require(phase["N"].nunique() == 121, "Figure 3 campaign-size grid changed")
    require(phase["alpha"].nunique() == 181, "Figure 3 alpha grid changed")
    require(len(boundary) == 484, "Figure 3 boundary table changed")
    require(len(exact_slice) == 15 and set(exact_slice["q"]) == set(range(1, 16)), "Figure 3 N=16 slice changed")

    registered = 0.02 / 7.0
    q_slice = exact_slice["q"].to_numpy(dtype=int)
    probability = exact_slice["boundary_null_probability"].to_numpy(dtype=float)
    minimum_index = int(np.argmin(probability))
    require(int(q_slice[minimum_index]) == 11, "Figure 3 optimum q changed")
    require(math.isclose(float(probability[minimum_index]), 1 / 56, abs_tol=1e-14), "Figure 3 minimum probability changed")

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
        left=0.082,
        right=0.935,
        bottom=0.085,
        top=0.925,
        height_ratios=[1.58, 1.0],
        hspace=0.40,
        wspace=1.18,
    )
    ax_a = fig.add_subplot(gs[0, :])
    ax_b = fig.add_subplot(gs[1, :5])
    ax_c = fig.add_subplot(gs[1, 6:])
    provenance_tag(fig, "Exact calculation", SECONDARY)

    panel_label(ax_a, "A", x=-0.050)
    levels = np.array([0.03, 0.10, 0.20, 0.30, 0.45, 0.60, 0.75])
    cmap = ListedColormap(["#EDF4F3", "#D9E9E7", "#BDD9D5", "#91C4BD", "#5BA69B", FALLBACK])
    cmap.set_bad(PALE_NEGATIVE)
    norm = BoundaryNorm(levels, cmap.N)
    field = ax_a.contourf(
        n_values,
        log_alpha,
        np.ma.masked_invalid(grid),
        levels=levels,
        cmap=cmap,
        norm=norm,
        antialiased=True,
    )
    # Rasterize only the dense exact-cell field. Axes, contours, labels and
    # annotations remain vector, while the PDF avoids the malformed long-path
    # content stream seen in an earlier manuscript build.
    field.set_zorder(0)
    ax_a.set_rasterization_zorder(0.5)
    contour_levels = [0.10, 0.20, 0.30, 0.45]
    lines = ax_a.contour(
        n_values,
        log_alpha,
        np.ma.masked_invalid(grid),
        levels=contour_levels,
        colors=WHITE,
        linewidths=0.78,
        alpha=0.96,
    )
    contour_labels = ax_a.clabel(
        lines,
        fmt=lambda value: f"q†/N={value:.2g}",
        fontsize=7.0,
        inline=True,
        inline_spacing=5,
        colors=INK,
        manual=[
            (108, math.log10(0.0010)),
            (70, math.log10(0.00034)),
            (52, math.log10(0.00035)),
            (31, math.log10(0.0015)),
        ],
    )
    for label in contour_labels:
        label.set_bbox({"boxstyle": "round,pad=0.10", "facecolor": WHITE, "edgecolor": "none", "alpha": 0.9})

    feasible = phase.loc[phase["feasible"].astype(bool)]
    first_feasible = feasible.groupby("N", as_index=False)["alpha"].min()
    ax_a.plot(first_feasible["N"], np.log10(first_feasible["alpha"]), color=INK, linewidth=1.35, zorder=4)
    ax_a.scatter([16], [math.log10(registered)], s=48, marker="D", color=WITHHELD, edgecolor=WHITE, linewidth=0.8, zorder=5)
    ax_a.annotate(
        "N=16, α=0.02/7 · infeasible",
        xy=(16, math.log10(registered)),
        xytext=(31, math.log10(0.0067)),
        fontsize=7.0,
        color=INK,
        arrowprops={"arrowstyle": "-", "color": SECONDARY, "lw": 0.7},
        bbox={"boxstyle": "round,pad=0.18", "facecolor": WHITE, "edgecolor": GRID, "alpha": 0.96},
    )
    ax_a.text(12, math.log10(2.0e-4), "No qualifying pilot", fontsize=7.2, color=NEGATIVE, fontweight="bold")
    ax_a.text(94, math.log10(3.8e-2), "Qualifying q exists", fontsize=7.2, color=POSITIVE, fontweight="bold", ha="center")
    ax_a.set_xlim(8, 128)
    ax_a.set_xticks([16, 32, 64, 96, 128])
    alpha_ticks = [1e-4, 1e-3, 1e-2, 1e-1]
    ax_a.set_yticks(np.log10(alpha_ticks), ["0.0001", "0.001", "0.01", "0.1"])
    ax_a.set_xlabel("campaign size N")
    ax_a.set_ylabel("one-sided test size α")
    ax_a.set_title("Exact evidence boundary across 21,901 design cells", loc="left", pad=7)
    cbar = fig.colorbar(field, ax=ax_a, pad=0.012, fraction=0.026)
    cbar.set_ticks([0.10, 0.20, 0.30, 0.45, 0.60])
    cbar.set_label("minimum qualifying fraction q†/N", fontsize=7.2, labelpad=3)
    cbar.outline.set_linewidth(0.5)
    card_axis(ax_a)

    panel_label(ax_b, "B", x=-0.17)
    ax_b.axhspan(8e-4, registered, color=PALE_AUTHORIZED, zorder=0)
    ax_b.plot(q_slice, probability, color=FALLBACK, linewidth=1.55, zorder=2)
    ax_b.scatter(q_slice, probability, s=25, facecolor=WHITE, edgecolor=FALLBACK, linewidth=0.9, zorder=3)
    ax_b.scatter([11], [probability[minimum_index]], s=46, marker="D", color=WITHHELD, edgecolor=WHITE, linewidth=0.75, zorder=4)
    ax_b.axhline(registered, color=CRITERION, linewidth=1.05, linestyle=(0, (3, 2)))
    ax_b.annotate(
        "best q=11: 0.01786\n6.25× registered α",
        xy=(11, probability[minimum_index]),
        xytext=(3.3, 0.0060),
        fontsize=7.0,
        color=NEGATIVE,
        arrowprops={"arrowstyle": "-", "color": SECONDARY, "lw": 0.7},
    )
    ax_b.set_yscale("log")
    ax_b.set_xlim(0.5, 15.5)
    ax_b.set_ylim(8e-4, 0.68)
    ax_b.set_xticks([1, 3, 5, 7, 9, 11, 13, 15])
    ax_b.set_yticks([registered, 0.01, 0.03, 0.1, 0.3], ["0.00286", "0.01", "0.03", "0.1", "0.3"])
    ax_b.set_xlabel("pilot size q at N=16")
    ax_b.set_ylabel("boundary-null probability")
    ax_b.set_title("No q reaches the N=16 boundary", loc="left", pad=7)
    card_axis(ax_b, "both")

    panel_label(ax_c, "C", x=-0.13)
    alpha_order = [0.001, registered, 0.01, 0.05]
    alpha_labels = ["α=0.001", "registered α=0.02/7", "α=0.01", "α=0.05"]
    colours = [COMPARATOR, WITHHELD, CONTEXT_BLUE, CONTEXT_PURPLE]
    styles = [(0, (2, 2)), "-", (0, (5, 2)), (0, (1, 2))]
    candidates = boundary["alpha"].unique()
    registered_frame: pd.DataFrame | None = None
    for alpha, label, colour, style in zip(alpha_order, alpha_labels, colours, styles):
        chosen = candidates[np.argmin(np.abs(candidates - alpha))]
        frame = boundary.loc[np.isclose(boundary["alpha"], chosen)].sort_values("N", kind="mergesort")
        salient = math.isclose(alpha, registered, abs_tol=1e-12)
        ax_c.plot(
            frame["N"],
            frame["minimum_feasible_q"],
            color=colour,
            linewidth=2.0 if salient else 1.15,
            linestyle=style,
            marker="o" if salient else None,
            markersize=2.4 if salient else 0,
            alpha=1.0 if salient else 0.85,
            label=label,
        )
        if salient:
            registered_frame = frame
    require(registered_frame is not None, "Registered boundary missing")
    first = registered_frame.loc[registered_frame["feasible"].astype(bool)].iloc[0]
    require(int(first["N"]) == 25 and int(first["minimum_feasible_q"]) == 14, "Figure 3 first not-excluded point changed")
    ax_c.scatter([25], [14], s=46, marker="D", color=WITHHELD, edgecolor=WHITE, linewidth=0.75, zorder=4)
    ax_c.annotate(
        "first not excluded\nN=25, q†=14",
        xy=(25, 14),
        xytext=(43, 17.0),
        fontsize=7.0,
        arrowprops={"arrowstyle": "-", "color": SECONDARY, "lw": 0.7},
    )
    ax_c.set_xlim(8, 128)
    ax_c.set_ylim(0, 20.5)
    ax_c.set_xticks([16, 32, 64, 96, 128])
    ax_c.set_xlabel("campaign size N")
    ax_c.set_ylabel("minimum qualifying pilot q†", labelpad=2)
    ax_c.set_title("The noiseless boundary first stops excluding a design at N=25", loc="left", pad=7)
    ax_c.legend(loc="lower right", ncol=2, handlelength=1.6, columnspacing=0.8)
    card_axis(ax_c, "y")

    return export_figure(
        fig,
        root=ROOT,
        stem="fig3_evidence_boundary",
        sources=[phase_path, boundary_path, slice_path],
        panel_notes={
            "A": "All 21,901 exact design cells; only the dense filled field is rasterized at 600 dpi to protect PDF content-stream integrity.",
            "B": "All q=1,...,15 values for the registered N=16 design.",
            "C": "Registered alpha is emphasized; this is a necessary best-case boundary, not a sufficient deployment condition.",
        },
        data_counts={
            "phase_cells": len(phase),
            "campaign_sizes": phase["N"].nunique(),
            "alpha_values": phase["alpha"].nunique(),
            "n16_q_values": len(exact_slice),
            "first_not_excluded_N": 25,
            "first_not_excluded_q": 14,
        },
    )


def _load_figure4_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[Path]]:
    ledger_path, provenance_path, frontier_path, reconciliation_path = _source_paths(
        "main_fig4_bank_reconciliation_compact.csv",
        "main_fig4_bank_reconciliation_compact.provenance.json",
        "main_fig2a_frontier.csv",
        "main_fig2b_reconciliation.csv",
    )
    ledger = pd.read_csv(ledger_path)
    frontier = pd.read_csv(frontier_path).sort_values("lambda", kind="mergesort")
    reconciliation = pd.read_csv(reconciliation_path)
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))

    required = {
        "bank_id",
        "mechanism_cell_id",
        "outer_fold",
        "Uexec_selK",
        "Uexec_fixedK2",
        "executed_gain_selector_vs_fixed2",
    }
    require(set(ledger.columns) == required, "Figure 4 ledger columns changed")
    require(len(ledger) == 720 and ledger["bank_id"].nunique() == 720, "Figure 4 requires 720 unique banks")
    require(provenance["output_sha256"] == sha256(ledger_path), "Figure 4 provenance hash failed")
    require(len(frontier) == 6 and len(reconciliation) == 5, "Figure 4 staged record counts changed")

    paired = ledger["Uexec_selK"].to_numpy(dtype=float) - ledger["Uexec_fixedK2"].to_numpy(dtype=float)
    reported = ledger["executed_gain_selector_vs_fixed2"].to_numpy(dtype=float)
    require(bool(np.allclose(paired, reported, atol=5e-13, rtol=0)), "Figure 4 paired differences do not reconcile")
    equal = np.isclose(paired, 0.0, atol=5e-13, rtol=0)
    positive = paired > 5e-13
    negative = paired < -5e-13
    require((int(equal.sum()), int(positive.sum()), int(negative.sum())) == (487, 74, 159), "Figure 4 sign counts changed")
    require(math.isclose(float(paired.mean()), -0.0008143706597222677, abs_tol=5e-15), "Figure 4 paired mean changed")
    require(math.isclose(float(paired.min() * 1000), -92.3802083333318, abs_tol=5e-11), "Figure 4 negative extreme changed")
    require(math.isclose(float(paired.max() * 1000), 53.1374999999996, abs_tol=5e-11), "Figure 4 positive extreme changed")

    expected_reconciliation = np.array(
        [
            [0.005548969907407399, 0.005548969907407399],
            [0.006397238136573871, 0.01194620804398127],
            [0.000100996817129637, 0.012047204861110907],
            [-0.012861575520833175, -0.0008143706597222682],
            [-0.0008143706597222682, -0.0008143706597222682],
        ]
    )
    actual = reconciliation[["display_value", "cumulative_value"]].to_numpy(dtype=float)
    require(bool(np.allclose(actual, expected_reconciliation, atol=5e-15, rtol=0)), "Figure 4 reconciliation changed")
    require(math.isclose(float(paired.mean()), float(reconciliation.iloc[-1]["cumulative_value"]), abs_tol=5e-15), "Figure 4 mean and executed total diverged")

    lcb = frontier["simultaneous_lcb"].to_numpy(dtype=float)
    ucb = frontier["simultaneous_ucb"].to_numpy(dtype=float)
    require(bool(np.all(lcb < 0)), "A Figure 4 simultaneous LCB is nonnegative")
    crosses = (lcb <= 0) & (ucb >= 0)
    require(int(crosses.sum()) == 1 and math.isclose(float(frontier.loc[crosses, "lambda_label"].iloc[0]), 0.0), "Figure 4 zero-crossing count changed")
    require(bool(np.all(ucb[~crosses] < 0)), "Figure 4 noncrossing intervals changed")
    require(frontier["reps"].eq(2000).all(), "Figure 4 bootstrap count changed")
    require(np.allclose(frontier["max_t_critical_value"], 3.15801796218, atol=5e-12, rtol=0), "Figure 4 max-t critical value changed")
    return ledger, frontier, reconciliation, [ledger_path, provenance_path, frontier_path, reconciliation_path]


def build_figure4() -> dict[str, object]:
    ledger, frontier, reconciliation, sources = _load_figure4_data()
    paired = ledger["executed_gain_selector_vs_fixed2"].to_numpy(dtype=float)
    equal = np.isclose(paired, 0.0, atol=5e-13, rtol=0)
    positive = paired > 5e-13
    negative = paired < -5e-13

    fig = plt.figure(figsize=(WIDTH_IN, HEIGHT_IN), facecolor=WHITE)
    gs = fig.add_gridspec(
        2,
        12,
        left=0.082,
        right=0.952,
        bottom=0.09,
        top=0.91,
        height_ratios=[1.02, 0.93],
        hspace=0.43,
        wspace=0.75,
    )
    ax_a = fig.add_subplot(gs[0, :7])
    ax_c = fig.add_subplot(gs[0, 7:])
    ax_b = fig.add_subplot(gs[1, :])
    provenance_tag(fig, "Mechanism simulation", COMPARATOR)

    # A: signed waterfall with a truthful, uninflated small policy step.
    panel_label(ax_a, "A", x=-0.13)
    increments = reconciliation["display_value"].to_numpy(dtype=float)[:4] * 1000
    cumulative = reconciliation["cumulative_value"].to_numpy(dtype=float)[:4] * 1000
    executed_total = float(reconciliation.iloc[-1]["cumulative_value"]) * 1000
    bottoms = np.r_[0.0, cumulative[:3]]
    for index, (increment, bottom) in enumerate(zip(increments, bottoms)):
        colour = POSITIVE if increment >= 0 else NEGATIVE
        ax_a.bar(index, increment, width=0.58, bottom=bottom, color=colour, edgecolor=WHITE, linewidth=0.7, zorder=3)
        if index < 3:
            ax_a.plot([index + 0.29, index + 0.71], [cumulative[index], cumulative[index]], color=SECONDARY, linewidth=0.8, linestyle=(0, (2, 2)), zorder=2)
    ax_a.bar(4, executed_total, width=0.58, bottom=0, color=NEGATIVE, edgecolor=WHITE, linewidth=0.7, zorder=3)
    ax_a.axhline(0, color=INK, linewidth=0.85)
    labels = ["+5.549", "+6.397", "+0.101", "−12.862"]
    for index, (increment, bottom, label) in enumerate(zip(increments, bottoms, labels)):
        top = bottom + increment
        if index == 2:
            # The 0.101 step remains at true scale. A bracket/callout makes it
            # legible without inventing a minimum bar height.
            ax_a.annotate(
                label,
                xy=(index, top),
                xytext=(index + 0.36, top + 1.05),
                ha="left",
                va="bottom",
                fontsize=7.0,
                fontweight="bold",
                color=POSITIVE,
                arrowprops={"arrowstyle": "-[", "color": POSITIVE, "lw": 0.75, "mutation_scale": 4},
            )
        elif increment > 0:
            ax_a.text(index, top + 0.48, label, ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=POSITIVE)
        else:
            ax_a.text(
                index + 0.36,
                bottom + increment / 2,
                label,
                ha="left",
                va="center",
                fontsize=7.0,
                fontweight="bold",
                color=NEGATIVE,
                bbox={"facecolor": WHITE, "edgecolor": "none", "alpha": 0.96, "pad": 0.35},
                zorder=5,
            )
    ax_a.text(4, executed_total - 0.45, "−0.814", ha="center", va="top", fontsize=7.0, fontweight="bold", color=NEGATIVE)
    ax_a.set_xlim(-0.55, 4.65)
    ax_a.set_ylim(-2.8, 15.0)
    ax_a.set_xticks(range(5), ["surrogate", "value\nsource", "policy\nrule", "baseline\nK=1→2", "executed"])
    ax_a.set_ylabel(r"value contrast ($\times 10^{-3}$)")
    ax_a.set_title("The executed comparator reverses the surrogate gain", loc="left", pad=7)
    card_axis(ax_a, "y")

    # C: the inferential family. Integrity fix: only lambda=0 crosses zero.
    panel_label(ax_c, "C", x=-0.16)
    y = np.arange(len(frontier))[::-1]
    points = frontier["point"].to_numpy(dtype=float) * 1000
    lo = frontier["simultaneous_lcb"].to_numpy(dtype=float) * 1000
    hi = frontier["simultaneous_ucb"].to_numpy(dtype=float) * 1000
    ax_c.axvline(0, color=CRITERION, linewidth=1.0, linestyle=(0, (3, 2)), zorder=1)
    for yy, centre, lower, upper in zip(y, points, lo, hi):
        ax_c.hlines(yy, lower, upper, color=FALLBACK, linewidth=2.8, zorder=2)
        ax_c.plot([lower, upper], [yy, yy], "|", color=INK, markersize=6.5, markeredgewidth=0.8, zorder=3)
        ax_c.scatter(centre, yy, s=28, facecolor=WHITE, edgecolor=FALLBACK, linewidth=1.0, zorder=4)
    policy_labels = [
        "Greedy · λ=0",
        "Legacy · 0.25",
        "α=0.20 · 0.84",
        "α=0.10 · 1.28",
        "α=0.05 · 1.64",
        "α=0.003 · 2.75",
    ]
    ax_c.set_yticks(y, policy_labels)
    ax_c.set_xlim(-14.5, 1.2)
    ax_c.set_xticks([-14, -10, -6, -2, 0])
    ax_c.set_xlabel(r"executed value $\Delta$ ($\times 10^{-3}$)")
    ax_c.set_title("No rule has a positive simultaneous lower bound", loc="left", pad=7)
    card_axis(ax_c, "x")

    # B: every nonzero paired shift on a symlog axis; zero banks are counted.
    panel_label(ax_b, "B", x=-0.075)
    scaled = paired * 1000
    rng = np.random.default_rng(11)
    specs = [
        (scaled[negative], NEGATIVE, -0.36, "selector worse", -112),
        (scaled[positive], POSITIVE, 0.28, "selector better", 1.15),
    ]
    for values, colour, base, label, text_x in specs:
        offsets = rng.uniform(-0.14, 0.14, len(values))
        ax_b.scatter(values, np.full(len(values), base) + offsets, s=10, color=colour, alpha=0.72, linewidth=0, rasterized=True, zorder=3)
        ax_b.text(text_x, base + 0.22, f"{label} · n={len(values)}", color=colour, fontsize=7.0, fontweight="bold", ha="left", va="bottom")
    mean_scaled = float(scaled.mean())
    ax_b.axvline(0, color=SECONDARY, linewidth=0.8, zorder=1)
    ax_b.axvline(mean_scaled, color=INK, linewidth=0.65, linestyle=(0, (2, 2)), zorder=2)
    ax_b.scatter([mean_scaled], [0.70], marker="D", s=34, color=INK, zorder=5)
    ax_b.annotate(
        r"mean $-0.814\times 10^{-3}$",
        (mean_scaled, 0.70),
        textcoords="offset points",
        xytext=(-8, 0),
        ha="right",
        va="center",
        fontsize=7.0,
        fontweight="bold",
    )
    ax_b.text(
        0.98,
        0.13,
        "487 of 720 banks\nexactly unchanged\n(not plotted)",
        transform=ax_b.transAxes,
        ha="right",
        va="center",
        fontsize=7.0,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.34", "facecolor": WHITE, "edgecolor": GRID, "alpha": 0.97},
    )
    ax_b.set_xscale("symlog", linthresh=1.0, linscale=0.55)
    ax_b.set_xlim(-130, 75)
    ax_b.set_ylim(-0.72, 0.88)
    ax_b.set_xticks([-100, -30, -10, -3, -1, 0, 1, 3, 10, 30, 60])
    ax_b.set_xticklabels(["−100", "−30", "−10", "−3", "−1", "0", "1", "3", "10", "30", "60"])
    ax_b.set_yticks([])
    ax_b.set_xlabel(r"executed utility, frozen selector $-$ fixed $K_0=2$ ($\times 10^{-3}$, symlog)")
    ax_b.set_title("Most banks are unchanged; declines outnumber gains", loc="left", pad=7)
    card_axis(ax_b, "x")

    return export_figure(
        fig,
        root=ROOT,
        stem="fig4_executed_value",
        sources=sources,
        panel_notes={
            "A": "Exact five-stage signed reconciliation; the 0.101 step remains at true height and is revealed by a bracket callout.",
            "B": "All 233 nonzero bank shifts are displayed on a symmetric-log axis with deterministic seed-11 vertical offsets; 487 exact zeros are counted separately.",
            "C": "Six simultaneous max-t intervals. Exactly one interval (lambda=0) crosses zero; all six lower bounds are negative.",
        },
        data_counts={
            "banks": len(ledger),
            "unchanged": int(equal.sum()),
            "selector_better": int(positive.sum()),
            "selector_worse": int(negative.sum()),
            "mean_difference_x1e3": mean_scaled,
            "frontier_intervals": len(frontier),
            "bootstrap_replicates": 2000,
            "reconciliation_stages": len(reconciliation),
        },
    )


def _load_figure5_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[int, int], list[Path]]:
    states_path, campaigns_path, values_path = _source_paths(
        "main_fig3_exact_observation_states.csv",
        "main_fig3_unit_level_campaigns.csv.gz",
        "main_fig3_campaign_values.csv.gz",
    )
    states = pd.read_csv(states_path)
    campaigns = pd.read_csv(campaigns_path)
    values = pd.read_csv(values_path)
    q_set = {2, 4, 6, 8, 10, 12, 14}
    require(len(states) == 1_113 and set(states["q"].unique()) == q_set, "Figure 5 exact-state ledger changed")
    require(states["deployed_action"].eq(2).all() and states["state"].eq("INDETERMINATE").all(), "Figure 5 deployment states changed")
    require((states["delta_lcb"] < 0).all(), "Figure 5 exact-state LCB crossed zero")
    require(len(campaigns) == 52_094 and campaigns["campaign_id"].nunique() == 7_442, "Figure 5 campaign ledger changed")
    require(len(values) == 52_094 and values["campaign_id"].nunique() == 7_442, "Figure 5 value ledger changed")
    require(set(campaigns["q"].unique()) == q_set and set(values["q"].unique()) == q_set, "Figure 5 pilot grid changed")
    require(float(campaigns["delta_lcb"].max()) == -0.06875 and (campaigns["delta_lcb"] < 0).all(), "Figure 5 lower-bound maximum changed")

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
    path_matrix = campaigns.pivot(index="campaign_id", columns="q", values="delta_lcb")
    path_matrix = path_matrix.reindex(index=final["campaign_id"], columns=sorted(q_set))
    require(path_matrix.shape == (7_442, 7) and not path_matrix.isna().any().any(), "Figure 5 lower-bound matrix incomplete")

    qs = np.array(sorted(q_set))
    information_bill = values.groupby("q")["C_info_total"].first().reindex(qs).to_numpy(dtype=float) / 16.0
    expected_bill = np.array([0.06875, 0.13125, 0.19375, 0.25625, 0.31875, 0.38125, 0.44375])
    require(bool(np.allclose(information_bill, expected_bill, atol=5e-14, rtol=0)), "Figure 5 information bill changed")
    require(math.isclose(float(values["gross_gain_oracle_realized"].max()), 0.05, abs_tol=5e-14), "Figure 5 oracle maximum changed")
    oracle_max_by_q = values.groupby("q")["gross_gain_oracle_realized"].max().reindex(qs).to_numpy(dtype=float)
    require(bool(np.all(information_bill > oracle_max_by_q)), "Figure 5 information bill no longer exceeds oracle gain")
    return states, campaigns, values, final, path_matrix, class_counts, [states_path, campaigns_path, values_path]


def _class_quantiles(final: pd.DataFrame, path_matrix: pd.DataFrame, class_id: int) -> tuple[np.ndarray, int]:
    ids = final.loc[final["opportunity_class"].eq(class_id), "campaign_id"]
    matrix = path_matrix.reindex(ids).to_numpy(dtype=float)
    return np.quantile(matrix, [0.05, 0.25, 0.50, 0.75, 0.95], axis=0), len(ids)


def _draw_quantile_path(
    ax: plt.Axes,
    x: np.ndarray,
    quantiles: np.ndarray,
    *,
    colour: str,
    marker: str,
    label: str | None = None,
    zorder: int = 3,
) -> None:
    ax.vlines(x, quantiles[0], quantiles[4], color=colour, linewidth=1.0, alpha=0.70, zorder=zorder)
    ax.vlines(x, quantiles[1], quantiles[3], color=colour, linewidth=4.2, alpha=0.82, zorder=zorder + 1)
    ax.plot(x, quantiles[2], color=colour, linewidth=1.1, zorder=zorder + 1)
    ax.scatter(x, quantiles[2], s=29, marker=marker, facecolor=WHITE, edgecolor=colour, linewidth=1.0, zorder=zorder + 2, label=label)


def build_figure5() -> dict[str, object]:
    states, campaigns, values, final, path_matrix, class_counts, sources = _load_figure5_data()
    qs = np.array(sorted(campaigns["q"].unique()), dtype=float)
    q_nonpositive, _ = _class_quantiles(final, path_matrix, 0)
    q_full_only, _ = _class_quantiles(final, path_matrix, 1)
    q_deployable, _ = _class_quantiles(final, path_matrix, 2)
    require(bool(np.allclose(q_full_only[1:4], q_nonpositive[1:4], atol=0, rtol=0)), "Figure 5 full-state-only median/IQR no longer coincide")
    require(bool(np.allclose(q_full_only[0, 3:], q_nonpositive[0, 3:], atol=0, rtol=0)), "Figure 5 full-state-only late lower tail changed")

    fig = plt.figure(figsize=(WIDTH_IN, HEIGHT_IN), facecolor=WHITE)
    gs = fig.add_gridspec(
        2,
        12,
        left=0.085,
        right=0.95,
        bottom=0.09,
        top=0.91,
        height_ratios=[1.02, 1.0],
        hspace=0.42,
        wspace=0.80,
    )
    ax_a = fig.add_subplot(gs[0, :9])
    ax_comp = fig.add_subplot(gs[0, 9:])
    ax_b = fig.add_subplot(gs[1, :])
    provenance_tag(fig, "Mechanism simulation", COMPARATOR)

    panel_label(ax_a, "A", x=-0.11)
    ax_a.axhline(0, color=CRITERION, linewidth=1.0, linestyle=(0, (3, 2)), zorder=1)
    _draw_quantile_path(ax_a, qs, q_nonpositive, colour=COMPARATOR, marker="o")
    _draw_quantile_path(ax_a, qs, q_deployable, colour=POSITIVE, marker="D")
    # The full-state-only median and IQR are exactly identical to the
    # nonpositive path. Show only the lower-tail departures at q=2,4,6.
    early = np.array([0, 1, 2])
    ax_a.plot(qs[early], q_full_only[0, early], color=PURPLE, linestyle=(0, (2, 2)), linewidth=1.0, zorder=4)
    ax_a.scatter(qs[early], q_full_only[0, early], s=24, marker="s", facecolor=WHITE, edgecolor=PURPLE, linewidth=0.95, zorder=5)
    ax_a.annotate(
        "full-state-only lower 5th percentile",
        xy=(4, q_full_only[0, 1]),
        xytext=(5.1, -0.31),
        fontsize=7.0,
        color=PURPLE,
        arrowprops={"arrowstyle": "-", "color": PURPLE, "lw": 0.7},
    )
    ax_a.annotate(
        "maximum −0.0688",
        xy=(2, q_nonpositive[2, 0]),
        xytext=(2.6, -0.035),
        fontsize=7.0,
        color=NEGATIVE,
        arrowprops={"arrowstyle": "-", "color": SECONDARY, "lw": 0.7},
    )
    ax_a.text(11.55, q_nonpositive[2, -2] + 0.022, "nonpositive median", color=COMPARATOR, fontsize=7.0, ha="left", va="center")
    ax_a.text(11.55, q_deployable[2, -2] - 0.016, "deployable median", color=POSITIVE, fontsize=7.0, ha="left", va="center")
    ax_a.set_xlim(1.3, 15.5)
    ax_a.set_ylim(-0.515, 0.035)
    ax_a.set_xticks(qs.astype(int))
    ax_a.set_yticks([-0.5, -0.4, -0.3, -0.2, -0.1, 0.0])
    ax_a.set_xlabel("registered pilot size q")
    ax_a.set_ylabel("costed lower bound")
    ax_a.set_title("All 52,094 finite-evidence lower bounds remain below zero", loc="left", pad=7)
    card_axis(ax_a, "both")

    ax_comp.set_facecolor(SURFACE)
    ax_comp.set_axis_off()
    ax_comp.add_patch(plt.Rectangle((0, 0), 1, 1, transform=ax_comp.transAxes, facecolor=PANEL, edgecolor=GRID, linewidth=0.65))
    ax_comp.text(0.08, 0.91, "q=14 composition", transform=ax_comp.transAxes, fontsize=8.2, fontweight="bold", ha="left", va="top")
    class_rows = [
        ("nonpositive", class_counts[0], COMPARATOR),
        ("full-state only", class_counts[1], PURPLE),
        ("deployable", class_counts[2], POSITIVE),
    ]
    for index, (label, count, colour) in enumerate(class_rows):
        y = 0.70 - index * 0.22
        ax_comp.scatter([0.12], [y], transform=ax_comp.transAxes, s=28, color=colour, clip_on=False)
        ax_comp.text(0.22, y + 0.025, label, transform=ax_comp.transAxes, fontsize=7.0, fontweight="bold", ha="left", va="center", color=colour)
        ax_comp.text(0.22, y - 0.055, f"{count:,} · {100 * count / 7442:.1f}%", transform=ax_comp.transAxes, fontsize=7.0, ha="left", va="center")
    ax_comp.text(0.08, 0.055, "Full-state-only median/IQR\ncoincide with nonpositive.", transform=ax_comp.transAxes, fontsize=7.0, color=SECONDARY, ha="left", va="bottom")

    panel_label(ax_b, "B", x=-0.075)
    information_bill = values.groupby("q")["C_info_total"].first().reindex(qs.astype(int)).to_numpy(dtype=float) / 16.0
    selected_summaries = []
    oracle_summaries = []
    for q in qs.astype(int):
        frame = values.loc[values["q"].eq(q)]
        selected_summaries.append(np.quantile(frame["gross_gain_selected_realized"], [0, 0.25, 0.5, 0.75, 1]))
        oracle_summaries.append(np.quantile(frame["gross_gain_oracle_realized"], [0, 0.25, 0.5, 0.75, 1]))
    selected_summary = np.asarray(selected_summaries).T
    oracle_summary = np.asarray(oracle_summaries).T
    _draw_quantile_path(ax_b, qs - 0.16, selected_summary, colour=POSITIVE, marker="o")
    _draw_quantile_path(ax_b, qs + 0.16, oracle_summary, colour=WITHHELD, marker="s")
    ax_b.plot(qs, -information_bill, color=NEGATIVE, linewidth=1.7, marker="D", markersize=4.2, markerfacecolor=WHITE, markeredgewidth=1.0, zorder=5)
    ax_b.axhline(0, color=INK, linewidth=0.8)
    ax_b.annotate(
        "smallest information bill\n0.06875 > max oracle gain 0.05",
        xy=(2, -information_bill[0]),
        xytext=(3.0, -0.12),
        fontsize=7.0,
        color=NEGATIVE,
        arrowprops={"arrowstyle": "-", "color": NEGATIVE, "lw": 0.7},
        bbox={"boxstyle": "round,pad=0.14", "facecolor": WHITE, "edgecolor": "none", "alpha": 0.92},
    )
    ax_b.text(14.35, -information_bill[-1], "− information bill", color=NEGATIVE, fontsize=7.0, fontweight="bold", ha="left", va="center")
    ax_b.text(14.35, oracle_summary[3, -1], "oracle gross gain", color=WITHHELD, fontsize=7.0, ha="left", va="center")
    ax_b.text(14.35, selected_summary[2, -1] - 0.025, "selected gross gain", color=POSITIVE, fontsize=7.0, ha="left", va="center")
    ax_b.set_xlim(1.3, 15.8)
    ax_b.set_ylim(-0.52, 0.082)
    ax_b.set_xticks(qs.astype(int))
    ax_b.set_xlabel("pilot size q")
    ax_b.set_ylabel("campaign-scale contribution")
    ax_b.set_title("The information bill exceeds every attainable gross gain", loc="left", pad=7)
    card_axis(ax_b, "both")

    return export_figure(
        fig,
        root=ROOT,
        stem="fig5_finite_campaign",
        sources=sources,
        panel_notes={
            "A": "All 52,094 campaign-look lower bounds summarized by exact opportunity class and q; full-state-only overlapping medians/IQRs are not drawn twice.",
            "composition": "Exact q=14 class counts and percentages for all 7,442 campaigns.",
            "B": "Min/max, IQR and median summaries use all 104,188 selected/oracle values; the information bill is plotted with its actual negative sign.",
        },
        data_counts={
            "campaigns": campaigns["campaign_id"].nunique(),
            "campaign_looks": len(campaigns),
            "gain_values": 2 * len(values),
            "exact_states": len(states),
            "nonpositive": class_counts[0],
            "full_state_only": class_counts[1],
            "deployable": class_counts[2],
            "maximum_lower_bound": float(campaigns["delta_lcb"].max()),
            "minimum_information_bill": float(information_bill.min()),
            "maximum_oracle_gain": float(values["gross_gain_oracle_realized"].max()),
        },
    )


def build_supp_finite_campaign() -> dict[str, object]:
    states, campaigns, values, final, path_matrix, class_counts, sources = _load_figure5_data()
    qs = np.array(sorted(campaigns["q"].unique()), dtype=float)
    fig = plt.figure(figsize=(WIDTH_IN, HEIGHT_IN), facecolor=WHITE)
    gs = fig.add_gridspec(2, 1, left=0.10, right=0.95, bottom=0.09, top=0.91, hspace=0.42)
    ax_a = fig.add_subplot(gs[0])
    ax_b = fig.add_subplot(gs[1])
    provenance_tag(fig, "Mechanism simulation", COMPARATOR)

    panel_label(ax_a, "A", x=-0.075)
    specs = [
        (0, "nonpositive", COMPARATOR, "o", -0.16),
        (1, "full-state only", PURPLE, "s", 0.0),
        (2, "deployable", POSITIVE, "D", 0.16),
    ]
    for class_id, label, colour, marker, offset in specs:
        quantiles, n = _class_quantiles(final, path_matrix, class_id)
        _draw_quantile_path(ax_a, qs + offset, quantiles, colour=colour, marker=marker, label=f"{label} (n={n:,})")
    ax_a.axhline(0, color=CRITERION, linewidth=1.0, linestyle=(0, (3, 2)))
    ax_a.set_xlim(1.25, 14.75)
    ax_a.set_ylim(-0.515, 0.035)
    ax_a.set_xticks(qs.astype(int))
    ax_a.set_xlabel("registered pilot size q")
    ax_a.set_ylabel("costed lower bound")
    ax_a.set_title("Complete opportunity-class lower-bound distributions", loc="left", pad=7)
    ax_a.legend(loc="lower left", ncol=3, handletextpad=0.25, columnspacing=0.65)
    card_axis(ax_a, "both")

    panel_label(ax_b, "B", x=-0.075)
    q_values = sorted(states["q"].unique())
    cmap = ListedColormap(plt.get_cmap("Blues")(np.linspace(0.34, 0.92, len(q_values))))
    q_map = {q: cmap(index) for index, q in enumerate(q_values)}
    markers = {0: "o", 1: "D", 2: "s"}
    for action, marker in markers.items():
        frame = states.loc[states["selected_action"].eq(action)]
        ax_b.scatter(
            frame["n_pairs"],
            frame["delta_lcb"],
            s=25 if action == 1 else 11,
            marker=marker,
            c=[q_map[int(q)] for q in frame["q"]],
            alpha=0.58,
            edgecolor=WHITE if action == 1 else "none",
            linewidth=0.35 if action == 1 else 0,
            rasterized=True,
        )
    ax_b.axhline(0, color=CRITERION, linewidth=1.0, linestyle=(0, (3, 2)))
    ax_b.set_xscale("log")
    ax_b.set_xlim(25, 1_850)
    ax_b.set_ylim(-0.505, 0.022)
    ax_b.set_xticks([50, 200, 800], ["50", "200", "800"])
    ax_b.set_xlabel("compatible confidence pairs")
    ax_b.set_ylabel("costed lower bound")
    ax_b.set_title(r"All 1,113 exact states deploy fixed $K_0=2$", loc="left", pad=7)
    action_handles = [Line2D([0], [0], marker=markers[a], linestyle="none", color=INK, markersize=4.5, label=f"nominal K={a}") for a in (0, 1, 2)]
    ax_b.legend(handles=action_handles, loc="upper left", ncol=3, handletextpad=0.2, columnspacing=0.65)
    ax_b.text(0.98, 0.95, "colour: q=2 (light) → q=14 (dark)", transform=ax_b.transAxes, fontsize=7.0, color=SECONDARY, ha="right", va="top")
    card_axis(ax_b, "both")

    return export_figure(
        fig,
        root=ROOT,
        stem="supp_fig_finite_campaign_diagnostics",
        sources=sources,
        panel_notes={
            "A": "Complete three-class 5th--95th percentile, IQR and median display for all 52,094 campaign looks.",
            "B": "All 1,113 exact states; marker denotes nominal selection and colour denotes q, while deployed action is fixed K0=2 throughout.",
        },
        data_counts={
            "campaigns": campaigns["campaign_id"].nunique(),
            "campaign_looks": len(campaigns),
            "exact_states": len(states),
            "nonpositive": class_counts[0],
            "full_state_only": class_counts[1],
            "deployable": class_counts[2],
        },
    )


def build_supp_risk_validation() -> dict[str, object]:
    scores_path, fixtures_path, risk_path, values_path = _source_paths(
        "main_fig5a_scores.csv",
        "main_fig5b_continuous_population.csv",
        "main_fig5c_risk.csv",
        "main_fig5_positive_fixture_values.csv",
    )
    scores = pd.read_csv(scores_path)
    fixtures = pd.read_csv(fixtures_path)
    risk = pd.read_csv(risk_path)
    fixture_values = pd.read_csv(values_path)
    tau = 0.01808060981095313
    require(len(scores) == 1_540 and len(fixtures) == 900 and len(fixture_values) == 500, "Risk-validation record counts changed")
    require(set(risk["partition"]) == {"risk_lock", "null_validation"}, "Risk partitions changed")
    expected_active = fixture_values["diagnostic_score"].gt(tau)
    require(bool(np.array_equal(fixture_values["active"].astype(bool).to_numpy(), expected_active.to_numpy())), "Frozen threshold changed")
    active = fixture_values["active"].astype(bool)
    fallback = ~active
    harm_removed = fallback & fixture_values["greedy_delta"].lt(0)
    gain_declined = fallback & fixture_values["greedy_delta"].gt(0)
    require((int(active.sum()), int(gain_declined.sum()), int(harm_removed.sum())) == (342, 90, 68), "Risk paired-value categories changed")
    require(bool(np.allclose(fixture_values.loc[active, "greedy_delta"], fixture_values.loc[active, "gated_delta"], atol=1e-14, rtol=0)), "Active values changed")
    require(bool(np.allclose(fixture_values.loc[fallback, "gated_delta"], 0.0, atol=1e-14, rtol=0)), "Fallback values changed")

    fig = plt.figure(figsize=(WIDTH_IN, HEIGHT_IN), facecolor=WHITE)
    gs = fig.add_gridspec(2, 2, left=0.085, right=0.95, bottom=0.085, top=0.91, hspace=0.40, wspace=0.40)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])
    provenance_tag(fig, "Mechanism simulation", COMPARATOR)

    panel_label(ax_a, "A", x=-0.13)
    partition_specs = [
        ("NULL tuning", COMPARATOR, (0, (5, 2)), "tuning NULL (140)"),
        ("NULL risk lock", CONTEXT_BLUE, (0, (4, 1, 1, 1)), "risk-lock NULL (500)"),
        ("NULL validation", FALLBACK, "-", "validation NULL (400)"),
        ("positive validation", AUTHORIZED, "-", "positive (500)"),
    ]
    for partition, colour, style, label in partition_specs:
        data = np.sort(scores.loc[scores["partition"].eq(partition), "diagnostic_score"].to_numpy(dtype=float))
        y = np.arange(1, len(data) + 1, dtype=float) / len(data)
        ax_a.step(data, y, where="post", color=colour, linestyle=style, linewidth=1.35, label=label)
    ax_a.axvline(tau, color=CRITERION, linewidth=1.1, linestyle=(0, (3, 2)), label="frozen τ=0.0181")
    ax_a.set_xlabel("evaluation score")
    ax_a.set_ylabel("empirical cumulative probability")
    ax_a.set_title("The frozen threshold separates held-out score tails", loc="left", pad=7)
    ax_a.legend(loc="upper left", ncol=2, handlelength=1.35, handletextpad=0.25, columnspacing=0.55)
    card_axis(ax_a, "both")

    panel_label(ax_b, "B", x=-0.13)
    for partition, colour, marker, label in [
        ("NULL_VALIDATION", FALLBACK, "o", "NULL (n=400)"),
        ("POSITIVE_VALIDATION", AUTHORIZED, "^", "positive (n=500)"),
    ]:
        frame = fixtures.loc[fixtures["partition"].eq(partition)]
        ax_b.scatter(frame["G_M_eval_only"], frame["diagnostic_score"], s=11, marker=marker, color=colour, alpha=0.52, edgecolor="none", rasterized=True, label=label)
    ax_b.axhline(tau, color=CRITERION, linewidth=1.05, linestyle=(0, (3, 2)))
    ax_b.set_xlim(-0.01, 0.25)
    ax_b.set_xlabel("full-state opportunity (evaluation only)")
    ax_b.set_ylabel("evaluation score")
    ax_b.set_title("The frozen score separates risk classes", loc="left", pad=7)
    ax_b.legend(loc="upper left")
    card_axis(ax_b, "both")

    panel_label(ax_c, "C", x=-0.13)
    risk_rows = risk.set_index("partition").loc[["risk_lock", "null_validation"]]
    risk_y = np.array([1.0, 0.0])
    risk_upper = risk_rows["ucb_99p5"].to_numpy(dtype=float) * 100
    ax_c.errorbar(np.zeros(2), risk_y, xerr=np.vstack([np.zeros(2), risk_upper]), fmt="o", color=FALLBACK, markerfacecolor=WHITE, markeredgewidth=1.0, markersize=5.2, capsize=3.0, linewidth=1.2)
    ax_c.axvline(5.0, color=CRITERION, linewidth=1.0, linestyle=(0, (3, 2)))
    for y, value in zip(risk_y, risk_upper):
        ax_c.text(value + 0.15, y, f"{value:.2f}%", fontsize=7.0, fontweight="bold", ha="left", va="center")
    sensitivity_point = 342 / 500 * 100
    sensitivity_lo = 0.6412492396559966 * 100
    sensitivity_hi = 0.7245585280148439 * 100
    ax_c.errorbar(
        [sensitivity_point],
        [2.0],
        xerr=np.array([[sensitivity_point - sensitivity_lo], [sensitivity_hi - sensitivity_point]]),
        fmt="D",
        color=AUTHORIZED,
        markerfacecolor=AUTHORIZED,
        markersize=5.0,
        capsize=3.0,
        linewidth=1.2,
    )
    ax_c.set_xlim(-0.1, 76)
    ax_c.set_ylim(-0.45, 2.45)
    ax_c.set_yticks([2, 1, 0], ["positive\n342/500", "risk lock\n0/500", "validation\n0/400"])
    ax_c.set_xticks([0, 5, 20, 40, 60, 76])
    ax_c.set_xlabel("rate or one-sided upper bound (%)")
    ax_c.set_title("Risk <5%; sensitivity reaches 68.4%", loc="left", pad=7)
    card_axis(ax_c, "x")

    panel_label(ax_d, "D", x=-0.13)
    gate_change = fixture_values["gated_delta"].to_numpy(dtype=float) - fixture_values["greedy_delta"].to_numpy(dtype=float)
    category_specs = [
        (active, FALLBACK, "unchanged", 2.0),
        (gain_declined, NEGATIVE, "gain declined", 1.0),
        (harm_removed, AUTHORIZED, "harm removed", 0.0),
    ]
    for mask, colour, _, y in category_specs:
        ordered = np.sort(gate_change[mask.to_numpy()], kind="mergesort")
        offsets = ((np.arange(len(ordered)) % 19) / 18.0 - 0.5) * 0.34
        ax_d.scatter(ordered, np.full(len(ordered), y) + offsets, s=10, color=colour, alpha=0.30, linewidth=0, rasterized=True, zorder=2)
        q0, q25, median, q75, q100 = np.quantile(ordered, [0, 0.25, 0.5, 0.75, 1])
        ax_d.hlines(y, q0, q100, color=colour, linewidth=1.1, zorder=3)
        ax_d.hlines(y, q25, q75, color=colour, linewidth=5.0, zorder=4)
        ax_d.plot([q0, q100], [y, y], "|", color=colour, markersize=7, markeredgewidth=0.9, zorder=4)
        ax_d.scatter(median, y, s=34, marker="D", facecolor=WHITE, edgecolor=colour, linewidth=1.0, zorder=5)
    ax_d.axvline(0, color=INK, linewidth=0.9)
    ax_d.set_xlim(-0.022, 0.080)
    ax_d.set_ylim(-0.55, 2.55)
    ax_d.set_yticks([2, 1, 0], [f"unchanged\n(n={int(active.sum())})", f"gain declined\n(n={int(gain_declined.sum())})", f"harm removed\n(n={int(harm_removed.sum())})"])
    ax_d.set_xlabel("gate-induced value change (gated − forced active)")
    ax_d.set_title("The gate declines small gains and removes harms", loc="left", pad=7)
    card_axis(ax_d, "x")

    return export_figure(
        fig,
        root=ROOT,
        stem="supp_fig_risk_validation",
        sources=[scores_path, fixtures_path, risk_path, values_path],
        panel_notes={
            "A": "All 1,540 scores from four disjoint simulator partitions.",
            "B": "All 900 held-out score-opportunity records.",
            "C": "One-sided 99.5% risk bounds and a separate two-sided 95% sensitivity interval.",
            "D": "All 500 paired gate-induced changes with deterministic offsets, ranges, IQRs and medians.",
        },
        data_counts={
            "scores": len(scores),
            "score_opportunity_pairs": len(fixtures),
            "paired_values": len(fixture_values),
            "unchanged": int(active.sum()),
            "gain_declined": int(gain_declined.sum()),
            "harm_removed": int(harm_removed.sum()),
        },
    )


BUILDERS = {
    "fig3": build_figure3,
    "fig4": build_figure4,
    "fig5": build_figure5,
    "supp_finite": build_supp_finite_campaign,
    "supp_risk": build_supp_risk_validation,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figures", nargs="+", choices=sorted(BUILDERS), default=sorted(BUILDERS))
    args = parser.parse_args()
    apply_style()
    records: dict[str, object] = {}
    for name in args.figures:
        records[name] = BUILDERS[name]()
    record_path = FIGURES / "sa_figures_3_5_and_supp_build_record.json"
    record = {
        "builder": str(Path(__file__).relative_to(ROOT)),
        "builder_sha256": sha256(Path(__file__)),
        "style_module": "figure_code/sa_figstyle.py",
        "style_sha256": sha256(Path(__file__).with_name("sa_figstyle.py")),
        "backend": "Python/matplotlib",
        "canvas_inches": [WIDTH_IN, HEIGHT_IN],
        "figures": records,
        "data_changes": "None. Presentation-only rebuild from staged values.",
        "no_fabrication": True,
    }
    record_path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"built": list(args.figures), "record": str(record_path.relative_to(ROOT))}, sort_keys=True))


if __name__ == "__main__":
    main()
