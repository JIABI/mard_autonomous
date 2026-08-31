#!/usr/bin/env python3
"""Build the data-dense mechanism figure from all 720 frozen banks."""

from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

from build_sa_figures_3_5_and_supp import _load_figure4_data
from sa_figstyle import (
    COMPARATOR,
    CRITERION,
    GRID,
    HEIGHT_IN,
    INK,
    NEGATIVE,
    POSITIVE,
    SECONDARY,
    SURFACE,
    WHITE,
    WIDTH_IN,
    apply_style,
    clean_axis,
    export_figure,
    panel_label,
    provenance_tag,
)


ROOT = Path(__file__).resolve().parents[1]


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def _cell_number(value: str) -> int:
    match = re.match(r"C(\d+)_", value)
    require(match is not None, f"Unexpected mechanism cell: {value}")
    return int(match.group(1))


def build() -> tuple[plt.Figure, list[Path], dict[str, str], dict[str, int | float]]:
    ledger, frontier, reconciliation, sources = _load_figure4_data()
    frame = ledger.copy()
    frame["cell_number"] = frame["mechanism_cell_id"].map(_cell_number)
    frame["bank_replicate"] = frame["bank_id"].str.extract(r"_(\d{3})$").astype(int)
    frame["delta_x1e3"] = 1000 * frame["executed_gain_selector_vs_fixed2"]
    matrix = (
        frame.pivot(index="cell_number", columns="bank_replicate", values="delta_x1e3")
        .reindex(index=np.arange(45), columns=np.arange(16))
        .to_numpy(float)
    )
    require(matrix.shape == (45, 16) and np.isfinite(matrix).all(), "The 45 x 16 bank matrix is incomplete")
    flat = frame["delta_x1e3"].to_numpy(float)
    equal = np.isclose(flat, 0.0, atol=5e-10, rtol=0)
    negative = flat < -5e-10
    positive = flat > 5e-10
    require((int(equal.sum()), int(negative.sum()), int(positive.sum())) == (487, 159, 74), "Bank sign counts changed")

    fig = plt.figure(figsize=(WIDTH_IN, HEIGHT_IN), facecolor=WHITE)
    grid = fig.add_gridspec(
        2,
        2,
        left=0.085,
        right=0.975,
        bottom=0.085,
        top=0.925,
        height_ratios=[1.18, 0.94],
        width_ratios=[1.18, 0.82],
        hspace=0.39,
        wspace=0.34,
    )
    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1])
    ax_c = fig.add_subplot(grid[1, 0])
    ax_d = fig.add_subplot(grid[1, 1])
    provenance_tag(fig, "MECHANISM SIMULATION", COMPARATOR)

    panel_label(ax_a, "A", x=-0.13, y=1.04)
    ax_a.set_title("All 720 banks reveal structured gains and losses", loc="left", pad=5)
    cmap = mpl.colors.LinearSegmentedColormap.from_list("signed_delta", [NEGATIVE, "#F7F8F7", POSITIVE])
    norm = mpl.colors.SymLogNorm(linthresh=1.0, linscale=0.65, vmin=-100, vmax=60, base=10)
    image = ax_a.imshow(matrix, aspect="auto", interpolation="nearest", cmap=cmap, norm=norm, rasterized=True)
    ax_a.set_xticks([0, 3, 7, 11, 15], ["1", "4", "8", "12", "16"])
    ax_a.set_yticks([0, 9, 19, 29, 39, 44], ["C00", "C09", "C19", "C29", "C39", "C44"])
    ax_a.set_xlabel("Bank replicate within mechanism cell")
    ax_a.set_ylabel("Mechanism cell")
    cbar = fig.colorbar(image, ax=ax_a, orientation="horizontal", pad=0.14, fraction=0.075, aspect=28)
    cbar.set_ticks([-100, -30, -10, -3, -1, 0, 1, 3, 10, 30, 60])
    cbar.set_ticklabels(["−100", "−30", "−10", "−3", "−1", "0", "1", "3", "10", "30", "60"])
    cbar.set_label(r"selector $-$ fixed $K_0=2$ ($\times 10^{-3}$; symlog)", labelpad=2)
    cbar.outline.set_linewidth(0.5)
    for side in ("top", "right"):
        ax_a.spines[side].set_visible(False)

    panel_label(ax_b, "B", x=-0.16, y=1.04)
    ax_b.set_title("Declines outnumber gains", loc="left", pad=5)
    ordered = np.sort(flat)
    ranks = np.arange(1, len(ordered) + 1)
    colours = np.where(ordered < -5e-10, NEGATIVE, np.where(ordered > 5e-10, POSITIVE, COMPARATOR))
    ax_b.scatter(ranks, ordered, s=7, color=colours, linewidth=0, alpha=0.78, rasterized=True)
    ax_b.axhline(0, color=INK, linewidth=0.75)
    ax_b.axhline(float(flat.mean()), color=INK, linewidth=0.75, linestyle=(0, (2, 2)))
    ax_b.text(0.03, 0.07, "159 lower", transform=ax_b.transAxes, color=NEGATIVE, fontweight="bold", ha="left")
    ax_b.text(0.53, 0.62, "487 unchanged", transform=ax_b.transAxes, color=SECONDARY, fontweight="bold", ha="center", va="bottom")
    ax_b.text(0.97, 0.91, "74 higher", transform=ax_b.transAxes, color=POSITIVE, fontweight="bold", ha="right")
    ax_b.text(0.56, 0.43, r"mean $-0.814\times 10^{-3}$", transform=ax_b.transAxes, ha="center", va="top")
    ax_b.set_xlim(0, 721)
    ax_b.set_ylim(-100, 60)
    ax_b.set_xticks([1, 160, 320, 480, 640, 720])
    ax_b.set_xlabel("Bank rank by executed contrast")
    ax_b.set_ylabel(r"Executed contrast ($\times 10^{-3}$)")
    clean_axis(ax_b, "y")

    panel_label(ax_c, "C", x=-0.13, y=1.04)
    ax_c.set_title("The fixed-baseline comparison reverses the surrogate gain", loc="left", pad=5)
    increments = reconciliation["display_value"].to_numpy(float)[:4] * 1000
    cumulative = reconciliation["cumulative_value"].to_numpy(float)[:4] * 1000
    executed_total = float(reconciliation.iloc[-1]["cumulative_value"]) * 1000
    bottoms = np.r_[0.0, cumulative[:3]]
    labels = ["+5.549", "+6.397", "+0.101", "−12.862"]
    for index, (increment, bottom, label) in enumerate(zip(increments, bottoms, labels)):
        colour = POSITIVE if increment >= 0 else NEGATIVE
        edge = INK if index == 2 else WHITE
        ax_c.bar(index, increment, width=0.60, bottom=bottom, color=colour, edgecolor=edge, linewidth=1.0 if index == 2 else 0.7)
        top = bottom + increment
        if index == 2:
            ax_c.text(index, top + 0.48, label, color=POSITIVE, fontweight="bold", ha="center", va="bottom")
            ax_c.scatter([index, index], [bottom, top], marker="_", s=58, color=INK, linewidth=0.9, zorder=5)
        elif increment > 0:
            ax_c.text(index, top + 0.48, label, color=POSITIVE, fontweight="bold", ha="center", va="bottom")
        else:
            ax_c.text(index + 0.36, bottom + increment / 2, label, color=NEGATIVE, fontweight="bold", ha="left", va="center")
    ax_c.bar(4, executed_total, width=0.60, color=NEGATIVE, edgecolor=WHITE, linewidth=0.7)
    ax_c.text(4, executed_total - 0.45, "−0.814", color=NEGATIVE, fontweight="bold", ha="center", va="top")
    policy_start = float(bottoms[2])
    policy_end = float(bottoms[2] + increments[2])
    inset = inset_axes(
        ax_c,
        width="24%",
        height="25%",
        loc="lower center",
        bbox_to_anchor=(0.02, 0.10, 0.96, 0.96),
        bbox_transform=ax_c.transAxes,
        borderpad=0,
    )
    inset.bar([0], [policy_end - policy_start], bottom=[policy_start], width=0.50, color=POSITIVE, edgecolor=INK, linewidth=0.8)
    inset.scatter([0, 0], [policy_start, policy_end], marker="_", s=44, color=INK, linewidth=0.8, zorder=4)
    inset.set_xlim(-0.55, 0.55)
    inset.set_ylim(policy_start - 0.025, policy_end + 0.025)
    inset.set_xticks([0], ["+0.101"])
    inset.set_yticks([policy_start, policy_end], [f"{policy_start:.3f}", f"{policy_end:.3f}"])
    inset.set_title("policy-rule step · local view", fontsize=7.0, pad=2)
    inset.tick_params(labelsize=7.0, length=2)
    inset.set_facecolor(WHITE)
    for side in ("top", "right"):
        inset.spines[side].set_visible(False)
    inset.spines["left"].set_linewidth(0.55)
    inset.spines["bottom"].set_linewidth(0.55)
    ax_c.axhline(0, color=INK, linewidth=0.75)
    ax_c.set_ylim(-3, 15)
    ax_c.set_xticks(range(5), ["surrogate", "value\nsource", "policy\nrule", "baseline\nK=1→2", "executed"])
    ax_c.set_ylabel(r"Value contrast ($\times 10^{-3}$)")
    clean_axis(ax_c, "y")

    panel_label(ax_d, "D", x=-0.17, y=1.04)
    ax_d.set_title("Every simultaneous LCB is nonpositive", loc="left", pad=5)
    y = np.arange(len(frontier))[::-1]
    points = frontier["point"].to_numpy(float) * 1000
    lower = frontier["simultaneous_lcb"].to_numpy(float) * 1000
    upper = frontier["simultaneous_ucb"].to_numpy(float) * 1000
    ax_d.axvline(0, color=CRITERION, linewidth=0.9, linestyle=(0, (3, 2)))
    for yy, centre, lo, hi in zip(y, points, lower, upper):
        ax_d.hlines(yy, lo, hi, color=POSITIVE, linewidth=2.3)
        ax_d.plot([lo, hi], [yy, yy], "|", color=INK, markersize=6, markeredgewidth=0.75)
        ax_d.scatter(centre, yy, s=27, facecolor=WHITE, edgecolor=POSITIVE, linewidth=0.9, zorder=3)
    ax_d.set_yticks(y, ["Greedy · 0", "Legacy · 0.25", "α=.20 · .84", "α=.10 · 1.28", "α=.05 · 1.64", "α=.003 · 2.75"])
    ax_d.set_xlim(-14.5, 1.3)
    ax_d.set_xticks([-14, -10, -6, -2, 0])
    ax_d.set_xlabel(r"Executed value $\Delta$ ($\times 10^{-3}$)")
    clean_axis(ax_d, "x")

    notes = {
        "A": "All 45 mechanism cells by all 16 bank replicates are displayed. Symmetric-log colour preserves exact zero and both tails.",
        "B": "All 720 bank contrasts are ranked without jitter; the 487 exact zeros remain visible as the central plateau.",
        "C": "The five-stage signed reconciliation remains at exact plotted scale; a labelled local inset shows the exact +0.101 policy-rule increment without inflating its height in the main waterfall.",
        "D": "All six simultaneous max-t intervals are shown; one crosses zero and five lie below it.",
    }
    counts = {
        "banks": 720,
        "mechanism_cells": 45,
        "bank_replicates_per_cell": 16,
        "unchanged": 487,
        "selector_lower": 159,
        "selector_higher": 74,
        "frontier_intervals": 6,
        "bootstrap_replicates": 2_000,
        "mean_difference_x1e3": float(flat.mean()),
    }
    return fig, sources, notes, counts


def main() -> None:
    apply_style()
    fig, sources, notes, counts = build()
    record = export_figure(
        fig,
        root=ROOT,
        stem="fig4_executed_value",
        sources=sources,
        panel_notes=notes,
        data_counts=counts,
    )
    record_path = ROOT / "figures" / "data_dense_figure4_build_record.json"
    record_path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"code": "DATA_DENSE_FIGURE4_PASS", "record": str(record_path)}, sort_keys=True))


if __name__ == "__main__":
    main()
