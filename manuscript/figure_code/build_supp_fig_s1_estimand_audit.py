#!/usr/bin/env python3
"""Rebuild Supplementary Fig. S1 from the frozen released source tables.

This is the scoped successor to ``extended_figure_1_estimand_audit`` in the
legacy manuscript builder. The legacy panel C selected the first available
numeric column, which is the constant per-fold count (144), and therefore
collapsed to a one-bin histogram. Here panel C displays the two recorded
fold-level value contrasts while retaining the exact 5 x 144 = 720 count.
No source table is rewritten.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sa_figstyle import (
    COMPARATOR,
    GRID,
    INK,
    NEGATIVE,
    POSITIVE,
    SECONDARY,
    WHITE,
    apply_style,
    clean_axis,
    panel_label,
    provenance_tag,
    sha256,
)


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "figure_source_data"
FIGURES = ROOT / "figures"
STEM = "extended_data_fig1_estimand_audit"
FIGSIZE = (7.20, 2.85)

# These are the released tables copied from the authoritative legacy build.
# Locking them here ensures that a visual-only rebuild cannot drift a value.
EXPECTED_SOURCE_SHA256 = {
    "extended_data_fig1a_estimands.csv": "ec821972df3a405a2008e45c22aa9dd01f5d6ca3c9ef34d639e3e781561cde4f",
    "extended_data_fig1b_baselines.csv": "f67f2f9c8c0f8f7cca706de75c36cbf032458c73948508d581f241df21efe512",
    "extended_data_fig1c_reconciliation.csv": "c2c295234b830c981511a52e3a108a96504608d29cab0dd3e9d2a6fd6a95bd8d",
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def load_sources() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[Path]]:
    paths = [SOURCE / name for name in EXPECTED_SOURCE_SHA256]
    for path in paths:
        require(path.is_file(), f"Missing frozen source table: {path.name}")
        require(
            sha256(path) == EXPECTED_SOURCE_SHA256[path.name],
            f"Frozen source table changed: {path.name}",
        )

    estimands = pd.read_csv(paths[0])
    baselines = pd.read_csv(paths[1])
    reconciliation = pd.read_csv(paths[2])

    require(len(estimands) == 12, "S1 estimand record count changed")
    require(len(baselines) == 4, "S1 baseline record count changed")
    require(len(reconciliation) == 5, "S1 fold count changed")
    require(reconciliation["n"].eq(144).all(), "S1 no longer has 144 banks per fold")
    require(int(reconciliation["n"].sum()) == 720, "S1 fold counts no longer sum to 720")
    return estimands, baselines, reconciliation, paths


def build() -> tuple[plt.Figure, list[Path], dict[str, object]]:
    estimands, baselines, reconciliation, sources = load_sources()
    e1 = estimands.loc[estimands["display_estimand"].eq("E1_K_ONLY")].sort_values("order")
    e2 = estimands.loc[estimands["display_estimand"].eq("E2_EXECUTED")].sort_values("order")
    require(len(e1) == len(e2) == 6, "S1 estimand policy grid changed")

    fig = plt.figure(figsize=FIGSIZE)
    grid = fig.add_gridspec(
        1,
        3,
        width_ratios=(1.25, 1.08, 1.12),
        left=0.087,
        right=0.985,
        bottom=0.225,
        top=0.795,
        wspace=0.62,
    )
    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1])
    ax_c = fig.add_subplot(grid[0, 2])
    provenance_tag(fig, "MECHANISM SIMULATION", COMPARATOR)

    # A | The same six frozen policies imply different values after execution.
    panel_label(ax_a, "A", x=-0.22, y=1.035)
    x = np.arange(6)
    ax_a.plot(
        x,
        e1["point"],
        marker="o",
        markersize=3.4,
        linewidth=1.15,
        color=COMPARATOR,
        zorder=3,
    )
    ax_a.plot(
        x,
        e2["point"],
        marker="D",
        markersize=3.1,
        linewidth=1.15,
        color=NEGATIVE,
        zorder=3,
    )
    ax_a.axhline(0, color=INK, linewidth=0.75, zorder=2)
    # Reserve a data-free interval for direct series labels. The trajectories
    # end at x=5, so neither label can cover a point or line segment.
    ax_a.set_xlim(-0.25, 6.72)
    ax_a.set_ylim(-0.0143, 0.0066)
    ax_a.set_xticks(x, ["0", "0.25", "0.84", "1.28", "1.64", "2.75"], rotation=28)
    ax_a.set_xlabel("λ")
    ax_a.set_ylabel("Value contrast")
    ax_a.set_title("Execution changes the estimand", loc="left", pad=5)
    ax_a.text(
        5.22,
        float(e1["point"].iloc[-1]) + 0.00115,
        "E1 surrogate",
        color=COMPARATOR,
        fontweight="bold",
        ha="left",
        va="center",
    )
    ax_a.text(
        5.22,
        float(e2["point"].iloc[-1]),
        "E2 executed",
        color=NEGATIVE,
        fontweight="bold",
        ha="left",
        va="center",
    )
    clean_axis(ax_a, "y")

    # B | The four frozen contrasts reproduce the sign reversal exactly.
    panel_label(ax_b, "B", x=-0.22, y=1.035)
    display_labels = [
        "E1 surrogate",
        "greedy / fold $K_0$",
        "selector / fold $K_0$",
        "selector / fixed $K=2$",
    ]
    colours = [COMPARATOR, POSITIVE, POSITIVE, NEGATIVE]
    y = np.arange(4)
    ax_b.barh(
        y,
        baselines["contrast"],
        color=colours,
        height=0.62,
        edgecolor=WHITE,
        linewidth=0.55,
        zorder=3,
    )
    ax_b.axvline(0, color=INK, linewidth=0.75, zorder=2)
    ax_b.set_xlim(-0.0031, 0.0141)
    ax_b.set_yticks(y, display_labels)
    ax_b.invert_yaxis()
    ax_b.set_xlabel("Value contrast")
    ax_b.set_title("The fixed baseline reverses sign", loc="left", pad=5)
    for yy, value in zip(y, baselines["contrast"]):
        value = float(value)
        if value >= 0:
            x_text, ha = value + 0.00025, "left"
        else:
            # The negative bar is short; label it in the empty positive half
            # rather than allowing the text to collide with its row label.
            x_text, ha = 0.00035, "left"
        signed_value = f"{value:+.4f}".replace("-", "−")
        ax_b.text(x_text, yy, signed_value, color=INK, ha=ha, va="center")
    clean_axis(ax_b, "x")

    # C | Show the recorded fold-level contrasts, not a histogram of n=144.
    panel_label(ax_c, "C", x=-0.20, y=1.035)
    e1_fold = reconciliation["mean_Konly_greedy"].to_numpy(dtype=float)
    e2_fold = reconciliation["mean_executed_selector_vs_fixed2"].to_numpy(dtype=float)
    for left_value, right_value in zip(e1_fold, e2_fold):
        ax_c.plot(
            [0, 1],
            [left_value, right_value],
            color=GRID,
            linewidth=0.85,
            zorder=1,
        )
    ax_c.scatter(
        np.zeros_like(e1_fold),
        e1_fold,
        s=24,
        marker="o",
        facecolor=WHITE,
        edgecolor=COMPARATOR,
        linewidth=0.95,
        zorder=3,
    )
    ax_c.scatter(
        np.ones_like(e2_fold),
        e2_fold,
        s=24,
        marker="D",
        facecolor=NEGATIVE,
        edgecolor=WHITE,
        linewidth=0.55,
        zorder=3,
    )
    mean_e1 = float(e1_fold.mean())
    mean_e2 = float(e2_fold.mean())
    ax_c.hlines(mean_e1, -0.18, 0.18, color=INK, linewidth=1.45, zorder=4)
    ax_c.hlines(mean_e2, 0.82, 1.18, color=INK, linewidth=1.45, zorder=4)
    ax_c.axhline(0, color=INK, linewidth=0.75, zorder=2)
    ax_c.set_xlim(-0.42, 1.42)
    ax_c.set_ylim(-0.0036, 0.0102)
    ax_c.set_xticks([0, 1], ["E1 $K$-only\nsurrogate", "E2 executed\nvs fixed $K=2$"])
    ax_c.set_xlabel("5 folds × 144 banks = 720", color=SECONDARY, labelpad=2)
    ax_c.set_ylabel("Fold-mean value contrast")
    ax_c.set_title("Fold means reverse sign", loc="left", pad=5)
    clean_axis(ax_c, "y")

    counts: dict[str, object] = {
        "estimand_rows": int(len(estimands)),
        "baseline_stages": int(len(baselines)),
        "folds": int(len(reconciliation)),
        "banks_per_fold": 144,
        "banks_total": 720,
        "e1_fold_means": [float(value) for value in e1_fold],
        "e2_fold_means": [float(value) for value in e2_fold],
        "e1_fold_mean": mean_e1,
        "e2_fold_mean": mean_e2,
    }
    return fig, sources, counts


def validate_geometry(fig: plt.Figure) -> dict[str, object]:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    canvas = fig.bbox
    texts = [
        text
        for text in fig.findobj(mpl.text.Text)
        if text.get_visible() and text.get_text().strip()
    ]
    minimum_font = min(float(text.get_fontsize()) for text in texts)
    require(minimum_font >= 7.0, "S1 contains text below 7 pt")

    outside: list[str] = []
    for text in texts:
        bbox = text.get_window_extent(renderer=renderer)
        tolerance = 3.0
        if (
            bbox.x0 < canvas.x0 - tolerance
            or bbox.y0 < canvas.y0 - tolerance
            or bbox.x1 > canvas.x1 + tolerance
            or bbox.y1 > canvas.y1 + tolerance
        ):
            outside.append(text.get_text())
    require(not outside, f"Text outside S1 canvas: {outside}")

    titles = [axis.title.get_window_extent(renderer=renderer) for axis in fig.axes]
    for left, right in zip(titles[:-1], titles[1:]):
        require(not left.overlaps(right), "Adjacent S1 panel titles overlap")

    require(abs(fig.get_figwidth() - FIGSIZE[0]) < 1e-9, "S1 width changed")
    require(abs(fig.get_figheight() - FIGSIZE[1]) < 1e-9, "S1 height changed")
    return {
        "canvas_inches": [float(fig.get_figwidth()), float(fig.get_figheight())],
        "minimum_text_pt": minimum_font,
        "text_items_checked": len(texts),
        "text_outside_canvas": 0,
        "adjacent_title_overlaps": 0,
    }


def main() -> None:
    apply_style()
    fig, sources, counts = build()
    geometry = validate_geometry(fig)
    FIGURES.mkdir(parents=True, exist_ok=True)
    pdf_path = FIGURES / f"{STEM}.pdf"
    fig.savefig(pdf_path, dpi=600, facecolor=WHITE)
    plt.close(fig)

    qa = {
        "backend": "Python/matplotlib",
        "figure": STEM,
        "source_data": {
            str(path.relative_to(ROOT)): sha256(path)
            for path in sources
        },
        "data_counts": counts,
        "outputs": {
            "pdf": {
                "path": str(pdf_path.relative_to(ROOT)),
                "sha256": sha256(pdf_path),
                "bytes": pdf_path.stat().st_size,
            }
        },
        "panel_notes": {
            "A": "Series labels occupy a reserved x interval after the final point, so they cannot cover trajectories.",
            "B": "The four frozen baseline contrasts and their signs are unchanged.",
            "C": "All five recorded fold means are shown as paired contrasts; the constant n=144 is retained as a sample-size annotation rather than plotted as a distribution.",
        },
        "visual_assertions": {
            "source_hashes_locked": True,
            "no_sub_7pt_text": True,
            "no_text_outside_canvas": True,
            "no_adjacent_title_overlap": True,
            "panel_c_uses_fold_values_not_constant_count": True,
        },
        **geometry,
    }
    qa_path = FIGURES / f"{STEM}_qa.json"
    qa_path.write_text(json.dumps(qa, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "code": "SUPP_FIG_S1_ESTIMAND_AUDIT_PASS",
                "pdf": str(pdf_path),
                "qa": str(qa_path),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
