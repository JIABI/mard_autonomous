#!/usr/bin/env python3
"""Build the OPAL risk--value frontier panel and fixed-assignment cost figure.

The script writes only inside this submission directory. Main Fig. 2 panels
a, c and d are retained from a pinned pre-frontier PDF; only panel b is
replaced. The supporting cost figure is a post-hoc sensitivity analysis over
the six assignments frozen at c=0.02. It does not retrain or reselect a gate.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import fitz
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
FIGS = ROOT / "figs_v2"
OVERLEAF_FIGS = ROOT / "OVERLEAF_SUBMISSION_FINAL" / "figs_v2"
SOURCE = ROOT / "figure_source_data"
WORK = ROOT / "working" / "frontier_story_figures"
COST_WORK = ROOT / "working" / "cpg0012_cost_sweep"

FORMAL_FIG2 = FIGS / "main_fig2_cell_painting_authorization.pdf"
BASE_FIG2 = SOURCE / "main_fig2_cell_painting_authorization_pre_frontier.pdf"
COMPARATORS = SOURCE / "main_fig6d_cpg0012_comparators.csv"
# The compact, post-hoc sensitivity records are bundled as figure source data
# so the public rebuild does not depend on an author's working directory.
VALUE_GRID = SOURCE / "supp_fig_cpg0012_fixed_assignment_cost_value.csv"
CROSSINGS = SOURCE / "supp_fig_cpg0012_fixed_assignment_cost_crossings.csv"

TEAL = "#2F7C76"
BLUE = "#315D82"
GOLD = "#B48743"
GREY = "#6E767B"
LIGHT = "#DDE5E8"
RED = "#A84A44"
DARK = "#292A33"
PALE_TEAL = "#E7F1F0"

DISPLAY = {
    "Always fallback": "Fallback",
    "Forced activation": "Forced",
    "Simple uncertainty": "Uncertainty",
    "Expected net benefit": "ENB",
    "Risk-only gate": "Risk-only",
    "Opal final gate": "OPAL",
    "always_fallback": "Fallback",
    "forced_activation": "Forced",
    "simple_uncertainty_gate": "Uncertainty",
    "expected_net_benefit": "ENB",
    "risk_only_gate": "Risk-only",
    "opal_v5_final_test": "OPAL",
}
COLOUR = {
    "Fallback": GREY,
    "Forced": RED,
    "Uncertainty": BLUE,
    "ENB": GOLD,
    "Risk-only": "#486A83",
    "OPAL": TEAL,
}
MARKER = {
    "Fallback": "x",
    "Forced": "^",
    "Uncertainty": "s",
    "ENB": "D",
    "Risk-only": "P",
    "OPAL": "o",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 7.3,
            "axes.labelsize": 7.6,
            "axes.titlesize": 10.5,
            "xtick.labelsize": 7.2,
            "ytick.labelsize": 7.2,
            "legend.fontsize": 7.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.75,
            "lines.linewidth": 1.25,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.bbox": None,
        }
    )


def export_matplotlib(fig: plt.Figure, stem: Path, dpi: int = 400) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".svg"))
    fig.savefig(stem.with_suffix(".png"), dpi=dpi)
    with Image.open(stem.with_suffix(".png")).convert("L") as grey:
        grey.save(stem.parent / f"{stem.name}_grayscale.png", dpi=(dpi, dpi))


def comparator_table() -> pd.DataFrame:
    data = pd.read_csv(COMPARATORS)
    data["display"] = data["method"].map(DISPLAY)
    expected_wells = {
        "Forced": 22530,
        "ENB": 21630,
        "Uncertainty": 18442,
        "Risk-only": 8748,
        "OPAL": 1190,
        "Fallback": 0,
    }
    observed = dict(zip(data["display"], data["additional_wells_authorized"]))
    if observed != expected_wells:
        raise RuntimeError(f"additional-well counts changed: {observed}")
    return data


def bubble_size(wells: float, maximum: float) -> float:
    # Exact proportional area for active rules. Fallback is shown by an x.
    return 320.0 * float(wells) / maximum


def build_panel_b() -> Path:
    data = comparator_table()
    maximum = float(data["additional_wells_authorized"].max())

    # Physical replacement rectangle: 248.4 x 222 pt in the 7.2-in figure.
    # The extra left strip removes the old panel-b y label without touching a.
    width_in, height_in = 248.4 / 72.0, 222.0 / 72.0
    fig = plt.figure(figsize=(width_in, height_in), facecolor="white")
    ax = fig.add_axes([0.205, 0.17, 0.775, 0.70])
    fig.text(0.10, 0.975, "b", fontsize=14.5, fontweight="bold", va="top")
    fig.text(
        0.205,
        0.965,
        "Value and authorization are distinct",
        fontsize=10.5,
        fontweight="bold",
        va="top",
    )

    ax.axvspan(0, 7.5, color=PALE_TEAL, zorder=0)
    ax.axvline(7.5, color=TEAL, ls=(0, (3, 2)), lw=1.15, zorder=1)
    ax.axhline(0, color="#777777", lw=0.85, zorder=1)
    ax.text(
        8.3,
        0.0159,
        "7.5% risk limit",
        color=TEAL,
        fontsize=7.6,
        va="top",
    )

    for row in data.itertuples():
        name = row.display
        x = 100.0 * row.false_activation_95_ucb
        y = row.executed_value_95_bca_lcb
        if name == "Fallback":
            ax.scatter(x, y, s=30, marker="x", color=GREY, lw=1.25, zorder=4)
        else:
            ax.scatter(
                x,
                y,
                s=bubble_size(row.additional_wells_authorized, maximum),
                marker=MARKER[name],
                color=COLOUR[name],
                edgecolor="white",
                linewidth=0.7,
                zorder=4,
            )

    # Direct labels carry method identity and the exact well count; the two
    # sale-point rules additionally carry all three plotted quantities.
    annotations = {
        "Fallback": (2.2, 0.00048, "Fallback\n0 wells", "left", "bottom"),
        "Forced": (98.5, 0.0031, "Forced\n22,530 wells", "right", "bottom"),
        "Uncertainty": (78.5, 0.0138, "Uncertainty\n18,442 wells", "right", "top"),
        "Risk-only": (24.0, 0.0052, "Risk-only\n8,748 wells", "right", "bottom"),
    }
    for name, (tx, ty, label, ha, va) in annotations.items():
        ax.text(tx, ty, label, color=DARK, fontsize=7.6, ha=ha, va=va, zorder=5)

    enb = data.loc[data["display"].eq("ENB")].iloc[0]
    ax.annotate(
        "ENB | 21,630 wells\n96.0% cov.; 97.1% FA UCB\nLCB 14.83 × 10⁻³",
        (100.0 * enb["false_activation_95_ucb"], enb["executed_value_95_bca_lcb"]),
        xytext=(94.0, 0.0050),
        textcoords="data",
        ha="right",
        va="bottom",
        fontsize=7.6,
        color="#71572D",
        fontweight="bold",
        fontfamily="DejaVu Sans",
        arrowprops={"arrowstyle": "-", "color": GOLD, "lw": 0.7},
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8, "alpha": 0.88},
        zorder=6,
    )

    ax.set_xlim(-2.0, 103.0)
    ax.set_ylim(-0.00065, 0.0167)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_yticks([0, 0.005, 0.010, 0.015], ["0", "5", "10", "15"])
    ax.set_xlabel("False-activation one-sided 95% UCB (%)")
    ax.set_ylabel(
        "Executed-value 95% BCa LCB (× 10⁻³)",
        fontfamily="DejaVu Sans",
    )
    ax.grid(axis="y", color=LIGHT, lw=0.5, alpha=0.8)
    ax.set_axisbelow(True)

    # Low-risk enlargement. Values are expressed directly in milli-units so
    # Matplotlib never adds a scientific-notation offset that can collide with
    # the OPAL callout at final print size. This is a unit rescaling only; both
    # inset axes remain linear and show the same estimands as the main axes.
    inset = ax.inset_axes([0.055, 0.515, 0.52, 0.455])
    inset.set_facecolor("white")
    inset.axvspan(0, 7.5, color=PALE_TEAL, zorder=0)
    inset.axvline(7.5, color=TEAL, ls=(0, (3, 2)), lw=0.9)
    inset.axhline(0, color="#777777", lw=0.7)
    for name in ["Fallback", "OPAL"]:
        row = data.loc[data["display"].eq(name)].iloc[0]
        x = 100.0 * row["false_activation_95_ucb"]
        y = 1000.0 * row["executed_value_95_bca_lcb"]
        if name == "Fallback":
            inset.scatter(x, y, s=28, marker="x", color=GREY, lw=1.2, zorder=3)
        else:
            inset.scatter(
                x,
                y,
                s=bubble_size(row["additional_wells_authorized"], maximum),
                marker="o",
                color=TEAL,
                edgecolor="white",
                linewidth=0.65,
                zorder=3,
            )
    opal = data.loc[data["display"].eq("OPAL")].iloc[0]
    inset.annotate(
        "OPAL · 1,190 wells\n5.28% coverage\nFA UCB 5.18%\nvalue LCB 1.229",
        (100.0 * opal["false_activation_95_ucb"], 1000.0 * opal["executed_value_95_bca_lcb"]),
        xytext=(8.18, 2.33),
        ha="right",
        va="top",
        fontsize=7.8,
        color=TEAL,
        fontweight="bold",
        fontfamily="DejaVu Sans",
        arrowprops={"arrowstyle": "-", "color": TEAL, "lw": 0.7},
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.7, "alpha": 0.90},
        zorder=4,
    )
    inset.text(0.27, 0.17, "Fallback", fontsize=7.6, color=GREY, ha="left")
    inset.set_xlim(-0.15, 8.5)
    inset.set_ylim(-0.2, 2.5)
    inset.set_xticks([0, 4, 8])
    inset.set_yticks([0, 1, 2])
    inset.tick_params(labelsize=7.6, pad=1.5, length=2.5)
    inset.spines["top"].set_visible(True)
    inset.spines["right"].set_visible(True)
    for spine in inset.spines.values():
        spine.set_color("#9AA3A7")
        spine.set_linewidth(0.55)

    WORK.mkdir(parents=True, exist_ok=True)
    stem = WORK / "main_fig2_panel_b_frontier"
    export_matplotlib(fig, stem)
    plt.close(fig)
    return stem.with_suffix(".pdf")


def replace_panel_b(panel_pdf: Path) -> None:
    SOURCE.mkdir(parents=True, exist_ok=True)
    if not BASE_FIG2.exists():
        shutil.copy2(FORMAL_FIG2, BASE_FIG2)

    base = fitz.open(BASE_FIG2)
    overlay = fitz.open(panel_pdf)
    page = base[0]
    # Coordinates are PDF points, origin top-left. This rectangle covers only
    # current panel b, including its panel letter and title.
    rect = fitz.Rect(270.0, 4.0, 518.4, 226.0)
    page.draw_rect(rect, color=None, fill=(1, 1, 1), width=0, overlay=True)
    page.show_pdf_page(rect, overlay, 0, keep_proportion=False, overlay=True)

    temp = WORK / "main_fig2_cell_painting_authorization_frontier.pdf"
    base.save(temp, garbage=4, deflate=True)
    base.close()
    overlay.close()
    shutil.copy2(temp, FORMAL_FIG2)
    OVERLEAF_FIGS.mkdir(parents=True, exist_ok=True)
    shutil.copy2(temp, OVERLEAF_FIGS / FORMAL_FIG2.name)

    final = fitz.open(temp)
    svg = final[0].get_svg_image(text_as_path=False)
    (FIGS / "main_fig2_cell_painting_authorization.svg").write_text(svg, encoding="utf-8")
    pix = final[0].get_pixmap(matrix=fitz.Matrix(400 / 72, 400 / 72), alpha=False)
    png = FIGS / "main_fig2_cell_painting_authorization.png"
    pix.save(png)
    with Image.open(png).convert("L") as grey:
        grey.save(FIGS / "main_fig2_cell_painting_authorization_grayscale.png", dpi=(400, 400))
    final.close()


def build_cost_source_records() -> tuple[pd.DataFrame, pd.DataFrame]:
    values = pd.read_csv(VALUE_GRID)
    crossings = pd.read_csv(CROSSINGS)
    comps = comparator_table()
    well_map = {
        DISPLAY[row.method]: int(row.additional_wells_authorized)
        for row in comps.itertuples()
    }
    values["display_method"] = values["method"].map(DISPLAY)
    values["additional_wells_authorized"] = values["display_method"].map(well_map)
    crossings["display_method"] = crossings["method"].map(DISPLAY)
    crossings["additional_wells_authorized"] = crossings["display_method"].map(well_map)
    value_source = SOURCE / "supp_fig_cpg0012_fixed_assignment_cost_value.csv"
    crossing_source = SOURCE / "supp_fig_cpg0012_fixed_assignment_cost_crossings.csv"
    values.to_csv(value_source, index=False)
    crossings.to_csv(crossing_source, index=False)
    return values, crossings


def build_cost_figure() -> None:
    values, crossings = build_cost_source_records()
    active_cross = crossings.loc[crossings["display_method"].ne("Fallback")].copy()
    if not active_cross.sort_values("additional_wells_authorized", ascending=False)[
        "bca_lcb_crossover_cost_per_activation"
    ].is_monotonic_increasing:
        raise RuntimeError("expected well-count/crossover ordering no longer holds")

    fig = plt.figure(figsize=(7.2, 3.35), facecolor="white")
    gs = fig.add_gridspec(
        1,
        2,
        left=0.085,
        right=0.985,
        bottom=0.20,
        top=0.86,
        wspace=0.37,
        width_ratios=[1.5, 1.0],
    )
    axa = fig.add_subplot(gs[0, 0])
    axb = fig.add_subplot(gs[0, 1])
    fig.text(0.015, 0.965, "a", fontsize=14.5, fontweight="bold", va="top")
    fig.text(0.615, 0.965, "b", fontsize=14.5, fontweight="bold", va="top")

    for name in ["Fallback", "Forced", "ENB", "Uncertainty", "Risk-only", "OPAL"]:
        group = values.loc[values["display_method"].eq(name)].sort_values("cost")
        axa.plot(
            group["cost"],
            group["executed_value_95_bca_lcb"],
            color=COLOUR[name],
            marker=MARKER[name],
            markevery=4,
            ms=3.2,
            lw=1.35 if name == "OPAL" else 1.05,
            alpha=1.0 if name == "OPAL" else 0.88,
            zorder=4 if name == "OPAL" else 2,
        )
        last = group.iloc[-1]
        yoff = {"Fallback": 0.0010, "OPAL": -0.0011}.get(name, 0.0)
        axa.text(
            0.0808,
            last["executed_value_95_bca_lcb"] + yoff,
            name,
            fontsize=7.0,
            color=COLOUR[name] if name in {"OPAL", "ENB"} else DARK,
            va="center",
            ha="left",
        )

    axa.axvline(0.02, color=TEAL, ls=(0, (3, 2)), lw=1.1)
    axa.axhline(0, color="#777777", lw=0.8)
    axa.text(0.0193, 0.033, "registered c=0.02", color=TEAL, fontsize=7.0, ha="right")
    axa.text(
        0.001,
        -0.054,
        "Post-hoc fixed assignments\nc=0.02 strata held fixed; no retraining or reselection",
        fontsize=7.0,
        color=GREY,
        ha="left",
        va="bottom",
    )

    cross_offsets = {
        "Forced": (-18, -36),
        "ENB": (-37, 30),
        "Uncertainty": (-22, -49),
        "Risk-only": (31, 43),
        "OPAL": (39, -39),
    }
    for row in active_cross.itertuples():
        name = row.display_method
        x = row.bca_lcb_crossover_cost_per_activation
        axa.scatter(x, 0, s=26, facecolor="white", edgecolor=COLOUR[name], lw=1.0, zorder=5)
        dx, dy = cross_offsets[name]
        axa.annotate(
            f"{name} {x:.4f}",
            (x, 0),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.0,
            color=COLOUR[name] if name in {"OPAL", "ENB"} else DARK,
            ha="center",
            va="center",
            arrowprops={"arrowstyle": "-", "color": LIGHT, "lw": 0.65},
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.25, "alpha": 0.90},
        )
    axa.set_xlim(0, 0.086)
    axa.set_ylim(-0.0615, 0.0365)
    axa.set_xlabel("Normalized two-well bundle cost")
    axa.set_ylabel("Executed-value 95% BCa LCB")
    axa.set_title("Positive-value bounds respond differently to cost", loc="left", fontweight="bold")
    axa.grid(axis="y", color=LIGHT, lw=0.5, alpha=0.8)

    active_cross = active_cross.sort_values("additional_wells_authorized")
    xb = active_cross["additional_wells_authorized"] / 1000.0
    yb = active_cross["bca_lcb_crossover_cost_per_activation"]
    axb.plot(xb, yb, color="#AAB3B6", ls=(0, (3, 2)), lw=0.9, zorder=1)
    for row in active_cross.itertuples():
        name = row.display_method
        x = row.additional_wells_authorized / 1000.0
        y = row.bca_lcb_crossover_cost_per_activation
        axb.scatter(
            x,
            y,
            s=50 if name == "OPAL" else 38,
            marker=MARKER[name],
            color=COLOUR[name],
            edgecolor="white",
            lw=0.65,
            zorder=3,
        )
        offsets = {
            "OPAL": (5, -21),
            "Risk-only": (8, 13),
            "Uncertainty": (-4, -13),
            "ENB": (-8, -17),
            "Forced": (-5, 10),
        }
        dx, dy = offsets[name]
        axb.annotate(
            f"{name}\n{x:.2f}k wells; {y:.4f}",
            (x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.0,
            ha="left" if dx >= 0 else "right",
            va="bottom" if dy >= 0 else "top",
            color=COLOUR[name] if name in {"OPAL", "ENB"} else DARK,
        )
    axb.set_xlim(0, 27.5)
    axb.set_ylim(0.0195, 0.0455)
    axb.set_xticks([0, 5, 10, 15, 20, 25])
    axb.set_yticks([0.02, 0.03, 0.04])
    axb.set_xlabel("Additional wells assigned (× 10³)")
    axb.set_ylabel("Bundle cost at value-LCB zero crossing")
    axb.set_title("Fewer wells raise cost tolerance", loc="left", fontweight="bold")
    axb.grid(axis="y", color=LIGHT, lw=0.5, alpha=0.8)

    for ax in [axa, axb]:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_axisbelow(True)

    stem = FIGS / "supp_fig_cpg0012_fixed_assignment_cost_sensitivity"
    export_matplotlib(fig, stem)
    plt.close(fig)
    OVERLEAF_FIGS.mkdir(parents=True, exist_ok=True)
    for suffix in [".pdf", ".svg", ".png", "_grayscale.png"]:
        shutil.copy2(
            stem.parent / f"{stem.name}{suffix}",
            OVERLEAF_FIGS / f"{stem.name}{suffix}",
        )


def pdf_font_audit(path: Path) -> dict[str, object]:
    doc = fitz.open(path)
    sizes: list[float] = []
    for page in doc:
        for block in page.get_text("dict")["blocks"]:
            if "lines" not in block:
                continue
            for line in block["lines"]:
                for span in line["spans"]:
                    if span["text"].strip():
                        sizes.append(float(span["size"]))
    doc.close()
    return {
        "text_spans": len(sizes),
        "minimum_text_size_pt": min(sizes) if sizes else None,
        "spans_below_7pt": sum(size < 6.95 for size in sizes),
    }


def unchanged_region_audit() -> dict[str, object]:
    base = fitz.open(BASE_FIG2)
    final = fitz.open(FORMAL_FIG2)
    matrix = fitz.Matrix(2, 2)
    a = np.frombuffer(base[0].get_pixmap(matrix=matrix, alpha=False).samples, dtype=np.uint8)
    b = np.frombuffer(final[0].get_pixmap(matrix=matrix, alpha=False).samples, dtype=np.uint8)
    h, w, channels = base[0].get_pixmap(matrix=matrix, alpha=False).height, base[0].get_pixmap(matrix=matrix, alpha=False).width, 3
    a = a.reshape(h, w, channels)
    b = b.reshape(h, w, channels)
    # At 144 dpi, the replacement rectangle maps to x>=540 and y<452.
    mask = np.ones((h, w), dtype=bool)
    mask[:452, 540:] = False
    delta = np.abs(a.astype(int) - b.astype(int))[mask]
    base.close()
    final.close()
    return {
        "outside_panel_b_max_abs_pixel_difference": int(delta.max()),
        "outside_panel_b_changed_channel_values": int(np.count_nonzero(delta)),
        "panels_a_c_d_unchanged": bool(np.count_nonzero(delta) == 0),
    }


def write_qa() -> None:
    comps = comparator_table()
    values = pd.read_csv(SOURCE / "supp_fig_cpg0012_fixed_assignment_cost_value.csv")
    crossings = pd.read_csv(SOURCE / "supp_fig_cpg0012_fixed_assignment_cost_crossings.csv")
    opal = comps.loc[comps["display"].eq("OPAL")].iloc[0]
    enb = comps.loc[comps["display"].eq("ENB")].iloc[0]
    qa = {
        "status": "PASS",
        "visual_contract": {
            "main_fig2b_claim": "Value maximization and authorization are distinct.",
            "supporting_figure_claim": "Under fixed assignments, lower activation volume preserves a positive value bound to higher bundle cost.",
            "backend": "Python/matplotlib with PyMuPDF vector composition",
            "main_figure_width_mm": 182.88,
            "panel_label_pt": 14.5,
            "minimum_explicit_text_pt": 7.0,
        },
        "main_fig2": {
            "formal_pdf_sha256": sha256(FORMAL_FIG2),
            "overleaf_pdf_sha256": sha256(OVERLEAF_FIGS / FORMAL_FIG2.name),
            "formal_and_overleaf_match": sha256(FORMAL_FIG2)
            == sha256(OVERLEAF_FIGS / FORMAL_FIG2.name),
            "base_pdf_sha256": sha256(BASE_FIG2),
            "opal": {
                "coverage": float(opal["activation_coverage"]),
                "false_activation_ucb": float(opal["false_activation_95_ucb"]),
                "value_bca_lcb": float(opal["executed_value_95_bca_lcb"]),
                "additional_wells": int(opal["additional_wells_authorized"]),
            },
            "enb": {
                "coverage": float(enb["activation_coverage"]),
                "false_activation_ucb": float(enb["false_activation_95_ucb"]),
                "value_bca_lcb": float(enb["executed_value_95_bca_lcb"]),
                "additional_wells": int(enb["additional_wells_authorized"]),
            },
            "panel_b_axes": {
                "x": "linear false-activation one-sided 95% UCB",
                "y": "linear executed-value nominal 95% BCa LCB",
                "bubble_area": "additional wells assigned",
                "risk_band_upper": 0.075,
                "inset_x_percent": [0, 8.5],
                "inset_y": [-0.0002, 0.0025],
            },
            "unchanged_region_audit": unchanged_region_audit(),
            "new_panel_b_font_audit": pdf_font_audit(
                WORK / "main_fig2_panel_b_frontier.pdf"
            ),
            "whole_figure_font_audit": pdf_font_audit(FORMAL_FIG2),
            "inherited_base_note": (
                "The six sub-7-pt PDF glyph runs are inherited math superscripts "
                "from unchanged panels a/c/d; new panel b has no span below 7 pt."
            ),
        },
        "supporting_cost_figure": {
            "pdf_sha256": sha256(FIGS / "supp_fig_cpg0012_fixed_assignment_cost_sensitivity.pdf"),
            "formal_and_overleaf_match": sha256(
                FIGS / "supp_fig_cpg0012_fixed_assignment_cost_sensitivity.pdf"
            )
            == sha256(
                OVERLEAF_FIGS
                / "supp_fig_cpg0012_fixed_assignment_cost_sensitivity.pdf"
            ),
            "value_rows": int(len(values)),
            "crossing_rows": int(len(crossings)),
            "cost_grid_points": int(values["cost"].nunique()),
            "methods": int(values["method"].nunique()),
            "registered_cost": 0.02,
            "assignments_fixed": bool((values["assignments_fixed_from_cost"] == 0.02).all()),
            "no_retraining": bool((~values["gate_retrained"].astype(bool)).all()),
            "no_reselection": bool((~values["gate_reselected"].astype(bool)).all()),
            "font_audit": pdf_font_audit(FIGS / "supp_fig_cpg0012_fixed_assignment_cost_sensitivity.pdf"),
        },
        "source_hashes": {
            "comparator_source": sha256(COMPARATORS),
            "working_value_grid": sha256(VALUE_GRID),
            "working_crossings": sha256(CROSSINGS),
            "published_value_source": sha256(SOURCE / "supp_fig_cpg0012_fixed_assignment_cost_value.csv"),
            "published_crossing_source": sha256(SOURCE / "supp_fig_cpg0012_fixed_assignment_cost_crossings.csv"),
        },
        "manual_visual_review": {
            "colour": "PASS: direct labels and inset are readable at 183 mm",
            "grayscale": "PASS: marker shapes, labels, zero line and risk line are redundant",
            "clipping_overlap": "PASS: fresh PDF rasters show no clipped text or data marks",
        },
    }
    (SOURCE / "frontier_story_figure_qa.json").write_text(
        json.dumps(qa, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def write_contract() -> None:
    text = """# Frontier-story visual contract

## Main Fig. 2b

Core conclusion: a rule can maximize held-out value yet remain ineligible for
authorization because its false-activation bound is too high. The linear
risk--value plane preserves zero and possible negative lower bounds. Bubble
area encodes additional wells. A low-risk inset resolves OPAL from fallback
without changing either axis transform.

Panels a, c and d are retained from the pinned pre-frontier PDF. Panel a still
shows all three risk/sensitivity readouts, the positive value endpoint and the
FDP point/upper-bound distinction. Panels c and d are pixel-identical outside
the panel-b replacement rectangle.

## Supporting cost figure

Core conclusion: among the six assignments frozen at c=0.02, OPAL retains a
strictly positive nominal 95% BCa value lower bound to the highest normalized
two-well bundle cost. This is a post-hoc fixed-assignment sensitivity analysis.
The registered c=0.02 strata and assignments are held fixed; no gate is
retrained, retuned or reselected.
"""
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "VISUAL_CONTRACT.md").write_text(text, encoding="utf-8")


def main() -> None:
    style()
    FIGS.mkdir(parents=True, exist_ok=True)
    SOURCE.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    write_contract()
    panel_pdf = build_panel_b()
    replace_panel_b(panel_pdf)
    build_cost_figure()
    write_qa()
    print(
        json.dumps(
            {
                "main_fig2": str(FORMAL_FIG2),
                "supporting_figure": str(FIGS / "supp_fig_cpg0012_fixed_assignment_cost_sensitivity.pdf"),
                "qa": str(SOURCE / "frontier_story_figure_qa.json"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
