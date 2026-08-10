#!/usr/bin/env python3
"""Build the editorial Fig. 1 without touching the shared main-figure builder.

Figure contract
---------------
Conclusion
    Held-out evidence separates predicted value from support for changing a
    fixed measurement plan.  In the frozen cpg0012 evaluation, the rule with the
    highest executed-value lower bound would re-image 96.01% of the library,
    whereas the sparse OPAL candidate activated 5.28%; false-discovery
       uncertainty nevertheless retained the fixed plan.

Evidence logic
    a, the locked, deterministic Cell Painting exemplar shows which archived
       profiles were available before and after assignment;
    b, a compact bridge distinguishes value optimization from authorization;
    c, the six prespecified static rules are compared using the frozen held-out
       comparator table, with risk and value aligned by rule;
    d, the four registered contract components are shown on their native scales.

Integrity boundaries
    The microscopy tiles and molecular structure are existing, provenance-
    recorded assets.  No image is reselected and no numerical value is inferred
    from the display.  The panel depicts an archive-based, outcome-unopened
    analysis sequence, not prospective execution on an instrument.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "figure_source_data"
FIGS = ROOT / "figs_v2"
IMAGE_BUILD = ROOT / "working" / "fig2_image_quant_candidate"
QA_DIR = ROOT / "working" / "nc_figure_redesign"

FINAL_WIDTH_MM = 182.88
FINAL_HEIGHT_MM = 150.0
PANEL_LABEL_PT = 10.0
BODY_TEXT_FLOOR_PT = 7.5

TEAL = "#2F7C76"
NAVY = "#315D82"
BLUE = "#6B97B5"
GOLD = "#B48743"
RUST = "#A84A44"
GREY = "#6E767B"
DARK = "#292A33"
LIGHT = "#DDE5E8"
PALE_TEAL = "#E7F1F0"
PALE_GOLD = "#F4EEE3"
PALE_RUST = "#F4E8E6"
WHITE = "#FFFFFF"

EXEMPLAR = "BRD-K62307953-001-02-2"
ROLES = [
    ("DECISION_TIME_BASE", "base profile"),
    ("AUTHORIZED_INCREMENT_1", "additional 1"),
    ("AUTHORIZED_INCREMENT_2", "additional 2"),
    ("HELDOUT_VERIFIER", "verifier"),
]


def style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 8.4,
            "axes.labelsize": 8.2,
            "axes.titlesize": 10.0,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "axes.linewidth": 0.70,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": DARK,
            "axes.labelcolor": DARK,
            "text.color": DARK,
            "xtick.color": DARK,
            "ytick.color": DARK,
            "xtick.major.width": 0.60,
            "ytick.major.width": 0.60,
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


def panel_letter(ax: plt.Axes, label: str) -> None:
    ax.text(
        0.0,
        1.035,
        label,
        transform=ax.transAxes,
        fontsize=PANEL_LABEL_PT,
        fontweight="bold",
        ha="left",
        va="bottom",
        color=DARK,
        clip_on=False,
    )


def crop_structure(path: Path) -> Image.Image:
    structure = Image.open(path).convert("RGBA")
    arr = np.asarray(structure)
    foreground = np.any(arr[..., :3] < 245, axis=2) & (arr[..., 3] > 0)
    if foreground.any():
        yy, xx = np.where(foreground)
        pad = 6
        structure = structure.crop(
            (
                max(0, int(xx.min()) - pad),
                max(0, int(yy.min()) - pad),
                min(arr.shape[1], int(xx.max()) + pad + 1),
                min(arr.shape[0], int(yy.max()) + pad + 1),
            )
        )
    return structure


def draw_evidence_chain(ax: plt.Axes) -> None:
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    panel_letter(ax, "a")
    ax.text(0.055, 1.035, "Held-out evidence is opened after assignment", transform=ax.transAxes,
            fontsize=10.0, fontweight="bold", ha="left", va="bottom")
    ax.text(0.055, 0.955, "outcome-unopened archive", transform=ax.transAxes,
            fontsize=7.8, color=TEAL, fontweight="bold", ha="left", va="top")

    required = [
        IMAGE_BUILD / "raw_tiff" / "structures" / f"{EXEMPLAR}.png",
        *[IMAGE_BUILD / "derived_composites" / f"{EXEMPLAR}__{role}.png" for role, _ in ROLES],
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Locked Fig. 1 assets are missing:\n" + "\n".join(missing))

    structure = crop_structure(required[0])
    structure_ax = ax.inset_axes([0.005, 0.245, 0.145, 0.435])
    structure_ax.imshow(np.asarray(structure), interpolation="lanczos")
    structure_ax.set_axis_off()
    ax.text(0.055, 0.195, "compound", ha="center", va="top", fontsize=7.5,
            color=DARK, fontweight="bold")

    tile_x = [0.175, 0.385, 0.590, 0.795]
    tile_width = 0.175
    tile_y = 0.245
    tile_height = 0.435
    for x0, (role, label) in zip(tile_x, ROLES):
        image = Image.open(IMAGE_BUILD / "derived_composites" / f"{EXEMPLAR}__{role}.png").convert("RGB")
        child = ax.inset_axes([x0, tile_y, tile_width, tile_height])
        child.imshow(image, interpolation="lanczos")
        child.set_facecolor("black")
        child.set_xticks([])
        child.set_yticks([])
        for spine in child.spines.values():
            spine.set_visible(True)
            spine.set_color("#AAB6BA")
            spine.set_linewidth(0.65)
        visible_label = "base profile\navailable at assignment" if role == "DECISION_TIME_BASE" else label
        ax.text(x0 + tile_width / 2, 0.195, visible_label, ha="center", va="top", fontsize=7.7,
                color=NAVY if role == "DECISION_TIME_BASE" else DARK,
                fontweight="bold" if role in {"DECISION_TIME_BASE", "HELDOUT_VERIFIER"} else "normal",
                linespacing=1.02)

    # The commitment line falls in the gutter after the base profile.
    commit_x = 0.365
    ax.plot([commit_x, commit_x], [0.130, 0.790], color=RUST, linewidth=1.0,
            linestyle=(0, (3, 2)), clip_on=False)
    ax.text(commit_x, 0.505, "assignment fixed", ha="center", va="center", fontsize=7.5,
            color=RUST, fontweight="bold", rotation=90, rotation_mode="anchor",
            bbox={"boxstyle": "square,pad=0.10", "facecolor": WHITE, "edgecolor": "none"})

    # A simple bracket marks the late evidence without suggesting live actuation.
    bracket_y = 0.870
    late_left = tile_x[1] - 0.006
    late_right = tile_x[-1] + tile_width + 0.006
    ax.plot([late_left, late_right], [bracket_y, bracket_y], color=TEAL, linewidth=0.85)
    ax.plot([late_left, late_left], [bracket_y - 0.025, bracket_y], color=TEAL, linewidth=0.85)
    ax.plot([late_right, late_right], [bracket_y - 0.025, bracket_y], color=TEAL, linewidth=0.85)
    ax.text((late_left + late_right) / 2, bracket_y + 0.025, "opened only after assignment",
            ha="center", va="bottom", fontsize=7.7, color=TEAL, fontweight="bold")
    ax.text(0.005, 0.015, f"{EXEMPLAR} · archived site 1 · fixed W1–W5 display transform",
            ha="left", va="bottom", fontsize=7.5, color=GREY)


def draw_decision_bridge(ax: plt.Axes) -> None:
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    panel_letter(ax, "b")
    ax.text(0.10, 1.035, "The new decision", transform=ax.transAxes,
            fontsize=10.0, fontweight="bold", ha="left", va="bottom")

    ax.plot([0.075, 0.075], [0.575, 0.885], color=GOLD, linewidth=3.0,
            solid_capstyle="butt")
    ax.text(0.12, 0.875, "VALUE RANKING", color=GOLD, fontsize=8.0, fontweight="bold",
            ha="left", va="top")
    ax.text(0.12, 0.750, "Which selection rule gives\nthe largest expected benefit?", fontsize=8.3,
            ha="left", va="top", linespacing=1.15)

    ax.text(0.50, 0.525, "≠", fontsize=15.0, color=GREY, ha="center", va="center")

    ax.plot([0.075, 0.075], [0.165, 0.455], color=TEAL, linewidth=3.0,
            solid_capstyle="butt")
    ax.text(0.12, 0.445, "EVIDENCE CHECK", color=TEAL, fontsize=8.0, fontweight="bold",
            ha="left", va="top")
    ax.text(0.12, 0.325, "Is the evidence strong enough\nto replace K$_0$?", fontsize=8.3,
            ha="left", va="top", linespacing=1.15)

    ax.text(0.12, 0.055, "Held-out outcomes determine\nwhether the fixed plan changes.",
            fontsize=7.5, color=GREY, ha="left", va="bottom", linespacing=1.10)


def load_comparators() -> pd.DataFrame:
    path = SOURCE / "main_fig6d_cpg0012_comparators.csv"
    data = pd.read_csv(path)
    expected = {
        "Expected net benefit": (0.9600532623169108, 0.9713927232044105, 0.01482889720642936, 21630),
        "Opal final gate": (0.052818464269862406, 0.05177610588584915, 0.001228626430304597, 1190),
        "Risk-only gate": (0.3882822902796272, 0.3793561042638864, 0.007750237767196348, 8748),
    }
    for method, values in expected.items():
        row = data.loc[data["method"].eq(method)]
        if len(row) != 1:
            raise ValueError(f"Comparator row missing or duplicated: {method}")
        observed = row.iloc[0]
        keys = ["activation_coverage", "false_activation_95_ucb", "executed_value_95_bca_lcb", "additional_wells_authorized"]
        for key, value in zip(keys, values):
            if not np.isclose(float(observed[key]), float(value), rtol=0, atol=1e-12):
                raise ValueError(f"Frozen comparator value changed: {method} / {key}")
    return data


def draw_aligned_policy_comparison(ax: plt.Axes) -> None:
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    panel_letter(ax, "c")
    ax.text(0.055, 1.035, "The highest-value rule re-images 96% of the library",
            transform=ax.transAxes, fontsize=10.0, fontweight="bold", ha="left", va="bottom")

    data = load_comparators().set_index("method")
    ordered = [
        "Expected net benefit",
        "Opal final gate",
        "Risk-only gate",
        "Simple uncertainty",
        "Forced activation",
        "Always fallback",
    ]
    display = {
        "Expected net benefit": "ENB\n96.01% · 21,630 wells",
        "Opal final gate": "OPAL\n5.28% · 1,190 wells",
        "Risk-only gate": "Risk-only",
        "Simple uncertainty": "Uncertainty",
        "Forced activation": "Forced",
        "Always fallback": "Fallback",
    }
    colours = {
        "Expected net benefit": GOLD,
        "Opal final gate": TEAL,
        "Risk-only gate": NAVY,
        "Simple uncertainty": BLUE,
        "Forced activation": RUST,
        "Always fallback": GREY,
    }
    y = np.arange(len(ordered))[::-1]

    risk = ax.inset_axes([0.205, 0.105, 0.475, 0.790])
    value = ax.inset_axes([0.750, 0.105, 0.245, 0.790], sharey=risk)
    risk.axvspan(0, 7.5, color=PALE_TEAL, zorder=0)
    risk.axvline(7.5, color=TEAL, linewidth=0.95, linestyle=(0, (3, 2)), zorder=1)
    risk.text(8.5, 5.54, "registered\n7.5%", color=TEAL, fontsize=7.5,
              ha="left", va="bottom", fontweight="bold", linespacing=0.90,
              bbox={"boxstyle": "square,pad=0.08", "facecolor": WHITE, "edgecolor": "none"})

    for yy, method in zip(y, ordered):
        row = data.loc[method]
        risk_value = 100 * float(row["false_activation_95_ucb"])
        value_lcb = 1000 * float(row["executed_value_95_bca_lcb"])
        colour = colours[method]
        risk.hlines(yy, 0, risk_value, color=LIGHT, linewidth=1.4, zorder=1)
        marker = "x" if method == "Always fallback" else "o"
        if marker == "x":
            risk.scatter(risk_value, yy, s=34, marker=marker, color=colour,
                         linewidth=1.0, zorder=3)
        else:
            risk.scatter(risk_value, yy,
                         s=48 if method in {"Expected net benefit", "Opal final gate"} else 34,
                         marker=marker, color=colour, edgecolor=WHITE,
                         linewidth=0.65, zorder=3)

        if method == "Expected net benefit":
            risk.text(risk_value - 2.5, yy + 0.26, "97.14%", fontsize=7.7, color=GOLD,
                      fontweight="bold", ha="right", va="bottom")
        elif method == "Opal final gate":
            risk.text(risk_value + 2.8, yy + 0.02, "5.18%", fontsize=7.7, color=TEAL,
                      fontweight="bold", ha="left", va="center")
        elif method == "Risk-only gate":
            risk.text(risk_value + 2.3, yy + 0.02, "next active 37.94%", fontsize=7.5,
                      color=NAVY, fontweight="bold", ha="left", va="center")
        else:
            risk.text(risk_value - 1.8 if risk_value > 70 else risk_value + 2.0, yy + 0.02,
                      f"{risk_value:.2f}%", fontsize=7.5, color=GREY,
                      ha="right" if risk_value > 70 else "left", va="center")

        value.barh(yy, value_lcb, height=0.42, color=colour, alpha=0.88, edgecolor="none", zorder=2)
        value.text(value_lcb + 0.28, yy, f"{value_lcb:.3g}", fontsize=7.5, color=colour,
                   fontweight="bold" if method in {"Expected net benefit", "Opal final gate"} else "normal",
                   ha="left", va="center")

    risk.set_xlim(0, 102)
    risk.set_ylim(-0.55, 5.85)
    risk.set_yticks(y, [display[method] for method in ordered])
    risk.tick_params(axis="y", length=0, pad=5, labelsize=7.5)
    for tick, method in zip(risk.get_yticklabels(), ordered):
        tick.set_color(colours[method] if method in {"Expected net benefit", "Opal final gate"} else DARK)
        tick.set_fontweight("bold" if method in {"Expected net benefit", "Opal final gate"} else "normal")
    risk.set_xticks([0, 25, 50, 75, 100])
    risk.set_xlabel("false-activation UCB (%)", labelpad=3)
    risk.grid(axis="x", color=LIGHT, linewidth=0.45, alpha=0.80, zorder=0)
    risk.spines["left"].set_visible(False)
    risk.spines["bottom"].set_color("#AAB4B7")

    value.set_xlim(0, 16.8)
    value.set_ylim(risk.get_ylim())
    value.tick_params(axis="y", left=False, labelleft=False)
    value.set_xticks([0, 5, 10, 15])
    value.set_xlabel("executed-value LCB\n(×10$^{-3}$)", labelpad=3)
    value.grid(axis="x", color=LIGHT, linewidth=0.45, alpha=0.80, zorder=0)
    value.spines["left"].set_visible(False)
    value.spines["bottom"].set_color("#AAB4B7")

    ax.text(0.205, 0.930, "RISK", fontsize=7.8, color=TEAL, fontweight="bold",
            ha="left", va="bottom")
    ax.text(0.750, 0.930, "VALUE", fontsize=7.8, color=GOLD, fontweight="bold",
            ha="left", va="bottom")


def load_contract() -> pd.DataFrame:
    path = SOURCE / "main_fig6c_cpg0012_final_contract.csv"
    data = pd.read_csv(path).set_index("metric")
    expected = {
        "False activation": (0.04626094767572423, 0.05177610588584915, 0.075, "pass"),
        "False discovery": (0.346218487394958, 0.37966015430992994, 0.35, "not_met"),
        "Positive sensitivity": (0.05876951331496786, 0.05405366134043641, 0.05, "pass"),
        "Executed value": (0.0019481901985066693, 0.0012286124772420536, 0.0, "pass"),
    }
    for metric, values in expected.items():
        if metric not in data.index:
            raise ValueError(f"Contract row missing: {metric}")
        row = data.loc[metric]
        for key, value in zip(["point_estimate", "one_sided_bound", "criterion"], values[:3]):
            if not np.isclose(float(row[key]), float(value), rtol=0, atol=1e-12):
                raise ValueError(f"Frozen contract value changed: {metric} / {key}")
        if row["status"] != values[3]:
            raise ValueError(f"Frozen contract status changed: {metric}")
    return data


def draw_contract(ax: plt.Axes) -> None:
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    panel_letter(ax, "d")
    ax.text(0.10, 1.035, "False-discovery uncertainty\nretains the fixed plan",
            transform=ax.transAxes, fontsize=10.0, fontweight="bold", ha="left", va="bottom",
            linespacing=0.95)

    data = load_contract()
    rows = [
        ("False activation", 0.0, 0.085, "UCB 5.18% ≤ 7.50%", "upper", 100.0),
        ("False discovery", 0.30, 0.40, "UCB 37.97% > 35.00%", "upper", 1.0),
        ("Positive sensitivity", 0.0, 0.070, "LCB 5.41% ≥ 5.00%", "lower", 100.0),
        ("Executed value", -0.0002, 0.0022, "BCa LCB 1.229 × 10$^{-3}$ > 0", "lower", 1000.0),
    ]
    tops = [0.855, 0.650, 0.445, 0.255]
    track_left, track_right = 0.055, 0.945

    ax.text(0.055, 0.940, "● point    ▲/▼ bound    | target",
            fontsize=7.5, color=GREY, ha="left", va="top")

    for (metric, low, high, comparison, direction, scale), top_y in zip(rows, tops):
        row = data.loc[metric]
        binding = metric == "False discovery"
        colour = RUST if binding else TEAL
        track_y = top_y - 0.095
        ax.text(track_left, top_y, metric.upper(), fontsize=7.7, fontweight="bold",
                color=colour, ha="left", va="top")
        ax.text(track_right, top_y - 0.046, comparison, fontsize=7.5,
                fontweight="bold" if binding else "normal", color=colour, ha="right", va="top")

        def xpos(value: float) -> float:
            return track_left + (float(value) - low) / (high - low) * (track_right - track_left)

        point_x = xpos(float(row["point_estimate"]))
        bound_x = xpos(float(row["one_sided_bound"]))
        criterion_x = xpos(float(row["criterion"]))
        ax.plot([track_left, track_right], [track_y, track_y], color=LIGHT, linewidth=1.2, zorder=1)
        ax.plot([point_x, bound_x], [track_y, track_y], color=colour, linewidth=2.0, zorder=2)
        ax.scatter(point_x, track_y, s=27, color=colour, edgecolor=WHITE, linewidth=0.55, zorder=3)
        ax.scatter(bound_x, track_y, s=37, marker="^" if direction == "upper" else "v",
                   color=colour, edgecolor=WHITE, linewidth=0.55, zorder=3)
        ax.plot([criterion_x, criterion_x], [track_y - 0.035, track_y + 0.015], color=DARK,
                linewidth=1.1, zorder=3)

        # Native scale endpoints make clear that the rows have not been normalized
        # to a common scientific unit, while keeping the actual values in the label.
        if scale == 100.0:
            left_label, right_label = f"{100*low:g}%", f"{100*high:g}%"
        elif scale == 1000.0:
            left_label = f"{1000*low:g} × 10$^{{-3}}$"
            right_label = f"{1000*high:g} × 10$^{{-3}}$"
        else:
            left_label, right_label = f"{100*low:g}%", f"{100*high:g}%"
        ax.text(track_left, track_y - 0.040, left_label, fontsize=7.5, color=GREY,
                ha="left", va="top")
        ax.text(track_right, track_y - 0.040, right_label, fontsize=7.5, color=GREY,
                ha="right", va="top")

    box = FancyBboxPatch(
        (0.045, 0.004), 0.910, 0.070,
        boxstyle="round,pad=0.005,rounding_size=0.012",
        facecolor=PALE_RUST, edgecolor=RUST, linewidth=0.8,
    )
    ax.add_patch(box)
    ax.text(0.50, 0.039, "FDP uncertainty · fixed plan K$_0$ retained",
            fontsize=7.7, color=RUST, fontweight="bold", ha="center", va="center")


def audit_figure(fig: plt.Figure) -> dict[str, object]:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    canvas = fig.bbox
    text_items = []
    outside = []
    undersized = []
    for artist in fig.findobj(mpl.text.Text):
        if not artist.get_visible() or not artist.get_text().strip():
            continue
        size = float(artist.get_fontsize())
        bbox = artist.get_window_extent(renderer=renderer)
        entry = {"text": artist.get_text(), "font_pt": size,
                 "bbox_px": [float(bbox.x0), float(bbox.y0), float(bbox.x1), float(bbox.y1)]}
        text_items.append(entry)
        if size + 1e-9 < BODY_TEXT_FLOOR_PT:
            undersized.append(entry)
        tolerance = 2.0
        if bbox.x0 < canvas.x0 - tolerance or bbox.y0 < canvas.y0 - tolerance or \
                bbox.x1 > canvas.x1 + tolerance or bbox.y1 > canvas.y1 + tolerance:
            outside.append(entry)
    if undersized:
        raise RuntimeError(f"Text below {BODY_TEXT_FLOOR_PT} pt: {undersized}")
    if outside:
        raise RuntimeError(f"Text extends outside the figure canvas: {outside}")
    return {
        "canvas_inches": [float(fig.get_figwidth()), float(fig.get_figheight())],
        "canvas_mm": [float(fig.get_figwidth() * 25.4), float(fig.get_figheight() * 25.4)],
        "minimum_text_pt": min(item["font_pt"] for item in text_items),
        "panel_label_pt": PANEL_LABEL_PT,
        "text_items_checked": len(text_items),
        "text_outside_canvas": len(outside),
    }


def export(fig: plt.Figure, audit: dict[str, object], dpi: int = 450) -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    QA_DIR.mkdir(parents=True, exist_ok=True)
    stem = "main_fig1_framework"
    base = FIGS / stem
    fig.savefig(base.with_suffix(".pdf"), dpi=dpi, facecolor=WHITE)
    fig.savefig(base.with_suffix(".svg"), dpi=dpi, facecolor=WHITE)
    fig.savefig(base.with_suffix(".png"), dpi=dpi, facecolor=WHITE)
    with Image.open(base.with_suffix(".png")).convert("L") as image:
        image.save(FIGS / f"{stem}_grayscale.png", dpi=(dpi, dpi))
        pixel_size = list(image.size)
    plt.close(fig)

    audit.update(
        {
            "backend": "Python/matplotlib",
            "source_data": {
                "comparators": str(SOURCE / "main_fig6d_cpg0012_comparators.csv"),
                "contract": str(SOURCE / "main_fig6c_cpg0012_final_contract.csv"),
                "selection_summary": str(IMAGE_BUILD / "selection_summary.csv"),
            },
            "locked_exemplar": EXEMPLAR,
            "archive_boundary": "outcome-unopened archival sequence; no prospective actuation",
            "data_changes": "none",
            "png_pixels": pixel_size,
            "exports": {
                suffix: sha256(base.with_suffix(f".{suffix}"))
                for suffix in ["pdf", "svg", "png"]
            },
            "grayscale_png_sha256": sha256(FIGS / f"{stem}_grayscale.png"),
        }
    )
    (QA_DIR / "main_fig1_framework_editorial_qa.json").write_text(
        json.dumps(audit, indent=2) + "\n", encoding="utf-8"
    )


def build() -> None:
    style()
    fig = plt.figure(
        figsize=(FINAL_WIDTH_MM / 25.4, FINAL_HEIGHT_MM / 25.4),
        facecolor=WHITE,
    )
    gs = fig.add_gridspec(
        2,
        12,
        left=0.045,
        right=0.985,
        bottom=0.055,
        top=0.950,
        height_ratios=[0.77, 1.34],
        hspace=0.255,
        wspace=0.88,
    )
    axa = fig.add_subplot(gs[0, :8])
    axb = fig.add_subplot(gs[0, 8:])
    axc = fig.add_subplot(gs[1, :8])
    axd = fig.add_subplot(gs[1, 8:])

    draw_evidence_chain(axa)
    draw_decision_bridge(axb)
    draw_aligned_policy_comparison(axc)
    draw_contract(axd)

    audit = audit_figure(fig)
    export(fig, audit)


if __name__ == "__main__":
    build()
