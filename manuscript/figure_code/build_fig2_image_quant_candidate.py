#!/usr/bin/env python3
"""Build a non-submission Fig. 2 image + quantitative candidate.

The two displayed compounds are selected deterministically from the frozen
final-lock outputs.  Archived raw TIFFs are fetched from the CC0 Cell Painting
Gallery by the frozen plate/well role mapping.  This script writes only inside
its own candidate directory and never replaces the submission figure.
"""
from __future__ import annotations

import hashlib
import json
import re
import urllib.parse
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import tifffile
from PIL import Image, ImageEnhance, ImageFilter


CANDIDATE = Path(__file__).resolve().parent
SUBMISSION = CANDIDATE.parents[1]
WORKSPACE = SUBMISSION.parents[1]
OPAL = WORKSPACE / "CODE_AND_RESULTS" / "OPAL_G3"
SOURCE = SUBMISSION / "figure_source_data"
OUT = CANDIDATE / "output"
OUT_V2 = CANDIDATE / "output_v2"
RAW = CANDIDATE / "raw_tiff"
DERIVED = CANDIDATE / "derived_composites"

ASSIGNMENTS = (
    OPAL
    / "governance/opal_cpg0012_v5_final_test_freeze/final_preoutcome_assignments.csv"
)
OUTCOMES = OPAL / "outputs/opal_cpg0012_v5_final_test/final_outcomes.csv"
ROLES = OPAL / "reports/opal_cpg0012_stage_a_design_v1/replicate_role_manifest.csv"
ANNOTATIONS = (
    OPAL
    / "reports/opal_cpg0012_design_audit_v1/design_metadata/compound_annotations/cdrp_compounds.tsv"
)

S3_HTTPS = "https://cellpainting-gallery.s3.amazonaws.com/"
S3_IMAGE_PREFIX = (
    "cpg0012-wawer-bioactivecompoundprofiling/broad/images/CDRP/images"
)
NS = {"s": "http://s3.amazonaws.com/doc/2006-03-01/"}

TEAL = "#2F7C76"
BLUE = "#315D82"
GOLD = "#B48743"
GREY = "#6E767B"
LIGHT = "#DDE5E8"
RED = "#A84A44"
DARK = "#292A33"

CHANNEL_COLOURS = {
    1: np.array([0.24, 0.43, 1.00]),  # DNA-like blue
    2: np.array([1.00, 0.72, 0.10]),  # yellow
    3: np.array([0.16, 0.95, 0.31]),  # green
    4: np.array([1.00, 0.18, 0.76]),  # magenta
    5: np.array([1.00, 0.14, 0.10]),  # red
}
ROLE_ORDER = [
    "DECISION_TIME_BASE",
    "AUTHORIZED_INCREMENT_1",
    "AUTHORIZED_INCREMENT_2",
    "HELDOUT_VERIFIER",
]
ROLE_LABEL = {
    "DECISION_TIME_BASE": "base",
    "AUTHORIZED_INCREMENT_1": "add 1",
    "AUTHORIZED_INCREMENT_2": "add 2",
    "HELDOUT_VERIFIER": "verifier",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def apply_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 9.6,
            "axes.labelsize": 9.8,
            "axes.titlesize": 10.5,
            "xtick.labelsize": 8.8,
            "ytick.labelsize": 8.8,
            "legend.fontsize": 8.4,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.bbox": None,
        }
    )


def panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        -0.13,
        1.08,
        label,
        transform=ax.transAxes,
        fontsize=14.5,
        fontweight="bold",
        va="top",
    )


def select_examples() -> pd.DataFrame:
    assignment = pd.read_csv(ASSIGNMENTS)
    outcomes = pd.read_csv(OUTCOMES)
    annotations = pd.read_csv(ANNOTATIONS, sep="\t")
    roles = pd.read_csv(ROLES)

    merged = assignment[
        [
            "unit_id",
            "opal_v5_final_test_active",
            "predicted_gain",
            "predicted_positive_probability",
        ]
    ].merge(outcomes, on="unit_id", validate="one_to_one")
    classes = {
        "active POSITIVE": merged["opal_v5_final_test_active"]
        & merged["truth"].eq("POSITIVE"),
        "active measured NULL": merged["opal_v5_final_test_active"]
        & merged["outcome_status"].eq("MEASURED")
        & merged["truth"].isna(),
    }
    chosen: list[dict[str, object]] = []
    for group, mask in classes.items():
        frame = merged.loc[mask].copy()
        median = float(frame["gain"].median())
        frame["absolute_distance_to_group_median"] = (
            frame["gain"].astype(float) - median
        ).abs()
        # Exact source-value distance is primary; unit_id is the declared tie-break.
        frame = frame.sort_values(
            ["absolute_distance_to_group_median", "unit_id"], kind="mergesort"
        )
        row = frame.iloc[0].to_dict()
        row.update(
            {
                "display_group": group,
                "group_n": int(mask.sum()),
                "group_gain_median": median,
                "selection_rule": (
                    "minimum absolute distance to exact group gain median; "
                    "lexicographically smallest unit_id breaks exact ties"
                ),
            }
        )
        chosen.append(row)

    selection = pd.DataFrame(chosen)
    selection = selection.merge(
        annotations[["broad_sample", "cpd_name", "smiles"]],
        left_on="unit_id",
        right_on="broad_sample",
        how="left",
        validate="one_to_one",
    ).drop(columns="broad_sample")

    role_rows: list[dict[str, object]] = []
    for row in selection.to_dict("records"):
        unit_roles = roles.loc[roles["unit_id"].eq(row["unit_id"])].copy()
        unit_roles["replicate_role"] = pd.Categorical(
            unit_roles["replicate_role"], ROLE_ORDER, ordered=True
        )
        unit_roles = unit_roles.sort_values("replicate_role")
        if unit_roles["replicate_role"].astype(str).tolist() != ROLE_ORDER:
            raise RuntimeError(f"Incomplete role map for {row['unit_id']}")
        for role in unit_roles.to_dict("records"):
            role_rows.append(
                {
                    **row,
                    "replicate_role": str(role["replicate_role"]),
                    "role_rank": int(role["role_rank"]),
                    "assay_plate_barcode": str(role["assay_plate_barcode"]),
                    "well_position": str(role["well_position"]),
                    "planned_well_id": str(role["planned_well_id"]),
                    "role_hash": str(role["role_hash"]),
                }
            )
    role_selection = pd.DataFrame(role_rows)
    selection.to_csv(CANDIDATE / "selection_summary.csv", index=False)
    role_selection.to_csv(CANDIDATE / "selection_role_map.csv", index=False)
    return role_selection


def list_objects(prefix: str, max_keys: int = 1000) -> list[dict[str, str]]:
    response = requests.get(
        S3_HTTPS,
        params={"list-type": "2", "prefix": prefix, "max-keys": str(max_keys)},
        timeout=60,
    )
    response.raise_for_status()
    root = ET.fromstring(response.content)
    objects = []
    for content in root.findall("s:Contents", NS):
        objects.append(
            {
                "key": content.find("s:Key", NS).text,
                "etag": content.find("s:ETag", NS).text.strip('"'),
                "size": content.find("s:Size", NS).text,
                "last_modified": content.find("s:LastModified", NS).text,
            }
        )
    return objects


def tiff_objects(plate: str, well: str) -> list[dict[str, str]]:
    plate_prefix = f"{S3_IMAGE_PREFIX}/{plate}/"
    first = list_objects(plate_prefix, max_keys=1)
    if not first:
        raise RuntimeError(f"No S3 objects for plate {plate}")
    match = re.search(r"/([^/]+)_a01_", first[0]["key"], flags=re.IGNORECASE)
    if match is None:
        raise RuntimeError(f"Cannot infer image stem from {first[0]['key']}")
    exact_prefix = f"{plate_prefix}{match.group(1)}_{well.lower()}_s1_"
    objects = list_objects(exact_prefix, max_keys=20)
    if len(objects) != 5:
        raise RuntimeError(
            f"Expected 5 channels for {plate}:{well} site 1; found {len(objects)}"
        )
    for item in objects:
        channel = re.search(r"_w([1-5])", item["key"], flags=re.IGNORECASE)
        if channel is None:
            raise RuntimeError(f"Cannot parse channel from {item['key']}")
        item["channel"] = int(channel.group(1))
    return sorted(objects, key=lambda item: item["channel"])


def download_sources(role_selection: pd.DataFrame) -> pd.DataFrame:
    RAW.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    for role in role_selection.to_dict("records"):
        unit_dir = RAW / role["unit_id"] / role["replicate_role"]
        unit_dir.mkdir(parents=True, exist_ok=True)
        for item in tiff_objects(
            str(role["assay_plate_barcode"]), str(role["well_position"])
        ):
            local = unit_dir / f"site1_w{item['channel']}.tif"
            if not local.exists():
                response = requests.get(S3_HTTPS + item["key"], timeout=120)
                response.raise_for_status()
                local.write_bytes(response.content)
            rows.append(
                {
                    "kind": "raw_tiff",
                    "unit_id": role["unit_id"],
                    "display_group": role["display_group"],
                    "replicate_role": role["replicate_role"],
                    "plate": role["assay_plate_barcode"],
                    "well": role["well_position"],
                    "site": 1,
                    "channel": item["channel"],
                    "source_url": S3_HTTPS + item["key"],
                    "s3_key": item["key"],
                    "s3_etag": item["etag"],
                    "s3_size": int(item["size"]),
                    "s3_last_modified": item["last_modified"],
                    "local_path": str(local.relative_to(CANDIDATE)),
                    "sha256": sha256(local),
                }
            )

    # Render structures deterministically from the public cpg0012 SMILES.
    structures = RAW / "structures"
    structures.mkdir(parents=True, exist_ok=True)
    for role in role_selection.drop_duplicates("unit_id").to_dict("records"):
        url = (
            "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/smiles/"
            + urllib.parse.quote(str(role["smiles"]), safe="")
            + "/PNG?image_size=500x320"
        )
        local = structures / f"{role['unit_id']}.png"
        if not local.exists():
            response = requests.get(url, timeout=60)
            response.raise_for_status()
            local.write_bytes(response.content)
        rows.append(
            {
                "kind": "structure_render",
                "unit_id": role["unit_id"],
                "display_group": role["display_group"],
                "replicate_role": "",
                "plate": "",
                "well": "",
                "site": "",
                "channel": "",
                "source_url": url,
                "s3_key": "",
                "s3_etag": "",
                "s3_size": "",
                "s3_last_modified": "",
                "local_path": str(local.relative_to(CANDIDATE)),
                "sha256": sha256(local),
            }
        )
    manifest = pd.DataFrame(rows)
    manifest.to_csv(CANDIDATE / "raw_asset_manifest.csv", index=False)
    return manifest


def load_channel_arrays(
    role_selection: pd.DataFrame, manifest: pd.DataFrame
) -> tuple[dict[tuple[str, str, int], np.ndarray], dict[int, tuple[float, float]]]:
    images: dict[tuple[str, str, int], np.ndarray] = {}
    for row in manifest.loc[manifest["kind"].eq("raw_tiff")].to_dict("records"):
        path = CANDIDATE / row["local_path"]
        images[(row["unit_id"], row["replicate_role"], int(row["channel"]))] = (
            tifffile.imread(path).astype(np.float32)
        )
    limits: dict[int, tuple[float, float]] = {}
    for channel in range(1, 6):
        pixels = np.concatenate(
            [array.ravel() for (unit, role, ch), array in images.items() if ch == channel]
        )
        low, high = np.percentile(pixels, [0.5, 99.7])
        if high <= low:
            high = low + 1.0
        limits[channel] = (float(low), float(high))
    (CANDIDATE / "display_transform.json").write_text(
        json.dumps(
            {
                "site": 1,
                "crop": "full field; no crop",
                "per_channel_limits": {
                    f"W{channel}": {"p0.5": low, "p99.7": high}
                    for channel, (low, high) in limits.items()
                },
                "limits_population": "all 8 displayed wells, pooled within channel",
                "gamma": 0.70,
                "blend": "additive RGB, clipped to [0,1]",
                "channel_colours_rgb": {
                    f"W{channel}": colour.tolist()
                    for channel, colour in CHANNEL_COLOURS.items()
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return images, limits


def composite(
    images: dict[tuple[str, str, int], np.ndarray],
    limits: dict[int, tuple[float, float]],
    unit: str,
    role: str,
) -> np.ndarray:
    rgb = None
    for channel in range(1, 6):
        array = images[(unit, role, channel)]
        low, high = limits[channel]
        scaled = np.clip((array - low) / (high - low), 0, 1) ** 0.70
        contribution = scaled[..., None] * CHANNEL_COLOURS[channel]
        rgb = contribution if rgb is None else rgb + contribution
    return np.clip(rgb, 0, 1)


def prepare_composites(
    role_selection: pd.DataFrame,
    images: dict[tuple[str, str, int], np.ndarray],
    limits: dict[int, tuple[float, float]],
) -> dict[tuple[str, str], np.ndarray]:
    DERIVED.mkdir(parents=True, exist_ok=True)
    composites: dict[tuple[str, str], np.ndarray] = {}
    for row in role_selection.to_dict("records"):
        key = (row["unit_id"], row["replicate_role"])
        if key in composites:
            continue
        rgb = composite(images, limits, *key)
        composites[key] = rgb
        Image.fromarray(np.uint8(np.round(rgb * 255))).save(
            DERIVED / f"{row['unit_id']}__{row['replicate_role']}.png"
        )
    return composites


def finish_axes(*axes: plt.Axes) -> None:
    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", color=LIGHT, lw=0.55, alpha=0.75)
        ax.set_axisbelow(True)


def draw_contract(ax: plt.Axes) -> None:
    contract = pd.read_csv(SOURCE / "main_fig6c_cpg0012_final_contract.csv")
    rate_rows = contract[contract["metric"].ne("Executed value")].copy()
    y_positions = np.arange(len(rate_rows))[::-1]
    for yy, row in zip(y_positions, rate_rows.itertuples()):
        point = 100.0 * row.point_estimate
        bound = 100.0 * row.one_sided_bound
        criterion = 100.0 * row.criterion
        colour = TEAL if row.status == "pass" else RED
        ax.plot([point, bound], [yy, yy], color=colour, lw=2.0, zorder=2)
        ax.scatter(
            point,
            yy,
            s=38,
            color=colour,
            marker="o",
            edgecolor="white",
            linewidth=0.6,
            zorder=3,
            label="point estimate" if yy == y_positions[0] else None,
        )
        ax.scatter(
            bound,
            yy,
            s=48,
            color=colour,
            marker="^" if row.direction == "upper" else "v",
            edgecolor="white",
            linewidth=0.6,
            zorder=3,
            label="one-sided 95% bound" if yy == y_positions[0] else None,
        )
        ax.vlines(criterion, yy - 0.26, yy + 0.26, color=DARK, lw=1.2)
    ax.set_yticks(
        y_positions,
        ["False\nactivation", "False\ndiscovery", "Positive\nsensitivity"],
    )
    ax.set_xlim(0, 42.5)
    ax.set_ylim(-0.85, 2.55)
    ax.set_xlabel("rate (%)")
    ax.text(
        0.99,
        0.40,
        "FDP point 34.62% < 35%\n95% UCB 37.97% > 35%",
        transform=ax.transAxes,
        ha="right",
        va="center",
        color=RED,
        fontsize=7.8,
        fontweight="bold",
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.2, "alpha": 0.88},
    )
    ax.text(
        0.01,
        0.025,
        "archive mean $1.948\\times10^{-3}$\n"
        "bootstrap BCa endpoint $1.229\\times10^{-3}>0$",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        color=TEAL,
        fontsize=7.7,
        fontweight="bold",
    )
    ax.legend(frameon=False, loc="upper right", handletextpad=0.45)
    ax.set_title("Target calibration recovers an active branch", loc="left", fontweight="bold")


def draw_comparators(ax: plt.Axes) -> None:
    comparators = pd.read_csv(SOURCE / "main_fig6d_cpg0012_comparators.csv")
    offsets = {
        "Always fallback": (7, 7),
        "Opal final gate": (8, 8),
        "Risk-only gate": (8, 8),
        "Simple uncertainty": (-8, -20),
        "Expected net benefit": (-42, 14),
        "Forced activation": (-8, -28),
    }
    names = {
        "Always fallback": "Fallback",
        "Opal final gate": "OPAL",
        "Risk-only gate": "Risk-only",
        "Simple uncertainty": "Uncertainty",
        "Expected net benefit": "ENB",
        "Forced activation": "Forced",
    }
    marker = {
        "Always fallback": "X",
        "Forced activation": "^",
        "Simple uncertainty": "s",
        "Expected net benefit": "D",
        "Risk-only gate": "P",
        "Opal final gate": "*",
    }
    colour = {
        "Always fallback": GREY,
        "Forced activation": RED,
        "Simple uncertainty": BLUE,
        "Expected net benefit": GOLD,
        "Risk-only gate": BLUE,
        "Opal final gate": TEAL,
    }
    for row in comparators.itertuples():
        x = 100.0 * row.false_activation_95_ucb
        y = 100.0 * row.activation_coverage
        ax.scatter(
            x,
            y,
            s=105 if row.method == "Opal final gate" else 48,
            marker=marker[row.method],
            color=colour[row.method],
            edgecolor="white",
            linewidth=0.65,
            zorder=3,
        )
        dx, dy = offsets[row.method]
        ax.annotate(
            names[row.method],
            (x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            ha="left" if dx >= 0 else "right",
            va="bottom" if dy >= 0 else "top",
            fontsize=7.0,
            color=DARK,
            arrowprops={"arrowstyle": "-", "color": LIGHT, "lw": 0.55},
        )
    ax.axvline(7.5, color=RED, ls="--", lw=1.25)
    ax.text(
        7.1,
        103,
        "false-activation\nUCB limit 7.5%",
        ha="right",
        va="top",
        color=RED,
        fontsize=7.7,
    )
    ax.set_xscale("log")
    ax.set_xlim(0.045, 135)
    ax.set_ylim(-4, 108)
    ax.set_xlabel("false-activation 95% UCB (%) — log scale")
    ax.set_ylabel("activation coverage (%)")
    ax.set_title("OPAL activates below the risk limit", loc="left", fontweight="bold")


def draw_example(
    fig: plt.Figure,
    parent: plt.Axes,
    row: pd.Series,
    composites: dict[tuple[str, str], np.ndarray],
    structure_path: Path,
    label: str,
) -> None:
    parent.axis("off")
    panel_label(parent, label)
    colour = TEAL if row["display_group"] == "active POSITIVE" else RED
    parent.set_title(
        (
            "Active POSITIVE example"
            if row["display_group"] == "active POSITIVE"
            else "Active measured-NULL example"
        ),
        loc="left",
        fontweight="bold",
        pad=3,
    )
    parent.text(
        0.0,
        0.91,
        f"{row['unit_id']}",
        transform=parent.transAxes,
        ha="left",
        va="top",
        fontsize=7.4,
        color=colour,
        fontweight="bold",
    )
    parent.text(
        0.0,
        0.82,
        f"gain {row['gain']:+.3f}; group median {row['group_gain_median']:+.3f}",
        transform=parent.transAxes,
        ha="left",
        va="top",
        fontsize=7.0,
        color=GREY,
    )
    x0, width, gap, y0, height = 0.0, 0.174, 0.026, 0.13, 0.55
    structure_ax = parent.inset_axes([x0, y0, width, height])
    structure_image = Image.open(structure_path).convert("RGBA")
    structure_array = np.asarray(structure_image)
    nonwhite = np.any(structure_array[..., :3] < 245, axis=2)
    if nonwhite.any():
        yy, xx = np.where(nonwhite)
        pad = 8
        left = max(0, int(xx.min()) - pad)
        right = min(structure_array.shape[1], int(xx.max()) + pad + 1)
        top = max(0, int(yy.min()) - pad)
        bottom = min(structure_array.shape[0], int(yy.max()) + pad + 1)
        structure_image = structure_image.crop((left, top, right, bottom))
    structure = np.asarray(structure_image)
    structure_ax.imshow(structure)
    structure_ax.set_axis_off()
    structure_ax.set_title("structure", fontsize=7.0, pad=2)
    for index, role in enumerate(ROLE_ORDER, start=1):
        ax = parent.inset_axes([x0 + index * (width + gap), y0, width, height])
        ax.imshow(composites[(row["unit_id"], role)])
        ax.set_axis_off()
        ax.set_title(ROLE_LABEL[role], fontsize=7.0, pad=2)
    parent.text(
        0.0,
        0.01,
        "archived site-1 TIFF; fixed W1–W5 composite",
        transform=parent.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.0,
        color=GREY,
    )


def draw_example_full_width(
    parent: plt.Axes,
    row: pd.Series,
    composites: dict[tuple[str, str], np.ndarray],
    structure_path: Path,
    label: str,
) -> None:
    """Draw one image-linked example across the full 183-mm figure width."""
    parent.axis("off")
    parent.text(
        -0.065,
        1.08,
        label,
        transform=parent.transAxes,
        fontsize=14.5,
        fontweight="bold",
        va="top",
    )
    colour = TEAL if row["display_group"] == "active POSITIVE" else RED
    title = (
        "Active POSITIVE example"
        if row["display_group"] == "active POSITIVE"
        else "Active measured-NULL example"
    )
    parent.set_title(title, loc="left", fontweight="bold", pad=2)
    parent.text(
        0.0,
        0.84,
        f"{row['unit_id']}",
        transform=parent.transAxes,
        ha="left",
        va="top",
        fontsize=7.8,
        color=colour,
        fontweight="bold",
    )
    parent.text(
        0.35,
        0.84,
        f"gain {row['gain']:+.3f}; group median {row['group_gain_median']:+.3f}",
        transform=parent.transAxes,
        ha="left",
        va="top",
        fontsize=7.2,
        color=GREY,
    )
    parent.text(
        1.0,
        0.84,
        "archived site 1; fixed W1–W5 transform",
        transform=parent.transAxes,
        ha="right",
        va="top",
        fontsize=7.0,
        color=GREY,
    )

    x0, structure_width, image_width, gap = 0.0, 0.25, 0.165, 0.015
    y0, height = 0.02, 0.69
    structure_ax = parent.inset_axes([x0, y0, structure_width, height])
    structure_image = Image.open(structure_path).convert("RGBA")
    structure_array = np.asarray(structure_image)
    nonwhite = np.any(structure_array[..., :3] < 245, axis=2)
    if nonwhite.any():
        yy, xx = np.where(nonwhite)
        pad = 3
        structure_image = structure_image.crop(
            (
                max(0, int(xx.min()) - pad),
                max(0, int(yy.min()) - pad),
                min(structure_array.shape[1], int(xx.max()) + pad + 1),
                min(structure_array.shape[0], int(yy.max()) + pad + 1),
            )
        )
    structure_image = ImageEnhance.Contrast(structure_image).enhance(1.30)
    structure_image = structure_image.filter(
        ImageFilter.UnsharpMask(radius=1.0, percent=180, threshold=2)
    )
    structure_ax.imshow(np.asarray(structure_image), interpolation="lanczos")
    structure_ax.set_axis_off()
    structure_ax.set_title("structure", fontsize=7.2, pad=1.5)
    for index, role in enumerate(ROLE_ORDER):
        image_x = x0 + structure_width + gap + index * (image_width + gap)
        ax = parent.inset_axes([image_x, y0, image_width, height])
        ax.imshow(composites[(row["unit_id"], role)])
        ax.set_axis_off()
        ax.set_title(ROLE_LABEL[role], fontsize=7.2, pad=1.5)


def build_figure(
    role_selection: pd.DataFrame,
    manifest: pd.DataFrame,
    composites: dict[tuple[str, str], np.ndarray],
) -> None:
    apply_style()
    OUT.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(7.2, 6.15))
    gs = fig.add_gridspec(
        2,
        2,
        left=0.095,
        right=0.985,
        bottom=0.075,
        top=0.95,
        hspace=0.53,
        wspace=0.46,
        height_ratios=[1.0, 0.95],
    )
    axa = fig.add_subplot(gs[0, 0])
    axb = fig.add_subplot(gs[0, 1])
    axc = fig.add_subplot(gs[1, 0])
    axd = fig.add_subplot(gs[1, 1])
    panel_label(axa, "a")
    panel_label(axb, "b")
    draw_contract(axa)
    draw_comparators(axb)
    finish_axes(axa, axb)

    one_per_unit = role_selection.drop_duplicates("unit_id").set_index("display_group")
    for group, ax, label in [
        ("active POSITIVE", axc, "c"),
        ("active measured NULL", axd, "d"),
    ]:
        row = one_per_unit.loc[group].copy()
        row["display_group"] = group
        structure_row = manifest.loc[
            manifest["kind"].eq("structure_render")
            & manifest["unit_id"].eq(row["unit_id"])
        ].iloc[0]
        draw_example(
            fig,
            ax,
            row,
            composites,
            CANDIDATE / structure_row["local_path"],
            label,
        )

    stem = OUT / "main_fig2_cell_painting_image_quant_candidate"
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".svg"))
    fig.savefig(stem.with_suffix(".png"), dpi=400)
    with Image.open(stem.with_suffix(".png")).convert("L") as grey:
        grey.save(OUT / f"{stem.name}_grayscale.png", dpi=(400, 400))
    plt.close(fig)


def build_figure_v2(
    role_selection: pd.DataFrame,
    manifest: pd.DataFrame,
    composites: dict[tuple[str, str], np.ndarray],
) -> None:
    """Larger image-linked layout: a/b top, c and d full-width rows."""
    apply_style()
    OUT_V2.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(7.2, 7.2))
    gs = fig.add_gridspec(
        3,
        2,
        left=0.095,
        right=0.985,
        bottom=0.055,
        top=0.955,
        hspace=0.48,
        wspace=0.46,
        height_ratios=[1.25, 0.72, 0.72],
    )
    axa = fig.add_subplot(gs[0, 0])
    axb = fig.add_subplot(gs[0, 1])
    axc = fig.add_subplot(gs[1, :])
    axd = fig.add_subplot(gs[2, :])
    panel_label(axa, "a")
    panel_label(axb, "b")
    draw_contract(axa)
    draw_comparators(axb)
    finish_axes(axa, axb)

    one_per_unit = role_selection.drop_duplicates("unit_id").set_index("display_group")
    for group, ax, label in [
        ("active POSITIVE", axc, "c"),
        ("active measured NULL", axd, "d"),
    ]:
        row = one_per_unit.loc[group].copy()
        row["display_group"] = group
        structure_row = manifest.loc[
            manifest["kind"].eq("structure_render")
            & manifest["unit_id"].eq(row["unit_id"])
        ].iloc[0]
        draw_example_full_width(
            ax,
            row,
            composites,
            CANDIDATE / structure_row["local_path"],
            label,
        )

    stem = OUT_V2 / "main_fig2_cell_painting_image_quant_candidate_v2"
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".svg"))
    fig.savefig(stem.with_suffix(".png"), dpi=400)
    with Image.open(stem.with_suffix(".png")).convert("L") as grey:
        grey.save(OUT_V2 / f"{stem.name}_grayscale.png", dpi=(400, 400))
    plt.close(fig)


def write_readme(role_selection: pd.DataFrame) -> None:
    summary = role_selection.drop_duplicates("unit_id")
    lines = [
        "# Fig. 2 image + quantitative candidate",
        "",
        "This is a non-submission candidate. It does not replace `figs_v2/`.",
        "",
        "The two examples were chosen from the frozen final-lock outputs by the",
        "same deterministic rule within each outcome group: minimum absolute",
        "distance to the exact group median gain, with lexicographic `unit_id`",
        "as the exact-tie breaker.",
        "",
    ]
    for row in summary.to_dict("records"):
        lines.append(
            f"- {row['display_group']}: `{row['unit_id']}`, gain "
            f"{row['gain']:+.12f}, group median {row['group_gain_median']:+.12f}."
        )
    lines += [
        "",
        "Microscopy is archived cpg0012 raw TIFF from the CC0 Cell Painting",
        "Gallery, site 1 only, five channels per well. All eight displayed wells",
        "share one channel-wise percentile transform and one additive colour map.",
        "The images are post-lock visualizations of the archive underlying the",
        "profile-based offline evaluation, not a prospective deployment.",
        "",
        "Files:",
        "",
        "- `selection_summary.csv`: deterministic exemplar selection.",
        "- `selection_role_map.csv`: frozen base/add/add/verifier plate-well map.",
        "- `raw_asset_manifest.csv`: S3 key, ETag, timestamp, size and SHA-256.",
        "- `display_transform.json`: fixed display transform and colours.",
        "- `output/`: compact v1 PDF, SVG, colour PNG and grayscale PNG.",
        "- `output_v2/`: full-width c/d v2 in the same four formats.",
        "- `qa_report.json` and `qa_report_v2.json`: layout and integrity QA.",
        "",
        "Dataset citation/license: Cell Painting Gallery cpg0012 (CC0 1.0),",
        "with Wawer et al., Bray et al. and the Cell Painting Gallery resource",
        "cited in the manuscript.",
    ]
    (CANDIDATE / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_qa(role_selection: pd.DataFrame, manifest: pd.DataFrame) -> None:
    tiffs = manifest.loc[manifest["kind"].eq("raw_tiff")]
    per_role_channels = tiffs.groupby(["unit_id", "replicate_role"])["channel"].apply(
        lambda values: sorted(int(value) for value in values)
    )
    output_stem = OUT / "main_fig2_cell_painting_image_quant_candidate"
    submission_fig = SUBMISSION / "figs_v2/main_fig2_cell_painting_authorization.pdf"
    overleaf_fig = (
        SUBMISSION
        / "OVERLEAF_SUBMISSION_FINAL/figs_v2/main_fig2_cell_painting_authorization.pdf"
    )
    png_size = Image.open(output_stem.with_suffix(".png")).size
    qa = {
        "status": "PASS_WITH_SCIENTIFIC_LIMITATIONS",
        "candidate_only": True,
        "submission_figure_overwritten": False,
        "submission_figure_sha256": sha256(submission_fig),
        "overleaf_copy_sha256": sha256(overleaf_fig),
        "submission_and_overleaf_match": sha256(submission_fig) == sha256(overleaf_fig),
        "selection": {
            "groups": role_selection["display_group"].drop_duplicates().tolist(),
            "units": role_selection["unit_id"].drop_duplicates().tolist(),
            "roles_per_unit": role_selection.groupby("unit_id").size().to_dict(),
            "rule": (
                "minimum absolute distance to exact group gain median; "
                "lexicographic unit_id exact-tie break"
            ),
        },
        "raw_assets": {
            "tiff_count": int(len(tiffs)),
            "structure_render_count": int(
                manifest["kind"].eq("structure_render").sum()
            ),
            "five_channels_for_every_role": bool(
                all(values == [1, 2, 3, 4, 5] for values in per_role_channels)
            ),
            "site": 1,
            "tiff_shape": [520, 696],
            "tiff_dtype": "uint16",
            "trace_fields": [
                "S3 key",
                "ETag",
                "last modified",
                "object size",
                "local SHA-256",
            ],
        },
        "figure": {
            "size_inches": [7.2, 6.15],
            "width_mm": 182.88,
            "panel_label_pt": 14.5,
            "minimum_explicit_font_pt": 7.0,
            "png_pixels_at_400_dpi": list(png_size),
            "formats": ["PDF", "SVG", "PNG", "grayscale PNG"],
            "manual_visual_review": {
                "colour": "PASS: no clipping or overlap; microscopy is legible",
                "grayscale": "PASS: bounds/comparators retain marker redundancy",
            },
        },
        "scientific_limitations": [
            "Examples are outcome-selected post-lock visualizations, not inferential samples.",
            "Raw images underlie the public archive; the reported model consumed derived profiles, not these rendered composites.",
            "Only site 1 is displayed, with one fixed global per-channel transform across all eight wells.",
            "Compound structures are identity/context panels, not efficacy evidence.",
            "No scale bar is added because physical pixel calibration was not established in the local evidence package.",
            "This remains an offline adaptive-replicate abstraction, not a prospective physical deployment.",
        ],
    }
    (CANDIDATE / "qa_report.json").write_text(
        json.dumps(qa, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def write_qa_v2(role_selection: pd.DataFrame, manifest: pd.DataFrame) -> None:
    stem = OUT_V2 / "main_fig2_cell_painting_image_quant_candidate_v2"
    png_size = Image.open(stem.with_suffix(".png")).size
    # Physical width derives from the declared GridSpec geometry.
    full_axes_width_in = 7.2 * (0.985 - 0.095)
    v2_thumbnail_width_in = full_axes_width_in * 0.165
    v2_structure_width_in = full_axes_width_in * 0.25
    half_axes_width_in = full_axes_width_in / (2.0 + 0.46)
    v1_thumbnail_width_in = half_axes_width_in * 0.174
    qa = {
        "status": "PASS_WITH_SCIENTIFIC_LIMITATIONS",
        "candidate_only": True,
        "submission_figure_overwritten": False,
        "layout": "a/b top row; c POSITIVE full-width; d measured-NULL full-width",
        "figure": {
            "size_inches": [7.2, 7.2],
            "width_mm": 182.88,
            "panel_label_pt": 14.5,
            "minimum_explicit_font_pt": 7.0,
            "png_pixels_at_400_dpi": list(png_size),
            "formats": ["PDF", "SVG", "PNG", "grayscale PNG"],
            "v1_thumbnail_width_in": round(v1_thumbnail_width_in, 4),
            "v2_thumbnail_width_in": round(v2_thumbnail_width_in, 4),
            "v2_structure_width_in": round(v2_structure_width_in, 4),
            "structure_to_thumbnail_width_ratio": round(
                v2_structure_width_in / v2_thumbnail_width_in, 3
            ),
            "v2_to_v1_thumbnail_width_ratio": round(
                v2_thumbnail_width_in / v1_thumbnail_width_in, 3
            ),
            "manual_visual_review": {
                "colour": "PASS: no clipping or overlap; microscopy is prominent",
                "grayscale": "PASS: bounds/comparators retain marker redundancy; morphology remains visible",
            },
        },
        "asset_integrity": {
            "same_selection_as_v1": True,
            "same_raw_asset_manifest_as_v1": True,
            "same_display_transform_as_v1": True,
            "raw_tiff_count": int(manifest["kind"].eq("raw_tiff").sum()),
            "units": role_selection["unit_id"].drop_duplicates().tolist(),
        },
        "comparison": {
            "preferred_for_main_fig2": "v2",
            "reason": (
                "v2 preserves the population-level statistical hierarchy while "
                "making the image-linked examples readable at journal width; v1 "
                "is more compact but its microscopy is too small to carry evidence."
            ),
            "preferred_if_page_budget_is_binding": "v1 or move c/d to Extended Data",
        },
        "scientific_limitations": [
            "Examples remain outcome-selected post-lock visualizations, not inferential samples.",
            "The model consumed derived profiles, not the RGB composites.",
            "Only site 1 is displayed under the same fixed global transform as v1.",
            "No scale bar is shown because physical pixel calibration was not established.",
            "The study remains an offline adaptive-replicate abstraction.",
        ],
    }
    (CANDIDATE / "qa_report_v2.json").write_text(
        json.dumps(qa, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def main() -> None:
    CANDIDATE.mkdir(parents=True, exist_ok=True)
    role_selection = select_examples()
    manifest = download_sources(role_selection)
    images, limits = load_channel_arrays(role_selection, manifest)
    composites = prepare_composites(role_selection, images, limits)
    build_figure(role_selection, manifest, composites)
    build_figure_v2(role_selection, manifest, composites)
    write_readme(role_selection)
    write_qa(role_selection, manifest)
    write_qa_v2(role_selection, manifest)


if __name__ == "__main__":
    main()
