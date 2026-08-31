#!/usr/bin/env python3
"""Select display sites for the two frozen Cell Painting exemplars.

The exemplar wells and replicate roles are already frozen.  This script only
chooses one common microscopy site index for all eight role images.  The rule
is outcome-independent: among sites 1--6 it minimizes a fixed pixel-artifact
score computed from W1, W3 and W4 without using predicted or realized gains.
This is post-lock display QC, not biological evidence.  All candidate scores,
selected source URLs and file hashes are recorded.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
import urllib.parse
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "figure_source_data"
ASSETS = ROOT / "figure_assets"
RAW_OUT = ASSETS / "cell_painting_selected_raw"
COMPOSITE_OUT = ASSETS / "cell_painting_selected_reference"

BUCKET = "https://cellpainting-gallery.s3.amazonaws.com"
KEY_ROOT = "cpg0012-wawer-bioactivecompoundprofiling/broad/images/CDRP/images"
DISPLAY_CHANNELS = (1, 3, 4)
ALL_CHANNELS = (1, 2, 3, 4, 5)
SITES = tuple(range(1, 7))
LOW_PERCENTILE = 0.5
HIGH_PERCENTILE = 99.9
GAMMA = 0.80


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def center_square(array: np.ndarray) -> np.ndarray:
    height, width = array.shape
    side = min(height, width)
    top = (height - side) // 2
    left = (width - side) // 2
    return array[top : top + side, left : left + side]


def list_objects(plate: int, well: str, filename_prefix: str) -> list[dict[str, object]]:
    prefix = f"{KEY_ROOT}/{plate}/{filename_prefix}"
    query = urllib.parse.urlencode({"list-type": "2", "prefix": prefix})
    payload = subprocess.check_output(
        ["/usr/bin/curl", "-fsSL", f"{BUCKET}/?{query}"],
        text=False,
    )
    tree = ET.fromstring(payload)
    namespace = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
    records: list[dict[str, object]] = []
    for item in tree.findall("s3:Contents", namespace):
        key = item.findtext("s3:Key", namespaces=namespace)
        if key is None:
            continue
        name = Path(key).name
        if f"_{well.lower()}_" not in name:
            continue
        records.append(
            {
                "key": key,
                "etag": (item.findtext("s3:ETag", namespaces=namespace) or "").strip('"'),
                "size": int(item.findtext("s3:Size", namespaces=namespace) or 0),
                "last_modified": item.findtext("s3:LastModified", namespaces=namespace) or "",
            }
        )
    if len(records) != 30:
        raise RuntimeError(f"Expected 30 site/channel TIFFs for {plate}:{well}, found {len(records)}")
    return records


def parse_site_channel(key: str) -> tuple[int, int]:
    name = Path(key).name
    try:
        site = int(name.split("_s", 1)[1].split("_w", 1)[0])
        channel = int(name.split("_w", 1)[1][0])
    except (IndexError, ValueError) as exc:
        raise RuntimeError(f"Cannot parse site/channel from {name}") from exc
    return site, channel


def download(record: dict[str, object], destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["/usr/bin/curl", "-fsSL", f"{BUCKET}/{record['key']}", "-o", str(destination)],
        check=True,
    )
    if destination.stat().st_size != int(record["size"]):
        raise RuntimeError(f"Downloaded size mismatch: {destination}")


def pooled_site_limits(
    site_arrays: dict[tuple[str, str, int, int], np.ndarray]
) -> dict[int, tuple[float, float]]:
    limits: dict[int, tuple[float, float]] = {}
    for channel in DISPLAY_CHANNELS:
        pooled = np.concatenate(
            [
                array.ravel()
                for (unit, role, site, observed_channel), array in site_arrays.items()
                if observed_channel == channel
            ]
        ).astype(np.float32)
        low = float(np.percentile(pooled, LOW_PERCENTILE))
        high = float(np.percentile(pooled, HIGH_PERCENTILE))
        if not high > low:
            raise RuntimeError(f"Degenerate site-selection range for W{channel}")
        limits[channel] = (low, high)
    return limits


def normalize(array: np.ndarray, low: float, high: float) -> np.ndarray:
    scaled = np.clip((array.astype(np.float32) - low) / (high - low), 0.0, 1.0)
    return np.power(scaled, GAMMA)


def image_artifact_metrics(rgb: np.ndarray) -> dict[str, float]:
    """Return display-only metrics for one fixed-transform microscopy crop."""
    luminance = rgb.max(axis=-1)
    near_black = luminance < 0.035
    labels, components = ndimage.label(near_black, structure=np.ones((3, 3), dtype=int))
    if components:
        sizes = np.bincount(labels.ravel())[1:]
        largest_dark_component = float(sizes.max() / near_black.size)
    else:
        largest_dark_component = 0.0

    band = max(12, int(round(0.07 * luminance.shape[0])))
    border_mask = np.zeros_like(luminance, dtype=bool)
    border_mask[:band, :] = True
    border_mask[-band:, :] = True
    border_mask[:, :band] = True
    border_mask[:, -band:] = True
    blue = rgb[..., 2]
    other = np.maximum(rgb[..., 0], rgb[..., 1])
    edge_artifact = (luminance > 0.985) | ((blue > 0.65) & (blue > 1.40 * other))
    return {
        "largest_dark_component_fraction": largest_dark_component,
        "edge_bright_or_blue_fraction": float(np.mean(edge_artifact[border_mask])),
        "near_black_fraction": float(np.mean(near_black)),
    }


def build_rgb(
    unit: str,
    role: str,
    site: int,
    arrays: dict[tuple[str, str, int, int], np.ndarray],
    limits: dict[int, tuple[float, float]],
) -> np.ndarray:
    return np.stack(
        [
            normalize(arrays[(unit, role, site, channel)], *limits[channel])
            for channel in (3, 4, 1)
        ],
        axis=-1,
    )


def site_score(
    site: int,
    wells: list[tuple[str, str]],
    arrays: dict[tuple[str, str, int, int], np.ndarray],
    limits: dict[int, tuple[float, float]],
) -> tuple[dict[str, float], list[dict[str, object]]]:
    per_image: list[dict[str, object]] = []
    for unit, role in wells:
        metrics = image_artifact_metrics(build_rgb(unit, role, site, arrays, limits))
        per_image.append({"unit_id": unit, "replicate_role": role, "site": site, **metrics})
    summary = {
        "max_largest_dark_component_fraction": max(
            float(row["largest_dark_component_fraction"]) for row in per_image
        ),
        "max_edge_bright_or_blue_fraction": max(
            float(row["edge_bright_or_blue_fraction"]) for row in per_image
        ),
        "mean_near_black_fraction": float(
            np.mean([float(row["near_black_fraction"]) for row in per_image])
        ),
    }
    return summary, per_image


def legacy_site_score(
    site: int,
    arrays: dict[tuple[int, int], np.ndarray],
    limits: dict[int, tuple[float, float]],
) -> dict[str, float]:
    rgb = np.stack(
        [
            normalize(arrays[(site, channel)], *limits[channel])
            for channel in (3, 4, 1)
        ],
        axis=-1,
    )
    luminance = rgb.max(axis=-1)
    band = max(12, int(round(0.07 * luminance.shape[0])))
    border_mask = np.zeros_like(luminance, dtype=bool)
    border_mask[:band, :] = True
    border_mask[-band:, :] = True
    border_mask[:, :band] = True
    border_mask[:, -band:] = True
    interior_mask = ~border_mask
    dark_fraction = float(np.mean(luminance < 0.035))
    border_dark_fraction = float(np.mean(luminance[border_mask] < 0.035))
    border_highlight_fraction = float(np.mean(luminance[border_mask] > 0.985))
    border_median = float(np.median(luminance[border_mask]))
    interior_median = float(np.median(luminance[interior_mask]))
    border_deviation = abs(border_median - interior_median)
    objective = (
        dark_fraction
        + 2.0 * border_dark_fraction
        + 0.50 * border_highlight_fraction
        + 0.50 * border_deviation
    )
    return {
        "dark_fraction": dark_fraction,
        "border_dark_fraction": border_dark_fraction,
        "border_highlight_fraction": border_highlight_fraction,
        "border_median_deviation": border_deviation,
        "artifact_score": objective,
    }


def build_selected_composites(selected_paths: list[dict[str, object]]) -> dict[str, object]:
    rows = pd.DataFrame(selected_paths)
    limits: dict[int, tuple[float, float]] = {}
    for channel in DISPLAY_CHANNELS:
        arrays = [
            center_square(np.asarray(Image.open(path), dtype=np.float32))
            for path in rows.loc[rows["channel"].eq(channel), "local_path_absolute"]
        ]
        pooled = np.concatenate([array.ravel() for array in arrays])
        low = float(np.percentile(pooled, LOW_PERCENTILE))
        high = float(max(np.percentile(array, HIGH_PERCENTILE) for array in arrays))
        raw_max = float(pooled.max())
        maximum_fraction = max(float((array == raw_max).mean()) for array in arrays)
        if maximum_fraction >= 0.01:
            high = max(high, raw_max * 1.06)
        limits[channel] = (low, high)

    COMPOSITE_OUT.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, object]] = []
    for (unit, role), group in rows.groupby(["unit_id", "replicate_role"], sort=False):
        channel_paths = {
            int(row.channel): Path(str(row.local_path_absolute))
            for row in group.itertuples(index=False)
        }
        rgb = np.zeros((520, 520, 3), dtype=np.float32)
        for target, channel in enumerate((3, 4, 1)):
            array = center_square(np.asarray(Image.open(channel_paths[channel]), dtype=np.float32))
            rgb[..., target] = normalize(array, *limits[channel])
        output = COMPOSITE_OUT / f"{unit}__{role}.png"
        Image.fromarray(np.round(rgb * 255).astype(np.uint8), mode="RGB").save(
            output,
            dpi=(600, 600),
            optimize=True,
        )
        records.append(
            {
                "unit_id": unit,
                "role": role,
                "site": int(group["site"].iloc[0]),
                "output": str(output.relative_to(ROOT)),
                "sha256": sha256(output),
                "clipped_fraction_ge_250": {
                    name: float((rgb[..., index] >= 250.0 / 255.0).mean())
                    for index, name in enumerate(("red", "green", "blue"))
                },
            }
        )
    return {
        "crop": "fixed centered 520 x 520 pixels from each selected 696 x 520 TIFF",
        "rgb_assignment": {"R": "W3 RNA", "G": "W4 AGP", "B": "W1 DNA"},
        "pooled_percentiles": [LOW_PERCENTILE, HIGH_PERCENTILE],
        "gamma": GAMMA,
        "channel_limits": {f"W{channel}": list(value) for channel, value in limits.items()},
        "composites": records,
        "nominal_pixel_size_um": 0.656,
        "nominal_50_um_scale_bar_pixels": 50.0 / 0.656,
    }


def main() -> None:
    role_map = pd.read_csv(SOURCE / "main_fig2c_d_role_map.csv")
    role_map = role_map.drop_duplicates(["unit_id", "replicate_role"]).copy()
    if len(role_map) != 8:
        raise RuntimeError("Expected exactly eight frozen exemplar-role wells")

    candidate_records: list[dict[str, object]] = []
    per_image_records: list[dict[str, object]] = []
    selected_records: list[dict[str, object]] = []
    with tempfile.TemporaryDirectory(prefix="opal_cell_sites_") as temporary:
        temporary_root = Path(temporary)
        all_arrays: dict[tuple[str, str, int, int], np.ndarray] = {}
        object_maps: dict[tuple[str, str], dict[tuple[int, int], dict[str, object]]] = {}
        for row in role_map.itertuples(index=False):
            unit = str(row.unit_id)
            role = str(row.replicate_role)
            plate = int(row.assay_plate_barcode)
            well = str(row.well_position)
            original_url = str(
                pd.read_csv(SOURCE / "main_fig2c_d_raw_asset_manifest.csv")
                .loc[
                    lambda frame: frame["unit_id"].eq(unit)
                    & frame["replicate_role"].eq(role)
                    & frame["kind"].eq("raw_tiff")
                ]
                .iloc[0]["source_url"]
            )
            filename_prefix = Path(original_url).name.split("_s1_", 1)[0] + "_"
            objects = list_objects(plate, well, filename_prefix)
            object_map = {parse_site_channel(str(item["key"])): item for item in objects}
            object_maps[(unit, role)] = object_map
            for site in SITES:
                for channel in DISPLAY_CHANNELS:
                    record = object_map[(site, channel)]
                    path = temporary_root / unit / role / f"site{site}_w{channel}.tif"
                    download(record, path)
                    all_arrays[(unit, role, site, channel)] = center_square(
                        np.asarray(Image.open(path), dtype=np.float32)
                    )

        wells = [
            (str(row.unit_id), str(row.replicate_role))
            for row in role_map.itertuples(index=False)
        ]
        limits = pooled_site_limits(all_arrays)
        score_rows: list[tuple[int, dict[str, float]]] = []
        for site in SITES:
            summary, per_image = site_score(site, wells, all_arrays, limits)
            score_rows.append((site, summary))
            candidate_records.append({"site": site, **summary, "selected": False})
            per_image_records.extend(per_image)
        selected_site = min(
            score_rows,
            key=lambda pair: (
                pair[1]["max_largest_dark_component_fraction"],
                pair[1]["max_edge_bright_or_blue_fraction"],
                pair[0],
            ),
        )[0]
        for record in candidate_records:
            record["selected"] = int(record["site"]) == selected_site

        for row in role_map.itertuples(index=False):
            unit = str(row.unit_id)
            role = str(row.replicate_role)
            plate = int(row.assay_plate_barcode)
            well = str(row.well_position)
            object_map = object_maps[(unit, role)]
            for channel in ALL_CHANNELS:
                record = object_map[(selected_site, channel)]
                destination = RAW_OUT / unit / role / f"site{selected_site}_w{channel}.tif"
                if channel in DISPLAY_CHANNELS:
                    source_path = temporary_root / unit / role / f"site{selected_site}_w{channel}.tif"
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    destination.write_bytes(source_path.read_bytes())
                else:
                    download(record, destination)
                selected_records.append(
                    {
                        "unit_id": unit,
                        "replicate_role": role,
                        "plate": plate,
                        "well": well,
                        "site": selected_site,
                        "channel": channel,
                        "source_url": f"{BUCKET}/{record['key']}",
                        "s3_key": record["key"],
                        "s3_etag": record["etag"],
                        "s3_size": record["size"],
                        "s3_last_modified": record["last_modified"],
                        "local_path": str(destination.relative_to(ROOT)),
                        "local_path_absolute": str(destination),
                        "sha256": sha256(destination),
                    }
                )

    candidate_frame = pd.DataFrame(candidate_records)
    candidate_path = SOURCE / "main_fig2_site_selection_scores.csv"
    candidate_frame.to_csv(candidate_path, index=False, lineterminator="\n")
    per_image_path = SOURCE / "main_fig2_site_selection_image_metrics.csv"
    pd.DataFrame(per_image_records).to_csv(per_image_path, index=False, lineterminator="\n")

    selected_frame = pd.DataFrame(selected_records)
    manifest_path = SOURCE / "main_fig2_selected_raw_asset_manifest.csv"
    selected_frame.drop(columns=["local_path_absolute"]).to_csv(
        manifest_path,
        index=False,
        lineterminator="\n",
    )
    transform = build_selected_composites(selected_records)
    transform.update(
        {
            "purpose": "display-only site selection and composite rendering",
            "site_selection_population": (
                "one common site index from sites 1--6, evaluated across all eight frozen "
                "exemplar-role wells"
            ),
            "site_selection_blindness": (
                "Post hoc display QC uses only fixed-transform W1/W3/W4 pixels. It does "
                "not use predicted or realized gains. The chosen common site is applied "
                "to all eight role images and is not biological evidence."
            ),
            "site_selection_objective": (
                "lexicographically minimize (maximum 8-connected near-black component "
                "fraction across eight images, maximum outer-edge bright-or-blue artifact "
                "fraction across eight images, site index)"
            ),
            "score_manifest": str(candidate_path.relative_to(ROOT)),
            "per_image_metric_manifest": str(per_image_path.relative_to(ROOT)),
            "selected_raw_manifest": str(manifest_path.relative_to(ROOT)),
        }
    )
    transform_path = SOURCE / "main_fig2_selected_site_transform.json"
    transform_path.write_text(json.dumps(transform, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "status": "PASS",
                "selected_site": int(selected_site),
                "manifest": str(manifest_path.relative_to(ROOT)),
                "transform": str(transform_path.relative_to(ROOT)),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
