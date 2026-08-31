#!/usr/bin/env python3
"""Build display assets from staged Cell Painting TIFFs and frozen SMILES.

This is a display-only transformation. It does not calculate a feature, score,
assignment, endpoint, or scientific result. The same fixed crop and pooled
channel transform are applied to all eight microscopy images.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "figure_source_data"
RAW = ROOT / "figure_assets" / "cell_painting_raw"
OUT = ROOT / "figure_assets" / "cell_painting_reference"
STRUCTURES = ROOT / "figure_assets" / "compound_structures_reference"

UNITS = ["BRD-K62307953-001-02-2", "BRD-K55252655-001-01-2"]
ROLES = [
    "DECISION_TIME_BASE",
    "AUTHORIZED_INCREMENT_1",
    "AUTHORIZED_INCREMENT_2",
    "HELDOUT_VERIFIER",
]
RGB_CHANNELS = {"red": 3, "green": 4, "blue": 1}
LOW_PERCENTILE = 0.5
HIGH_PERCENTILE = 99.9
GAMMA = 0.80
PIXEL_SIZE_UM = 0.656


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def raw_path(unit: str, role: str, channel: int) -> Path:
    return RAW / unit / role / f"site1_w{channel}.tif"


def center_square(array: np.ndarray) -> np.ndarray:
    height, width = array.shape
    side = min(height, width)
    top = (height - side) // 2
    left = (width - side) // 2
    return array[top : top + side, left : left + side]


def verify_raw_assets() -> dict[str, str]:
    manifest = pd.read_csv(SOURCE / "main_fig2c_d_raw_asset_manifest.csv")
    manifest = manifest.loc[manifest["kind"].eq("raw_tiff") & manifest["channel"].notna()]
    expected = {
        (str(row.unit_id), str(row.replicate_role), int(row.channel)): str(row.sha256)
        for row in manifest.itertuples(index=False)
    }
    observed: dict[str, str] = {}
    for unit in UNITS:
        for role in ROLES:
            for channel in range(1, 6):
                path = raw_path(unit, role, channel)
                if not path.is_file():
                    raise FileNotFoundError(path)
                digest = sha256(path)
                if digest != expected[(unit, role, channel)]:
                    raise RuntimeError(f"Raw TIFF hash mismatch: {path}")
                observed[str(path.relative_to(ROOT))] = digest
    return observed


def pooled_limits() -> dict[int, tuple[float, float]]:
    limits: dict[int, tuple[float, float]] = {}
    for channel in RGB_CHANNELS.values():
        arrays = []
        for unit in UNITS:
            for role in ROLES:
                arrays.append(
                    center_square(
                        np.asarray(Image.open(raw_path(unit, role, channel)), dtype=np.float32)
                    ).ravel()
                )
        pooled = np.concatenate(arrays)
        lo = float(np.percentile(pooled, LOW_PERCENTILE))
        hi = float(max(np.percentile(array, HIGH_PERCENTILE) for array in arrays))
        raw_max = float(pooled.max())
        maximum_fraction = max(float((array == raw_max).mean()) for array in arrays)
        if maximum_fraction >= 0.01:
            # W1 contains one sensor-saturated view. A fixed headroom guard keeps
            # those raw saturated pixels visible without display clipping.
            hi = max(hi, raw_max * 1.06)
        if not hi > lo:
            raise RuntimeError(f"Degenerate display range for W{channel}")
        limits[channel] = (lo, hi)
    return limits


def normalize(array: np.ndarray, low: float, high: float) -> np.ndarray:
    scaled = np.clip((array.astype(np.float32) - low) / (high - low), 0.0, 1.0)
    return np.power(scaled, GAMMA)


def build_composites(limits: dict[int, tuple[float, float]]) -> list[dict[str, object]]:
    OUT.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, object]] = []
    for unit in UNITS:
        for role in ROLES:
            rgb = np.zeros((520, 520, 3), dtype=np.float32)
            for target_index, channel in enumerate([3, 4, 1]):
                array = center_square(np.asarray(Image.open(raw_path(unit, role, channel))))
                low, high = limits[channel]
                rgb[..., target_index] = normalize(array, low, high)
            clipped = {
                label: float((rgb[..., index] >= (250.0 / 255.0)).mean())
                for index, label in enumerate(["red", "green", "blue"])
            }
            if max(clipped.values()) >= 0.01:
                raise RuntimeError(
                    f"Highlight clipping exceeds 1% for {unit} {role}: {clipped}"
                )
            output = OUT / f"{unit}__{role}.png"
            Image.fromarray(np.round(rgb * 255).astype(np.uint8), mode="RGB").save(
                output, dpi=(600, 600), optimize=True
            )
            records.append(
                {
                    "unit_id": unit,
                    "role": role,
                    "output": str(output.relative_to(ROOT)),
                    "sha256": sha256(output),
                    "clipped_fraction_ge_250": clipped,
                }
            )
    return records


def build_structures() -> list[dict[str, str]]:
    STRUCTURES.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(SOURCE / "main_fig1_2_compound_smiles.csv")
    records: list[dict[str, str]] = []
    for row in table.itertuples(index=False):
        molecule = Chem.MolFromSmiles(str(row.smiles))
        if molecule is None:
            raise RuntimeError(f"Invalid staged SMILES for {row.unit_id}")
        Chem.rdDepictor.Compute2DCoords(molecule)

        svg_path = STRUCTURES / f"{row.unit_id}.svg"
        svg_drawer = rdMolDraw2D.MolDraw2DSVG(1400, 760)
        svg_drawer.drawOptions().padding = 0.025
        svg_drawer.drawOptions().bondLineWidth = 2.0
        svg_drawer.DrawMolecule(molecule)
        svg_drawer.FinishDrawing()
        svg_path.write_text(svg_drawer.GetDrawingText(), encoding="utf-8")

        png_path = STRUCTURES / f"{row.unit_id}.png"
        png_drawer = rdMolDraw2D.MolDraw2DCairo(1400, 760)
        png_drawer.drawOptions().padding = 0.025
        png_drawer.drawOptions().bondLineWidth = 2.0
        png_drawer.DrawMolecule(molecule)
        png_drawer.FinishDrawing()
        png_path.write_bytes(png_drawer.GetDrawingText())

        records.append(
            {
                "unit_id": str(row.unit_id),
                "smiles": str(row.smiles),
                "svg": str(svg_path.relative_to(ROOT)),
                "svg_sha256": sha256(svg_path),
                "png": str(png_path.relative_to(ROOT)),
                "png_sha256": sha256(png_path),
            }
        )
    return records


def main() -> None:
    source_hashes = verify_raw_assets()
    limits = pooled_limits()
    composite_records = build_composites(limits)
    structure_records = build_structures()
    report = {
        "purpose": "display-only Cell Painting and chemical-structure assets",
        "crop": "fixed centered 520 x 520 pixels from each 696 x 520 TIFF",
        "rgb_assignment": {"R": "W3 RNA", "G": "W4 AGP", "B": "W1 DNA"},
        "pooled_percentiles": [LOW_PERCENTILE, HIGH_PERCENTILE],
        "gamma": GAMMA,
        "nominal_pixel_size_um": PIXEL_SIZE_UM,
        "nominal_50_um_scale_bar_pixels": 50.0 / PIXEL_SIZE_UM,
        "channel_limits": {f"W{channel}": list(values) for channel, values in limits.items()},
        "raw_source_hashes": source_hashes,
        "composites": composite_records,
        "structures": structure_records,
    }
    report_path = SOURCE / "main_fig1_2_reference_asset_transform.json"
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {"status": "PASS", "report": str(report_path.relative_to(ROOT))},
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
