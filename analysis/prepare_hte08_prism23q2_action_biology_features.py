#!/usr/bin/env python3
"""Prepare outcome-blind PRISM HTE08 metadata and action-biology features."""
from __future__ import annotations

import hashlib
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "config/opal_hte08_prism23q2_panel_v1.json"
PARTITION = ROOT / "governance/OPAL_HTE08_PRISM23Q2_PARTITION_V1.csv"
RAW = ROOT / "external_data/hte/HTE06_DEPMAP24Q4_CCLE/raw"
OUTPUT = (
    ROOT
    / "external_data/hte/PRISM23Q2/derived/"
    "prism23q2_hte08_action_biology_features.csv"
)
REPORT = (
    ROOT
    / "external_data/hte/PRISM23Q2/reports/"
    "hte08_action_biology_feature_manifest.json"
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def symbol(column: str) -> str:
    return str(column).split(" (", 1)[0]


def slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", value).strip("_")


def read_selected(
    path: Path, requested: list[str], gene_columns: bool
) -> tuple[pd.DataFrame, list[str]]:
    header = pd.read_csv(path, nrows=0).columns.astype(str).tolist()
    lookup = (
        {symbol(column): column for column in header[1:]}
        if gene_columns
        else {column: column for column in header[1:]}
    )
    present = [lookup[item] for item in requested if item in lookup]
    frame = pd.read_csv(
        path, usecols=[header[0], *present], index_col=0
    )
    frame.index = frame.index.astype(str)
    if frame.index.duplicated().any():
        raise RuntimeError(f"duplicate rows in {path.name}")
    if gene_columns:
        frame = frame.rename(columns={column: symbol(column) for column in frame})
    missing = [item for item in requested if item not in frame.columns]
    return frame, missing


def align(
    matrix: pd.DataFrame, depmap_ids: pd.Index, columns: list[str]
) -> pd.DataFrame:
    result = matrix.reindex(depmap_ids).reindex(columns=columns)
    result.index = depmap_ids
    return result


def row_any(frame: pd.DataFrame) -> pd.Series:
    observed = frame.notna().any(axis=1)
    result = (frame.fillna(0.0) > 0).any(axis=1).astype(float)
    return result.where(observed, np.nan)


def main() -> int:
    if OUTPUT.exists() or REPORT.exists():
        print("refusing to overwrite versioned PRISM features", file=sys.stderr)
        return 1
    cfg: dict[str, Any] = json.loads(PANEL.read_text())
    partition = pd.read_csv(PARTITION, dtype=str, keep_default_na=False)
    if len(partition) != 919 or partition["depmap_id"].duplicated().any():
        raise RuntimeError("invalid PRISM partition")
    depmap_ids = pd.Index(partition["depmap_id"].astype(str), name="depmap_id")

    genes: list[str] = []
    pathways: list[str] = []
    for compound in cfg["compounds"]:
        for gene in compound["direct_target_genes"]:
            if gene not in genes:
                genes.append(gene)
        for pathway in compound["pathways"]:
            if pathway not in pathways:
                pathways.append(pathway)

    expression, missing_expression = read_selected(
        RAW / "OmicsExpressionProteinCodingGenesTPMLogp1.csv", genes, True
    )
    damaging, missing_damaging = read_selected(
        RAW / "OmicsSomaticMutationsMatrixDamaging.csv", genes, True
    )
    hotspot, missing_hotspot = read_selected(
        RAW / "OmicsSomaticMutationsMatrixHotspot.csv", genes, True
    )
    copy_number, missing_copy = read_selected(
        RAW / "OmicsCNGene.csv", genes, True
    )
    pathway, missing_pathway = read_selected(
        RAW / "OmicsExpressionGeneSetEnrichment.csv", pathways, False
    )
    if missing_expression or missing_copy or missing_pathway:
        raise RuntimeError(
            "required dense feature missing: "
            f"{missing_expression}, {missing_copy}, {missing_pathway}"
        )

    damaging_profiles = set(damaging.index)
    hotspot_profiles = set(hotspot.index)
    for gene in missing_damaging:
        damaging[gene] = 0.0
    for gene in missing_hotspot:
        hotspot[gene] = 0.0
    damaging = damaging.reindex(columns=genes)
    hotspot = hotspot.reindex(columns=genes)

    matrices = {
        "expression": align(expression, depmap_ids, genes),
        "copy_number": align(copy_number, depmap_ids, genes),
        "damaging": align(damaging, depmap_ids, genes),
        "hotspot": align(hotspot, depmap_ids, genes),
        "pathway": align(pathway, depmap_ids, pathways),
    }
    matrices["damaging"].loc[
        ~depmap_ids.isin(damaging_profiles), :
    ] = np.nan
    matrices["hotspot"].loc[
        ~depmap_ids.isin(hotspot_profiles), :
    ] = np.nan

    metadata = partition.set_index("depmap_id").reindex(depmap_ids)
    output = metadata.copy()
    output["depmap_mapping_available"] = 1
    output["expression_profile_available"] = (
        matrices["expression"].notna().any(axis=1).astype(int)
    )
    output["mutation_profile_available"] = (
        matrices["damaging"].notna().any(axis=1).astype(int)
    )
    output["copy_number_profile_available"] = (
        matrices["copy_number"].notna().any(axis=1).astype(int)
    )
    output["pathway_profile_available"] = (
        matrices["pathway"].notna().any(axis=1).astype(int)
    )

    pieces: list[pd.DataFrame] = [output]
    for compound in cfg["compounds"]:
        key = compound["compound_key"]
        target_genes = compound["direct_target_genes"]
        compound_pathways = compound["pathways"]
        part = pd.DataFrame(index=depmap_ids)
        for modality in ("expression", "copy_number", "damaging", "hotspot"):
            for gene in target_genes:
                part[f"drug_{key}__{modality}__{gene}"] = matrices[
                    modality
                ][gene]
        for pathway_name in compound_pathways:
            part[f"drug_{key}__pathway__{slug(pathway_name)}"] = matrices[
                "pathway"
            ][pathway_name]
        part[f"drug_{key}__target_expression_mean"] = matrices[
            "expression"
        ][target_genes].mean(axis=1, skipna=True)
        part[f"drug_{key}__target_copy_number_mean"] = matrices[
            "copy_number"
        ][target_genes].mean(axis=1, skipna=True)
        part[f"drug_{key}__target_damaging_any"] = row_any(
            matrices["damaging"][target_genes]
        )
        part[f"drug_{key}__target_hotspot_any"] = row_any(
            matrices["hotspot"][target_genes]
        )
        part[f"drug_{key}__pathway_mean"] = matrices["pathway"][
            compound_pathways
        ].mean(axis=1, skipna=True)
        part[f"drug_{key}__pathway_max"] = matrices["pathway"][
            compound_pathways
        ].max(axis=1, skipna=True)
        pieces.append(part)
    result = pd.concat(pieces, axis=1).reset_index()
    if (
        len(result) != 919
        or result["depmap_id"].duplicated().any()
        or np.isinf(
            result.select_dtypes(include=[np.number]).to_numpy(dtype=float)
        ).any()
    ):
        raise RuntimeError("invalid PRISM action-biology feature table")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUTPUT, index=False)
    report = {
        "schema": "OPAL_HTE08_PRISM23Q2_ACTION_BIOLOGY_FEATURE_MANIFEST_V1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "evidence_status": cfg["evidence_status"],
        "n_cell_lines": len(result),
        "n_columns": len(result.columns),
        "n_target_genes": len(genes),
        "n_pathways": len(pathways),
        "profile_coverage": {
            column: int(result[column].sum())
            for column in [
                "expression_profile_available",
                "mutation_profile_available",
                "copy_number_profile_available",
                "pathway_profile_available",
            ]
        },
        "structurally_absent_mutation_columns_zero_filled_when_profile_available": {
            "damaging": missing_damaging,
            "hotspot": missing_hotspot,
        },
        "outcome_matrix_body_rows_read": 0,
        "outcome_values_used": False,
        "panel_sha256": sha256_file(PANEL),
        "partition_sha256": sha256_file(PARTITION),
        "output_path": str(OUTPUT.relative_to(ROOT)),
        "output_sha256": sha256_file(OUTPUT),
        "implementation_sha256": sha256_file(Path(__file__).resolve()),
    }
    REPORT.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
