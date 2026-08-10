#!/usr/bin/env python3
"""Build outcome-blind CCLE features for the expanded PRISM HTE09 panel."""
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
PANEL = ROOT / "config/opal_hte09_prism_expanded_panel_v1.json"
PANEL_SEAL = ROOT / "governance/OPAL_HTE09_PRISM_EXPANDED_PANEL_SEAL_V1.json"
PRIMARY_PARTITION = ROOT / "governance/OPAL_HTE08_PRISM23Q2_PARTITION_V1.csv"
SECONDARY_REGISTRY = (
    ROOT / "governance/OPAL_HTE09_PRISM_SECONDARY_CELL_REGISTRY_V1.csv"
)
RAW = ROOT / "external_data/hte/HTE06_DEPMAP24Q4_CCLE/raw"
OUTPUT = (
    ROOT
    / "external_data/hte/PRISM19Q4_secondary/derived/"
    "prism_hte09_expanded_ccle_features.csv"
)
REPORT = (
    ROOT
    / "external_data/hte/PRISM19Q4_secondary/reports/"
    "hte09_expanded_feature_manifest.json"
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
    return re.sub(r"[^a-z0-9]+", "_", str(value).lower()).strip("_")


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
    frame = pd.read_csv(path, usecols=[header[0], *present], index_col=0)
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
        print("refusing to overwrite versioned HTE09 features", file=sys.stderr)
        return 1
    panel: dict[str, Any] = json.loads(PANEL.read_text())
    seal = json.loads(PANEL_SEAL.read_text())
    if (
        seal["panel_sha256"] != sha256_file(PANEL)
        or seal["secondary_outcome_body_rows_read"] != 0
        or seal["secondary_outcome_file_present"]
    ):
        raise RuntimeError("invalid HTE09 pre-outcome panel seal")

    primary = pd.read_csv(
        PRIMARY_PARTITION, dtype=str, keep_default_na=False
    )
    secondary = pd.read_csv(
        SECONDARY_REGISTRY, dtype=str, keep_default_na=False
    )
    primary_ids = set(primary["depmap_id"].astype(str))
    secondary_ids = set(secondary["depmap_id"].astype(str))
    depmap_ids = pd.Index(
        sorted(primary_ids | secondary_ids), name="depmap_id"
    )

    genes = sorted(
        {
            gene
            for compound in panel["compounds"]
            for gene in compound["direct_target_genes"]
        }
    )
    expression, missing_expression = read_selected(
        RAW / "OmicsExpressionProteinCodingGenesTPMLogp1.csv", genes, True
    )
    copy_number, missing_copy = read_selected(
        RAW / "OmicsCNGene.csv", genes, True
    )
    damaging, missing_damaging = read_selected(
        RAW / "OmicsSomaticMutationsMatrixDamaging.csv", genes, True
    )
    hotspot, missing_hotspot = read_selected(
        RAW / "OmicsSomaticMutationsMatrixHotspot.csv", genes, True
    )
    if missing_expression or missing_copy:
        raise RuntimeError(
            f"dense target features missing: {missing_expression}, {missing_copy}"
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
    }
    matrices["damaging"].loc[
        ~depmap_ids.isin(damaging_profiles), :
    ] = np.nan
    matrices["hotspot"].loc[
        ~depmap_ids.isin(hotspot_profiles), :
    ] = np.nan

    model = pd.read_csv(RAW / "Model.csv", dtype={"ModelID": str})
    model = (
        model.sort_values("ModelID", kind="mergesort")
        .drop_duplicates("ModelID", keep="first")
        .set_index("ModelID")
        .reindex(depmap_ids)
    )
    output = pd.DataFrame(index=depmap_ids)
    categorical_map = {
        "ccle_name": "CCLEName",
        "depmap_model_type": "DepmapModelType",
        "oncotree_primary_disease": "OncotreePrimaryDisease",
        "oncotree_lineage": "OncotreeLineage",
        "oncotree_subtype": "OncotreeSubtype",
        "growth_pattern": "GrowthPattern",
        "primary_or_metastasis": "PrimaryOrMetastasis",
    }
    for destination, source in categorical_map.items():
        output[destination] = model[source].fillna("").astype(str)
    output["expression_profile_available"] = (
        matrices["expression"].notna().any(axis=1).astype(int)
    )
    output["mutation_profile_available"] = (
        matrices["damaging"].notna().any(axis=1).astype(int)
    )
    output["copy_number_profile_available"] = (
        matrices["copy_number"].notna().any(axis=1).astype(int)
    )
    output["in_primary_23q2_registry"] = depmap_ids.isin(primary_ids).astype(int)
    output["in_secondary_19q4_registry"] = depmap_ids.isin(
        secondary_ids
    ).astype(int)

    pieces: list[pd.DataFrame] = [output]
    for modality, matrix in matrices.items():
        renamed = matrix.copy()
        renamed.columns = [
            f"gene__{modality}__{gene}" for gene in renamed.columns
        ]
        pieces.append(renamed)

    for compound in panel["compounds"]:
        key = slug(compound["compound_key"])
        target_genes = list(compound["direct_target_genes"])
        part = pd.DataFrame(index=depmap_ids)
        part[f"drug__{key}__target_expression_mean"] = matrices[
            "expression"
        ][target_genes].mean(axis=1, skipna=True)
        part[f"drug__{key}__target_expression_max"] = matrices[
            "expression"
        ][target_genes].max(axis=1, skipna=True)
        part[f"drug__{key}__target_copy_number_mean"] = matrices[
            "copy_number"
        ][target_genes].mean(axis=1, skipna=True)
        part[f"drug__{key}__target_copy_number_max"] = matrices[
            "copy_number"
        ][target_genes].max(axis=1, skipna=True)
        part[f"drug__{key}__target_damaging_any"] = row_any(
            matrices["damaging"][target_genes]
        )
        part[f"drug__{key}__target_hotspot_any"] = row_any(
            matrices["hotspot"][target_genes]
        )
        pieces.append(part)

    result = pd.concat(pieces, axis=1).reset_index()
    numeric = result.select_dtypes(include=[np.number])
    if (
        len(result) != len(depmap_ids)
        or result["depmap_id"].duplicated().any()
        or np.isinf(numeric.to_numpy(dtype=float)).any()
    ):
        raise RuntimeError("invalid HTE09 feature table")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUTPUT, index=False)
    report = {
        "schema": "OPAL_HTE09_PRISM_EXPANDED_FEATURE_MANIFEST_V1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_unique_cell_lines": len(result),
        "n_primary_registry_cell_lines": len(primary_ids),
        "n_secondary_registry_cell_lines": len(secondary_ids),
        "n_registry_overlap": len(primary_ids & secondary_ids),
        "n_columns": len(result.columns),
        "n_target_genes": len(genes),
        "n_drug_specific_aggregates": 6 * len(panel["compounds"]),
        "profile_coverage": {
            column: int(result[column].sum())
            for column in [
                "expression_profile_available",
                "mutation_profile_available",
                "copy_number_profile_available",
            ]
        },
        "structurally_absent_mutation_columns_zero_filled_when_profile_available": {
            "damaging": missing_damaging,
            "hotspot": missing_hotspot,
        },
        "primary_outcome_matrix_body_rows_read": 0,
        "secondary_outcome_body_rows_read": 0,
        "outcome_values_used": False,
        "panel_sha256": sha256_file(PANEL),
        "panel_seal_sha256": sha256_file(PANEL_SEAL),
        "primary_partition_sha256": sha256_file(PRIMARY_PARTITION),
        "secondary_registry_sha256": sha256_file(SECONDARY_REGISTRY),
        "output_path": str(OUTPUT.relative_to(ROOT)),
        "output_sha256": sha256_file(OUTPUT),
        "implementation_sha256": sha256_file(Path(__file__).resolve()),
    }
    REPORT.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
