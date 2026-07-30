#!/usr/bin/env python3
"""Freeze and audit the CTRP-to-DepMap 24Q4 molecular-feature crosswalk.

This preparation step is outcome-blind.  It uses only cell-line identifiers,
DepMap model metadata and the row identifiers of the molecular matrices.
It does not read CTRP response outcomes or modify any HTE04/HTE05 artifact.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "external_data" / "hte" / "HTE06_DEPMAP24Q4_CCLE"
RAW = SOURCE / "raw"
DERIVED = SOURCE / "derived"
REPORTS = SOURCE / "reports"

CTRP_MODELS = (
    ROOT
    / "external_data"
    / "hte"
    / "HTE03_CTRP"
    / "extracted"
    / "CTRPv2.0_2015_ctd2_ExpandedDataset"
    / "v20.meta.per_cell_line.txt"
)
FAMILY_REGISTRY = (
    ROOT
    / "reports"
    / "opal_hte03_ctrp_auc_source_corrigendum_v1"
    / "02_corrected_family_registry.csv"
)

FILES = {
    "model": "Model.csv",
    "default_profiles": "OmicsDefaultModelProfiles.csv",
    "readme": "README.txt",
    "expression": "OmicsExpressionProteinCodingGenesTPMLogp1.csv",
    "mutation_damaging": "OmicsSomaticMutationsMatrixDamaging.csv",
    "mutation_hotspot": "OmicsSomaticMutationsMatrixHotspot.csv",
    "copy_number": "OmicsCNGene.csv",
    "copy_number_absolute_auxiliary": "OmicsAbsoluteCNGene.csv",
}

EXPECTED_MD5 = {
    "Model.csv": "675210d17675f3517b0ce39a3c274f16",
    "OmicsDefaultModelProfiles.csv": "4d342a03701c0a4c0742fedb56c1de40",
    "README.txt": "54628c15a10b9ff6536db245cfed5231",
    "OmicsExpressionProteinCodingGenesTPMLogp1.csv": (
        "71794802b750ce77c422dad0720a40af"
    ),
    "OmicsSomaticMutationsMatrixDamaging.csv": (
        "cb20fdbe1cf3b9b0d8ed4f53e1f399b6"
    ),
    "OmicsSomaticMutationsMatrixHotspot.csv": (
        "a5aeb1deef897ead3c955c372148d840"
    ),
    "OmicsCNGene.csv": "4696565fa74dc805983bc278b4a41802",
    "OmicsAbsoluteCNGene.csv": "16afffb33230de2fd13e15e753e28a9b",
}

# Frozen identifier-only aliases.  These are not inferred from response data.
ALIASES = {
    "H292": {
        "ModelID": "ACH-001075",
        "reason": "DepMap canonical name NCI-H292",
    },
    "NCIH1339": {
        "ModelID": "ACH-000921",
        "reason": (
            "DepMap model comment identifies this stock as previously labelled "
            "NCI-H1339 and now NCI-H157-DM"
        ),
    },
}

DERIVED_MODEL_TOKENS = ("MATCHED_NORMAL_TISSUE", "RESISTANT")


class HTE06PreparationError(RuntimeError):
    """Fail-closed molecular-feature preparation error."""


def file_digest(path: Path, algorithm: str) -> str:
    digest = hashlib.new(algorithm)
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def normalize(value: Any) -> str:
    return re.sub(r"[^A-Z0-9]", "", str(value).upper())


def matrix_index(path: Path) -> tuple[set[str], int]:
    """Return row IDs and feature count without materializing a large matrix."""
    row_ids: set[str] = set()
    with path.open("rb") as handle:
        header = handle.readline()
        if not header:
            raise HTE06PreparationError(f"empty matrix: {path}")
        n_features = header.count(b",")
        for line in handle:
            if not line.strip():
                continue
            model_id = line.split(b",", 1)[0].decode("utf-8")
            if model_id in row_ids:
                raise HTE06PreparationError(
                    f"duplicate row identifier {model_id} in {path.name}"
                )
            row_ids.add(model_id)
    return row_ids, n_features


def build_name_index(models: pd.DataFrame) -> dict[str, set[str]]:
    index: dict[str, set[str]] = {}
    for row in models.itertuples(index=False):
        values = [
            row.CellLineName,
            row.StrippedCellLineName,
            row.CCLEName,
            str(row.CCLEName).split("_")[0],
        ]
        for value in values:
            key = normalize(value)
            if key:
                index.setdefault(key, set()).add(str(row.ModelID))
    return index


def exclude_derived_candidates(
    candidates: list[str], models_by_id: pd.DataFrame
) -> list[str]:
    kept: list[str] = []
    for model_id in candidates:
        model = models_by_id.loc[model_id]
        ccle_name = str(model["CCLEName"]).upper()
        cultured_resistance = str(model["CulturedResistanceDrug"]).strip()
        if any(token in ccle_name for token in DERIVED_MODEL_TOKENS):
            continue
        if cultured_resistance:
            continue
        kept.append(model_id)
    return kept


def resolve_model(
    ctrp_name: str,
    ctrp_site: str,
    name_index: dict[str, set[str]],
    models_by_id: pd.DataFrame,
) -> tuple[str, str, str]:
    key = normalize(ctrp_name)
    candidates = sorted(name_index.get(key, set()))
    method = "NORMALIZED_MODEL_OR_CCLE_NAME"
    note = ""

    if not candidates and key in ALIASES:
        alias = ALIASES[key]
        candidates = [str(alias["ModelID"])]
        method = "FROZEN_IDENTIFIER_ALIAS"
        note = str(alias["reason"])

    if len(candidates) > 1:
        filtered = exclude_derived_candidates(candidates, models_by_id)
        if filtered:
            candidates = filtered
            method += ";EXCLUDE_DERIVED_OR_MATCHED_NORMAL"

    if len(candidates) > 1:
        site_key = normalize(ctrp_site)
        site_matches = [
            model_id
            for model_id in candidates
            if site_key
            and site_key in normalize(models_by_id.loc[model_id, "CCLEName"])
        ]
        if len(site_matches) == 1:
            candidates = site_matches
            method += ";CCLE_SITE_TIEBREAK"

    if len(candidates) > 1:
        raise HTE06PreparationError(
            f"ambiguous DepMap mapping for {ctrp_name}: {candidates}"
        )
    if not candidates:
        return "", "NO_DEPMAP24Q4_MODEL", "No identifier-only match"
    return candidates[0], method, note


def main() -> int:
    paths = {role: RAW / name for role, name in FILES.items()}
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise HTE06PreparationError(f"missing DepMap input files: {missing}")

    source_manifest: dict[str, Any] = {
        "schema": "OPAL_HTE06_DEPMAP24Q4_SOURCE_MANIFEST_V1",
        "release": "DepMap 24Q4 Public",
        "figshare_article_id": 27993248,
        "doi": "10.25452/figshare.plus.27993248.v1",
        "files": {},
    }
    for role, path in paths.items():
        observed_md5 = file_digest(path, "md5")
        expected_md5 = EXPECTED_MD5[path.name]
        if observed_md5 != expected_md5:
            raise HTE06PreparationError(
                f"MD5 mismatch for {path.name}: {observed_md5} != {expected_md5}"
            )
        source_manifest["files"][role] = {
            "path": str(path.relative_to(ROOT)),
            "bytes": path.stat().st_size,
            "md5": observed_md5,
            "sha256": file_digest(path, "sha256"),
        }

    models = pd.read_csv(paths["model"], dtype=str, keep_default_na=False)
    if models["ModelID"].duplicated().any():
        raise HTE06PreparationError("duplicate ModelID in Model.csv")
    models_by_id = models.set_index("ModelID", verify_integrity=True)
    name_index = build_name_index(models)

    registry = pd.read_csv(
        FAMILY_REGISTRY, dtype=str, keep_default_na=False
    )[["family_id", "partition"]]
    ctrp = pd.read_csv(
        CTRP_MODELS, sep="\t", dtype=str, keep_default_na=False
    )
    selected = registry.merge(
        ctrp,
        left_on="family_id",
        right_on="master_ccl_id",
        how="left",
        validate="one_to_one",
    )
    if len(selected) != 623 or selected["ccl_name"].eq("").any():
        raise HTE06PreparationError("corrected 623-family CTRP registry mismatch")

    matrix_meta: dict[str, Any] = {}
    matrix_rows: dict[str, set[str]] = {}
    for role in (
        "expression",
        "mutation_damaging",
        "mutation_hotspot",
        "copy_number",
    ):
        rows, n_features = matrix_index(paths[role])
        matrix_rows[role] = rows
        matrix_meta[role] = {
            "n_models": len(rows),
            "n_features": n_features,
        }

    profiles = pd.read_csv(
        paths["default_profiles"], dtype=str, keep_default_na=False
    )
    default_rna = set(
        profiles.loc[profiles["ProfileType"] == "rna", "ModelID"]
    )
    default_dna = set(
        profiles.loc[profiles["ProfileType"] == "dna", "ModelID"]
    )

    crosswalk_rows: list[dict[str, Any]] = []
    for row in selected.itertuples(index=False):
        model_id, method, note = resolve_model(
            str(row.ccl_name),
            str(row.ccle_primary_site),
            name_index,
            models_by_id,
        )
        model = models_by_id.loc[model_id] if model_id else None
        has_expression = model_id in matrix_rows["expression"]
        has_mutation_damaging = model_id in matrix_rows["mutation_damaging"]
        has_mutation_hotspot = model_id in matrix_rows["mutation_hotspot"]
        has_copy_number = model_id in matrix_rows["copy_number"]
        crosswalk_rows.append(
            {
                "family_id": str(row.family_id),
                "original_partition_provenance": str(row.partition),
                "ctrp_ccl_name": str(row.ccl_name),
                "ctrp_ccle_primary_site": str(row.ccle_primary_site),
                "DepMap_ID": model_id,
                "mapping_method": method,
                "mapping_note": note,
                "depmap_cell_line_name": (
                    "" if model is None else str(model["CellLineName"])
                ),
                "depmap_ccle_name": (
                    "" if model is None else str(model["CCLEName"])
                ),
                "depmap_rrid": "" if model is None else str(model["RRID"]),
                "has_default_rna_profile": model_id in default_rna,
                "has_default_dna_profile": model_id in default_dna,
                "has_expression": has_expression,
                "has_mutation_damaging": has_mutation_damaging,
                "has_mutation_hotspot": has_mutation_hotspot,
                "has_mutation": (
                    has_mutation_damaging and has_mutation_hotspot
                ),
                "has_copy_number": has_copy_number,
                "has_all_three_modalities": (
                    has_expression
                    and has_mutation_damaging
                    and has_mutation_hotspot
                    and has_copy_number
                ),
            }
        )

    crosswalk = pd.DataFrame(crosswalk_rows).sort_values(
        "family_id", kind="mergesort"
    )
    if crosswalk["family_id"].duplicated().any():
        raise HTE06PreparationError("duplicate family in frozen crosswalk")

    DERIVED.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    crosswalk_path = DERIVED / "ctrp_depmap24q4_model_crosswalk.csv"
    crosswalk.to_csv(
        crosswalk_path,
        index=False,
        quoting=csv.QUOTE_MINIMAL,
    )

    n = len(crosswalk)
    summary = {
        "schema": "OPAL_HTE06_DEPMAP24Q4_MAPPING_SUMMARY_V1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "evidence_status": (
            "OUTCOME_BLIND_IDENTIFIER_AND_MODALITY_AVAILABILITY_PREPARATION;"
            "HTE06_REMAINS_RETROSPECTIVE"
        ),
        "n_ctrp_families": n,
        "n_unique_depmap_models": int(crosswalk["DepMap_ID"].ne("").sum()),
        "coverage": {
            "mapped": int(crosswalk["DepMap_ID"].ne("").sum()),
            "expression": int(crosswalk["has_expression"].sum()),
            "mutation": int(crosswalk["has_mutation"].sum()),
            "copy_number": int(crosswalk["has_copy_number"].sum()),
            "all_three": int(crosswalk["has_all_three_modalities"].sum()),
        },
        "coverage_fraction": {
            "mapped": float(crosswalk["DepMap_ID"].ne("").mean()),
            "expression": float(crosswalk["has_expression"].mean()),
            "mutation": float(crosswalk["has_mutation"].mean()),
            "copy_number": float(crosswalk["has_copy_number"].mean()),
            "all_three": float(
                crosswalk["has_all_three_modalities"].mean()
            ),
        },
        "unmapped": crosswalk.loc[
            crosswalk["DepMap_ID"].eq(""),
            ["family_id", "ctrp_ccl_name", "mapping_note"],
        ].to_dict("records"),
        "matrix_dimensions": matrix_meta,
        "crosswalk_path": str(crosswalk_path.relative_to(ROOT)),
        "crosswalk_sha256": file_digest(crosswalk_path, "sha256"),
        "outcome_files_read": False,
        "mapping_or_feature_availability_selected_by_outcomes": False,
    }
    (REPORTS / "mapping_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    source_manifest["crosswalk_sha256"] = summary["crosswalk_sha256"]
    (REPORTS / "source_manifest.json").write_text(
        json.dumps(source_manifest, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
