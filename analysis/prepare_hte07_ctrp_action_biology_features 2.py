#!/usr/bin/env python3
"""Prepare outcome-blind, action-specific DepMap features for CTRP HTE07.

This program reads only baseline observables, the HTE06 DepMap crosswalk,
pre-outcome compound rankings, a frozen biology registry and DepMap 24Q4
molecular matrices.  It does not accept or open a CTRP response/outcome file.
"""
from __future__ import annotations

import argparse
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
DEFAULT_REGISTRY = (
    ROOT / "config" / "opal_hte07_action_biology_registry_v1.json"
)
DEFAULT_OUTPUT = (
    ROOT
    / "external_data"
    / "hte"
    / "HTE07_ACTION_BIOLOGY"
    / "derived"
    / "ctrp_hte07_action_biology_features.csv"
)
DEFAULT_REPORTS = (
    ROOT / "external_data" / "hte" / "HTE07_ACTION_BIOLOGY" / "reports"
)

INPUTS = {
    "observables": ROOT / "reports/opal_hte03_ctrp_design_v1/05_family_observables.csv",
    "family_registry": ROOT
    / "reports/opal_hte03_ctrp_auc_source_corrigendum_v1/02_corrected_family_registry.csv",
    "panel": ROOT / "reports/opal_hte03_ctrp_design_v1/02_compound_panel_registry.csv",
    "crosswalk": ROOT
    / "external_data/hte/HTE06_DEPMAP24Q4_CCLE/derived/ctrp_depmap24q4_model_crosswalk.csv",
    "development_rankings": ROOT
    / "outputs/opal_hte03_ctrp_development_v1/raw/capacity_value_targets.csv",
    "calibration_rankings": ROOT
    / "outputs/opal_hte03_ctrp_calibration_v1/raw/calibration_policy_assignment_preoutcome.csv",
    "hte04_rankings": ROOT
    / "outputs/opal_hte04_ctrp_assignment_v1/raw/locked_policy_assignment_preoutcome.csv",
    "expression": ROOT
    / "external_data/hte/HTE06_DEPMAP24Q4_CCLE/raw/OmicsExpressionProteinCodingGenesTPMLogp1.csv",
    "mutation_damaging": ROOT
    / "external_data/hte/HTE06_DEPMAP24Q4_CCLE/raw/OmicsSomaticMutationsMatrixDamaging.csv",
    "mutation_hotspot": ROOT
    / "external_data/hte/HTE06_DEPMAP24Q4_CCLE/raw/OmicsSomaticMutationsMatrixHotspot.csv",
    "copy_number": ROOT
    / "external_data/hte/HTE06_DEPMAP24Q4_CCLE/raw/OmicsCNGene.csv",
    "pathway": ROOT
    / "external_data/hte/HTE06_DEPMAP24Q4_CCLE/raw/OmicsExpressionGeneSetEnrichment.csv",
}


class HTE07FeatureError(RuntimeError):
    """Fail-closed error for HTE07 feature preparation."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", value).strip("_")


def symbol(column: str) -> str:
    return str(column).split(" (", 1)[0]


def read_selected_matrix(
    path: Path,
    requested: list[str],
    *,
    gene_columns: bool,
) -> tuple[pd.DataFrame, list[str]]:
    """Read only requested columns, returning an index-by-requested table."""
    header = pd.read_csv(path, nrows=0).columns.astype(str).tolist()
    if len(header) < 2:
        raise HTE07FeatureError(f"invalid matrix header: {path}")
    if gene_columns:
        lookup = {symbol(column): column for column in header[1:]}
    else:
        lookup = {column: column for column in header[1:]}
    selected = [lookup[item] for item in requested if item in lookup]
    frame = pd.read_csv(
        path,
        usecols=[header[0], *selected],
        index_col=0,
    )
    frame.index = frame.index.astype(str)
    if frame.index.duplicated().any():
        raise HTE07FeatureError(f"duplicate model rows: {path.name}")
    if gene_columns:
        frame = frame.rename(columns={column: symbol(column) for column in frame})
    missing = [item for item in requested if item not in frame.columns]
    return frame, missing


def load_rankings(panel_ids: list[str]) -> pd.DataFrame:
    development = pd.read_csv(
        INPUTS["development_rankings"], dtype=str, keep_default_na=False
    )
    development = development.loc[
        development["action"].eq("K4"),
        ["family_id", "selected_compound_ids_oof"],
    ].rename(columns={"selected_compound_ids_oof": "ranked_compound_ids"})
    calibration = pd.read_csv(
        INPUTS["calibration_rankings"], dtype=str, keep_default_na=False
    )[["family_id", "ranked_compound_ids"]]
    hte04 = pd.read_csv(
        INPUTS["hte04_rankings"], dtype=str, keep_default_na=False
    )[["family_id", "ranked_compound_ids"]]
    rankings = pd.concat([development, calibration, hte04], ignore_index=True)
    rankings["family_id"] = rankings["family_id"].astype(str)
    if len(rankings) != 623 or rankings["family_id"].duplicated().any():
        raise HTE07FeatureError("pre-outcome ranking registry is incomplete")
    expected = set(panel_ids)
    split = rankings["ranked_compound_ids"].str.split("|", regex=False)
    for family, items in zip(rankings["family_id"], split, strict=True):
        if len(items) != 4 or set(items) != expected:
            raise HTE07FeatureError(f"invalid compound ranking: {family}")
    for rank in range(1, 5):
        rankings[f"rank{rank}_compound_id"] = split.str[rank - 1]
    return rankings.drop(columns="ranked_compound_ids")


def map_matrix(
    crosswalk: pd.DataFrame,
    matrix: pd.DataFrame,
    columns: list[str],
) -> pd.DataFrame:
    mapped = matrix.reindex(crosswalk["DepMap_ID"].astype(str))
    mapped.index = crosswalk.index
    return mapped.reindex(columns=columns)


def profile_observed(
    crosswalk: pd.DataFrame, matrix: pd.DataFrame
) -> pd.Series:
    index_set = set(matrix.index.astype(str))
    return crosswalk["DepMap_ID"].astype(str).isin(index_set)


def row_mean(frame: pd.DataFrame) -> pd.Series:
    return frame.mean(axis=1, skipna=True)


def row_any(frame: pd.DataFrame) -> pd.Series:
    observed = frame.notna().any(axis=1)
    result = (frame.fillna(0.0) > 0.0).any(axis=1).astype(float)
    return result.where(observed, np.nan)


def build_features(registry: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    missing_files = [str(path) for path in INPUTS.values() if not path.is_file()]
    if missing_files:
        raise HTE07FeatureError(f"missing required source files: {missing_files}")

    panel = pd.read_csv(INPUTS["panel"], dtype=str, keep_default_na=False)
    panel_ids = panel["master_cpd_id"].astype(str).tolist()
    registry_ids = [
        str(item["master_cpd_id"]) for item in registry["compounds"]
    ]
    if len(panel_ids) != 4 or registry_ids != panel_ids:
        raise HTE07FeatureError(
            "biology registry does not exactly preserve panel order"
        )

    observables_all = pd.read_csv(
        INPUTS["observables"], dtype=str, keep_default_na=False
    )
    observables_all["family_id"] = observables_all["family_id"].astype(str)
    family_registry = pd.read_csv(
        INPUTS["family_registry"], dtype=str, keep_default_na=False
    )
    family_registry["family_id"] = family_registry["family_id"].astype(str)
    observables = family_registry[["family_id"]].merge(
        observables_all.drop(columns=["partition"], errors="ignore"),
        on="family_id",
        how="left",
        validate="one_to_one",
    )
    crosswalk = pd.read_csv(
        INPUTS["crosswalk"], dtype=str, keep_default_na=False
    )
    crosswalk["family_id"] = crosswalk["family_id"].astype(str)
    if (
        len(observables) != 623
        or len(crosswalk) != 623
        or observables["family_id"].duplicated().any()
        or crosswalk["family_id"].duplicated().any()
        or set(observables["family_id"]) != set(crosswalk["family_id"])
    ):
        raise HTE07FeatureError("family registry/crosswalk mismatch")
    crosswalk = crosswalk.set_index("family_id").reindex(
        observables["family_id"]
    )
    crosswalk.index.name = "family_id"

    genes: list[str] = []
    pathways: list[str] = []
    for compound in registry["compounds"]:
        for gene in compound["direct_target_genes"]:
            if gene not in genes:
                genes.append(gene)
        for pathway in compound["pathways"]:
            if pathway not in pathways:
                pathways.append(pathway)

    expression, missing_expression = read_selected_matrix(
        INPUTS["expression"], genes, gene_columns=True
    )
    damaging, missing_damaging = read_selected_matrix(
        INPUTS["mutation_damaging"], genes, gene_columns=True
    )
    hotspot, missing_hotspot = read_selected_matrix(
        INPUTS["mutation_hotspot"], genes, gene_columns=True
    )
    copy_number, missing_copy_number = read_selected_matrix(
        INPUTS["copy_number"], genes, gene_columns=True
    )
    pathway_matrix, missing_pathway = read_selected_matrix(
        INPUTS["pathway"], pathways, gene_columns=False
    )
    if missing_expression or missing_copy_number or missing_pathway:
        raise HTE07FeatureError(
            "required expression, copy-number or pathway columns missing: "
            f"expression={missing_expression}, copy_number={missing_copy_number}, "
            f"pathway={missing_pathway}"
        )

    # A gene absent from a sparse mutation matrix means zero calls for models
    # with a mutation profile, not a missing measurement.
    damaging_observed = profile_observed(crosswalk, damaging)
    hotspot_observed = profile_observed(crosswalk, hotspot)
    for gene in missing_damaging:
        damaging[gene] = 0.0
    for gene in missing_hotspot:
        hotspot[gene] = 0.0
    damaging = damaging.reindex(columns=genes)
    hotspot = hotspot.reindex(columns=genes)

    mapped = {
        "expression": map_matrix(crosswalk, expression, genes),
        "damaging": map_matrix(crosswalk, damaging, genes),
        "hotspot": map_matrix(crosswalk, hotspot, genes),
        "copy_number": map_matrix(crosswalk, copy_number, genes),
        "pathway": map_matrix(crosswalk, pathway_matrix, pathways),
    }
    mapped["damaging"].loc[~damaging_observed, :] = np.nan
    mapped["hotspot"].loc[~hotspot_observed, :] = np.nan

    output = pd.DataFrame(index=crosswalk.index)
    output["DepMap_ID"] = crosswalk["DepMap_ID"]
    output["depmap_mapping_available"] = crosswalk["DepMap_ID"].ne("").astype(int)
    output["expression_profile_available"] = (
        mapped["expression"].notna().any(axis=1).astype(int)
    )
    output["mutation_profile_available"] = (
        mapped["damaging"].notna().any(axis=1).astype(int)
    )
    output["copy_number_profile_available"] = (
        mapped["copy_number"].notna().any(axis=1).astype(int)
    )
    output["pathway_profile_available"] = (
        mapped["pathway"].notna().any(axis=1).astype(int)
    )

    aggregate_columns: dict[str, list[str]] = {}
    for compound in registry["compounds"]:
        compound_id = str(compound["master_cpd_id"])
        target_genes = list(compound["direct_target_genes"])
        compound_pathways = list(compound["pathways"])
        prefix = f"cpd_{compound_id}"
        generated: list[str] = []
        for modality in ("expression", "copy_number", "damaging", "hotspot"):
            for gene in target_genes:
                name = f"{prefix}__{modality}__{gene}"
                output[name] = mapped[modality][gene]
                generated.append(name)
        for pathway in compound_pathways:
            name = f"{prefix}__pathway__{slug(pathway)}"
            output[name] = mapped["pathway"][pathway]
            generated.append(name)
        output[f"{prefix}__target_expression_mean"] = row_mean(
            mapped["expression"][target_genes]
        )
        output[f"{prefix}__target_copy_number_mean"] = row_mean(
            mapped["copy_number"][target_genes]
        )
        output[f"{prefix}__target_damaging_any"] = row_any(
            mapped["damaging"][target_genes]
        )
        output[f"{prefix}__target_hotspot_any"] = row_any(
            mapped["hotspot"][target_genes]
        )
        output[f"{prefix}__pathway_mean"] = row_mean(
            mapped["pathway"][compound_pathways]
        )
        output[f"{prefix}__pathway_max"] = mapped["pathway"][
            compound_pathways
        ].max(axis=1, skipna=True)
        generated.extend(
            [
                f"{prefix}__target_expression_mean",
                f"{prefix}__target_copy_number_mean",
                f"{prefix}__target_damaging_any",
                f"{prefix}__target_hotspot_any",
                f"{prefix}__pathway_mean",
                f"{prefix}__pathway_max",
            ]
        )
        aggregate_columns[compound_id] = generated

    rankings = load_rankings(panel_ids).set_index("family_id")
    output = output.join(rankings, how="left", validate="one_to_one")
    if output[[f"rank{i}_compound_id" for i in range(1, 5)]].isna().any().any():
        raise HTE07FeatureError("rank alignment failed")
    aligned_metrics = [
        "target_expression_mean",
        "target_copy_number_mean",
        "target_damaging_any",
        "target_hotspot_any",
        "pathway_mean",
        "pathway_max",
    ]
    for rank in range(1, 5):
        rank_id = output[f"rank{rank}_compound_id"].astype(str)
        for metric in aligned_metrics:
            column = f"rank{rank}__{metric}"
            output[column] = np.nan
            for compound_id in panel_ids:
                mask = rank_id.eq(compound_id)
                source = f"cpd_{compound_id}__{metric}"
                output.loc[mask, column] = output.loc[mask, source]

    output = output.reset_index()
    if (
        len(output) != 623
        or output["family_id"].duplicated().any()
        or set(output["family_id"]) != set(observables["family_id"])
    ):
        raise HTE07FeatureError("derived feature table is incomplete")
    numeric = output.select_dtypes(include=[np.number])
    if np.isinf(numeric.to_numpy(dtype=float)).any():
        raise HTE07FeatureError("infinite value in derived feature table")

    coverage = {
        "schema": "OPAL_HTE07_ACTION_BIOLOGY_FEATURE_COVERAGE_V1",
        "n_families": len(output),
        "panel_ids": panel_ids,
        "n_unique_target_genes": len(genes),
        "n_unique_pathways": len(pathways),
        "target_genes": genes,
        "pathways": pathways,
        "mutation_columns_structurally_absent_and_zero_filled_when_profile_available": {
            "damaging": missing_damaging,
            "hotspot": missing_hotspot,
        },
        "profile_coverage": {
            column: int(output[column].sum())
            for column in [
                "depmap_mapping_available",
                "expression_profile_available",
                "mutation_profile_available",
                "copy_number_profile_available",
                "pathway_profile_available",
            ]
        },
        "n_derived_columns_including_family_id": len(output.columns),
        "outcome_files_opened": 0,
        "outcome_values_used_for_feature_selection": False,
    }
    return output, coverage


def run(registry_path: Path, output_path: Path, reports_dir: Path) -> None:
    if output_path.exists():
        raise HTE07FeatureError(
            f"refusing to overwrite versioned feature artifact: {output_path}"
        )
    registry = json.loads(registry_path.read_text())
    if registry["selection_rules"]["outcome_use"] != "FORBIDDEN":
        raise HTE07FeatureError("registry does not prohibit outcome use")
    features, coverage = build_features(registry)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    features.to_csv(output_path, index=False)
    coverage["derived_feature_sha256"] = sha256_file(output_path)
    coverage["registry_sha256"] = sha256_file(registry_path)
    (reports_dir / "feature_coverage.json").write_text(
        json.dumps(coverage, indent=2, sort_keys=True) + "\n"
    )
    source_manifest = {
        "schema": "OPAL_HTE07_ACTION_BIOLOGY_SOURCE_MANIFEST_V1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "evidence_status": registry["evidence_status"],
        "outcome_blind_feature_preparation": True,
        "registry": str(registry_path.relative_to(ROOT)),
        "registry_sha256": sha256_file(registry_path),
        "derived_features": str(output_path.relative_to(ROOT)),
        "derived_features_sha256": sha256_file(output_path),
        "inputs": {
            role: {
                "path": str(path.relative_to(ROOT)),
                "sha256": sha256_file(path),
            }
            for role, path in INPUTS.items()
            if role
            not in {
                "expression",
                "mutation_damaging",
                "mutation_hotspot",
                "copy_number",
                "pathway",
            }
        },
        "large_molecular_input_hashes": {
            "expression": "2a71dc94110efcc0221eae821bb93a9f03b54bea16f005818911a09d33383d56",
            "mutation_damaging": "1b33be5c3bebf30f52421384e268016afbd5e2257b75d65cfe2c09e21daba0f9",
            "mutation_hotspot": "6444ce819a28d4228ff7b748e309611c5830c551620d8d2c7f86052e2675e3d8",
            "copy_number": "4851d3e939d48837a39a0f01294deb90fa507a85703586a927b77474f999134c",
            "pathway": "6fbaaff44f7a5320d5c3ee420d6e1fe0a28b0a2362d0b58c435c0d8f216f77ae",
        },
    }
    (reports_dir / "source_manifest.json").write_text(
        json.dumps(source_manifest, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(coverage, indent=2, sort_keys=True))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--reports", type=Path, default=DEFAULT_REPORTS)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        run(args.registry.resolve(), args.output.resolve(), args.reports.resolve())
    except Exception as exc:
        print(
            f"HTE07 feature preparation failure: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
