#!/usr/bin/env python3
"""Freeze an outcome-blind, mechanism-diverse PRISM HTE09 drug panel.

This program is deliberately restricted to treatment/cell-line metadata and
omics headers.  It never opens either the 23Q2 primary outcome matrix or the
19Q4 secondary dose-response outcome table.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PRIMARY_META = (
    ROOT
    / "external_data/hte/PRISM23Q2/raw/"
    "Repurposing_Public_23Q2_Extended_Primary_Compound_List.csv"
)
SECONDARY_META = (
    ROOT
    / "external_data/hte/PRISM19Q4_secondary/raw/"
    "secondary-screen-replicate-collapsed-treatment-info.csv"
)
SECONDARY_CELLS = (
    ROOT
    / "external_data/hte/PRISM19Q4_secondary/raw/"
    "secondary-screen-cell-line-info.csv"
)
SECONDARY_README = (
    ROOT
    / "external_data/hte/PRISM19Q4_secondary/raw/"
    "secondary-screen-readme.txt"
)
OMICS = ROOT / "external_data/hte/HTE06_DEPMAP24Q4_CCLE/raw"
EXPRESSION = OMICS / "OmicsExpressionProteinCodingGenesTPMLogp1.csv"
COPY_NUMBER = OMICS / "OmicsCNGene.csv"

PANEL = ROOT / "config/opal_hte09_prism_expanded_panel_v1.json"
AUDIT = ROOT / "governance/OPAL_HTE09_PRISM_PANEL_ELIGIBILITY_V1.csv"
CELL_REGISTRY = ROOT / "governance/OPAL_HTE09_PRISM_SECONDARY_CELL_REGISTRY_V1.csv"
SEAL = ROOT / "governance/OPAL_HTE09_PRISM_EXPANDED_PANEL_SEAL_V1.json"

PANEL_SIZE = 48
MANDATORY_NAMES = ("paclitaxel", "doxorubicin", "vorinostat")
EXCLUDED_NAMES = ("bortezomib",)
CLINICAL_PHASES = ("Launched", "Phase 3", "Phase 2/Phase 3", "Phase 2")
SECONDARY_SCREEN_PRIORITY = ("MTS010", "MTS006", "MTS005", "HTS002")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def pert_id(value: Any) -> str:
    match = re.search(r"(BRD-[A-Z]\d{8})", str(value))
    return match.group(1) if match else ""


def gene_symbol(column: str) -> str:
    return str(column).split(" (", 1)[0]


def split_terms(value: Any) -> list[str]:
    if pd.isna(value):
        return []
    return sorted(
        {
            re.sub(r"\s+", " ", item.strip().lower())
            for item in str(value).split(",")
            if item.strip()
        }
    )


def split_genes(value: Any, available: set[str]) -> list[str]:
    if pd.isna(value):
        return []
    genes = []
    for item in str(value).split(","):
        gene = item.strip().upper()
        if re.fullmatch(r"[A-Z0-9][A-Z0-9.-]*", gene) and gene in available:
            genes.append(gene)
    return sorted(set(genes))


def consolidated_secondary(frame: pd.DataFrame) -> pd.DataFrame:
    """Collapse dose/screen rows without using any response measurement."""
    frame = frame.copy()
    frame["pert_id"] = frame["broad_id"].map(pert_id)
    frame = frame.loc[frame["pert_id"].ne("")].copy()
    rows: list[dict[str, Any]] = []
    for key, group in frame.groupby("pert_id", sort=True):
        ordered = group.sort_values(
            ["screen_id", "broad_id", "name"], kind="mergesort"
        )
        first = ordered.iloc[0]
        screens = sorted(
            set(ordered["screen_id"].dropna().astype(str)),
            key=lambda item: (
                SECONDARY_SCREEN_PRIORITY.index(item)
                if item in SECONDARY_SCREEN_PRIORITY
                else len(SECONDARY_SCREEN_PRIORITY),
                item,
            ),
        )
        broad_ids = sorted(set(ordered["broad_id"].dropna().astype(str)))
        rows.append(
            {
                "pert_id": key,
                "secondary_name": str(first["name"]).strip(),
                "secondary_phase": str(first["phase"]).strip(),
                "secondary_moa": str(first["moa"]).strip(),
                "secondary_target": str(first["target"]).strip(),
                "secondary_disease_area": str(first["disease.area"]).strip(),
                "secondary_screens": "|".join(screens),
                "secondary_broad_ids": "|".join(broad_ids),
                "secondary_preferred_screen": screens[0] if screens else "",
                "secondary_has_mts010": "MTS010" in screens,
            }
        )
    return pd.DataFrame(rows)


def candidate_table() -> pd.DataFrame:
    expression_header = pd.read_csv(EXPRESSION, nrows=0).columns.astype(str)
    copy_header = pd.read_csv(COPY_NUMBER, nrows=0).columns.astype(str)
    available_genes = {
        gene_symbol(column) for column in expression_header[1:]
    } & {gene_symbol(column) for column in copy_header[1:]}

    primary = pd.read_csv(PRIMARY_META, low_memory=False)
    primary = primary.loc[
        primary["screen"].eq("REP.PRIMARY")
        & pd.to_numeric(primary["dose"], errors="coerce").eq(2.5)
    ].copy()
    primary["pert_id"] = primary["IDs"].map(pert_id)
    primary = (
        primary.loc[primary["pert_id"].ne("")]
        .sort_values(["pert_id", "IDs", "Drug.Name"], kind="mergesort")
        .drop_duplicates("pert_id", keep="first")
    )

    secondary = consolidated_secondary(
        pd.read_csv(SECONDARY_META, low_memory=False)
    )
    merged = primary.merge(secondary, on="pert_id", how="inner", validate="1:1")
    merged["canonical_name"] = (
        merged["secondary_name"].astype(str).str.strip().str.lower()
    )
    merged["moa_terms"] = merged["secondary_moa"].map(split_terms)
    merged["moa_signature"] = merged["moa_terms"].map("|".join)
    merged["available_target_genes"] = merged["secondary_target"].map(
        lambda value: split_genes(value, available_genes)
    )
    merged["n_available_target_genes"] = merged[
        "available_target_genes"
    ].map(len)
    merged["available_target_genes_text"] = merged[
        "available_target_genes"
    ].map("|".join)
    disease = merged["secondary_disease_area"].fillna("").str.lower()
    merged["oncology_relevant"] = disease.str.contains(
        "oncology|hematologic malignancy", regex=True
    )
    merged["excluded_positive_control"] = merged["canonical_name"].isin(
        EXCLUDED_NAMES
    )
    merged["eligible"] = (
        merged["secondary_phase"].isin(CLINICAL_PHASES)
        & merged["oncology_relevant"]
        & merged["moa_signature"].ne("")
        & merged["n_available_target_genes"].gt(0)
        & ~merged["excluded_positive_control"]
    )
    return merged


def select_panel(candidates: pd.DataFrame) -> list[int]:
    eligible = candidates.loc[candidates["eligible"]].copy()
    if len(eligible) < PANEL_SIZE:
        raise RuntimeError(
            f"only {len(eligible)} outcome-blind eligible compounds"
        )
    for name in MANDATORY_NAMES:
        if int(eligible["canonical_name"].eq(name).sum()) != 1:
            raise RuntimeError(f"mandatory comparator missing/nonunique: {name}")

    selected: list[int] = []
    seen_signatures: set[str] = set()
    atomic_counts: dict[str, int] = {}

    def add(index: int) -> None:
        selected.append(index)
        row = eligible.loc[index]
        seen_signatures.add(str(row["moa_signature"]))
        for term in row["moa_terms"]:
            atomic_counts[term] = atomic_counts.get(term, 0) + 1

    for name in MANDATORY_NAMES:
        add(int(eligible.index[eligible["canonical_name"].eq(name)][0]))

    while len(selected) < PANEL_SIZE:
        remaining = eligible.loc[
            ~eligible.index.isin(selected)
            & ~eligible["moa_signature"].isin(seen_signatures)
        ].copy()
        if remaining.empty:
            raise RuntimeError("mechanism-diverse candidate pool exhausted")
        scored: list[tuple[tuple[Any, ...], int]] = []
        for index, row in remaining.iterrows():
            terms = list(row["moa_terms"])
            unseen_atomic = sum(atomic_counts.get(term, 0) == 0 for term in terms)
            max_repeat = max((atomic_counts.get(term, 0) for term in terms), default=0)
            # Fully deterministic and outcome-blind.  MTS010 is preferred
            # because the official README recommends it when available.
            score = (
                -unseen_atomic,
                max_repeat,
                -int(bool(row["secondary_has_mts010"])),
                int(row["n_available_target_genes"]),
                str(row["canonical_name"]),
                str(row["pert_id"]),
            )
            scored.append((score, int(index)))
        scored.sort()
        add(scored[0][1])
    return selected


def main() -> int:
    outputs = (PANEL, AUDIT, CELL_REGISTRY, SEAL)
    if any(path.exists() for path in outputs):
        print("refusing to overwrite versioned HTE09 freeze files", file=sys.stderr)
        return 1

    candidates = candidate_table()
    selected_indices = select_panel(candidates)
    candidates["selected"] = candidates.index.isin(selected_indices)
    selected = candidates.loc[selected_indices].copy()
    selected["selection_order"] = range(PANEL_SIZE)

    if (
        len(selected) != PANEL_SIZE
        or selected["pert_id"].duplicated().any()
        or selected["moa_signature"].duplicated().any()
        or set(MANDATORY_NAMES)
        - set(selected["canonical_name"].astype(str))
    ):
        raise RuntimeError("invalid expanded-panel selection")

    cells = pd.read_csv(SECONDARY_CELLS, dtype=str, keep_default_na=False)
    cells = cells.loc[
        cells["depmap_id"].ne("")
        & cells["passed_str_profiling"].str.upper().eq("TRUE")
    ].copy()
    cells = (
        cells.sort_values(["depmap_id", "row_name"], kind="mergesort")
        .drop_duplicates("depmap_id", keep="first")
        .reset_index(drop=True)
    )
    if cells["depmap_id"].duplicated().any() or len(cells) < 450:
        raise RuntimeError("invalid secondary cell registry")
    cells["registry_order"] = range(len(cells))
    cells["outcome_values_used"] = False

    PANEL.parent.mkdir(parents=True, exist_ok=True)
    AUDIT.parent.mkdir(parents=True, exist_ok=True)
    audit_columns = [
        "pert_id",
        "canonical_name",
        "Drug.Name",
        "IDs",
        "dose",
        "secondary_phase",
        "secondary_moa",
        "secondary_target",
        "secondary_disease_area",
        "secondary_screens",
        "secondary_preferred_screen",
        "secondary_has_mts010",
        "available_target_genes_text",
        "n_available_target_genes",
        "oncology_relevant",
        "excluded_positive_control",
        "eligible",
        "selected",
    ]
    candidates[audit_columns].sort_values(
        ["selected", "eligible", "canonical_name"],
        ascending=[False, False, True],
        kind="mergesort",
    ).to_csv(AUDIT, index=False)
    cells.to_csv(CELL_REGISTRY, index=False)

    panel_compounds = []
    for order, (_, row) in enumerate(selected.iterrows()):
        panel_compounds.append(
            {
                "panel_index": order,
                "compound_key": str(row["canonical_name"]),
                "drug_name_23q2": str(row["Drug.Name"]),
                "pert_id": str(row["pert_id"]),
                "primary_matrix_profile_id": str(row["IDs"]),
                "primary_dose_micromolar": 2.5,
                "secondary_broad_ids": str(row["secondary_broad_ids"]).split("|"),
                "secondary_screen_priority": str(
                    row["secondary_screens"]
                ).split("|"),
                "phase": str(row["secondary_phase"]),
                "moa": str(row["secondary_moa"]),
                "target_annotation": str(row["secondary_target"]),
                "direct_target_genes": list(row["available_target_genes"]),
                "disease_area": str(row["secondary_disease_area"]),
            }
        )

    panel = {
        "schema": "OPAL_HTE09_PRISM_EXPANDED_PANEL_V1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "freeze_status": (
            "FROZEN_BEFORE_SECONDARY_DOSE_RESPONSE_OUTCOME_DOWNLOAD"
        ),
        "evidence_status": (
            "ADAPTIVE_23Q2_DEVELOPMENT_WITH_ASSAY_ENDPOINT_HELD_OUT_"
            "19Q4_SECONDARY_PUBLIC_ARCHIVE"
        ),
        "selection_contract": {
            "panel_size": PANEL_SIZE,
            "mandatory_legacy_comparators": list(MANDATORY_NAMES),
            "excluded_positive_controls": list(EXCLUDED_NAMES),
            "clinical_phases": list(CLINICAL_PHASES),
            "disease_area_rule": "CONTAINS_ONCOLOGY_OR_HEMATOLOGIC_MALIGNANCY",
            "require_nonempty_moa": True,
            "require_at_least_one_expression_and_copy_number_target": True,
            "one_compound_per_exact_moa_signature": True,
            "greedy_priority": [
                "NEW_ATOMIC_MOA_TERMS",
                "LOWEST_MAX_ATOMIC_MOA_REUSE",
                "MTS010_WHEN_AVAILABLE_PER_OFFICIAL_README",
                "FEWER_TARGET_GENES",
                "LEXICOGRAPHIC_NAME",
                "LEXICOGRAPHIC_PERT_ID",
            ],
            "secondary_screen_priority": list(SECONDARY_SCREEN_PRIORITY),
            "outcome_values_used": False,
        },
        "outcome_contract": {
            "primary_development_endpoint": (
                "median-collapsed ComBat-corrected log2 fold change "
                "relative to DMSO at 2.5 micromolar"
            ),
            "secondary_lock_endpoint": (
                "four-parameter log-logistic dose-response AUC"
            ),
            "direction": "LOWER_IS_MORE_ACTIVE_FOR_BOTH_ENDPOINTS",
            "within_cell_efficacy": (
                "(CELL_PANEL_MEDIAN_MINUS_OUTCOME)/CELL_PANEL_IQR"
            ),
            "within_cell_iqr_floor": 1e-8,
            "lambda_after_scaling": 0.01,
            "g0_after_scaling": 0.01,
            "g1_after_scaling": 0.05,
            "complete_case_rule": (
                "ALL_48_SELECTED_DRUG_OUTCOMES_FINITE_FOR_A_CELL_LINE"
            ),
        },
        "actions": {
            "order": ["K1", "K2", "K4"],
            "slots": {"K1": 1, "K2": 2, "K4": 4},
            "fixed_comparator": "K2",
        },
        "compounds": panel_compounds,
        "source": {
            "primary_release": "Repurposing Public 23Q2 v4",
            "primary_doi": "10.6084/m9.figshare.23600310.v4",
            "secondary_release": "PRISM Repurposing 19Q4 v4",
            "secondary_doi": "10.6084/m9.figshare.9393293.v4",
            "secondary_outcome_file_id_reserved_unopened": 20237739,
            "secondary_outcome_file_official_md5": (
                "e629b9d505ad3d6bf65fde96f1c54bee"
            ),
        },
        "governance": {
            "secondary_outcome_downloaded_at_freeze": False,
            "secondary_outcome_body_rows_read_at_freeze": 0,
            "public_archive_is_not_newly_generated_external_data": True,
            "secondary_is_endpoint_held_out_not_temporally_forward": True,
            "prior_hte_outputs_may_not_be_modified": True,
        },
    }
    PANEL.write_text(json.dumps(panel, indent=2, sort_keys=True) + "\n")
    seal = {
        "schema": "OPAL_HTE09_PRISM_EXPANDED_PANEL_SEAL_V1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "panel_sha256": sha256_file(PANEL),
        "eligibility_audit_sha256": sha256_file(AUDIT),
        "secondary_cell_registry_sha256": sha256_file(CELL_REGISTRY),
        "primary_metadata_sha256": sha256_file(PRIMARY_META),
        "secondary_metadata_sha256": sha256_file(SECONDARY_META),
        "secondary_cell_metadata_sha256": sha256_file(SECONDARY_CELLS),
        "secondary_readme_sha256": sha256_file(SECONDARY_README),
        "expression_header_only_read": True,
        "copy_number_header_only_read": True,
        "primary_outcome_matrix_body_rows_read": 0,
        "secondary_outcome_file_present": False,
        "secondary_outcome_body_rows_read": 0,
        "n_cross_screen_candidates": int(len(candidates)),
        "n_eligible": int(candidates["eligible"].sum()),
        "n_selected": int(candidates["selected"].sum()),
        "n_secondary_registered_cell_lines": int(len(cells)),
        "selected_exact_moa_signatures": int(
            selected["moa_signature"].nunique()
        ),
        "implementation_sha256": sha256_file(Path(__file__).resolve()),
    }
    SEAL.write_text(json.dumps(seal, indent=2, sort_keys=True) + "\n")
    print(json.dumps(seal, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
