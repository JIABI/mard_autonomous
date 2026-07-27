"""Reproducible, fail-closed audit of the two public measured-HTE archives.

HTE01 is descriptive because its outcomes were exposed before the
dataset-specific design freeze. HTE02 is inspected through metadata columns
only. This program intentionally has no formal evaluation mode.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import subprocess
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config" / "opal_hte_public_source_audit_v1.json"
PROTOCOL = ROOT / "protocol" / "OPAL_HTE_PUBLIC_ARCHIVE_COMPATIBILITY_PROTOCOL_V1.md"
REPORT_ROOT = ROOT / "reports" / "opal_hte_public_source_compatibility_v1"
GOVERNANCE_ROOT = ROOT / "governance"
HTE01 = ROOT / "external_data" / "hte" / "HTE01" / "repository"
HTE02 = ROOT / "external_data" / "hte" / "HTE02" / "repository"
HTE02_FILES = (
    "buchwald_with_time.csv",
    "ullmann_with_time.csv",
    "homo_hydrogenation_with_time.csv",
    "hetero_hydrogenation_with_time.csv",
)
OUTCOME_TOKENS = ("yield", "yie", "selectivity", "conversion", "outcome", "score")
HTE02_METADATA_COLUMNS = (
    "SCREEN_ID", "NOTEBOOK_ID", "REACTION_ID", "ReactionGroup",
    "ReactionClass", "Year", "react_1_canon", "react_2_canon",
    "Reactant_1_ID", "Reactant_2_ID", "catalyst", "ligand",
)


class AuditError(RuntimeError):
    pass


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha256_obj(value: object) -> str:
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode()
    return hashlib.sha256(payload).hexdigest()


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(repo), *args], text=True
    ).strip()


def _source_snapshot(
    source_id: str, repo: Path, url: str, license_name: str = "LICENSE"
) -> dict:
    files = {
        str(path.relative_to(repo)): _sha256_file(path)
        for path in sorted(repo.rglob("*"))
        if path.is_file() and ".git" not in path.parts
    }
    return {
        "source_id": source_id,
        "repository_url": url,
        "commit": _git(repo, "rev-parse", "HEAD"),
        "commit_date": _git(repo, "show", "-s", "--format=%cI", "HEAD"),
        "license_path": license_name,
        "license_sha256": _sha256_file(repo / license_name),
        "n_snapshot_files": len(files),
        "source_tree_sha256": _sha256_obj(files),
        "file_hashes": files,
    }


def _outcome_columns(columns: Iterable[str]) -> list[str]:
    return sorted(
        column for column in columns
        if any(token in column.lower() for token in OUTCOME_TOKENS)
    )


def read_hte02_metadata_only(path: Path) -> tuple[pd.DataFrame, list[str]]:
    """Load an explicit allowlist and reject outcome-like column leakage."""
    header = list(pd.read_csv(path, nrows=0).columns)
    outcome_columns = _outcome_columns(header)
    safe = [column for column in HTE02_METADATA_COLUMNS if column in header]
    if not {"SCREEN_ID", "NOTEBOOK_ID", "REACTION_ID", "catalyst", "ligand"} <= set(safe):
        raise AuditError(f"required HTE02 metadata missing in {path.name}")
    if set(safe) & set(outcome_columns):
        raise AuditError("outcome-like column entered HTE02 metadata allowlist")
    frame = pd.read_csv(path, usecols=safe, low_memory=False)
    if set(frame.columns) & set(outcome_columns):
        raise AuditError("HTE02 outcome column was loaded")
    return frame, outcome_columns


def _unit_series(frame: pd.DataFrame) -> pd.Series:
    if {"react_1_canon", "react_2_canon"} <= set(frame):
        return (
            frame["react_1_canon"].fillna("<NA>").astype(str)
            + "||" + frame["react_2_canon"].fillna("<NA>").astype(str)
        )
    return (
        frame["Reactant_1_ID"].fillna("<NA>").astype(str)
        + "||" + frame["Reactant_2_ID"].fillna("<NA>").astype(str)
    )


def audit_hte02_metadata(repo: Path = HTE02) -> dict:
    reports = []
    total_screens: set[tuple[str, str]] = set()
    total_notebooks: set[tuple[str, str]] = set()
    for filename in HTE02_FILES:
        path = repo / "data" / "cleaned_datasets" / filename
        frame, excluded = read_hte02_metadata_only(path)
        frame = frame.copy()
        frame["_unit"] = _unit_series(frame)
        frame["_condition"] = (
            frame[["catalyst", "ligand"]]
            .fillna("<NA>").astype(str).agg("||".join, axis=1)
        )
        family_sets = {
            str(screen): set(rows["_condition"])
            for screen, rows in frame.groupby("SCREEN_ID", dropna=False)
        }
        intersection = set.intersection(*family_sets.values()) if family_sets else set()
        union = set.union(*family_sets.values()) if family_sets else set()
        prevalence = Counter(
            condition
            for conditions in family_sets.values()
            for condition in conditions
        )
        cells = frame.groupby(
            ["SCREEN_ID", "_unit", "_condition"], dropna=False
        ).size()
        units_per_screen = frame.groupby("SCREEN_ID", dropna=False)["_unit"].nunique()
        screen_count = len(family_sets)
        report = {
            "file": filename,
            "raw_sha256": _sha256_file(path),
            "rows_metadata_count_only": int(len(frame)),
            "outcome_columns_present_but_not_loaded": excluded,
            "metadata_columns_loaded": list(frame.columns[:-2]),
            "outcome_values_accessed": False,
            "n_screens": screen_count,
            "n_notebooks": int(frame["NOTEBOOK_ID"].nunique(dropna=True)),
            "n_reactions": int(frame["REACTION_ID"].nunique(dropna=True)),
            "n_condition_identities": len(union),
            "common_conditions_all_screens": len(intersection),
            "conditions_in_at_least_half_screens": sum(
                count >= screen_count / 2 for count in prevalence.values()
            ),
            "conditions_in_at_least_80pct_screens": sum(
                count >= 0.8 * screen_count for count in prevalence.values()
            ),
            "max_condition_screen_prevalence": max(prevalence.values(), default=0),
            "n_unique_screen_unit_condition_cells": int(len(cells)),
            "technical_repeat_count_min": int(cells.min()),
            "technical_repeat_count_median": float(cells.median()),
            "technical_repeat_count_max": int(cells.max()),
            "units_per_screen_min": int(units_per_screen.min()),
            "units_per_screen_median": float(units_per_screen.median()),
            "units_per_screen_max": int(units_per_screen.max()),
            "global_bundle_size_4_supported_all_screens": len(intersection) >= 4,
        }
        reports.append(report)
        total_screens |= {(filename, str(x)) for x in frame["SCREEN_ID"].dropna().unique()}
        total_notebooks |= {
            (filename, str(x)) for x in frame["NOTEBOOK_ID"].dropna().unique()
        }
    return {
        "schema": "OPAL_HTE02_METADATA_ONLY_COMPATIBILITY_AUDIT_V1",
        "source_id": "HTE02",
        "status": "FAIL_CURRENT_EXACT_GLOBAL_BUNDLE_CONTRACT",
        "outcome_access_status": "NOT_ACCESSED_METADATA_ALLOWLIST_ONLY",
        "outcome_values_accessed": False,
        "n_reaction_class_files": len(reports),
        "n_independent_screen_identifiers_across_classes": len(total_screens),
        "n_notebook_identifiers_across_classes": len(total_notebooks),
        "reaction_class_reports": reports,
        "checks": {
            "source_snapshot_available": True,
            "licence_available": True,
            "physically_measured_archive": True,
            "metadata_only_outcome_separation": True,
            "four_common_conditions_within_every_reaction_class": all(
                row["global_bundle_size_4_supported_all_screens"] for row in reports
            ),
            "common_condition_identity_across_reaction_classes": False,
            "documented_static_prefix_action_order": False,
            "documented_no_carryover_for_screen_local_prefixes": False,
            "current_global_bundle_adapter_compatible": False,
        },
        "scientific_reason": (
            "The archive is explicitly sparse rather than a full combinatorial "
            "cross; screen condition sets vary and cannot be pooled into one "
            "common nested action registry. Historical row order is not a "
            "documented intervention order."
        ),
        "formal_evaluation_permitted": False,
    }


def audit_hte01_descriptive(repo: Path = HTE01) -> dict:
    path = repo / "data_table.csv"
    frame = pd.read_csv(path)
    main = frame[
        frame["additive_number"].notna() & frame["aryl_halide_number"].notna()
    ].copy()
    main["_unit"] = (
        main["additive_number"].astype(int).astype(str)
        + "||" + main["aryl_halide_number"].astype(int).astype(str)
    )
    main["_condition"] = (
        main["ligand"].astype(str) + "||" + main["base"].astype(str)
    )
    counts = main.groupby("_unit")["_condition"].nunique()
    descriptor_path = repo / "R" / "additive.csv"
    descriptor = pd.read_csv(descriptor_path)
    additive_names = {
        value.strip().lower() for value in main["additive"].dropna().astype(str)
    }
    descriptor_names = {
        value.strip().lower() for value in descriptor["name"].dropna().astype(str)
    }
    descriptor_missing = sorted(additive_names - descriptor_names)
    descriptor_complete = main[
        ~main["additive"].astype(str).str.strip().str.lower().isin(
            descriptor_missing
        )
    ]
    complete_after_descriptor = (
        descriptor_complete.groupby("_unit")["_condition"].nunique() == 12
    )
    plate_additives = {
        str(plate): sorted(
            int(x) for x in rows["additive_number"].dropna().unique()
        )
        for plate, rows in main.groupby("plate")
    }
    incomplete = [
        {"unit": str(unit), "n_measured_conditions": int(n)}
        for unit, n in counts.items() if int(n) != 12
    ]
    return {
        "schema": "OPAL_HTE01_DESCRIPTIVE_COMPATIBILITY_AUDIT_V1",
        "source_id": "HTE01",
        "status": "DESCRIPTIVE_DEVELOPMENT_ONLY_NOT_LOCKED_EVIDENCE",
        "outcome_access_status": "EXPOSED_BEFORE_DATASET_SPECIFIC_FREEZE",
        "formal_evaluation_permitted": False,
        "raw_sha256": _sha256_file(path),
        "n_rows": int(len(frame)),
        "n_main_factorial_rows": int(len(main)),
        "n_physical_plates": int(main["plate"].nunique()),
        "n_chemical_families_additives": int(main["additive_number"].nunique()),
        "n_substrates_aryl_halides": int(main["aryl_halide_number"].nunique()),
        "n_ligand_base_conditions": int(main["_condition"].nunique()),
        "n_complete_unit_condition_matrices": int((counts == 12).sum()),
        "n_incomplete_unit_condition_matrices": int((counts != 12).sum()),
        "incomplete_units": incomplete,
        "descriptor_complete_additive_families": int(
            descriptor_complete["additive_number"].nunique()
        ),
        "descriptor_missing_additives": descriptor_missing,
        "complete_units_after_descriptor_filter": int(complete_after_descriptor.sum()),
        "plate_to_additive_numbers": plate_additives,
        "plate_additive_confounding": True,
        "checks": {
            "physically_measured_full_factorial_core": True,
            "complete_every_nominal_unit": bool((counts == 12).all()),
            "descriptor_complete_every_family": not descriptor_missing,
            "independent_family_count_sufficient": False,
            "physical_plate_count_sufficient": False,
            "mapping_frozen_before_outcome_access": False,
        },
    }


def _minimum_zero_event_n(alpha: float, target: float) -> int:
    return int(math.ceil(math.log(alpha) / math.log(1.0 - target)))


def power_report(hte01: dict, hte02: dict, cfg: dict) -> dict:
    target = float(cfg["risk_target"])
    primary_alpha = float(cfg["risk_alpha_primary"])
    sensitivity_alpha = float(cfg["risk_alpha_sensitivity"])
    primary_n = _minimum_zero_event_n(primary_alpha, target)
    sensitivity_n = _minimum_zero_event_n(sensitivity_alpha, target)
    hte01_families = int(hte01["descriptor_complete_additive_families"])
    hte02_families = int(hte02["n_independent_screen_identifiers_across_classes"])
    rows = []
    for source, families in (("HTE01", hte01_families), ("HTE02", hte02_families)):
        for alpha, label, required in (
            (primary_alpha, "PRIMARY", primary_n),
            (sensitivity_alpha, "SENSITIVITY", sensitivity_n),
        ):
            # The current safe-policy design needs a separate risk check in
            # calibration and locked evaluation, plus development and at least
            # one locked positive family.
            minimum_total = 2 * required + 2
            rows.append({
                "source_id": source,
                "confidence_role": label,
                "risk_alpha": alpha,
                "risk_target": target,
                "minimum_zero_event_null_families_per_risk_check": required,
                "separate_calibration_and_locked_checks": True,
                "minimum_total_families_including_one_development_and_one_positive": minimum_total,
                "available_independent_families": families,
                "family_count_feasible": families >= minimum_total,
            })
    return {
        "schema": "OPAL_HTE_PUBLIC_ARCHIVE_FAMILY_POWER_V1",
        "status": "DESIGN_NOT_FEASIBLE",
        "formula": "ceil(log(alpha)/log(1-risk_target))",
        "reaction_rows_are_not_independent_families": True,
        "assumptions": [
            "zero false activations in each NULL-family risk check",
            "separate calibration and locked-evaluation NULL checks",
            "at least one development family and one locked POSITIVE family",
            "no precision claim is attached to the single-POSITIVE minimum",
        ],
        "primary_minimum_null_families_per_check": primary_n,
        "sensitivity_minimum_null_families_per_check": sensitivity_n,
        "rows": rows,
        "formal_evaluation_permitted": False,
    }


def run() -> dict:
    cfg = json.loads(CONFIG.read_text())
    existing_snapshot = (
        GOVERNANCE_ROOT / "OPAL_HTE_PUBLIC_SOURCE_SNAPSHOTS_V1.json"
    )
    if existing_snapshot.is_file():
        prior = json.loads(existing_snapshot.read_text())
        created = prior.get("created_utc")
    else:
        created = None
    if not created:
        created = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    snapshots = {
        "schema": "OPAL_HTE_PUBLIC_SOURCE_SNAPSHOTS_V1",
        "created_utc": created,
        "sources": [
            _source_snapshot(
                "HTE01", HTE01, "https://github.com/doylelab/rxnpredict",
                license_name="LICENSE.txt",
            ),
            _source_snapshot(
                "HTE02", HTE02, "https://github.com/emmaking-smith/HiTEA"
            ),
        ],
    }
    hte01 = audit_hte01_descriptive()
    hte02 = audit_hte02_metadata()
    power = power_report(hte01, hte02, cfg)
    incident = {
        "schema": "OPAL_HTE_OUTCOME_ACCESS_INCIDENT_V1",
        "created_utc": created,
        "source_id": "HTE01",
        "incident": (
            "A carriage-return-delimited outcome file was emitted while its "
            "header was being inspected before a dataset-specific freeze."
        ),
        "affected_evidence_role": "INDEPENDENT_LOCKED_EVALUATION",
        "corrective_disposition": (
            "HTE01 permanently restricted to development/descriptive analysis; "
            "no overwrite, relabelling or outcome-blind claim."
        ),
        "scientific_evidence_eligible": False,
        "hte02_affected": False,
    }
    mapping_disposition = {
        "schema": "OPAL_HTE_DATASET_SPECIFIC_MAPPING_DISPOSITION_V1",
        "status": "NO_FORMAL_MAPPING_FREEZE_AUTHORIZED",
        "hte01": {
            "provisional_unit": "additive_x_aryl_halide",
            "provisional_family": "additive",
            "provisional_conditions": "ligand_x_base",
            "provisional_actions": {"K0": 1, "K1": 2, "K2": 4},
            "mapping_role": "DESCRIPTIVE_DEVELOPMENT_ONLY",
            "reason": "pre-freeze outcome exposure and insufficient independent families",
        },
        "hte02": {
            "provisional_unit": "physical_screen",
            "provisional_family": "SCREEN_ID_within_reaction_class",
            "provisional_condition": "catalyst_x_ligand",
            "provisional_actions": {"K0": 1, "K1": 2, "K2": 4},
            "mapping_role": "METADATA_COMPATIBILITY_ONLY",
            "reason": (
                "no common four-condition bundle across reaction classes, "
                "undocumented screen-local prefix order, and insufficient "
                "family-level calibration plus validation power"
            ),
        },
        "family_split": None,
        "action_bundle_registry": None,
        "locked_outcomes_may_be_opened": False,
    }
    final = {
        "schema": "OPAL_HTE_PUBLIC_ARCHIVE_DISPOSITION_SEAL_V1",
        "created_utc": created,
        "status": "NO_PUBLIC_ARCHIVE_ELIGIBLE_FOR_ONE_TIME_FORMAL_EVALUATION",
        "formal_evaluation_permitted": False,
        "hte01_status": hte01["status"],
        "hte02_status": hte02["status"],
        "power_status": power["status"],
        "tasks": {
            "1_source_snapshot_license_hash": "COMPLETE",
            "2_schema_coverage_repeat_batch_family_audit": "COMPLETE",
            "3_dataset_specific_mapping_and_split": "FAIL_CLOSED_NOT_FREEZABLE",
            "4_family_level_power_assurance": "COMPLETE_DESIGN_NOT_FEASIBLE",
            "5_canonicalize_freeze_one_time_evaluate": "PROHIBITED_BY_GATES",
        },
        "not_claimed": [
            "formal locked HTE evaluation",
            "active deployable branch on measured chemistry",
            "family-level false-activation control on HTE01 or HTE02",
        ],
        "next_valid_evidence_route": (
            "a larger prospectively locked archive with documented full action "
            "coverage and sufficient independent families, or the approved "
            "Remote Lab prospective experiment"
        ),
        "bindings": {
            "audit_code_sha256": _sha256_file(Path(__file__)),
            "config_sha256": _sha256_file(CONFIG),
            "protocol_sha256": _sha256_file(PROTOCOL),
            "source_snapshots_sha256": _sha256_obj(snapshots),
            "hte01_audit_sha256": _sha256_obj(hte01),
            "hte02_audit_sha256": _sha256_obj(hte02),
            "power_report_sha256": _sha256_obj(power),
            "mapping_disposition_sha256": _sha256_obj(mapping_disposition),
        },
    }
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    _write_json(REPORT_ROOT / "01_source_snapshots.json", snapshots)
    _write_json(REPORT_ROOT / "02_hte01_descriptive_compatibility.json", hte01)
    _write_json(REPORT_ROOT / "03_hte02_metadata_only_compatibility.json", hte02)
    _write_json(REPORT_ROOT / "04_family_power_assurance.json", power)
    _write_csv(REPORT_ROOT / "04_family_power_assurance.csv", power["rows"])
    _write_json(REPORT_ROOT / "05_mapping_disposition.json", mapping_disposition)
    _write_json(REPORT_ROOT / "06_final_disposition.json", final)
    _write_json(
        GOVERNANCE_ROOT / "OPAL_HTE_PUBLIC_SOURCE_SNAPSHOTS_V1.json", snapshots
    )
    _write_json(
        GOVERNANCE_ROOT / "OPAL_HTE_OUTCOME_ACCESS_INCIDENT_V1.json", incident
    )
    _write_json(
        GOVERNANCE_ROOT / "OPAL_HTE_PUBLIC_ARCHIVE_DISPOSITION_SEAL_V1.json",
        final,
    )
    return {
        "status": final["status"],
        "formal_evaluation_permitted": False,
        "hte01": {
            "families": hte01["descriptor_complete_additive_families"],
            "physical_plates": hte01["n_physical_plates"],
            "role": hte01["status"],
        },
        "hte02": {
            "independent_screens": hte02[
                "n_independent_screen_identifiers_across_classes"
            ],
            "outcomes_accessed": hte02["outcome_values_accessed"],
            "role": hte02["status"],
        },
        "family_power": {
            "primary_null_families_per_check": power[
                "primary_minimum_null_families_per_check"
            ],
            "sensitivity_null_families_per_check": power[
                "sensitivity_minimum_null_families_per_check"
            ],
            "status": power["status"],
        },
        "reports": str(REPORT_ROOT.relative_to(ROOT)),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()
    if not args.all:
        parser.error("use --all")
    try:
        result = run()
        print(json.dumps(result, indent=2))
        return 0
    except (AuditError, FileNotFoundError, subprocess.CalledProcessError) as exc:
        print(json.dumps({
            "status": "HTE_PUBLIC_SOURCE_AUDIT_FAIL_CLOSED",
            "formal_evaluation_permitted": False,
            "error": str(exc),
        }, indent=2))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
