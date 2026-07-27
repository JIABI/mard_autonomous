"""Freeze the HTE03 normalized-AUC source-mapping correction without outcomes."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path

from scipy.stats import norm


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config" / "opal_hte03_ctrp_auc_source_mapping_corrigendum_v1.json"
PROTOCOL = ROOT / "protocol" / "OPAL_HTE03_CTRP_AUC_SOURCE_MAPPING_CORRIGENDUM_V1.md"
SCRIPT = Path(__file__)
TEST = ROOT / "tests" / "test_hte03_ctrp_auc_corrigendum.py"
PANEL = ROOT / "reports" / "opal_hte03_ctrp_design_v1" / "02_compound_panel_registry.csv"
PARTITIONS = ROOT / "reports" / "opal_hte03_ctrp_design_v1" / "03_family_partition.csv"
DESIGN_FREEZE = ROOT / "governance" / "OPAL_HTE03_CTRP_DESIGN_FREEZE_V1.json"
REPORT = ROOT / "reports" / "opal_hte03_ctrp_auc_source_corrigendum_v1"
FREEZE = ROOT / "governance" / "OPAL_HTE03_CTRP_AUC_SOURCE_CORRIGENDUM_FREEZE_V1.json"


class CorrigendumError(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_obj(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        if not rows:
            return
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_config() -> dict:
    cfg = json.loads(CONFIG.read_text())
    if cfg.get("status") != "CORRECTIVE_SOURCE_MAPPING_TO_FREEZE":
        raise CorrigendumError("corrigendum config has wrong status")
    source = cfg["source"]
    for path_key, hash_key in (
        ("local_path", "sha256"),
        ("reference_code_local_path", "reference_code_sha256"),
        ("readme_local_path", "readme_sha256"),
    ):
        path = ROOT / source[path_key]
        if not path.is_file() or sha256_file(path) != source[hash_key]:
            raise CorrigendumError(f"pinned reference source drift: {path_key}")
    return cfg


def identifier_coverage(cfg: dict) -> tuple[list[dict], list[dict], dict]:
    with PANEL.open(newline="") as handle:
        panel = {
            row["master_cpd_id"] for row in csv.DictReader(handle)
        }
    with PARTITIONS.open(newline="") as handle:
        partitions = {
            row["family_id"]: row["partition"] for row in csv.DictReader(handle)
        }
    seen: dict[str, set[str]] = defaultdict(set)
    source = ROOT / cfg["source"]["local_path"]
    with source.open("rb") as handle:
        header = [
            field.decode("utf-8")
            for field in handle.readline().rstrip(b"\r\n").split(b"\t")
        ]
        expected = [
            "area_under_curve", "ec50_log2_umol", "pred_pv_high_conc",
            "master_cpd_id", "experiment_id", "master_ccl_id", "growth_mode_id",
        ]
        if header != expected:
            raise CorrigendumError("normalized reference AUC schema drift")
        for raw in handle:
            fields = raw.rstrip(b"\r\n").split(b"\t")
            if len(fields) != len(header):
                raise CorrigendumError("normalized reference row width drift")
            # Identifier-only projection. fields[0] is deliberately never
            # decoded or converted during this compatibility audit.
            compound = fields[3].decode("utf-8")
            family = fields[5].decode("utf-8")
            if family in partitions and compound in panel:
                seen[family].add(compound)
    retained = []
    excluded = []
    for family in sorted(partitions):
        missing = sorted(panel - seen[family])
        row = {"family_id": family, "partition": partitions[family]}
        if missing:
            excluded.append({
                **row,
                "missing_compound_ids": "|".join(missing),
                "exclusion_basis": "MISSING_NORMALIZED_POST_QC_PANEL_COVERAGE",
                "outcome_magnitudes_used": False,
            })
        else:
            retained.append(row)
    counts = Counter(row["partition"] for row in retained)
    summary = {
        "schema": "OPAL_HTE03_CTRP_AUC_SOURCE_COMPATIBILITY_V1",
        "status": (
            "CORRECTED_NORMALIZED_AUC_SOURCE_COMPATIBLE"
            if counts == {
                "DEVELOPMENT": 125,
                "CALIBRATION": 244,
                "LOCKED_EVALUATION": 254,
            } else "CORRECTED_NORMALIZED_AUC_SOURCE_INCOMPATIBLE"
        ),
        "source_sha256": sha256_file(source),
        "git_commit": cfg["source"]["git_commit"],
        "outcome_values_parsed": False,
        "identifier_columns_parsed": ["master_cpd_id", "master_ccl_id"],
        "initial_family_count": len(partitions),
        "retained_family_count": len(retained),
        "excluded_family_count": len(excluded),
        "retained_partition_counts": dict(sorted(counts.items())),
        "calibration_count_unchanged": counts["CALIBRATION"] == 244,
        "minimum_null_capacity_still_possible": (
            counts["CALIBRATION"] >= 104
            and counts["LOCKED_EVALUATION"] >= 104
        ),
    }
    return retained, excluded, summary


def build() -> dict:
    cfg = load_config()
    retained, excluded, summary = identifier_coverage(cfg)
    if summary["status"] != "CORRECTED_NORMALIZED_AUC_SOURCE_COMPATIBLE":
        raise CorrigendumError("normalized AUC identifier coverage is incompatible")
    n_locked = summary["retained_partition_counts"]["LOCKED_EVALUATION"]
    alpha = 0.025
    target_power = 0.90
    sd = 0.10
    mde = (
        norm.ppf(1 - alpha) + norm.ppf(target_power)
    ) * sd / math.sqrt(n_locked)
    power = {
        "schema": "OPAL_HTE03_CTRP_AUC_CORRECTIVE_POWER_V1",
        "planning_only_no_outcome_values_used": True,
        "corrected_locked_family_count": n_locked,
        "calibration_family_count": 244,
        "minimum_null_families": 104,
        "minimum_null_capacity_possible": True,
        "paired_value_one_sided_alpha": alpha,
        "paired_sd_reference": sd,
        "target_power": target_power,
        "minimum_detectable_mean_gain": float(mde),
        "scientific_thresholds_changed": False,
    }
    incident = {
        "schema": "OPAL_HTE03_CTRP_FAILED_DEVELOPMENT_INCIDENT_V1",
        "status": "INVALID_IMPLEMENTATION_LEGACY_UNNORMALIZED_AUC_MAPPING",
        "trigger": {
            "family_id": "115",
            "partition": "DEVELOPMENT",
            "master_cpd_id": "26956",
            "legacy_area_under_curve": 7.0937,
        },
        "development_value_rows_semantically_parsed_before_failure": 1,
        "calibration_value_rows_semantically_parsed": 0,
        "locked_evaluation_value_rows_semantically_parsed": 0,
        "output_directory_created": False,
        "development_freeze_created": False,
        "development_runs_consumed": 0,
        "disposition": "CORRECTIVE_REPLACEMENT_RUN_PERMITTED_ONCE",
    }
    attestation = {
        "schema": "OPAL_HTE03_CTRP_AUC_CORRIGENDUM_ACCESS_ATTESTATION_V1",
        "identifier_coverage_outcome_values_parsed": False,
        "retained_calibration_values_examined": False,
        "retained_locked_evaluation_values_examined": False,
        "known_disclosures": [
            "one legacy unnormalized DEVELOPMENT value that triggered fail-closed",
            "normalized reference header and seven family-130 rows outside the retained cohort",
        ],
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(REPORT / "01_auc_source_mapping_summary.json", summary)
    write_csv(REPORT / "02_corrected_family_registry.csv", retained)
    write_csv(REPORT / "03_excluded_families.csv", excluded)
    write_json(REPORT / "04_corrected_power.json", power)
    write_json(REPORT / "05_outcome_access_attestation.json", attestation)
    write_json(REPORT / "06_failed_development_incident.json", incident)
    return summary


def report_hashes() -> dict:
    names = [
        "01_auc_source_mapping_summary.json",
        "02_corrected_family_registry.csv",
        "03_excluded_families.csv",
        "04_corrected_power.json",
        "05_outcome_access_attestation.json",
        "06_failed_development_incident.json",
    ]
    missing = [name for name in names if not (REPORT / name).is_file()]
    if missing:
        raise CorrigendumError(f"corrigendum reports missing: {missing}")
    return {name: sha256_file(REPORT / name) for name in names}


def write_freeze() -> dict:
    cfg = load_config()
    summary = json.loads(
        (REPORT / "01_auc_source_mapping_summary.json").read_text()
    )
    if summary.get("status") != "CORRECTED_NORMALIZED_AUC_SOURCE_COMPATIBLE":
        raise CorrigendumError("build compatible reports before freezing")
    hashes = report_hashes()
    record = {
        "schema": "OPAL_HTE03_CTRP_AUC_SOURCE_CORRIGENDUM_FREEZE_V1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "CORRECTIVE_SOURCE_MAPPING_FROZEN_BEFORE_REPLACEMENT_DEVELOPMENT",
        "design_freeze_sha256": sha256_file(DESIGN_FREEZE),
        "protocol_sha256": sha256_file(PROTOCOL),
        "config_sha256": sha256_file(CONFIG),
        "script_sha256": sha256_file(SCRIPT),
        "test_sha256": sha256_file(TEST),
        "normalized_auc_source_sha256": cfg["source"]["sha256"],
        "reference_code_sha256": cfg["source"]["reference_code_sha256"],
        "reference_commit": cfg["source"]["git_commit"],
        "report_hashes": hashes,
        "report_tree_sha256": sha256_obj(hashes),
        "corrected_partition_counts": cfg["corrected_partition_counts"],
        "scientific_parameters_changed": False,
        "failed_attempt_consumed_development_run": False,
        "replacement_development_runs_permitted": 1,
        "calibration_outcomes_accessed": False,
        "locked_evaluation_outcomes_accessed": False,
        "supersedes": [
            "OPAL_HTE03_CTRP_IMPLEMENTATION_FREEZE_V1",
            "OPAL_HTE03_CTRP_IMPLEMENTATION_READINESS_V1",
        ],
    }
    write_json(FREEZE, record)
    return record


def freeze_check() -> dict:
    if not FREEZE.is_file():
        return {"status": "CORRIGENDUM_FREEZE_MISSING", "current": False}
    record = json.loads(FREEZE.read_text())
    cfg = load_config()
    hashes = report_hashes()
    expected = {
        "design_freeze_sha256": sha256_file(DESIGN_FREEZE),
        "protocol_sha256": sha256_file(PROTOCOL),
        "config_sha256": sha256_file(CONFIG),
        "script_sha256": sha256_file(SCRIPT),
        "test_sha256": sha256_file(TEST),
        "normalized_auc_source_sha256": cfg["source"]["sha256"],
        "reference_code_sha256": cfg["source"]["reference_code_sha256"],
        "report_hashes": hashes,
        "report_tree_sha256": sha256_obj(hashes),
    }
    drift = [key for key, value in expected.items() if record.get(key) != value]
    return {
        "status": (
            "HTE03_CTRP_AUC_CORRIGENDUM_FREEZE_CURRENT"
            if not drift else "HTE03_CTRP_AUC_CORRIGENDUM_FREEZE_DRIFT"
        ),
        "current": not drift,
        "drift": drift,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--build", action="store_true")
    modes.add_argument("--write-freeze", action="store_true")
    modes.add_argument("--freeze-check", action="store_true")
    args = parser.parse_args()
    try:
        if args.build:
            result = build()
        elif args.write_freeze:
            result = write_freeze()
        else:
            result = freeze_check()
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    except (CorrigendumError, FileNotFoundError, KeyError, ValueError) as exc:
        print(json.dumps({
            "status": "HTE03_CTRP_AUC_CORRIGENDUM_FAIL_CLOSED",
            "error": str(exc),
        }, indent=2))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

