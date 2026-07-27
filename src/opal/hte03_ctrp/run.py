"""Governed runner for the frozen HTE03 CTRP development implementation."""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd

from opal.hte03_ctrp import development as D
from opal.hte03_ctrp import validate as V
from opal.hte_exact import engine as HTE_ENGINE


IMPL_FREEZE = (
    D.ROOT / "governance" / "OPAL_HTE03_CTRP_IMPLEMENTATION_FREEZE_V2.json"
)
IMPL_READINESS = (
    D.ROOT / "governance" / "OPAL_HTE03_CTRP_IMPLEMENTATION_READINESS_V2.json"
)
TEST_EVIDENCE = (
    D.ROOT / "governance" / "OPAL_HTE03_CTRP_IMPLEMENTATION_TEST_EVIDENCE_V2.json"
)
DEV_FREEZE = (
    D.ROOT / "governance" / "OPAL_HTE03_CTRP_DEVELOPMENT_FREEZE_V1.json"
)
SMOKE_DIR = D.ROOT / "reports" / "opal_hte03_ctrp_implementation_smoke_v2"
DEV_DIR = D.ROOT / "outputs" / "opal_hte03_ctrp_development_v1"
RUNNER = D.ROOT / "run_opal_hte03_ctrp_development.sh"
TEST = D.ROOT / "tests" / "test_hte03_ctrp_development.py"


def implementation_paths() -> list[Path]:
    package = D.ROOT / "src" / "opal" / "hte03_ctrp"
    return sorted(package.glob("*.py")) + [
        RUNNER,
        TEST,
        D.ROOT / "tests" / "test_hte03_ctrp_auc_corrigendum.py",
        D.ROOT / "design" / "hte_exact" / "correct_ctrp_auc_source.py",
        D.CORRIGENDUM_CONFIG,
        D.ROOT
        / "protocol"
        / "OPAL_HTE03_CTRP_AUC_SOURCE_MAPPING_CORRIGENDUM_V1.md",
    ]


def implementation_hashes() -> dict[str, str]:
    paths = implementation_paths()
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise D.HTE03DevelopmentError(f"implementation surface missing: {missing}")
    return {
        str(path.relative_to(D.ROOT)): D.sha256_file(path)
        for path in paths
    }


def tree_hash(path: Path) -> dict:
    files = {
        str(item.relative_to(path)): D.sha256_file(item)
        for item in sorted(path.rglob("*"))
        if item.is_file()
    } if path.is_dir() else {}
    return {"n_files": len(files), "tree_sha256": D.sha256_obj(files), "files": files}


def write_implementation_freeze() -> dict:
    D.load_frozen_contract()
    if not HTE_ENGINE.protected_unchanged():
        raise D.HTE03DevelopmentError("protected D6/Study4P history drift")
    if DEV_DIR.exists() or DEV_FREEZE.exists():
        raise D.HTE03DevelopmentError(
            "cannot create implementation freeze after development output"
        )
    record = {
        "schema": "OPAL_HTE03_CTRP_IMPLEMENTATION_FREEZE_V2",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": (
            "CORRECTED_IMPLEMENTATION_FROZEN_BEFORE_REPLACEMENT_"
            "DEVELOPMENT_OUTCOME_OPENING"
        ),
        "design_freeze_sha256": D.sha256_file(D.DESIGN_FREEZE),
        "design_readiness_sha256": D.sha256_file(D.DESIGN_READINESS),
        "auc_source_corrigendum_freeze_sha256": D.sha256_file(
            D.CORRIGENDUM_FREEZE
        ),
        "implementation_files": implementation_hashes(),
        "implementation_tree_sha256": D.sha256_obj(implementation_hashes()),
        "development_outcomes_accessed": False,
        "calibration_outcomes_accessed": False,
        "locked_evaluation_outcomes_accessed": False,
        "development_runs_permitted": 1,
        "calibration_runs_permitted": 0,
        "hte04_runs_permitted": 0,
        "supersedes_implementation_freeze": (
            "OPAL_HTE03_CTRP_IMPLEMENTATION_FREEZE_V1"
        ),
    }
    D.write_json(IMPL_FREEZE, record)
    return record


def implementation_freeze_check() -> dict:
    if not IMPL_FREEZE.is_file():
        return {
            "status": "HTE03_IMPLEMENTATION_FREEZE_MISSING",
            "freeze_current": False,
            "drift": ["implementation_freeze_missing"],
        }
    record = D.read_json(IMPL_FREEZE)
    drift = []
    try:
        D.load_frozen_contract()
    except D.HTE03DevelopmentError as exc:
        drift.append(f"design:{exc}")
    expected = implementation_hashes()
    if record.get("implementation_files") != expected:
        drift.append("implementation_files")
    if record.get("implementation_tree_sha256") != D.sha256_obj(expected):
        drift.append("implementation_tree_sha256")
    if record.get("design_freeze_sha256") != D.sha256_file(D.DESIGN_FREEZE):
        drift.append("design_freeze_sha256")
    if record.get("design_readiness_sha256") != D.sha256_file(D.DESIGN_READINESS):
        drift.append("design_readiness_sha256")
    if record.get("auc_source_corrigendum_freeze_sha256") != D.sha256_file(
        D.CORRIGENDUM_FREEZE
    ):
        drift.append("auc_source_corrigendum_freeze_sha256")
    return {
        "status": (
            "HTE03_IMPLEMENTATION_FREEZE_CURRENT"
            if not drift else "HTE03_IMPLEMENTATION_FREEZE_DRIFT"
        ),
        "freeze_current": not drift,
        "drift": drift,
    }


def run_smoke(output_dir: Path = SMOKE_DIR) -> dict:
    check = implementation_freeze_check()
    if not check["freeze_current"]:
        raise D.HTE03DevelopmentError(
            f"implementation freeze is not current: {check['drift']}"
        )
    if output_dir.exists():
        raise D.HTE03DevelopmentError(f"smoke output already exists: {output_dir}")
    cfg = D.load_frozen_contract()
    with tempfile.TemporaryDirectory(prefix="hte03_isolation_") as temporary:
        normalized, development, panel_ids = D.make_normalized_isolation_fixture(
            Path(temporary)
        )
        source_hash = D.sha256_file(normalized)
        isolated, isolation = D.load_normalized_development_auc(
            normalized, development, panel_ids
        )
        if len(isolated) != len(development) * len(panel_ids):
            raise D.HTE03DevelopmentError("synthetic isolation fixture failed")
    observables, auc_rows, panel = D.synthetic_inputs(cfg)
    result = D.fit_development(
        observables, auc_rows, panel, cfg, bootstrap_reps=20
    )
    isolation["synthetic_training_outcomes"] = True
    isolation["synthetic_training_family_count"] = len(observables)
    D.write_development_output(
        output_dir,
        result,
        auc_rows,
        isolation,
        D.SMOKE_ROLE,
        source_hash,
    )
    validation = V.validate(output_dir, D.SMOKE_ROLE)
    if validation["status"] != "HTE03_DEVELOPMENT_VALIDATION_PASS":
        raise D.HTE03DevelopmentError(
            f"implementation smoke validation failed: {validation['failed']}"
        )
    result_summary = {
        "schema": "OPAL_HTE03_CTRP_IMPLEMENTATION_SMOKE_RESULT_V2",
        "status": "HTE03_IMPLEMENTATION_SMOKE_PASS",
        "formal_evidence_eligible": False,
        "synthetic_outcomes": True,
        "outcome_isolation_sentinel_pass": True,
        "calibration_outcomes_accessed": False,
        "locked_evaluation_outcomes_accessed": False,
        "n_development_families": len(observables),
        "fixed_action": result["bundle"]["fixed_action"],
        "bootstrap_reps": 20,
        "validator_checks": validation["n_checks"],
        "validator_failed": validation["n_failed"],
    }
    D.write_json(output_dir / "reports" / "smoke_result.json", result_summary)
    return result_summary


def run_test_suites() -> dict:
    tests = [
        "tests/test_hte_exact.py",
        "tests/test_hte_public_source_audit.py",
        "tests/test_hte03_ctrp_metadata_audit.py",
        "tests/test_hte03_ctrp_design.py",
        "tests/test_hte03_ctrp_auc_corrigendum.py",
        "tests/test_hte03_ctrp_development.py",
    ]
    completed = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", *tests],
        cwd=D.ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    match = re.search(r"(\d+) passed", completed.stdout)
    passed = int(match.group(1)) if match else 0
    record = {
        "schema": "OPAL_HTE03_CTRP_IMPLEMENTATION_TEST_EVIDENCE_V2",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "PASS" if completed.returncode == 0 else "FAIL",
        "tests": tests,
        "passed": passed,
        "failed": 0 if completed.returncode == 0 else 1,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
        "implementation_tree_sha256": D.sha256_obj(implementation_hashes()),
    }
    D.write_json(TEST_EVIDENCE, record)
    if completed.returncode != 0:
        raise D.HTE03DevelopmentError(completed.stdout + completed.stderr)
    return record


def write_readiness() -> dict:
    check = implementation_freeze_check()
    if not check["freeze_current"]:
        raise D.HTE03DevelopmentError(
            f"implementation freeze is not current: {check['drift']}"
        )
    if not SMOKE_DIR.is_dir():
        raise D.HTE03DevelopmentError("canonical implementation smoke is missing")
    validation = V.validate(SMOKE_DIR, D.SMOKE_ROLE)
    if validation["status"] != "HTE03_DEVELOPMENT_VALIDATION_PASS":
        raise D.HTE03DevelopmentError("canonical implementation smoke is invalid")
    tests = run_test_suites()
    if tests["passed"] < 45:
        raise D.HTE03DevelopmentError("unexpectedly small HTE test suite")
    if not HTE_ENGINE.protected_unchanged():
        raise D.HTE03DevelopmentError("protected D6/Study4P history drift")
    record = {
        "schema": "OPAL_HTE03_CTRP_IMPLEMENTATION_READINESS_V2",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "READY_TO_RUN_HTE03_CTRP_CORRECTED_DEVELOPMENT_ONCE",
        "development_permitted": True,
        "calibration_permitted": False,
        "hte04_locked_evaluation_permitted": False,
        "development_outcomes_accessed": False,
        "calibration_outcomes_accessed": False,
        "locked_evaluation_outcomes_accessed": False,
        "protected_history_unchanged": True,
        "bindings": {
            "implementation_freeze_sha256": D.sha256_file(IMPL_FREEZE),
            "implementation_files": implementation_hashes(),
            "implementation_tree_sha256": D.sha256_obj(implementation_hashes()),
            "design_freeze_sha256": D.sha256_file(D.DESIGN_FREEZE),
            "design_readiness_sha256": D.sha256_file(D.DESIGN_READINESS),
            "auc_source_corrigendum_freeze_sha256": D.sha256_file(
                D.CORRIGENDUM_FREEZE
            ),
            "smoke_tree_sha256": tree_hash(SMOKE_DIR)["tree_sha256"],
            "test_evidence_sha256": D.sha256_file(TEST_EVIDENCE),
        },
        "test_evidence": {
            "passed": tests["passed"],
            "failed": tests["failed"],
        },
        "next_authorized_command": (
            "./run_opal_hte03_ctrp_development.sh --development"
        ),
    }
    D.write_json(IMPL_READINESS, record)
    return record


def readiness_check() -> dict:
    if DEV_FREEZE.is_file():
        freeze = D.read_json(DEV_FREEZE)
        return {
            "status": freeze.get("status"),
            "development_permitted": False,
            "calibration_permitted": bool(
                freeze.get("hte03_calibration_permitted", False)
            ),
            "hte04_locked_evaluation_permitted": False,
            "development_already_run": True,
            "drift": [],
        }
    if not IMPL_READINESS.is_file():
        return {
            "status": "HTE03_IMPLEMENTATION_READINESS_MISSING",
            "development_permitted": False,
            "calibration_permitted": False,
            "hte04_locked_evaluation_permitted": False,
            "drift": ["implementation_readiness_missing"],
        }
    record = D.read_json(IMPL_READINESS)
    current = implementation_hashes()
    expected = record.get("bindings", {})
    drift = []
    if not implementation_freeze_check()["freeze_current"]:
        drift.append("implementation_freeze")
    if expected.get("implementation_files") != current:
        drift.append("implementation_files")
    if expected.get("implementation_tree_sha256") != D.sha256_obj(current):
        drift.append("implementation_tree_sha256")
    if expected.get("design_freeze_sha256") != D.sha256_file(D.DESIGN_FREEZE):
        drift.append("design_freeze_sha256")
    if expected.get("design_readiness_sha256") != D.sha256_file(D.DESIGN_READINESS):
        drift.append("design_readiness_sha256")
    if expected.get("auc_source_corrigendum_freeze_sha256") != D.sha256_file(
        D.CORRIGENDUM_FREEZE
    ):
        drift.append("auc_source_corrigendum_freeze_sha256")
    if expected.get("smoke_tree_sha256") != tree_hash(SMOKE_DIR)["tree_sha256"]:
        drift.append("smoke_tree_sha256")
    if not TEST_EVIDENCE.is_file() or expected.get(
        "test_evidence_sha256"
    ) != D.sha256_file(TEST_EVIDENCE):
        drift.append("test_evidence_sha256")
    if not HTE_ENGINE.protected_unchanged():
        drift.append("protected_history")
    return {
        "status": (
            "READY_TO_RUN_HTE03_CTRP_CORRECTED_DEVELOPMENT_ONCE"
            if not drift else "HTE03_IMPLEMENTATION_READINESS_DRIFT"
        ),
        "development_permitted": not drift and not DEV_DIR.exists(),
        "calibration_permitted": False,
        "hte04_locked_evaluation_permitted": False,
        "development_already_run": DEV_DIR.exists(),
        "drift": drift,
    }


def run_formal_development() -> dict:
    gate = readiness_check()
    if gate["status"] != "READY_TO_RUN_HTE03_CTRP_CORRECTED_DEVELOPMENT_ONCE":
        raise D.HTE03DevelopmentError(
            f"development readiness failed: {gate['drift']}"
        )
    if not gate["development_permitted"] or DEV_DIR.exists() or DEV_FREEZE.exists():
        raise D.HTE03DevelopmentError("single HTE03 development run already consumed")
    cfg = D.load_frozen_contract()
    normalized_source = D.verify_source(cfg)
    panel, partitions, observables = D.frozen_registries()
    development_ids = set(
        partitions.loc[
            partitions["partition"].eq("DEVELOPMENT"), "family_id"
        ].astype(str)
    )
    development_observables = observables[
        observables["family_id"].astype(str).isin(development_ids)
    ].copy()
    development_observables["partition"] = "DEVELOPMENT"
    auc_rows, isolation = D.load_normalized_development_auc(
        normalized_source,
        development_ids,
        [str(row["master_cpd_id"]) for row in panel],
    )
    result = D.fit_development(
        development_observables,
        auc_rows,
        panel,
        cfg,
        bootstrap_reps=None,
    )
    DEV_DIR.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".opal_hte03_development_", dir=DEV_DIR.parent
    ) as temporary:
        temporary_output = Path(temporary) / "artifact"
        D.write_development_output(
            temporary_output,
            result,
            auc_rows,
            isolation,
            D.FORMAL_ROLE,
            D.sha256_file(normalized_source),
        )
        validation = V.validate(temporary_output, D.FORMAL_ROLE)
        if validation["status"] != "HTE03_DEVELOPMENT_VALIDATION_PASS":
            raise D.HTE03DevelopmentError(
                f"formal development validation failed: {validation['failed']}"
            )
        os.rename(temporary_output, DEV_DIR)
    output_hash = tree_hash(DEV_DIR)
    freeze = {
        "schema": "OPAL_HTE03_CTRP_DEVELOPMENT_FREEZE_V1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": (
            "FROZEN_AFTER_SINGLE_CORRECTED_HTE03_DEVELOPMENT_"
            "BEFORE_CALIBRATION"
        ),
        "development_runs_consumed": 1,
        "development_runs_remaining": 0,
        "development_outcomes_accessed": True,
        "calibration_outcomes_accessed": False,
        "locked_evaluation_outcomes_accessed": False,
        "hte03_calibration_permitted": True,
        "hte04_locked_evaluation_permitted": False,
        "output_dir": str(DEV_DIR),
        "output_tree_sha256": output_hash["tree_sha256"],
        "output_files": output_hash["files"],
        "implementation_readiness_sha256": D.sha256_file(IMPL_READINESS),
        "implementation_tree_sha256": D.sha256_obj(implementation_hashes()),
        "design_freeze_sha256": D.sha256_file(D.DESIGN_FREEZE),
        "normalized_auc_source_sha256": D.sha256_file(normalized_source),
        "auc_source_corrigendum_freeze_sha256": D.sha256_file(
            D.CORRIGENDUM_FREEZE
        ),
        "fixed_action": result["bundle"]["fixed_action"],
        "n_development_families": len(result["family_ids"]),
        "bootstrap_family_reps": result["bundle"]["bootstrap_family_reps"],
        "next_authorized_step": (
            "implement and freeze the HTE03 CALIBRATION-only assignment and "
            "threshold-selection pipeline; do not access LOCKED_EVALUATION outcomes"
        ),
    }
    D.write_json(DEV_FREEZE, freeze)
    return freeze


def main() -> int:
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--write-implementation-freeze", action="store_true")
    modes.add_argument("--implementation-freeze-check", action="store_true")
    modes.add_argument("--smoke-only", action="store_true")
    modes.add_argument("--write-readiness", action="store_true")
    modes.add_argument("--readiness", action="store_true")
    modes.add_argument("--development", action="store_true")
    modes.add_argument("--validate-only", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    try:
        if args.write_implementation_freeze:
            result = write_implementation_freeze()
        elif args.implementation_freeze_check:
            result = implementation_freeze_check()
        elif args.smoke_only:
            result = run_smoke(args.output_dir or SMOKE_DIR)
        elif args.write_readiness:
            result = write_readiness()
        elif args.readiness:
            result = readiness_check()
        elif args.development:
            result = run_formal_development()
        else:
            target = args.output_dir
            if target is None:
                raise D.HTE03DevelopmentError(
                    "--validate-only requires --output-dir"
                )
            result = V.validate(target)
        print(json.dumps(result, indent=2, sort_keys=True, default=D._json_default))
        return 0
    except (
        D.HTE03DevelopmentError,
        FileNotFoundError,
        KeyError,
        ValueError,
    ) as exc:
        print(json.dumps({
            "status": "HTE03_DEVELOPMENT_FAIL_CLOSED",
            "development_permitted": False,
            "calibration_permitted": False,
            "hte04_locked_evaluation_permitted": False,
            "error": str(exc),
        }, indent=2))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
