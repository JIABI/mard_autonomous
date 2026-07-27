"""Governed runner for HTE04 assignment freeze and one-time evaluation."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from opal.hte03_ctrp import development as D
from opal.hte04_ctrp import evaluation as E
from opal.hte04_ctrp import validate as V
from opal.hte_exact import engine as HTE_ENGINE


PROTOCOL = (
    D.ROOT / "protocol" / "OPAL_HTE04_CTRP_LOCKED_EVALUATION_IMPLEMENTATION_PROTOCOL_V1.md"
)
RUNNER = D.ROOT / "run_opal_hte04_ctrp.sh"
TEST = D.ROOT / "tests" / "test_hte04_ctrp.py"
IMPL_FREEZE = D.ROOT / "governance" / "OPAL_HTE04_CTRP_IMPLEMENTATION_FREEZE_V1.json"
TEST_EVIDENCE = D.ROOT / "governance" / "OPAL_HTE04_CTRP_TEST_EVIDENCE_V1.json"
READINESS = D.ROOT / "governance" / "OPAL_HTE04_CTRP_READINESS_V1.json"
ASSIGNMENT_FREEZE = (
    D.ROOT / "governance" / "OPAL_HTE04_CTRP_ASSIGNMENT_FREEZE_V1.json"
)
FINAL_SEAL = (
    D.ROOT / "governance" / "OPAL_HTE04_CTRP_INDEPENDENT_EVALUATION_SEAL_V1.json"
)
SMOKE_DIR = D.ROOT / "reports" / "opal_hte04_ctrp_smoke_v1"
ASSIGNMENT_DIR = D.ROOT / "outputs" / "opal_hte04_ctrp_assignment_v1"
EVALUATION_DIR = (
    D.ROOT / "outputs" / "opal_hte04_ctrp_independent_evaluation_v1"
)


def source_path() -> Path:
    relative = D.read_json(D.CORRIGENDUM_CONFIG)["source"]["local_path"]
    return D.ROOT / relative


def implementation_paths() -> list[Path]:
    package = D.ROOT / "src" / "opal" / "hte04_ctrp"
    return [
        package / "__init__.py", package / "evaluation.py",
        package / "validate.py", package / "run.py",
        RUNNER, TEST, PROTOCOL,
    ]


def implementation_hashes() -> dict[str, str]:
    missing = [str(path) for path in implementation_paths() if not path.is_file()]
    if missing:
        raise D.HTE03DevelopmentError(
            f"HTE04 implementation surface missing: {missing}"
        )
    return {
        str(path.relative_to(D.ROOT)): D.sha256_file(path)
        for path in implementation_paths()
    }


def tree_hash(path: Path) -> dict:
    files = {
        str(item.relative_to(path)): D.sha256_file(item)
        for item in sorted(path.rglob("*")) if item.is_file()
    } if path.is_dir() else {}
    return {
        "n_files": len(files), "files": files,
        "tree_sha256": D.sha256_obj(files),
    }


def write_implementation_freeze() -> dict:
    E.verify_calibration_freeze()
    if ASSIGNMENT_DIR.exists() or ASSIGNMENT_FREEZE.exists():
        raise D.HTE03DevelopmentError(
            "cannot freeze HTE04 implementation after real assignment freeze"
        )
    if EVALUATION_DIR.exists() or FINAL_SEAL.exists():
        raise D.HTE03DevelopmentError("HTE04 evaluation already exists")
    if not HTE_ENGINE.protected_unchanged():
        raise D.HTE03DevelopmentError("protected D6/Study4P history drift")
    record = {
        "schema": "OPAL_HTE04_CTRP_IMPLEMENTATION_FREEZE_V1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "HTE04_IMPLEMENTATION_FROZEN_BEFORE_LOCKED_OUTCOME_ACCESS",
        "implementation_files": implementation_hashes(),
        "implementation_tree_sha256": D.sha256_obj(implementation_hashes()),
        "protocol_sha256": D.sha256_file(PROTOCOL),
        "calibration_freeze_sha256": D.sha256_file(E.CAL_FREEZE),
        "calibrated_bundle_sha256": D.sha256_file(E.CAL_BUNDLE),
        "development_bundle_sha256": D.sha256_file(E.C.DEV_BUNDLE),
        "normalized_auc_source_sha256": D.sha256_file(source_path()),
        "locked_evaluation_outcomes_accessed": False,
        "assignment_freezes_permitted": 1,
        "independent_evaluation_runs_permitted": 0,
    }
    D.write_json(IMPL_FREEZE, record)
    return record


def implementation_freeze_check() -> dict:
    if not IMPL_FREEZE.is_file():
        return {
            "status": "HTE04_IMPLEMENTATION_FREEZE_MISSING",
            "freeze_current": False, "drift": ["implementation_freeze_missing"],
        }
    record = D.read_json(IMPL_FREEZE)
    drift = []
    try:
        E.verify_calibration_freeze()
    except D.HTE03DevelopmentError as exc:
        drift.append(f"calibration:{exc}")
    expected = implementation_hashes()
    bindings = {
        "implementation_files": expected,
        "implementation_tree_sha256": D.sha256_obj(expected),
        "protocol_sha256": D.sha256_file(PROTOCOL),
        "calibration_freeze_sha256": D.sha256_file(E.CAL_FREEZE),
        "calibrated_bundle_sha256": D.sha256_file(E.CAL_BUNDLE),
        "development_bundle_sha256": D.sha256_file(E.C.DEV_BUNDLE),
        "normalized_auc_source_sha256": D.sha256_file(source_path()),
    }
    for key, expected_value in bindings.items():
        if record.get(key) != expected_value:
            drift.append(key)
    return {
        "status": (
            "HTE04_IMPLEMENTATION_FREEZE_CURRENT"
            if not drift else "HTE04_IMPLEMENTATION_FREEZE_DRIFT"
        ),
        "freeze_current": not drift, "drift": drift,
    }


def _real_assignments() -> tuple[list[dict], dict, dict]:
    cfg = D.load_frozen_contract()
    calibrated, development = E.load_calibrated_bundle()
    assignments = E.build_locked_assignments(
        E.locked_observables(), development, calibrated, cfg
    )
    return assignments, calibrated, development


def run_smoke() -> dict:
    check = implementation_freeze_check()
    if not check["freeze_current"]:
        raise D.HTE03DevelopmentError(
            f"implementation freeze drift: {check['drift']}"
        )
    if SMOKE_DIR.exists():
        raise D.HTE03DevelopmentError(f"smoke output exists: {SMOKE_DIR}")
    assignments, calibrated, development = _real_assignments()
    cfg = D.load_frozen_contract()
    with tempfile.TemporaryDirectory(prefix="hte04_smoke_") as temporary:
        temp = Path(temporary)
        assignment_dir = temp / "assignment"
        frozen = E.write_assignment_freeze(
            assignment_dir, assignments, calibrated
        )
        source = temp / "synthetic_locked_auc.tsv"
        E.make_synthetic_locked_source(
            source,
            [row["family_id"] for row in assignments],
            [str(row["master_cpd_id"]) for row in development["panel"]],
        )
        join_ns = time.time_ns()
        auc, isolation = E.load_locked_auc(
            source,
            {row["family_id"] for row in assignments},
            [str(row["master_cpd_id"]) for row in development["panel"]],
        )
        evaluation = E.evaluate_locked(assignments, auc, development, cfg)
        E.write_evaluation_output(
            SMOKE_DIR, assignments, auc, isolation, evaluation,
            frozen["seal"], join_ns, D.sha256_file(source), E.SMOKE_ROLE,
        )
        # Keep the synthetic assignment alongside the smoke for validation.
        smoke_assignment = SMOKE_DIR / "assignment"
        smoke_assignment.mkdir()
        for sub in ["raw", "reports"]:
            (smoke_assignment / sub).mkdir()
            for item in (assignment_dir / sub).iterdir():
                (smoke_assignment / sub / item.name).write_bytes(item.read_bytes())
    validation = V.validate_evaluation(
        SMOKE_DIR, SMOKE_DIR / "assignment", E.SMOKE_ROLE
    )
    D.write_json(SMOKE_DIR / "reports" / "validation_report.json", validation)
    if validation["n_failed"]:
        raise D.HTE03DevelopmentError(
            f"HTE04 smoke validation failed: {validation['failed']}"
        )
    return {
        "status": "HTE04_LOCKED_EVALUATION_SMOKE_PASS",
        "formal_evidence_eligible": False,
        "n_locked_families": len(assignments),
        "active_count": sum(bool(row["active"]) for row in assignments),
        "locked_outcome_isolation_sentinel_pass": True,
        "validator_checks": validation["n_checks"],
        "validator_failed": validation["n_failed"],
    }


def write_test_evidence() -> dict:
    command = [
        sys.executable, "-m", "pytest", "-q",
        "tests/test_hte_exact.py",
        "tests/test_hte_public_source_audit.py",
        "tests/test_hte03_ctrp_metadata_audit.py",
        "tests/test_hte03_ctrp_design.py",
        "tests/test_hte03_ctrp_auc_corrigendum.py",
        "tests/test_hte03_ctrp_development.py",
        "tests/test_hte03_ctrp_calibration.py",
        "tests/test_hte04_ctrp.py",
    ]
    result = subprocess.run(
        command, cwd=D.ROOT, text=True, capture_output=True, check=False
    )
    if result.returncode:
        raise D.HTE03DevelopmentError(
            f"HTE04 regression tests failed:\n{result.stdout}\n{result.stderr}"
        )
    import re
    match = re.search(r"(\d+) passed", result.stdout)
    passed = int(match.group(1)) if match else 0
    if passed < 90:
        raise D.HTE03DevelopmentError(
            f"unexpectedly small HTE04 test evidence: {passed}"
        )
    record = {
        "schema": "OPAL_HTE04_CTRP_TEST_EVIDENCE_V1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "passed": passed, "failed": 0,
        "implementation_tree_sha256": D.sha256_obj(implementation_hashes()),
        "stdout_sha256": D.sha256_obj(result.stdout),
    }
    D.write_json(TEST_EVIDENCE, record)
    return record


def write_assignment_readiness() -> dict:
    check = implementation_freeze_check()
    if not check["freeze_current"]:
        raise D.HTE03DevelopmentError(
            f"implementation freeze drift: {check['drift']}"
        )
    if not SMOKE_DIR.is_dir():
        raise D.HTE03DevelopmentError("canonical HTE04 smoke missing")
    smoke_validation = V.validate_evaluation(
        SMOKE_DIR, SMOKE_DIR / "assignment", E.SMOKE_ROLE
    )
    if smoke_validation["n_failed"]:
        raise D.HTE03DevelopmentError("canonical HTE04 smoke is invalid")
    evidence = write_test_evidence()
    record = {
        "schema": "OPAL_HTE04_CTRP_READINESS_V1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "READY_TO_FREEZE_HTE04_CTRP_ASSIGNMENTS",
        "assignment_freeze_permitted": True,
        "independent_evaluation_permitted": False,
        "locked_evaluation_outcomes_accessed": False,
        "next_authorized_command": "./run_opal_hte04_ctrp.sh --freeze-assignments",
        "bindings": {
            "implementation_freeze_sha256": D.sha256_file(IMPL_FREEZE),
            "implementation_tree_sha256": D.sha256_obj(implementation_hashes()),
            "calibration_freeze_sha256": D.sha256_file(E.CAL_FREEZE),
            "calibrated_bundle_sha256": D.sha256_file(E.CAL_BUNDLE),
            "smoke_tree_sha256": tree_hash(SMOKE_DIR)["tree_sha256"],
            "test_evidence_sha256": D.sha256_file(TEST_EVIDENCE),
        },
        "test_evidence": {"passed": evidence["passed"], "failed": 0},
    }
    D.write_json(READINESS, record)
    return record


def readiness_check() -> dict:
    drift = []
    check = implementation_freeze_check()
    if not check["freeze_current"]:
        drift.extend(check["drift"])
    if not READINESS.is_file():
        drift.append("readiness_missing")
    else:
        record = D.read_json(READINESS)
        expected = {
            "implementation_freeze_sha256": D.sha256_file(IMPL_FREEZE),
            "implementation_tree_sha256": D.sha256_obj(implementation_hashes()),
            "calibration_freeze_sha256": D.sha256_file(E.CAL_FREEZE),
            "calibrated_bundle_sha256": D.sha256_file(E.CAL_BUNDLE),
            "smoke_tree_sha256": tree_hash(SMOKE_DIR)["tree_sha256"],
            "test_evidence_sha256": D.sha256_file(TEST_EVIDENCE),
        }
        for key, value in expected.items():
            if record.get("bindings", {}).get(key) != value:
                drift.append(key)
    assignment = assignment_freeze_check()
    if assignment["assignment_frozen"]:
        drift.extend(assignment["drift"])
        status = (
            "READY_TO_RUN_HTE04_CTRP_INDEPENDENT_EVALUATION_ONCE"
            if not drift and not FINAL_SEAL.exists() and not EVALUATION_DIR.exists()
            else "HTE04_NOT_READY"
        )
        return {
            "status": status,
            "assignment_frozen": True,
            "assignment_freeze_permitted": False,
            "independent_evaluation_permitted": status.startswith("READY_"),
            "locked_evaluation_outcomes_accessed": FINAL_SEAL.exists(),
            "drift": drift,
            "next_authorized_command": (
                "./run_opal_hte04_ctrp.sh --independent-evaluation"
                if status.startswith("READY_") else None
            ),
        }
    status = "READY_TO_FREEZE_HTE04_CTRP_ASSIGNMENTS" if not drift else "HTE04_NOT_READY"
    return {
        "status": status,
        "assignment_frozen": False,
        "assignment_freeze_permitted": status.startswith("READY_"),
        "independent_evaluation_permitted": False,
        "locked_evaluation_outcomes_accessed": False,
        "drift": drift,
        "next_authorized_command": (
            "./run_opal_hte04_ctrp.sh --freeze-assignments"
            if status.startswith("READY_") else None
        ),
    }


def freeze_assignments() -> dict:
    ready = readiness_check()
    if ready["status"] != "READY_TO_FREEZE_HTE04_CTRP_ASSIGNMENTS":
        raise D.HTE03DevelopmentError(f"assignment gate failed: {ready}")
    if ASSIGNMENT_DIR.exists() or ASSIGNMENT_FREEZE.exists():
        raise D.HTE03DevelopmentError("real HTE04 assignments already frozen")
    assignments, calibrated, _ = _real_assignments()
    artifacts = E.write_assignment_freeze(
        ASSIGNMENT_DIR, assignments, calibrated
    )
    validation = V.validate_assignment(ASSIGNMENT_DIR)
    D.write_json(
        ASSIGNMENT_DIR / "reports" / "validation_report.json", validation
    )
    if validation["n_failed"]:
        raise D.HTE03DevelopmentError(
            f"real HTE04 assignment validation failed: {validation['failed']}"
        )
    tree = tree_hash(ASSIGNMENT_DIR)
    record = {
        "schema": "OPAL_HTE04_CTRP_ASSIGNMENT_FREEZE_V1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "FROZEN_HTE04_ASSIGNMENTS_BEFORE_LOCKED_OUTCOME_ACCESS",
        "n_locked_families": len(assignments),
        "active_count": artifacts["summary"]["active_count"],
        "fallback_count": artifacts["summary"]["fallback_count"],
        "selected_tau": calibrated["selected_tau"],
        "assignment_sha256": artifacts["seal"]["assignment_sha256"],
        "assignment_output_tree_sha256": tree["tree_sha256"],
        "assignment_output_files": tree["files"],
        "implementation_readiness_sha256": D.sha256_file(READINESS),
        "implementation_tree_sha256": D.sha256_obj(implementation_hashes()),
        "calibration_freeze_sha256": D.sha256_file(E.CAL_FREEZE),
        "calibrated_bundle_sha256": D.sha256_file(E.CAL_BUNDLE),
        "normalized_auc_source_sha256": D.sha256_file(source_path()),
        "locked_evaluation_outcomes_accessed": False,
        "independent_evaluation_runs_permitted": 1,
        "independent_evaluation_runs_consumed": 0,
        "next_authorized_step": (
            "run the one-time HTE04 locked measured-outcome evaluation"
        ),
    }
    D.write_json(ASSIGNMENT_FREEZE, record)
    return record


def assignment_freeze_check() -> dict:
    if not ASSIGNMENT_FREEZE.is_file():
        return {
            "status": "HTE04_ASSIGNMENT_NOT_FROZEN",
            "assignment_frozen": False, "drift": [],
        }
    record = D.read_json(ASSIGNMENT_FREEZE)
    drift = []
    if not ASSIGNMENT_DIR.is_dir():
        drift.append("assignment_output_missing")
    else:
        tree = tree_hash(ASSIGNMENT_DIR)
        if tree["tree_sha256"] != record.get("assignment_output_tree_sha256"):
            drift.append("assignment_output_tree_sha256")
        if tree["files"] != record.get("assignment_output_files"):
            drift.append("assignment_output_files")
        validation = V.validate_assignment(ASSIGNMENT_DIR)
        if validation["n_failed"]:
            drift.append("assignment_validation")
    bindings = {
        "implementation_readiness_sha256": D.sha256_file(READINESS),
        "implementation_tree_sha256": D.sha256_obj(implementation_hashes()),
        "calibration_freeze_sha256": D.sha256_file(E.CAL_FREEZE),
        "calibrated_bundle_sha256": D.sha256_file(E.CAL_BUNDLE),
        "normalized_auc_source_sha256": D.sha256_file(source_path()),
    }
    for key, value in bindings.items():
        if record.get(key) != value:
            drift.append(key)
    return {
        "status": (
            "HTE04_ASSIGNMENT_FREEZE_CURRENT"
            if not drift else "HTE04_ASSIGNMENT_FREEZE_DRIFT"
        ),
        "assignment_frozen": True, "drift": drift,
    }


def run_independent_evaluation() -> dict:
    ready = readiness_check()
    if ready["status"] != "READY_TO_RUN_HTE04_CTRP_INDEPENDENT_EVALUATION_ONCE":
        raise D.HTE03DevelopmentError(f"evaluation gate failed: {ready}")
    if EVALUATION_DIR.exists() or FINAL_SEAL.exists():
        raise D.HTE03DevelopmentError("HTE04 evaluation already consumed")
    assignment_path = (
        ASSIGNMENT_DIR / "raw" / "locked_policy_assignment_preoutcome.csv"
    )
    import csv
    with assignment_path.open(newline="") as handle:
        assignments = list(csv.DictReader(handle))
    seal = D.read_json(
        ASSIGNMENT_DIR / "reports" / "preoutcome_assignment_seal.json"
    )
    calibrated, development = E.load_calibrated_bundle()
    cfg = D.load_frozen_contract()
    panel = [str(row["master_cpd_id"]) for row in development["panel"]]
    join_ns = time.time_ns()
    auc, isolation = E.load_locked_auc(
        source_path(), {row["family_id"] for row in assignments}, panel
    )
    evaluation = E.evaluate_locked(assignments, auc, development, cfg)
    E.write_evaluation_output(
        EVALUATION_DIR, assignments, auc, isolation, evaluation, seal,
        join_ns, D.sha256_file(source_path()), E.EVALUATION_ROLE,
    )
    validation = V.validate_evaluation(
        EVALUATION_DIR, ASSIGNMENT_DIR, E.EVALUATION_ROLE
    )
    D.write_json(
        EVALUATION_DIR / "reports" / "validation_report.json", validation
    )
    tree = tree_hash(EVALUATION_DIR)
    final = {
        "schema": "OPAL_HTE04_CTRP_INDEPENDENT_EVALUATION_SEAL_V1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": (
            "FROZEN_AFTER_SINGLE_HTE04_INDEPENDENT_EVALUATION"
            if not validation["n_failed"]
            else "FROZEN_FAILED_VALIDATION_AFTER_LOCKED_OUTCOME_ACCESS"
        ),
        "primary_status": evaluation["summary"]["primary_status"],
        "locked_evaluation_outcomes_accessed": True,
        "independent_evaluation_runs_consumed": 1,
        "independent_evaluation_runs_remaining": 0,
        "assignment_freeze_sha256": D.sha256_file(ASSIGNMENT_FREEZE),
        "assignment_sha256": seal["assignment_sha256"],
        "output_dir": str(EVALUATION_DIR),
        "output_tree_sha256": tree["tree_sha256"],
        "output_files": tree["files"],
        "validation_status": validation["status"],
        "validation_failed": validation["failed"],
        "selected_tau": calibrated["selected_tau"],
        "n_locked_families": len(assignments),
        "next_authorized_step": (
            "freeze results and integrate HTE04 into the manuscript without rerun"
        ),
    }
    D.write_json(FINAL_SEAL, final)
    if validation["n_failed"]:
        raise D.HTE03DevelopmentError(
            f"locked evaluation validation failed: {validation['failed']}"
        )
    return final


def main() -> int:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write-implementation-freeze", action="store_true")
    group.add_argument("--implementation-freeze-check", action="store_true")
    group.add_argument("--smoke-only", action="store_true")
    group.add_argument("--write-readiness", action="store_true")
    group.add_argument("--readiness", action="store_true")
    group.add_argument("--freeze-assignments", action="store_true")
    group.add_argument("--assignment-freeze-check", action="store_true")
    group.add_argument("--independent-evaluation", action="store_true")
    group.add_argument("--validate-assignment", action="store_true")
    group.add_argument("--validate-evaluation", action="store_true")
    args = parser.parse_args()
    if args.write_implementation_freeze:
        result = write_implementation_freeze()
    elif args.implementation_freeze_check:
        result = implementation_freeze_check()
    elif args.smoke_only:
        result = run_smoke()
    elif args.write_readiness:
        result = write_assignment_readiness()
    elif args.readiness:
        result = readiness_check()
    elif args.freeze_assignments:
        result = freeze_assignments()
    elif args.assignment_freeze_check:
        result = assignment_freeze_check()
    elif args.independent_evaluation:
        result = run_independent_evaluation()
    elif args.validate_assignment:
        result = V.validate_assignment(ASSIGNMENT_DIR)
    else:
        result = V.validate_evaluation(
            EVALUATION_DIR, ASSIGNMENT_DIR, E.EVALUATION_ROLE
        )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
