"""Governed one-time HTE03 calibration runner."""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from opal.hte03_ctrp_calibration import calibration as C
from opal.hte03_ctrp import development as D
from opal.hte03_ctrp_calibration import validate_calibration as V
from opal.hte_exact import engine as HTE_ENGINE


PROTOCOL = (
    D.ROOT / "protocol" / "OPAL_HTE03_CTRP_CALIBRATION_IMPLEMENTATION_PROTOCOL_V1.md"
)
RUNNER = D.ROOT / "run_opal_hte03_ctrp_calibration.sh"
TEST = D.ROOT / "tests" / "test_hte03_ctrp_calibration.py"
IMPL_FREEZE = (
    D.ROOT / "governance" / "OPAL_HTE03_CTRP_CALIBRATION_IMPLEMENTATION_FREEZE_V1.json"
)
READINESS = (
    D.ROOT / "governance" / "OPAL_HTE03_CTRP_CALIBRATION_READINESS_V1.json"
)
TEST_EVIDENCE = (
    D.ROOT / "governance" / "OPAL_HTE03_CTRP_CALIBRATION_TEST_EVIDENCE_V1.json"
)
CALIBRATION_FREEZE = (
    D.ROOT / "governance" / "OPAL_HTE03_CTRP_CALIBRATION_FREEZE_V1.json"
)
SMOKE_DIR = D.ROOT / "reports" / "opal_hte03_ctrp_calibration_smoke_v2"
OUTPUT_DIR = D.ROOT / "outputs" / "opal_hte03_ctrp_calibration_v1"


def implementation_paths() -> list[Path]:
    return [
        D.ROOT / "src" / "opal" / "hte03_ctrp_calibration" / "__init__.py",
        D.ROOT / "src" / "opal" / "hte03_ctrp_calibration" / "calibration.py",
        D.ROOT / "src" / "opal" / "hte03_ctrp_calibration" / "validate_calibration.py",
        Path(__file__),
        RUNNER,
        TEST,
        PROTOCOL,
    ]


def implementation_hashes() -> dict[str, str]:
    missing = [str(path) for path in implementation_paths() if not path.is_file()]
    if missing:
        raise D.HTE03DevelopmentError(
            f"calibration implementation surface missing: {missing}"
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
        "n_files": len(files),
        "tree_sha256": D.sha256_obj(files),
        "files": files,
    }


def write_implementation_freeze() -> dict:
    C.verify_development_freeze()
    D.load_frozen_contract()
    if OUTPUT_DIR.exists() or CALIBRATION_FREEZE.exists():
        raise D.HTE03DevelopmentError(
            "cannot freeze calibration implementation after calibration output"
        )
    if not HTE_ENGINE.protected_unchanged():
        raise D.HTE03DevelopmentError("protected D6/Study4P history drift")
    record = {
        "schema": "OPAL_HTE03_CTRP_CALIBRATION_IMPLEMENTATION_FREEZE_V1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "CALIBRATION_IMPLEMENTATION_FROZEN_BEFORE_OUTCOME_ACCESS",
        "implementation_files": implementation_hashes(),
        "implementation_tree_sha256": D.sha256_obj(implementation_hashes()),
        "protocol_sha256": D.sha256_file(PROTOCOL),
        "development_freeze_sha256": D.sha256_file(C.DEV_FREEZE),
        "development_bundle_sha256": D.sha256_file(C.DEV_BUNDLE),
        "auc_source_corrigendum_freeze_sha256": D.sha256_file(
            D.CORRIGENDUM_FREEZE
        ),
        "calibration_outcomes_accessed": False,
        "locked_evaluation_outcomes_accessed": False,
        "calibration_runs_permitted": 1,
        "hte04_runs_permitted": 0,
    }
    D.write_json(IMPL_FREEZE, record)
    return record


def implementation_freeze_check() -> dict:
    if not IMPL_FREEZE.is_file():
        return {
            "status": "HTE03_CALIBRATION_IMPLEMENTATION_FREEZE_MISSING",
            "freeze_current": False,
            "drift": ["implementation_freeze_missing"],
        }
    record = D.read_json(IMPL_FREEZE)
    drift = []
    try:
        C.verify_development_freeze()
        D.load_frozen_contract()
    except D.HTE03DevelopmentError as exc:
        drift.append(f"upstream:{exc}")
    expected = implementation_hashes()
    if record.get("implementation_files") != expected:
        drift.append("implementation_files")
    if record.get("implementation_tree_sha256") != D.sha256_obj(expected):
        drift.append("implementation_tree_sha256")
    if record.get("protocol_sha256") != D.sha256_file(PROTOCOL):
        drift.append("protocol_sha256")
    if record.get("development_freeze_sha256") != D.sha256_file(C.DEV_FREEZE):
        drift.append("development_freeze_sha256")
    if record.get("development_bundle_sha256") != D.sha256_file(C.DEV_BUNDLE):
        drift.append("development_bundle_sha256")
    if record.get("auc_source_corrigendum_freeze_sha256") != D.sha256_file(
        D.CORRIGENDUM_FREEZE
    ):
        drift.append("auc_source_corrigendum_freeze_sha256")
    return {
        "status": (
            "HTE03_CALIBRATION_IMPLEMENTATION_FREEZE_CURRENT"
            if not drift else "HTE03_CALIBRATION_IMPLEMENTATION_FREEZE_DRIFT"
        ),
        "freeze_current": not drift,
        "drift": drift,
    }


def run_core(output_dir: Path, normalized_source: Path, role: str) -> dict:
    if output_dir.exists():
        raise D.HTE03DevelopmentError(f"calibration output already exists: {output_dir}")
    cfg = D.load_frozen_contract()
    bundle = C.load_development_bundle()
    observables = C.calibration_observables()
    assignments = C.assign_observables(observables, bundle, cfg)
    seal = C.write_preoutcome_assignment(output_dir, assignments, bundle)
    outcome_join_started_ns = time.time_ns()
    family_ids = {row["family_id"] for row in assignments}
    panel_ids = [
        str(row["master_cpd_id"]) for row in bundle["panel"]
    ]
    auc_rows, isolation = C.load_calibration_auc(
        normalized_source, family_ids, panel_ids
    )
    evaluation = C.evaluate_calibration(
        assignments, auc_rows, bundle, cfg
    )
    manifest = C.write_calibration_output(
        output_dir,
        assignments,
        auc_rows,
        isolation,
        evaluation,
        seal,
        role,
        outcome_join_started_ns,
        D.sha256_file(normalized_source),
    )
    validation = V.validate(output_dir, role)
    if validation["status"] != "HTE03_CALIBRATION_VALIDATION_PASS":
        raise D.HTE03DevelopmentError(
            f"calibration validation failed: {validation['failed']}"
        )
    return {
        "manifest": manifest,
        "summary": evaluation["summary"],
        "validation": validation,
    }


def run_smoke() -> dict:
    check = implementation_freeze_check()
    if not check["freeze_current"]:
        raise D.HTE03DevelopmentError(
            f"calibration implementation freeze drift: {check['drift']}"
        )
    observables = C.calibration_observables()
    bundle = C.load_development_bundle()
    with tempfile.TemporaryDirectory(prefix="hte03_calibration_source_") as tmp:
        source = Path(tmp) / "synthetic_normalized_auc.tsv"
        C.make_synthetic_calibration_source(
            source,
            observables["family_id"].astype(str).tolist(),
            [str(row["master_cpd_id"]) for row in bundle["panel"]],
        )
        result = run_core(SMOKE_DIR, source, C.SMOKE_ROLE)
    smoke = {
        "schema": "OPAL_HTE03_CTRP_CALIBRATION_SMOKE_RESULT_V1",
        "status": "HTE03_CALIBRATION_SMOKE_PASS",
        "formal_evidence_eligible": False,
        "synthetic_calibration_outcomes": True,
        "outcome_isolation_sentinel_pass": True,
        "n_calibration_families": 244,
        "selected_tau": result["summary"]["selected_tau"],
        "always_fallback": result["summary"]["always_fallback"],
        "validator_checks": result["validation"]["n_checks"],
        "validator_failed": result["validation"]["n_failed"],
        "locked_evaluation_outcomes_accessed": False,
    }
    D.write_json(SMOKE_DIR / "reports" / "smoke_result.json", smoke)
    return smoke


def run_tests() -> dict:
    tests = [
        "tests/test_hte_exact.py",
        "tests/test_hte_public_source_audit.py",
        "tests/test_hte03_ctrp_metadata_audit.py",
        "tests/test_hte03_ctrp_design.py",
        "tests/test_hte03_ctrp_auc_corrigendum.py",
        "tests/test_hte03_ctrp_development.py",
        "tests/test_hte03_ctrp_calibration.py",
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
        "schema": "OPAL_HTE03_CTRP_CALIBRATION_TEST_EVIDENCE_V1",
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
            f"calibration implementation freeze drift: {check['drift']}"
        )
    if not SMOKE_DIR.is_dir():
        raise D.HTE03DevelopmentError("canonical calibration smoke missing")
    validation = V.validate(SMOKE_DIR, C.SMOKE_ROLE)
    if validation["status"] != "HTE03_CALIBRATION_VALIDATION_PASS":
        raise D.HTE03DevelopmentError("canonical calibration smoke invalid")
    tests = run_tests()
    if tests["passed"] < 60:
        raise D.HTE03DevelopmentError("unexpected calibration test count")
    record = {
        "schema": "OPAL_HTE03_CTRP_CALIBRATION_READINESS_V1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "READY_TO_RUN_HTE03_CTRP_CALIBRATION_ONCE",
        "calibration_permitted": True,
        "hte04_locked_evaluation_permitted": False,
        "calibration_outcomes_accessed": False,
        "locked_evaluation_outcomes_accessed": False,
        "bindings": {
            "implementation_freeze_sha256": D.sha256_file(IMPL_FREEZE),
            "implementation_files": implementation_hashes(),
            "implementation_tree_sha256": D.sha256_obj(implementation_hashes()),
            "development_freeze_sha256": D.sha256_file(C.DEV_FREEZE),
            "development_bundle_sha256": D.sha256_file(C.DEV_BUNDLE),
            "smoke_tree_sha256": tree_hash(SMOKE_DIR)["tree_sha256"],
            "test_evidence_sha256": D.sha256_file(TEST_EVIDENCE),
        },
        "test_evidence": {
            "passed": tests["passed"],
            "failed": tests["failed"],
        },
        "next_authorized_command": (
            "./run_opal_hte03_ctrp_calibration.sh --calibration"
        ),
    }
    D.write_json(READINESS, record)
    return record


def readiness_check() -> dict:
    if CALIBRATION_FREEZE.is_file():
        freeze = D.read_json(CALIBRATION_FREEZE)
        return {
            "status": freeze["status"],
            "calibration_permitted": False,
            "hte04_assignment_freeze_permitted": bool(
                freeze.get("hte04_assignment_freeze_permitted", False)
            ),
            "hte04_locked_evaluation_permitted": False,
            "calibration_already_run": True,
            "drift": [],
        }
    if not READINESS.is_file():
        return {
            "status": "HTE03_CALIBRATION_READINESS_MISSING",
            "calibration_permitted": False,
            "hte04_locked_evaluation_permitted": False,
            "drift": ["readiness_missing"],
        }
    record = D.read_json(READINESS)
    current = implementation_hashes()
    binding = record["bindings"]
    drift = []
    if not implementation_freeze_check()["freeze_current"]:
        drift.append("implementation_freeze")
    if binding.get("implementation_files") != current:
        drift.append("implementation_files")
    if binding.get("implementation_tree_sha256") != D.sha256_obj(current):
        drift.append("implementation_tree_sha256")
    if binding.get("development_freeze_sha256") != D.sha256_file(C.DEV_FREEZE):
        drift.append("development_freeze_sha256")
    if binding.get("development_bundle_sha256") != D.sha256_file(C.DEV_BUNDLE):
        drift.append("development_bundle_sha256")
    if binding.get("smoke_tree_sha256") != tree_hash(SMOKE_DIR)["tree_sha256"]:
        drift.append("smoke_tree_sha256")
    if not TEST_EVIDENCE.is_file() or binding.get(
        "test_evidence_sha256"
    ) != D.sha256_file(TEST_EVIDENCE):
        drift.append("test_evidence_sha256")
    return {
        "status": (
            "READY_TO_RUN_HTE03_CTRP_CALIBRATION_ONCE"
            if not drift else "HTE03_CALIBRATION_READINESS_DRIFT"
        ),
        "calibration_permitted": not drift and not OUTPUT_DIR.exists(),
        "hte04_locked_evaluation_permitted": False,
        "calibration_already_run": OUTPUT_DIR.exists(),
        "drift": drift,
    }


def run_calibration() -> dict:
    gate = readiness_check()
    if gate["status"] != "READY_TO_RUN_HTE03_CTRP_CALIBRATION_ONCE":
        raise D.HTE03DevelopmentError(
            f"calibration readiness failed: {gate['drift']}"
        )
    if not gate["calibration_permitted"]:
        raise D.HTE03DevelopmentError("single calibration run already consumed")
    cfg = D.load_frozen_contract()
    source = D.verify_source(cfg)
    result = run_core(OUTPUT_DIR, source, C.CALIBRATION_ROLE)
    output = tree_hash(OUTPUT_DIR)
    freeze = {
        "schema": "OPAL_HTE03_CTRP_CALIBRATION_FREEZE_V1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "FROZEN_AFTER_SINGLE_HTE03_CALIBRATION",
        "calibration_runs_consumed": 1,
        "calibration_runs_remaining": 0,
        "calibration_outcomes_accessed": True,
        "locked_evaluation_outcomes_accessed": False,
        "calibration_status": result["summary"]["status"],
        "selected_tau": result["summary"]["selected_tau"],
        "always_fallback": result["summary"]["always_fallback"],
        "output_dir": str(OUTPUT_DIR),
        "output_tree_sha256": output["tree_sha256"],
        "output_files": output["files"],
        "implementation_readiness_sha256": D.sha256_file(READINESS),
        "development_freeze_sha256": D.sha256_file(C.DEV_FREEZE),
        "development_bundle_sha256": D.sha256_file(C.DEV_BUNDLE),
        "normalized_auc_source_sha256": D.sha256_file(source),
        "hte04_assignment_freeze_permitted": True,
        "hte04_locked_evaluation_permitted": False,
        "next_authorized_step": (
            "construct and freeze HTE04 observable-only locked assignments; "
            "do not access LOCKED_EVALUATION outcomes before that freeze"
        ),
    }
    D.write_json(CALIBRATION_FREEZE, freeze)
    return freeze


def main() -> int:
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--write-implementation-freeze", action="store_true")
    modes.add_argument("--implementation-freeze-check", action="store_true")
    modes.add_argument("--smoke-only", action="store_true")
    modes.add_argument("--write-readiness", action="store_true")
    modes.add_argument("--readiness", action="store_true")
    modes.add_argument("--calibration", action="store_true")
    modes.add_argument("--validate-only", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    try:
        if args.write_implementation_freeze:
            result = write_implementation_freeze()
        elif args.implementation_freeze_check:
            result = implementation_freeze_check()
        elif args.smoke_only:
            result = run_smoke()
        elif args.write_readiness:
            result = write_readiness()
        elif args.readiness:
            result = readiness_check()
        elif args.calibration:
            result = run_calibration()
        else:
            if args.output_dir is None:
                raise D.HTE03DevelopmentError(
                    "--validate-only requires --output-dir"
                )
            result = V.validate(args.output_dir)
        print(json.dumps(result, indent=2, sort_keys=True, default=D._json_default))
        return 0
    except (
        D.HTE03DevelopmentError,
        FileNotFoundError,
        KeyError,
        ValueError,
    ) as exc:
        print(json.dumps({
            "status": "HTE03_CALIBRATION_FAIL_CLOSED",
            "calibration_permitted": False,
            "hte04_locked_evaluation_permitted": False,
            "error": str(exc),
        }, indent=2))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
