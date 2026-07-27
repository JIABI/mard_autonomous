"""Post-run HTE04 validator corrigendum for machine-precision JSON equality."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from opal.hte03_ctrp import development as D  # noqa: E402
from opal.hte04_ctrp import evaluation as E  # noqa: E402
from opal.hte04_ctrp import run as R  # noqa: E402
from opal.hte04_ctrp import validate as V  # noqa: E402


PROTOCOL = (
    ROOT / "protocol"
    / "OPAL_HTE04_POSTRUN_VALIDATOR_FLOAT_TOLERANCE_CORRIGENDUM_V1.md"
)
SCRIPT = Path(__file__).resolve()
RUNNER = ROOT / "run_opal_hte04_postrun_validation.sh"
REPORT_DIR = ROOT / "reports" / "opal_hte04_ctrp_postrun_validation_corrigendum_v1"
FREEZE = (
    ROOT / "governance"
    / "OPAL_HTE04_CTRP_POSTRUN_VALIDATOR_CORRIGENDUM_FREEZE_V1.json"
)
ABS_TOL = 1e-12
REL_TOL = 1e-12


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tree(path: Path) -> dict[str, str]:
    return {
        str(item.relative_to(path)): sha256(item)
        for item in sorted(path.rglob("*")) if item.is_file()
    }


def compare(actual, expected, path: str = "") -> tuple[bool, list[dict]]:
    diffs: list[dict] = []
    if isinstance(actual, bool) or isinstance(expected, bool):
        return actual == expected and type(actual) is type(expected), diffs
    if isinstance(actual, (int, float)) and isinstance(expected, (int, float)):
        a = float(actual)
        e = float(expected)
        if not math.isfinite(a) or not math.isfinite(e):
            return False, [{
                "path": path, "actual": repr(actual), "expected": repr(expected),
                "absolute_difference": None, "within_tolerance": False,
            }]
        difference = abs(a - e)
        close = math.isclose(a, e, rel_tol=REL_TOL, abs_tol=ABS_TOL)
        if a != e:
            diffs.append({
                "path": path, "actual": repr(actual), "expected": repr(expected),
                "absolute_difference": difference, "within_tolerance": close,
            })
        return close, diffs
    if type(actual) is not type(expected):
        return False, [{
            "path": path, "actual": repr(actual), "expected": repr(expected),
            "absolute_difference": None, "within_tolerance": False,
        }]
    if isinstance(actual, dict):
        if set(actual) != set(expected):
            return False, [{
                "path": path, "actual": repr(sorted(actual)),
                "expected": repr(sorted(expected)),
                "absolute_difference": None, "within_tolerance": False,
            }]
        ok = True
        for key in sorted(actual):
            child_ok, child_diffs = compare(
                actual[key], expected[key], f"{path}/{key}"
            )
            ok = ok and child_ok
            diffs.extend(child_diffs)
        return ok, diffs
    if isinstance(actual, list):
        if len(actual) != len(expected):
            return False, [{
                "path": path, "actual": repr(len(actual)),
                "expected": repr(len(expected)),
                "absolute_difference": None, "within_tolerance": False,
            }]
        ok = True
        for index, (left, right) in enumerate(zip(actual, expected)):
            child_ok, child_diffs = compare(left, right, f"{path}/{index}")
            ok = ok and child_ok
            diffs.extend(child_diffs)
        return ok, diffs
    return actual == expected, ([] if actual == expected else [{
        "path": path, "actual": repr(actual), "expected": repr(expected),
        "absolute_difference": None, "within_tolerance": False,
    }])


def recompute_summary() -> dict:
    assignment = R.ASSIGNMENT_DIR / "raw" / "locked_policy_assignment_preoutcome.csv"
    with assignment.open(newline="") as handle:
        assignments = list(csv.DictReader(handle))
    outcomes = pd.read_csv(
        R.EVALUATION_DIR / "raw" / "locked_response_outcomes.csv",
        dtype={"family_id": str, "master_cpd_id": str},
    )
    _, development = E.load_calibrated_bundle()
    return E.evaluate_locked(
        assignments, outcomes, development, D.load_frozen_contract()
    )["summary"]


def build_report() -> tuple[dict, list[dict]]:
    original = V.validate_evaluation(
        R.EVALUATION_DIR, R.ASSIGNMENT_DIR, E.EVALUATION_ROLE
    )
    actual = json.loads(
        (
            R.EVALUATION_DIR / "reports" / "locked_evaluation_summary.json"
        ).read_text()
    )
    expected = recompute_summary()
    close, diffs = compare(actual, expected)
    other_failed = [
        item for item in original["failed"]
        if item != "11_summary_exact_reconstruction"
    ]
    checks = dict(original["checks"])
    checks["11_summary_exact_reconstruction"] = close
    checks["21_original_output_and_seal_immutable"] = (
        sha256(R.FINAL_SEAL)
        == "3f3844a8941cfacdd9eb2d35b5b6a97c045d4c04a3fb153babcd54373acf633e"
        and D.read_json(R.FINAL_SEAL).get("output_tree_sha256")
        == D.sha256_obj(tree(R.EVALUATION_DIR))
    )
    checks["22_only_registered_machine_precision_differences"] = (
        bool(diffs)
        and all(row["within_tolerance"] for row in diffs)
        and all(
            row["path"] in {
                "/paired_value/critical",
                "/positive_sensitivity_estimation_only/exact_95_ci_hi",
            }
            for row in diffs
        )
    )
    checks["23_no_other_original_check_failed"] = not other_failed
    failed = [key for key, value in checks.items() if not value]
    report = {
        "schema": "OPAL_HTE04_CTRP_POSTRUN_VALIDATOR_CORRIGENDUM_REPORT_V1",
        "status": (
            "HTE04_POSTRUN_CORRECTED_VALIDATION_PASS"
            if not failed else "HTE04_POSTRUN_CORRECTED_VALIDATION_FAIL"
        ),
        "original_result_unchanged": True,
        "rerun_performed": False,
        "absolute_tolerance": ABS_TOL,
        "relative_tolerance": REL_TOL,
        "checks": checks,
        "failed": failed,
        "n_checks": len(checks),
        "n_failed": len(failed),
        "original_primary_status": D.read_json(R.FINAL_SEAL)["primary_status"],
        "numeric_difference_count": len(diffs),
    }
    return report, diffs


def write() -> dict:
    if REPORT_DIR.exists() or FREEZE.exists():
        raise RuntimeError("post-run corrigendum already exists")
    report, diffs = build_report()
    if report["n_failed"]:
        raise RuntimeError(f"corrected validation failed: {report['failed']}")
    REPORT_DIR.mkdir(parents=True)
    D.write_json(REPORT_DIR / "validation_report.json", report)
    with (REPORT_DIR / "numeric_difference_ledger.csv").open("w", newline="") as handle:
        columns = [
            "path", "actual", "expected", "absolute_difference",
            "within_tolerance",
        ]
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(diffs)
    output_tree = tree(R.EVALUATION_DIR)
    report_tree = tree(REPORT_DIR)
    freeze = {
        "schema": "OPAL_HTE04_CTRP_POSTRUN_VALIDATOR_CORRIGENDUM_FREEZE_V1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "FROZEN_CORRECTED_VALIDATION_WITHOUT_HTE04_RERUN",
        "protocol_sha256": sha256(PROTOCOL),
        "script_sha256": sha256(SCRIPT),
        "runner_sha256": sha256(RUNNER),
        "original_final_seal_sha256": sha256(R.FINAL_SEAL),
        "original_output_tree_sha256": D.sha256_obj(output_tree),
        "original_output_files": output_tree,
        "corrigendum_report_tree_sha256": D.sha256_obj(report_tree),
        "corrigendum_report_files": report_tree,
        "primary_status_unchanged": D.read_json(R.FINAL_SEAL)["primary_status"],
        "locked_evaluation_runs_consumed": 1,
        "locked_evaluation_runs_remaining": 0,
        "rerun_permitted": False,
    }
    D.write_json(FREEZE, freeze)
    return freeze


def check() -> dict:
    if not FREEZE.is_file() or not REPORT_DIR.is_dir():
        return {"status": "HTE04_POSTRUN_CORRIGENDUM_MISSING", "current": False}
    frozen = D.read_json(FREEZE)
    drift = []
    bindings = {
        "protocol_sha256": sha256(PROTOCOL),
        "script_sha256": sha256(SCRIPT),
        "runner_sha256": sha256(RUNNER),
        "original_final_seal_sha256": sha256(R.FINAL_SEAL),
        "original_output_tree_sha256": D.sha256_obj(tree(R.EVALUATION_DIR)),
        "original_output_files": tree(R.EVALUATION_DIR),
        "corrigendum_report_tree_sha256": D.sha256_obj(tree(REPORT_DIR)),
        "corrigendum_report_files": tree(REPORT_DIR),
    }
    for key, value in bindings.items():
        if frozen.get(key) != value:
            drift.append(key)
    report, _ = build_report()
    if report["n_failed"]:
        drift.append("corrected_validation")
    return {
        "status": (
            "HTE04_POSTRUN_CORRIGENDUM_CURRENT"
            if not drift else "HTE04_POSTRUN_CORRIGENDUM_DRIFT"
        ),
        "current": not drift,
        "drift": drift,
        "primary_status": frozen.get("primary_status_unchanged"),
        "rerun_permitted": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write", action="store_true")
    group.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = write() if args.write else check()
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
