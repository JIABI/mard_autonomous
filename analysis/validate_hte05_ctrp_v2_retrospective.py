#!/usr/bin/env python3
"""Post-run validator for HTE05 CTRP retrospective policy-v2 outputs."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import joblib
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = (
    ROOT / "outputs" / "opal_hte05_ctrp_v2_retrospective_nested_cv_v1"
)
DEFAULT_REPORT = (
    ROOT
    / "reports"
    / "opal_hte05_ctrp_v2_retrospective_validation_v1"
    / "validation_report.json"
)
CONFIG = ROOT / "config" / "opal_hte05_ctrp_retrospective_policy_v2.json"
PROTOCOL = (
    ROOT / "protocol" / "OPAL_HTE05_CTRP_RETROSPECTIVE_POLICY_V2_PROTOCOL_V1.md"
)
IMPLEMENTATION = ROOT / "analysis" / "run_hte05_ctrp_v2_retrospective.py"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def check(
    checks: list[dict[str, Any]],
    name: str,
    condition: bool,
    detail: Any,
) -> None:
    checks.append(
        {
            "name": name,
            "passed": bool(condition),
            "detail": detail,
        }
    )


def validate(output: Path) -> dict[str, Any]:
    summary_path = output / "reports" / "run_summary.json"
    manifest_path = output / "reports" / "manifest.json"
    metric_path = output / "reports" / "nested_oof_policy_metrics.csv"
    family_path = output / "raw" / "nested_oof_policy_family_results.csv"
    inner_path = output / "raw" / "inner_candidate_threshold_ledger.csv"
    full_path = output / "raw" / "full_development_candidate_ledger.csv"
    selection_path = output / "raw" / "outer_fold_selection.csv"
    model_path = output / "models" / "policy_v2_development_candidate.joblib"
    required = [
        summary_path,
        manifest_path,
        metric_path,
        family_path,
        inner_path,
        full_path,
        selection_path,
        model_path,
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise RuntimeError(f"missing HTE05 outputs: {missing}")

    summary = json.loads(summary_path.read_text())
    manifest = json.loads(manifest_path.read_text())
    metrics = pd.read_csv(metric_path, keep_default_na=False)
    families = pd.read_csv(family_path, keep_default_na=False)
    inner = pd.read_csv(inner_path, keep_default_na=False)
    full = pd.read_csv(full_path, keep_default_na=False)
    selections = pd.read_csv(selection_path, keep_default_na=False)
    model = joblib.load(model_path)
    checks: list[dict[str, Any]] = []

    check(
        checks,
        "01_retrospective_status",
        summary["evidence_status"]
        == "RETROSPECTIVE_AFTER_HTE04_OUTCOME_OPENING_NOT_AN_INDEPENDENT_LOCK",
        summary["evidence_status"],
    )
    check(
        checks,
        "02_no_confirmatory_claim",
        summary["confirmatory_claim_permitted"] is False
        and summary["independent_lock_claim_permitted"] is False,
        {
            "confirmatory": summary["confirmatory_claim_permitted"],
            "independent": summary["independent_lock_claim_permitted"],
        },
    )
    check(
        checks,
        "03_old_hte04_not_rerun",
        summary["old_hte04_rerun"] is False,
        summary["old_hte04_rerun"],
    )
    check(
        checks,
        "04_protected_hte04_hash_invariant",
        summary["protected_hte04_tree_sha256_before"]
        == summary["protected_hte04_tree_sha256_after"]
        == manifest["protected_hte04_tree_sha256"],
        summary["protected_hte04_tree_sha256_after"],
    )
    check(
        checks,
        "05_full_runtime_not_smoke",
        summary["quick_smoke"] is False,
        summary["quick_smoke"],
    )
    check(
        checks,
        "06_expected_grid_sizes",
        len(inner) == 5 * 27 * 12
        and len(full) == 27 * 12
        and len(selections) == 5,
        {
            "inner": len(inner),
            "full": len(full),
            "outer_selections": len(selections),
        },
    )
    check(
        checks,
        "07_complete_family_policy_rows",
        len(families) == 623 * 6
        and families.groupby("policy")["family_id"].nunique().eq(623).all(),
        {
            "rows": len(families),
            "families_per_policy": families.groupby("policy")[
                "family_id"
            ].nunique().to_dict(),
        },
    )
    always = families[families["policy"] == "always-K2"]
    truth = always["truth_stratum_evaluation_only"].value_counts().to_dict()
    check(
        checks,
        "08_truth_counts_fixed",
        truth == {"NULL": 595, "POSITIVE": 19, "AMBIGUOUS": 9},
        truth,
    )
    partition_truth = (
        always.groupby(
            ["original_partition_provenance", "truth_stratum_evaluation_only"]
        )
        .size()
        .unstack(fill_value=0)
        .to_dict("index")
    )
    expected_partition_truth = {
        "DEVELOPMENT": {"NULL": 115, "AMBIGUOUS": 3, "POSITIVE": 7},
        "CALIBRATION": {"NULL": 236, "AMBIGUOUS": 3, "POSITIVE": 5},
        "LOCKED_EVALUATION": {
            "NULL": 244,
            "AMBIGUOUS": 3,
            "POSITIVE": 7,
        },
    }
    check(
        checks,
        "09_partition_truth_reconstruction",
        partition_truth == expected_partition_truth,
        partition_truth,
    )
    opal = metrics[metrics["policy"] == "OPAL-v2 joint development gate"]
    check(
        checks,
        "10_joint_gate_fail_closed",
        len(opal) == 1
        and int(opal.iloc[0]["activation_count"]) == 0
        and float(opal.iloc[0]["mean_executed_gain"]) == 0.0,
        opal.to_dict("records"),
    )
    check(
        checks,
        "11_no_jointly_eligible_full_candidate",
        int(full["joint_eligible"].astype(str).str.lower().eq("true").sum())
        == 0
        and summary["full_development_joint_candidate_found"] is False,
        {
            "joint_eligible_rows": int(
                full["joint_eligible"].astype(str).str.lower().eq("true").sum()
            ),
            "summary": summary["full_development_joint_candidate_found"],
        },
    )
    check(
        checks,
        "12_model_bundle_matches_summary",
        model["spec"]["spec_id"]
        == summary["full_development_selected_spec"]["spec_id"]
        and model["selected_threshold"] is None,
        {
            "model_spec": model["spec"]["spec_id"],
            "summary_spec": summary["full_development_selected_spec"]["spec_id"],
            "threshold": model["selected_threshold"],
        },
    )
    check(
        checks,
        "13_source_hashes_current",
        manifest["config_sha256"] == sha256_file(CONFIG)
        and manifest["protocol_sha256"] == sha256_file(PROTOCOL)
        and manifest["implementation_sha256"] == sha256_file(IMPLEMENTATION),
        {
            "config": manifest["config_sha256"],
            "protocol": manifest["protocol_sha256"],
            "implementation": manifest["implementation_sha256"],
        },
    )
    mismatched_outputs = {}
    for relative, expected in manifest["output_hashes"].items():
        path = output / relative
        observed = sha256_file(path) if path.is_file() else "MISSING"
        if observed != expected:
            mismatched_outputs[relative] = {
                "expected": expected,
                "observed": observed,
            }
    check(
        checks,
        "14_manifest_output_hashes_current",
        not mismatched_outputs,
        mismatched_outputs,
    )
    failed = [row["name"] for row in checks if not row["passed"]]
    return {
        "schema": "OPAL_HTE05_CTRP_RETROSPECTIVE_POLICY_V2_VALIDATION_V1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "PASS" if not failed else "FAIL",
        "n_checks": len(checks),
        "n_failed": len(failed),
        "failed": failed,
        "checks": checks,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()
    result = validate(args.output.resolve())
    report = args.report.resolve()
    if report.exists():
        raise RuntimeError(f"refusing to overwrite validation report: {report}")
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
