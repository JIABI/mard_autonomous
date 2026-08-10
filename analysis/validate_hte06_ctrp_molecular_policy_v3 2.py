#!/usr/bin/env python3
"""Validate the completed HTE06 molecular policy-v3 artifact chain."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import pandas as pd

import run_hte05_ctrp_v2_retrospective as h5
import run_hte06_ctrp_molecular_policy_v3 as h6


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config" / "opal_hte06_ctrp_molecular_policy_v3.json"
OUTPUT = ROOT / "outputs" / "opal_hte06_ctrp_molecular_policy_v3_nested_cv_v1"
REPORT = (
    ROOT / "reports" / "opal_hte06_ctrp_molecular_policy_v3_validation_v1"
)


def close(left: Any, right: Any, tolerance: float = 1e-12) -> bool:
    try:
        left_float = float(left)
        right_float = float(right)
    except (TypeError, ValueError):
        return left == right
    if math.isnan(left_float) and math.isnan(right_float):
        return True
    return math.isclose(
        left_float, right_float, rel_tol=tolerance, abs_tol=tolerance
    )


def main() -> int:
    checks: list[dict[str, Any]] = []

    def check(name: str, condition: bool, detail: Any) -> None:
        checks.append(
            {"name": name, "passed": bool(condition), "detail": detail}
        )

    cfg = h5.read_json(CONFIG)
    summary = h5.read_json(OUTPUT / "reports" / "run_summary.json")
    manifest = h5.read_json(OUTPUT / "reports" / "manifest.json")
    metrics = h5.read_json(
        OUTPUT / "reports" / "nested_oof_policy_metrics.json"
    )
    crosswalk = pd.read_csv(
        ROOT / cfg["inputs"]["depmap_crosswalk"],
        dtype=str,
        keep_default_na=False,
    )
    source_summary = h5.read_json(
        ROOT
        / "external_data"
        / "hte"
        / "HTE06_DEPMAP24Q4_CCLE"
        / "reports"
        / "mapping_summary.json"
    )

    check(
        "versioned_output_and_evidence_status",
        summary["quick_smoke"] is False
        and summary["confirmatory_claim_permitted"] is False
        and summary["independent_lock_claim_permitted"] is False
        and summary["old_hte04_rerun"] is False,
        summary["evidence_status"],
    )
    check(
        "source_release_and_doi",
        summary["molecular_release"] == "DepMap 24Q4 Public"
        and summary["molecular_doi"]
        == "10.25452/figshare.plus.27993248.v1",
        {
            "release": summary["molecular_release"],
            "doi": summary["molecular_doi"],
        },
    )
    check(
        "crosswalk_coverage_and_uniqueness",
        len(crosswalk) == 623
        and not crosswalk["family_id"].duplicated().any()
        and int(crosswalk["DepMap_ID"].ne("").sum()) == 621
        and int(
            crosswalk["has_all_three_modalities"].str.lower().eq("true").sum()
        )
        == 606,
        {
            "families": len(crosswalk),
            "mapped": int(crosswalk["DepMap_ID"].ne("").sum()),
            "all_three": int(
                crosswalk["has_all_three_modalities"]
                .str.lower()
                .eq("true")
                .sum()
            ),
        },
    )
    check(
        "mapping_preparation_outcome_blind",
        source_summary["outcome_files_read"] is False
        and source_summary[
            "mapping_or_feature_availability_selected_by_outcomes"
        ]
        is False,
        {
            "outcome_files_read": source_summary["outcome_files_read"],
            "outcome_selected": source_summary[
                "mapping_or_feature_availability_selected_by_outcomes"
            ],
        },
    )
    check(
        "fold_safe_preprocessing_registered",
        cfg["molecular_preprocessing"]["fit_scope"]
        == "TRAINING_FOLD_ONLY"
        and cfg["molecular_preprocessing"][
            "forbid_global_preprocessing_before_crossfit"
        ]
        is True
        and cfg["molecular_preprocessing"][
            "forbid_outcome_based_gene_selection"
        ]
        is True,
        cfg["molecular_preprocessing"]["fit_scope"],
    )
    prohibited = {
        "family_id",
        "partition",
        "truth_stratum_evaluation_only",
        "oracle_headroom_evaluation_only",
        "efficacy",
    }
    registered_features = set()
    for feature_set in cfg["feature_sets"].values():
        registered_features.update(feature_set["categorical"])
        registered_features.update(feature_set["numeric"])
    check(
        "prohibited_features_absent",
        not bool(prohibited & registered_features),
        sorted(prohibited & registered_features),
    )

    family_results = pd.read_csv(
        OUTPUT / "raw" / "nested_oof_policy_family_results.csv",
        keep_default_na=False,
    )
    expected_policies = cfg["reporting"]["comparators"]
    policy_counts = family_results["policy"].value_counts().to_dict()
    check(
        "nested_family_results_complete",
        len(family_results) == 623 * len(expected_policies)
        and all(policy_counts.get(policy) == 623 for policy in expected_policies),
        policy_counts,
    )
    check(
        "family_uniqueness_within_policy",
        not family_results.duplicated(["policy", "family_id"]).any(),
        int(family_results.duplicated(["policy", "family_id"]).sum()),
    )
    truth_counts = (
        family_results[
            family_results["policy"] == expected_policies[0]
        ]["truth_stratum_evaluation_only"]
        .value_counts()
        .to_dict()
    )
    check(
        "truth_contract_unchanged",
        truth_counts == {"NULL": 595, "POSITIVE": 19, "AMBIGUOUS": 9},
        truth_counts,
    )

    recomputed = {}
    for policy in expected_policies:
        rows = family_results[
            family_results["policy"] == policy
        ].to_dict("records")
        recomputed[policy] = h5.summarize_policy_rows(rows, cfg)
    reported = {item["policy"]: item for item in metrics}
    metric_fields = [
        "false_activation_count",
        "false_activation_cp_upper_99_5",
        "activation_count",
        "activation_coverage",
        "positive_sensitivity_point",
        "mean_executed_gain",
        "paired_t_lcb_97_5",
    ]
    metric_match = True
    mismatches = []
    for policy in expected_policies:
        for field in metric_fields:
            if not close(recomputed[policy][field], reported[policy][field]):
                metric_match = False
                mismatches.append(
                    {
                        "policy": policy,
                        "field": field,
                        "recomputed": recomputed[policy][field],
                        "reported": reported[policy][field],
                    }
                )
    check("reported_metrics_recompute", metric_match, mismatches)

    ledger = pd.read_csv(
        OUTPUT / "raw" / "full_development_candidate_ledger.csv"
    )
    check(
        "registered_grid_complete",
        ledger["spec_id"].nunique() == 36
        and len(ledger) == 36 * len(cfg["gate"]["threshold_grid"]),
        {
            "specs": int(ledger["spec_id"].nunique()),
            "rows": len(ledger),
        },
    )
    check(
        "no_joint_candidate_and_fail_closed",
        int(ledger["joint_eligible"].astype(bool).sum()) == 0
        and summary["full_development_joint_candidate_found"] is False
        and summary["status"]
        == "NO_JOINTLY_ELIGIBLE_MOLECULAR_POLICY_V3_ALWAYS_K2",
        {
            "joint_rows": int(
                ledger["joint_eligible"].astype(bool).sum()
            ),
            "status": summary["status"],
        },
    )
    joint_rows = family_results[
        family_results["policy"]
        == "OPAL-v3 molecular joint development gate"
    ]
    check(
        "joint_gate_is_exact_fallback",
        int(joint_rows["active"].astype(bool).sum()) == 0
        and joint_rows["selected_action"].eq("K2").all(),
        {
            "active": int(joint_rows["active"].astype(bool).sum()),
            "selected_actions": joint_rows["selected_action"]
            .value_counts()
            .to_dict(),
        },
    )

    check(
        "config_protocol_implementation_hashes",
        manifest["config_sha256"] == h5.sha256_file(CONFIG)
        and manifest["protocol_sha256"] == h5.sha256_file(h6.PROTOCOL)
        and manifest["implementation_sha256"]
        == h5.sha256_file(h6.Path(h6.__file__).resolve()),
        {
            "config": manifest["config_sha256"],
            "protocol": manifest["protocol_sha256"],
            "implementation": manifest["implementation_sha256"],
        },
    )
    current_output_hashes = h6.output_hashes(OUTPUT)
    check(
        "output_manifest_hashes",
        current_output_hashes == manifest["output_hashes"],
        {
            "expected_files": len(manifest["output_hashes"]),
            "observed_files": len(current_output_hashes),
        },
    )
    hte04_now = h5.tree_hash(h5.HTE04_PROTECTED)
    hte05_now = h5.tree_hash(h6.HTE05_PROTECTED)
    check(
        "protected_hte04_unchanged",
        hte04_now == summary["protected_hte04_tree_sha256_before"]
        == summary["protected_hte04_tree_sha256_after"],
        hte04_now,
    )
    check(
        "protected_hte05_unchanged",
        hte05_now == summary["protected_hte05_tree_sha256_before"]
        == summary["protected_hte05_tree_sha256_after"],
        hte05_now,
    )

    passed = sum(item["passed"] for item in checks)
    report = {
        "schema": "OPAL_HTE06_CTRP_MOLECULAR_POLICY_V3_VALIDATION_V1",
        "status": "PASS" if passed == len(checks) else "FAIL",
        "checks_passed": passed,
        "checks_total": len(checks),
        "checks": checks,
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    h5.write_json(REPORT / "validation_report.json", report)
    print(json.dumps(report, indent=2, default=h5.json_default))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
