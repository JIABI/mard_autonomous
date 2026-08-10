#!/usr/bin/env python3
"""Independently validate the HTE09 expanded PRISM endpoint evaluation."""
from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import beta as beta_distribution
from scipy.stats import t as student_t


ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "config/opal_hte09_prism_expanded_panel_v1.json"
POLICY = ROOT / "config/opal_hte09_prism_expanded_policy_v1.json"
ASSIGNMENT_DIR = (
    ROOT / "outputs/opal_hte09_prism_expanded_secondary_assignment_v1"
)
ASSIGNMENTS = ASSIGNMENT_DIR / "secondary_preoutcome_assignments.csv"
ASSIGNMENT_SEAL = ASSIGNMENT_DIR / "assignment_seal.json"
EVALUATION = (
    ROOT / "outputs/opal_hte09_prism_expanded_secondary_endpoint_lock_v1"
)
RESULTS = EVALUATION / "results_summary.json"
OUTCOME = (
    ROOT
    / "external_data/hte/PRISM19Q4_secondary/raw/"
    "secondary-screen-dose-response-curve-parameters.csv"
)
REPORT = ROOT / "reports/opal_hte09_prism_expanded_secondary_validation_v1"
OFFICIAL_MD5 = "e629b9d505ad3d6bf65fde96f1c54bee"


def digest_file(path: Path, algorithm: str) -> str:
    digest = hashlib.new(algorithm)
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def close(left: float, right: float, tolerance: float = 1e-12) -> bool:
    if math.isnan(left) and math.isnan(right):
        return True
    return math.isclose(left, right, rel_tol=tolerance, abs_tol=tolerance)


def recompute(rows: pd.DataFrame, alpha: float) -> dict[str, Any]:
    null = rows["truth_stratum_evaluation_only"].eq("NULL")
    ambiguous = rows["truth_stratum_evaluation_only"].eq("AMBIGUOUS")
    positive = rows["truth_stratum_evaluation_only"].eq("POSITIVE")
    active = rows["active"].astype(bool)
    gain = pd.to_numeric(rows["paired_gain_vs_K2"], errors="raise").to_numpy()
    false = int((null & active).sum())
    n_null = int(null.sum())
    n_positive = int(positive.sum())
    hit = int((positive & active).sum())
    beneficial = int((positive & active & (gain > 0)).sum())
    mean = float(gain.mean())
    sd = float(gain.std(ddof=1))
    lcb = (
        mean
        if sd == 0
        else mean
        - float(student_t.ppf(0.975, len(gain) - 1))
        * sd
        / math.sqrt(len(gain))
    )
    cp = (
        1.0
        if false >= n_null
        else float(
            beta_distribution.ppf(1 - alpha, false + 1, n_null - false)
        )
    )
    return {
        "n_families": len(rows),
        "truth_counts": {
            "NULL": n_null,
            "AMBIGUOUS": int(ambiguous.sum()),
            "POSITIVE": n_positive,
        },
        "activation_count": int(active.sum()),
        "false_activation_count": false,
        "false_activation_cp_upper_99_5": cp,
        "positive_active": hit,
        "positive_beneficial": beneficial,
        "mean_executed_gain": mean,
        "sd_executed_gain": sd,
        "paired_t_lcb_97_5": lcb,
    }


def main() -> int:
    if REPORT.exists():
        print("refusing to overwrite versioned HTE09 validation", file=sys.stderr)
        return 1
    REPORT.mkdir(parents=True)
    panel = json.loads(PANEL.read_text())
    policy = json.loads(POLICY.read_text())
    seal = json.loads(ASSIGNMENT_SEAL.read_text())
    results = json.loads(RESULTS.read_text())
    assignments = pd.read_csv(
        ASSIGNMENTS, dtype={"depmap_id": str}, keep_default_na=False
    )
    actual = pd.read_csv(
        EVALUATION / "secondary_actual_values.csv",
        dtype={"depmap_id": str},
        keep_default_na=False,
    )
    certified = pd.read_csv(
        EVALUATION / "certified_policy_rows.csv",
        dtype={"depmap_id": str},
        keep_default_na=False,
    )
    candidate = pd.read_csv(
        EVALUATION / "preoutcome_candidate_gate_rows.csv",
        dtype={"depmap_id": str},
        keep_default_na=False,
    )
    always_k4 = pd.read_csv(
        EVALUATION / "always_K4_rows.csv",
        dtype={"depmap_id": str},
        keep_default_na=False,
    )
    alpha = float(policy["selection"]["risk_alpha"])

    checks: list[dict[str, Any]] = []

    def check(name: str, passed: bool, detail: Any) -> None:
        checks.append({"check": name, "passed": bool(passed), "detail": detail})

    check(
        "official_outcome_md5",
        digest_file(OUTCOME, "md5") == OFFICIAL_MD5,
        digest_file(OUTCOME, "md5"),
    )
    check(
        "assignment_sealed_before_outcome",
        not seal["secondary_outcome_file_present_at_seal"]
        and seal["secondary_outcome_body_rows_read"] == 0,
        {
            "file_present": seal["secondary_outcome_file_present_at_seal"],
            "rows_read": seal["secondary_outcome_body_rows_read"],
        },
    )
    check(
        "assignment_hash",
        seal["assignments_sha256"] == digest_file(ASSIGNMENTS, "sha256"),
        seal["assignments_sha256"],
    )
    check(
        "panel_size_and_unique_mechanisms",
        len(panel["compounds"]) == 48
        and len({item["moa"] for item in panel["compounds"]}) == 48,
        len(panel["compounds"]),
    )
    check(
        "assignment_registry",
        len(assignments) == 568
        and not assignments["depmap_id"].duplicated().any(),
        len(assignments),
    )
    check(
        "evaluable_registry",
        len(actual) == 446
        and not actual["depmap_id"].duplicated().any()
        and set(actual["depmap_id"]).issubset(set(assignments["depmap_id"])),
        len(actual),
    )
    check(
        "frozen_ranking_alignment",
        all(
            actual.set_index("depmap_id")[f"rank_{rank}_compound"].equals(
                assignments.set_index("depmap_id")
                .reindex(actual["depmap_id"])[f"rank_{rank}_compound"]
            )
            for rank in range(1, 5)
        ),
        "rank_1..rank_4",
    )
    check(
        "certified_fallback_is_always_K2",
        certified["selected_action"].eq("K2").all()
        and not certified["active"].astype(bool).any(),
        certified["selected_action"].value_counts().to_dict(),
    )
    expected_candidate = (
        assignments.set_index("depmap_id")
        .reindex(candidate["depmap_id"])["candidate_action"]
        .eq("K4")
    )
    check(
        "candidate_gate_preoutcome_alignment",
        candidate["active"].astype(bool).to_numpy().tolist()
        == expected_candidate.to_numpy().tolist(),
        int(expected_candidate.sum()),
    )

    summaries = {
        "certified_policy": recompute(certified, alpha),
        "preoutcome_candidate_gate_noncertified": recompute(candidate, alpha),
        "always_K4": recompute(always_k4, alpha),
    }
    for name, recomputed in summaries.items():
        reported = results[name]
        scalar_keys = [
            "n_families",
            "activation_count",
            "false_activation_count",
            "false_activation_cp_upper_99_5",
            "mean_executed_gain",
            "sd_executed_gain",
            "paired_t_lcb_97_5",
        ]
        passed = reported["truth_counts"] == recomputed["truth_counts"]
        for key in scalar_keys:
            if isinstance(recomputed[key], float):
                passed &= close(float(reported[key]), float(recomputed[key]))
            else:
                passed &= int(reported[key]) == int(recomputed[key])
        check(f"summary_recomputed_{name}", passed, recomputed)

    candidate_summary = summaries[
        "preoutcome_candidate_gate_noncertified"
    ]
    check(
        "candidate_value_lcb_strictly_positive",
        candidate_summary["mean_executed_gain"] > 0
        and candidate_summary["paired_t_lcb_97_5"] > 0,
        {
            "mean": candidate_summary["mean_executed_gain"],
            "lcb": candidate_summary["paired_t_lcb_97_5"],
        },
    )
    check(
        "candidate_risk_contract_fails",
        candidate_summary["false_activation_cp_upper_99_5"]
        > float(policy["selection"]["risk_target"]),
        {
            "upper": candidate_summary["false_activation_cp_upper_99_5"],
            "target": policy["selection"]["risk_target"],
        },
    )
    check(
        "candidate_sensitivity_contract_fails",
        candidate_summary["positive_active"]
        / candidate_summary["truth_counts"]["POSITIVE"]
        < float(policy["selection"]["minimum_positive_sensitivity"]),
        {
            "sensitivity": candidate_summary["positive_active"]
            / candidate_summary["truth_counts"]["POSITIVE"],
            "minimum": policy["selection"]["minimum_positive_sensitivity"],
        },
    )
    check(
        "schema_deviation_disclosed",
        bool(results["protocol_deviation"]["present"])
        and not results["outcome_audit"]["convergence_column_present"],
        results["protocol_deviation"],
    )

    passed = sum(item["passed"] for item in checks)
    report = {
        "schema": "OPAL_HTE09_PRISM_SECONDARY_VALIDATION_REPORT_V1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "overall_pass": passed == len(checks),
        "checks_passed": passed,
        "checks_total": len(checks),
        "checks": checks,
        "validated_result": {
            "truth_counts": results["certified_policy"]["truth_counts"],
            "certified_policy": results["certified_policy"],
            "preoutcome_candidate_gate_noncertified": results[
                "preoutcome_candidate_gate_noncertified"
            ],
        },
        "validator_sha256": digest_file(Path(__file__).resolve(), "sha256"),
    }
    (REPORT / "validation_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["overall_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
