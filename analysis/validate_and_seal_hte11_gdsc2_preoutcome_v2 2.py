#!/usr/bin/env python3
"""Independently validate HTE11 v2 and seal its evaluation implementation."""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
BASE_CONFIG = ROOT / "config/opal_hte11_gdsc2_external_lock_v1.json"
CONFIG = ROOT / "config/opal_hte11_gdsc2_external_lock_v2.json"
PROTOCOL = ROOT / "protocol/OPAL_HTE11_GDSC2_EXTERNAL_LOCK_PROTOCOL_V2.md"
DIR = ROOT / "outputs/opal_hte11_gdsc2_preoutcome_assignment_v2"
ASSIGNMENTS = DIR / "gdsc2_preoutcome_assignments_v2.csv"
SEAL = DIR / "assignment_seal.json"
EVALUATION = ROOT / "analysis/run_hte11_gdsc2_external_lock_evaluation_v2.py"
PLAN = DIR / "evaluation_plan_seal.json"
REPORT = (
    ROOT
    / "reports/opal_hte11_gdsc2_preoutcome_assignment_v2/"
    "validation_report.json"
)


class ValidationError(RuntimeError):
    """Pre-outcome validation failure."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def main() -> int:
    if PLAN.exists() or REPORT.exists():
        print("refusing to overwrite HTE11 v2 validation artifacts", file=sys.stderr)
        return 1
    base = json.loads(BASE_CONFIG.read_text())
    cfg = json.loads(CONFIG.read_text())
    seal = json.loads(SEAL.read_text())
    outcome = ROOT / base["sources"]["reserved_outcome"]["path"]
    checks: list[dict[str, Any]] = []

    def check(name: str, condition: bool, detail: Any) -> None:
        checks.append({"check": name, "passed": bool(condition), "detail": detail})

    check("outcome_absent", not outcome.exists(), str(outcome))
    observed_hashes = {
        "config": sha256_file(CONFIG),
        "protocol": sha256_file(PROTOCOL),
        "implementation": sha256_file(
            ROOT / "analysis/prepare_hte11_gdsc2_external_lock_v2.py"
        ),
        "assignments": sha256_file(ASSIGNMENTS),
        "budget_ledger": sha256_file(DIR / "development_budget_ledger.csv"),
        "oof_predictions": sha256_file(
            DIR / "prism16_oof_gate_predictions.csv"
        ),
        "full_refit_model": sha256_file(
            DIR / "hte11_v2_full_refit_gate.joblib"
        ),
    }
    check(
        "assignment_seal_hashes",
        observed_hashes == seal["hashes"],
        observed_hashes,
    )
    assignments = pd.read_csv(ASSIGNMENTS, keep_default_na=False)
    active = assignments["v2_active"].astype(str).str.lower().eq("true")
    check("assignment_count", len(assignments) == 326, len(assignments))
    check(
        "activation_budget",
        int(active.sum()) == int(seal["chosen_activation_budget"]) == 12,
        int(active.sum()),
    )
    check(
        "unique_model_ids",
        not assignments["model_id"].duplicated().any(),
        int(assignments["model_id"].nunique()),
    )
    check(
        "unique_depmap_ids",
        not assignments["depmap_id"].duplicated().any(),
        int(assignments["depmap_id"].nunique()),
    )
    check(
        "active_rows_complete_omics",
        assignments.loc[active, "complete_ccle_omics"]
        .astype(str)
        .str.lower()
        .eq("true")
        .all(),
        int(
            assignments.loc[active, "complete_ccle_omics"]
            .astype(str)
            .str.lower()
            .eq("true")
            .sum()
        ),
    )
    check(
        "no_outcome_values_used",
        assignments["outcome_values_used"]
        .astype(str)
        .str.lower()
        .eq("false")
        .all()
        and not seal["gdsc2_outcome_values_used"],
        False,
    )
    check(
        "development_joint_contract",
        seal["chosen_development_metrics"]["eligible"]
        and seal["chosen_development_metrics"]["false_activation_ucb"] <= 0.05
        and seal["chosen_development_metrics"]["executed_gain_lcb"] > 0,
        seal["chosen_development_metrics"],
    )
    check(
        "evaluation_implementation_present",
        EVALUATION.is_file(),
        str(EVALUATION),
    )
    passed = all(item["passed"] for item in checks)
    report = {
        "schema": "OPAL_HTE11_GDSC2_PREOUTCOME_VALIDATION_V2",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "passed": passed,
        "n_checks": len(checks),
        "n_passed": sum(item["passed"] for item in checks),
        "checks": checks,
    }
    if not passed:
        write_json(REPORT, report)
        raise ValidationError("HTE11 v2 pre-outcome validation failed")
    plan = {
        "schema": "OPAL_HTE11_GDSC2_EVALUATION_PLAN_SEAL_V2",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "outcome_file_present_at_plan_seal": False,
        "outcome_body_rows_read_at_plan_seal": 0,
        "outcome_values_used": False,
        "reserved_outcome_url": base["sources"]["reserved_outcome"]["url"],
        "assignment_seal_sha256": sha256_file(SEAL),
        "assignments_sha256": sha256_file(ASSIGNMENTS),
        "config_sha256": sha256_file(CONFIG),
        "protocol_sha256": sha256_file(PROTOCOL),
        "evaluation_implementation_sha256": sha256_file(EVALUATION),
    }
    write_json(PLAN, plan)
    report["evaluation_plan_seal_sha256"] = sha256_file(PLAN)
    write_json(REPORT, report)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
