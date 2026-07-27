#!/usr/bin/env python3
"""Fail-closed validation for the D2-v4 aligned ceiling audit."""
from __future__ import annotations

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "reports" / "d2_v4_contract_aligned_ceiling_v1"
TOL = 1e-12


def main() -> int:
    audit = json.loads((OUT / "audit.json").read_text())
    identity = json.loads((OUT / "baseline_identity.json").read_text())
    rows = list(csv.DictReader((OUT / "aligned_bank_ledger.csv").open()))
    gain_columns = [
        key
        for key in rows[0]
        if key.endswith("_gain") or key == "actual_selector_gain_vs_Kfix"
    ]
    checks = {
        "audit_status": audit["status"] == "ALIGNED_CEILING_RECONSTRUCTED",
        "bank_count": len(rows) == int(audit["n_banks"]) == 720,
        "three_actions_present": all(
            all(row[f"U_K{k}"] != "" for k in range(3)) for row in rows
        ),
        "pathwise_ceiling": all(
            float(row[column]) <= float(row["aligned_full_state_headroom"]) + TOL
            for row in rows
            for column in gain_columns
        ),
        "no_recorded_violations": int(audit["pointwise_ceiling_violations"]) == 0,
        "baseline_identities_separated": (
            identity["K_ref_unique_values"] == [1]
            and identity["K_fix"] == 2
            and identity["K_safe_cohort_wrapper"] == 2
        ),
        "observable_oracles_not_overclaimed": (
            audit["G_X_status"] == "NOT_IDENTIFIABLE_FROM_FROZEN_LEDGER"
            and audit["G_XZ_status"] == "NOT_IDENTIFIABLE_FROM_FROZEN_LEDGER"
        ),
        "recovery_not_formed_from_nonpositive_gain": (
            audit["recovered_fraction"] is None
            and audit["recovered_fraction_status"]
            == "NOT_DEFINED_NONPOSITIVE_ATTAINED_GAIN"
        ),
        "legacy_quantity_not_strict_ceiling": (
            audit["legacy_cross_fitted_quantity"]["strict_E2_ceiling"] is False
        ),
    }
    failed = [key for key, value in checks.items() if not value]
    report = {
        "schema": "D2_V4_CONTRACT_ALIGNED_FULL_STATE_CEILING_VALIDATION_V1",
        "status": "PASS" if not failed else "FAIL",
        "n_checks": len(checks),
        "n_failed": len(failed),
        "failed": failed,
        "checks": checks,
    }
    (OUT / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
