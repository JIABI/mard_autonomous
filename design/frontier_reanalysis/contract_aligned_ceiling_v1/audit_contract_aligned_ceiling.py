#!/usr/bin/env python3
"""Read-only E2 contract-aligned full-state ceiling and baseline identity audit."""
from __future__ import annotations

import csv
import hashlib
import json
import statistics
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CORR = ROOT / "design" / "frontier_reanalysis" / "corrigendum_v2"
sys.path.insert(0, str(CORR))
import v2_common as C  # noqa: E402

OUT = ROOT / "reports" / "d2_v4_contract_aligned_ceiling_v1"
SOURCE = ROOT / "outputs" / "d2_v4_selector_frontier_stage1_v2_corrected"
LEGACY_GM = (
    ROOT
    / "outputs"
    / "opal_g3_d2_adoption_v4_development_HREF1000"
    / "summaries"
    / "33_d2_v4_opportunity_truth_adjudication.csv"
)
FIXED_K = 2
TOL = 1e-12


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def percentile(values, probability):
    ordered = sorted(values)
    index = min(
        len(ordered) - 1,
        max(0, int(round(probability * (len(ordered) - 1)))),
    )
    return ordered[index]


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    U = C.load_cached_executed_utility()
    if U is None:
        raise SystemExit("cached executed per-bank/per-K utility is absent")
    choices, fold_baselines = C.policy_choice_map()
    selector = C.chosen_K_selector()
    fold_of = C.fold_of()
    cell_of = C.cell_of()
    banks = sorted(selector)
    if any((bank, k) not in U for bank in banks for k in C.K_LEVELS):
        raise SystemExit("per-bank/per-K executed utility is incomplete")

    rows = []
    violation_count = 0
    for bank in banks:
        oracle_k = max(C.K_LEVELS, key=lambda k: (U[(bank, k)], -k))
        ceiling = U[(bank, oracle_k)] - U[(bank, FIXED_K)]
        row = {
            "bank_id": bank,
            "mechanism_cell_id": cell_of[bank],
            "outer_fold": fold_of[bank],
            "K_ref_minus_f": fold_baselines[fold_of[bank]],
            "K_fix": FIXED_K,
            "U_K0": U[(bank, 0)],
            "U_K1": U[(bank, 1)],
            "U_K2": U[(bank, 2)],
            "full_state_oracle_K": oracle_k,
            "aligned_full_state_headroom": ceiling,
            "actual_selector_K": selector[bank],
            "actual_selector_gain_vs_Kfix": U[(bank, selector[bank])]
            - U[(bank, FIXED_K)],
        }
        if row["actual_selector_gain_vs_Kfix"] > ceiling + TOL:
            violation_count += 1
        for policy_id, policy_choices in choices.items():
            action = policy_choices[bank]
            gain = U[(bank, action)] - U[(bank, FIXED_K)]
            row[f"{policy_id}_K"] = action
            row[f"{policy_id}_gain"] = gain
            if gain > ceiling + TOL:
                violation_count += 1
        rows.append(row)
    write_csv(OUT / "aligned_bank_ledger.csv", rows)

    ceiling_by_bank = {
        row["bank_id"]: float(row["aligned_full_state_headroom"]) for row in rows
    }
    reps, plan, plan_manifest = C.load_bootstrap_plan()
    point, draws = C.bootstrap_member(ceiling_by_bank, reps, plan)
    ci = [percentile(draws, 0.025), percentile(draws, 0.975)]

    frontier = list(
        csv.DictReader(
            (
                SOURCE / "summaries" / "08_full_lambda_replay_status.csv"
            ).open()
        )
    )
    actual = list(
        csv.DictReader(
            (
                SOURCE
                / "summaries"
                / "02_executed_policy_operational_contrasts.csv"
            ).open()
        )
    )
    attained = [float(row["executed_mean_delta_op"]) for row in frontier]
    attained.extend(
        float(row["contrast_vs_fixedK2"])
        for row in actual
        if row["policy"] != "global_fixed_K__no_probe_survey"
    )
    max_attained = max(attained)

    legacy = next(csv.DictReader(LEGACY_GM.open()))
    kref_values = sorted(set(fold_baselines.values()))
    identity = {
        "schema": "D2_V4_BASELINE_IDENTITY_V1",
        "K_ref_minus_f": fold_baselines,
        "K_ref_unique_values": kref_values,
        "K_fix": FIXED_K,
        "K_safe_cohort_wrapper": FIXED_K,
        "K_safe_note": (
            "The cohort-level simultaneous-band wrapper returns the executed "
            "fixed comparator K=2 when no learned whole-policy member qualifies. "
            "This is distinct from the fold-specific K_ref used inside the "
            "bank-level score."
        ),
        "score_fallback_note": (
            "The bank-level gated score reverts to fold-specific K_ref=1; that "
            "internal fallback is not itself a guarantee relative to executed "
            "K_fix=2."
        ),
    }
    (OUT / "baseline_identity.json").write_text(json.dumps(identity, indent=2) + "\n")

    result = {
        "schema": "D2_V4_CONTRACT_ALIGNED_FULL_STATE_CEILING_V1",
        "status": "ALIGNED_CEILING_RECONSTRUCTED",
        "run_role": "READ_ONLY_DESCRIPTIVE_FROZEN_LEDGER_AUDIT",
        "n_banks": len(banks),
        "n_cells": len(set(cell_of.values())),
        "cost_and_action_contract": {
            "baseline": "executed fixed K=2",
            "K_levels": list(C.K_LEVELS),
            "executor": C.EXEC_EXECUTOR,
            "commitment_mode": C.EXEC_MODE,
            "exercise_mode": C.EXEC_EXERCISE,
            "phi": C.cost_constants()["primary_phi"],
            "information_cost": 0.0,
            "scale": "operational",
        },
        "aligned_empirical_full_state_headroom": point,
        "descriptive_cell_stratified_bootstrap_95_interval": ci,
        "max_executed_frontier_gain": max_attained,
        "recovered_fraction": None,
        "recovered_fraction_status": "NOT_DEFINED_NONPOSITIVE_ATTAINED_GAIN",
        "pointwise_ceiling_violations": violation_count,
        "G_X_status": "NOT_IDENTIFIABLE_FROM_FROZEN_LEDGER",
        "G_XZ_status": "NOT_IDENTIFIABLE_FROM_FROZEN_LEDGER",
        "legacy_cross_fitted_quantity": {
            "point": float(legacy["G_M_point"]),
            "interval": [
                float(legacy["simultaneous_ci_lo"]),
                float(legacy["simultaneous_ci_hi"]),
            ],
            "label": "DESCRIPTIVE_CROSS_FITTED_FULL_STATE_ROUTING_QUANTITY",
            "strict_E2_ceiling": False,
            "reason": (
                "It uses a separate oracle evaluation ledger and evaluation "
                "fold/seed stream; it is not a pathwise numerical ceiling for "
                "the E2 counterfactual ledger."
            ),
        },
        "interpretation": (
            "The aligned quantity is the empirical per-bank maximum over the "
            "same executed K action paths used by E2, minus executed fixed K=2. "
            "It is therefore a pathwise ceiling for the frozen frontier. The "
            "ideal observable-information optima G_X and G_XZ are not identified."
        ),
        "hashes": {
            "executed_utility_by_bank_K": sha256_file(
                SOURCE / "raw" / "executed_utility_by_bank_K.csv"
            ),
            "frontier_summary": sha256_file(
                SOURCE / "summaries" / "08_full_lambda_replay_status.csv"
            ),
            "legacy_GM_summary": sha256_file(LEGACY_GM),
            "bootstrap_plan_manifest": sha256_file(
                C.RAW / "primary_bootstrap_plan_manifest.csv"
            ),
            "resample_plan_hash": plan_manifest[0]["resample_plan_hash"],
        },
    }
    (OUT / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if violation_count == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
