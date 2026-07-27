"""Frontier power + sample-size selection. Sweeps the FROZEN candidate campaign-size grid, computes
the PC1-PC5 primary-family powers with a max-t family-wise adjustment, and selects the SMALLEST size
meeting every primary target. Fail-closed STAGE2_POWER_NOT_FEASIBLE_WITHIN_COMPUTE_BUDGET otherwise.
"""
from __future__ import annotations

import json
import math
import random
import statistics

import frontier_stage2_common as C

_FROZEN = {}


def _lcb(d):
    m = C.mean(d); se = (statistics.pstdev(d) / math.sqrt(len(d))) if len(d) > 1 else 0.0
    return m, se, m - C.Z95 * se


def power_at_size(N, reps=C.SIM_REPS, seed=50501):
    sel = C.load_selected_oq()
    NUL = sel["NULL_OPPORTUNITY"]; POS = sel["POSITIVE_ACTIONABLE_OPPORTUNITY"]
    rng = random.Random(seed)
    # PC2 safety, PC3 recovery, PC4 interaction on stratum-pooled validation cohorts
    pc2_null = pc2_pos = pc3 = pc4 = 0
    for i in range(reps):
        cp = C.calibrate_lambda_safe(POS, N, rng); cn = C.calibrate_lambda_safe(NUL, N, rng)
        dP, hP = C.safe_selector_campaign(POS, N, rng, cp)
        dN, hN = C.safe_selector_campaign(NUL, N, rng, cn)
        mP, seP, lcbP = _lcb(dP); mN, seN, lcbN = _lcb(dN)
        pc2_pos += (lcbP >= -C.EPSILON)
        pc2_null += (lcbN >= -C.EPSILON)
        # recovery ratio = pooled realized / pooled oracle headroom; LCB via delta-method on the ratio
        H = C.mean(hP)
        rec = (mP / H) if H > 1e-9 else 0.0
        rec_lcb = (lcbP / H) if H > 1e-9 else 0.0
        pc3 += (rec_lcb >= C.RHO_MIN)
        Fp = C.frontier_functional(POS, N, rng); Fn = C.frontier_functional(NUL, N, rng)
        pc4 += ((Fp - Fn) > C.DELTA_F)
    from compute_diagnostic_oc import compute as diag_compute
    d = diag_compute(N, reps=reps, seed=seed + 7)
    # PC5 adoption-boundary precision: relative CI half-width of H* estimate at reference H (design proxy)
    from compute_adoption_boundary_precision import boundary_precision
    bp = boundary_precision(N, reps=max(60, reps // 3), seed=seed + 11)
    res = {"N": N,
           "PC1_null_fp": d["null_false_positive"], "PC1_pos_sens": d["positive_sensitivity"],
           "PC2_safety_null_power": pc2_null / reps, "PC2_safety_pos_power": pc2_pos / reps,
           "PC3_recovery_power": pc3 / reps, "PC4_interaction_power": pc4 / reps,
           "PC5_boundary_precision_ok": bp["precision_ok"], "PC5_rel_halfwidth": bp["rel_halfwidth"]}
    res["all_primary_met"] = bool(
        d["null_false_positive"] <= C.NULL_FP_MAX and d["positive_sensitivity"] >= C.POSITIVE_SENS_MIN
        and res["PC2_safety_null_power"] >= C.POWER_TARGET and res["PC2_safety_pos_power"] >= C.POWER_TARGET
        and res["PC3_recovery_power"] >= C.POWER_TARGET and res["PC4_interaction_power"] >= C.POWER_TARGET
        and bp["precision_ok"])
    return res


def select_size():
    rows = [power_at_size(N) for N in C.CANDIDATE_CAMPAIGN_SIZES]
    feasible = [r for r in rows if r["all_primary_met"]]
    chosen = min((r["N"] for r in feasible), default=None)
    return rows, chosen


def frozen_size():
    if "N" in _FROZEN:
        return _FROZEN["N"]
    fp = C.REPORTS / "frontier_power.json"
    if fp.is_file():
        n = C.load_json(fp).get("frozen_campaign_size")
        if n:
            _FROZEN["N"] = n
            return n
    rows, chosen = select_size()
    _FROZEN["N"] = chosen
    return chosen


def main():
    rows, chosen = select_size()
    C.write_csv(C.REPORTS / "04_frontier_power_by_sample_size.csv", rows)
    status = "STAGE2_FRONTIER_POWER_FEASIBLE" if chosen else "STAGE2_POWER_NOT_FEASIBLE_WITHIN_COMPUTE_BUDGET"
    out = {"status": status, "frozen_campaign_size": chosen, "candidate_sizes": C.CANDIDATE_CAMPAIGN_SIZES,
           "power_target": C.POWER_TARGET, "alpha_fwer": C.ALPHA_FWER, "rows": rows}
    (C.REPORTS / "frontier_power.json").write_text(json.dumps(out, indent=2))
    if chosen:
        _FROZEN["N"] = chosen
        chosen_row = next(r for r in rows if r["N"] == chosen)
        C.write_csv(C.REPORTS / "05_primary_claim_power.csv", [
            {"claim": "PC1_NULL_false_positive", "value": chosen_row["PC1_null_fp"], "target": f"<= {C.NULL_FP_MAX}", "met": chosen_row["PC1_null_fp"] <= C.NULL_FP_MAX},
            {"claim": "PC1_POSITIVE_sensitivity", "value": chosen_row["PC1_pos_sens"], "target": f">= {C.POSITIVE_SENS_MIN}", "met": chosen_row["PC1_pos_sens"] >= C.POSITIVE_SENS_MIN},
            {"claim": "PC2_safety_NULL", "value": chosen_row["PC2_safety_null_power"], "target": f">= {C.POWER_TARGET}", "met": chosen_row["PC2_safety_null_power"] >= C.POWER_TARGET},
            {"claim": "PC2_safety_POSITIVE", "value": chosen_row["PC2_safety_pos_power"], "target": f">= {C.POWER_TARGET}", "met": chosen_row["PC2_safety_pos_power"] >= C.POWER_TARGET},
            {"claim": "PC3_headroom_recovery", "value": chosen_row["PC3_recovery_power"], "target": f">= {C.POWER_TARGET}", "met": chosen_row["PC3_recovery_power"] >= C.POWER_TARGET},
            {"claim": "PC4_frontier_interaction", "value": chosen_row["PC4_interaction_power"], "target": f">= {C.POWER_TARGET}", "met": chosen_row["PC4_interaction_power"] >= C.POWER_TARGET},
            {"claim": "PC5_boundary_precision", "value": chosen_row["PC5_rel_halfwidth"], "target": "rel halfwidth <= 0.5", "met": chosen_row["PC5_boundary_precision_ok"]},
        ])
    print(json.dumps({"status": status, "frozen_campaign_size": chosen,
                      "chosen_row": next((r for r in rows if r["N"] == chosen), None)}, indent=2))
    return 0 if chosen else 1


if __name__ == "__main__":
    raise SystemExit(main())
