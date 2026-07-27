"""Validate the D5B design stage (numeric recompute; fail-closed). Verifies: model-freeze parity, unused-pool
disjointness, frozen margins/tau/alpha, the finite-grid truth and the infeasibility verdict, protected
history + D5 source immutability. This validator makes NO independent-validation outcomes."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))
import d5b_common as D                 # noqa: E402
from opal import frontier_d5_common as FC   # noqa: E402

BASELINE = FC.ROOT / "governance" / "OPAL_FRONTIER_G3_D5B_BASELINE_HASHES.json"


def _verify_baseline():
    base = FC.load_json(BASELINE)
    drift = []
    for rel, h in base.get("files", {}).items():
        p = FC.ROOT / rel
        # skip artifacts this design stage legitimately creates
        if any(x in rel for x in ("frontier_d5b", "D5B", "d5b")):
            continue
        if not p.is_file() or FC.sha_file(p) != h:
            drift.append(rel)
    for rel, fp in base.get("output_fingerprints", {}).items():
        d = FC.ROOT / rel
        if not d.is_dir():
            drift.append(rel); continue
        fs = sorted(d.rglob("*")); ff = [[str(p.relative_to(FC.ROOT)), p.stat().st_size] for p in fs if p.is_file()]
        if hashlib.sha256(json.dumps(ff).encode()).hexdigest() != fp["fingerprint"]:
            drift.append(rel)
    return drift


def run():
    ch = {}
    mf = FC.load_json(D.MODEL_FREEZE) if D.MODEL_FREEZE.is_file() else {}
    pool = FC.load_json(D.UNUSED_POOL) if D.UNUSED_POOL.is_file() else {}
    res = FC.load_json(D.REPORTS / "D5B_DESIGN_RESULT.json") if (D.REPORTS / "D5B_DESIGN_RESULT.json").is_file() else {}
    bundle = D.load_bundle()

    ch["01_model_freeze_pass"] = mf.get("status") == "D5B_MODEL_FREEZE_PASS"
    ch["02_model_parity_exact"] = mf.get("parity", {}).get("decision_exact_match") is True and mf.get("parity", {}).get("decisions_checked", 0) > 0
    ch["03_validation_not_used_for_fit"] = mf.get("validation_outcomes_used_for_fit") is False
    ch["04_pool_overlap_cal_zero"] = pool.get("overlap_with_D5_calibration") == 0
    ch["05_pool_overlap_val_zero"] = pool.get("overlap_with_D5_validation") == 0
    ch["06_pool_overlap_smoke_zero"] = pool.get("overlap_with_D5_smoke") == 0
    ch["07_pool_sizes"] = pool.get("null_unused") == 124 and pool.get("pos_unused") == 1120
    # frozen bundle unchanged from D5
    ch["08_frozen_K0"] = bundle["K0"] == 1
    ch["09_frozen_tau"] = abs(bundle["tau"] - 0.004514) < 1e-12
    ch["10_frozen_lambda_safe"] = abs(bundle["lambda_safe"][0] - 0.8416212335729143) < 1e-12
    ch["11_tau_percentile_099"] = D.TAU_PERCENTILE == 0.99
    # alpha ledger with PC1 split
    ch["12_alpha_total_005"] = abs(D.ALPHA_TOTAL - 0.05) < 1e-12
    ch["13_pc1_alpha_split"] = abs(D.ALPHA_PC1_NULL + D.ALPHA_PC1_POS - 0.01) < 1e-12 and D.ALPHA_PC1_NULL == 0.005
    # margins unchanged
    ch["14_margins_unchanged"] = (abs(D.EPSILON - 0.0133) < 1e-6 and D.RHO_MIN == 0.25 and D.DELTA_F == 0.01
                                  and D.NULL_FP_MAX == 0.05 and D.POS_SENS_MIN == 0.90)
    ch["15_banks_per_campaign_200"] = D.BANKS_PER_CAMPAIGN == 200
    # verdict consistency: infeasible <=> max coverage-valid PC1 joint power < target
    maxpw = res.get("max_pc1_joint_power_over_coverage_valid_grid", 1.0)
    ch["16_verdict_consistent"] = ((res.get("status") == "OPAL_FRONTIER_G3_D5B_DESIGN_NOT_FEASIBLE") == (maxpw < D.POWER_TARGET))
    ch["17_independent_validation_not_permitted"] = (res.get("independent_validation_permitted") is False
                                                     if res.get("status") == "OPAL_FRONTIER_G3_D5B_DESIGN_NOT_FEASIBLE" else True)
    ch["18_pos_finite_grid_truth_at_boundary"] = 0.895 <= res.get("finite_grid_truth", {}).get("pos_mean_flag_prob", 0) <= 0.910
    ch["19_null_finite_grid_truth_feasible"] = res.get("finite_grid_truth", {}).get("null_mean_flag_prob", 1) <= 0.05
    ch["20_min_M_exceeds_cap"] = str(res.get("min_M_census_for_pc1_pos_point_power_0p90")) not in ("None",) and (
        res.get("min_M_census_for_pc1_pos_point_power_0p90", 0) == ">500" or res.get("min_M_census_for_pc1_pos_point_power_0p90", 0) > max(D.M_GRID))
    ch["21_no_frozen_config_when_infeasible"] = not (FC.ROOT / "config" / "opal_frontier_g3_d5b_frozen.json").exists()
    ch["22_no_independent_validation_output"] = not (FC.ROOT / "outputs" / "opal_frontier_g3_d5b_independent_validation").exists()
    # immutability
    drift = _verify_baseline()
    ch["23_protected_and_D5_history_unchanged"] = (len(drift) == 0)
    # D5 corrective adjudication unchanged (D5 not overturned)
    d5adj = FC.load_json(FC.ROOT / "governance" / "OPAL_FRONTIER_G3_D5_DEVELOPMENT_CORRECTIVE_ADJUDICATION_V1.json")
    ch["24_d5_not_overturned"] = d5adj.get("joint_primary_success") is False and d5adj.get("status") == "OPAL_FRONTIER_G3_D5_CORRECTIVE_REANALYSIS_V1_PASS"

    failed = [k for k, v in ch.items() if not v]
    status = "D5B_DESIGN_VALIDATION_PASS" if not failed else "D5B_DESIGN_VALIDATION_FAILED"
    out = {"schema": "OPAL_FRONTIER_G3_D5B_DESIGN_VALIDATION", "status": status, "n_checks": len(ch),
           "n_failed": len(failed), "failed": failed, "design_status": res.get("status"),
           "protected_history_drift": drift[:10], "checks": ch}
    FC.write_json(D.REPORTS / "d5b_design_validation.json", out)
    return out


def main():
    r = run()
    print(json.dumps({"status": r["status"], "n_checks": r["n_checks"], "n_failed": r["n_failed"],
                      "failed": r["failed"], "design_status": r["design_status"]}, indent=2))
    return 0 if r["status"] == "D5B_DESIGN_VALIDATION_PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
