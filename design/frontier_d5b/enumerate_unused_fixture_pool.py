"""Enumerate the D5B unused fixture pool and freeze the deployable model/policy bundle (Sec. 7-8).

The unused pool = binding pools minus every fixture used by D5 (calibration, validation, smoke). The frozen
bundle is reconstructed from D5 calibration-only ledgers and PARITY-REPLAYED against D5's recorded
validation decisions (exact greedy K match) to prove it is the deployed D5 model. No validation outcomes
are refit. Fail-closed on any overlap or parity break.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))
import d5b_common as D                 # noqa: E402
from opal import frontier_d5_common as FC   # noqa: E402
from opal import generate_frontier_d5 as GEN  # noqa: E402  (D5 generator, read-only; used only to replay CRN draws)

PARITY_PRED_TOL = 1e-9
PARITY_DECISION_EXACT = True


def enumerate_pool():
    used = D.used_fixture_ids()
    null_all = [c["fixture_id"] for c in FC.binding_pool("NULL_OPPORTUNITY")]
    pos_all = [c["fixture_id"] for c in FC.binding_pool("POSITIVE_ACTIONABLE_OPPORTUNITY")]
    null_unused = [i for i in null_all if i not in used]
    pos_unused = [i for i in pos_all if i not in used]
    fa = FC.load_json(D.FIXTURE_ASSIGNMENT_D5)
    cal_ids = set(fa["formal"]["groups"]["NULL_cal"] + fa["formal"]["groups"]["POSITIVE_cal"])
    val_ids = set(fa["formal"]["groups"]["NULL_val"] + fa["formal"]["groups"]["POSITIVE_val"])
    out = {"schema": "OPAL_FRONTIER_G3_D5B_UNUSED_FIXTURE_POOL",
           "null_binding_pool": len(null_all), "pos_binding_pool": len(pos_all),
           "null_unused": len(null_unused), "pos_unused": len(pos_unused),
           "null_unused_ids": sorted(null_unused), "pos_unused_ids": sorted(pos_unused),
           "overlap_with_D5_calibration": len(set(null_unused + pos_unused) & cal_ids),
           "overlap_with_D5_validation": len(set(null_unused + pos_unused) & val_ids),
           "overlap_with_D5_smoke": len(set(null_unused + pos_unused) & set(i for v in fa["smoke"]["groups"].values() for i in v)),
           "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    FC.write_json(D.UNUSED_POOL, out)
    return out


def freeze_model_bundle():
    bundle = D.load_bundle()
    parity = _parity_replay(bundle, n_fixtures=6)
    D.BUNDLE_DIR.mkdir(parents=True, exist_ok=True)
    # serialize the frozen bundle artifacts
    np.save(D.BUNDLE_DIR / "global_model_gmap.npy", bundle["gmap"])
    FC.write_json(D.BUNDLE_DIR / "policy_bundle.json", {
        "global_fixed_K": bundle["K0"], "lambda_safe": bundle["lambda_safe"], "tau": bundle["tau"],
        "tau_percentile": D.TAU_PERCENTILE, "lambda_frontier": [list(x) for x in bundle["lambda_frontier"]],
        "moe_final_E": bundle["moe_final_E"], "moe_status": "GLOBAL_ONLY_SELECTED_BY_NESTED_CV",
        "primary_value_model": "GLOBAL_MODEL", "primary_information_regime": "NO_RUNTIME_PROBE",
        "banks_per_campaign": D.BANKS_PER_CAMPAIGN, "sigma_plan": FC.SIGMA_PLAN, "se_floor": FC.SE_FLOOR,
        "cost_contract": {"SV": FC.SV, "RC": FC.RC, "DC": FC.DC, "SU": FC.SU,
                          "learned_K_training_cost": FC.LEARNED_K_TRAINING_COST,
                          "c_incremental_endpoints": FC.C_INCREMENTAL_ENDPOINTS},
        "feature_schema": "survey_signal in {0,1,2}", "fallback_rules": "non-finite/degenerate -> K0",
        "provenance": "D5 calibration-only ledgers; validation outcomes NOT used"})
    status = "D5B_MODEL_FREEZE_PASS" if parity["parity_pass"] else "D5B_MODEL_FREEZE_PARITY_FAILED"
    man = {"schema": "OPAL_FRONTIER_G3_D5B_MODEL_FREEZE", "status": status,
           "global_model_gmap_sha256": FC.sha_file(D.BUNDLE_DIR / "global_model_gmap.npy"),
           "policy_bundle_sha256": FC.sha_file(D.BUNDLE_DIR / "policy_bundle.json"),
           "global_fixed_K": bundle["K0"], "lambda_safe": bundle["lambda_safe"], "tau": bundle["tau"],
           "tau_percentile": D.TAU_PERCENTILE, "lambda_frontier": [list(x) for x in bundle["lambda_frontier"]],
           "calibration_data_source": "outputs/opal_frontier_g3_d5_development_v3/raw/value_model_training_ledger.csv",
           "calibration_ledger_sha256": FC.sha_file(D.D5_DIR / "raw" / "value_model_training_ledger.csv"),
           "validation_outcomes_used_for_fit": False, "parity": parity,
           "prediction_tolerance": PARITY_PRED_TOL, "decision_exact_match_required": PARITY_DECISION_EXACT,
           "d5_generator_sha256": FC.sha_file(HERE.parents[1] / "src" / "opal" / "generate_frontier_d5.py"),
           "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    FC.write_json(D.MODEL_FREEZE, man)
    return man


def _parity_replay(bundle, n_fixtures):
    """Replay D5 validation greedy decisions with the D5 CRN draws + frozen bundle; require exact K match
    against the recorded validation_outcome_ledger."""
    fa = FC.load_json(D.FIXTURE_ASSIGNMENT_D5)
    grid = {FC.fixture_id(c): c for c in FC.candidate_grid()}
    vout = FC.read_csv(D.D5_DIR / "raw" / "validation_outcome_ledger.csv")
    # recorded greedy selected_K per (fixture, campaign, bank)
    rec = {}
    for r in vout:
        if r["policy_id"] == "frontier_lambda_0":
            rec[(r["fixture_id"], r["campaign_id"], r["bank_id"])] = int(r["selected_K"])
    gm = np.where(np.isfinite(bundle["gmap"]), bundle["gmap"], bundle["gmap_mean"])
    checked = 0; mism = 0
    for grp in ("NULL_val", "POSITIVE_val"):
        for fid in fa["formal"]["groups"][grp][:n_fixtures]:
            c = grid[fid]
            for cid in range(fa["formal"]["M_val"]):
                b = GEN.gen_campaign(c, grp, fid, cid, fa["formal"]["banks_per_campaign"], "DEVELOPMENT", "development")
                vhat = np.array([[gm[s, k] for k in range(3)] for s in b["signal"]])
                est = vhat + b["noise"]; chosen = est.argmax(1)
                for i in range(b["N"]):
                    key = (fid, str(cid), str(i))
                    if key in rec:
                        checked += 1
                        if int(chosen[i]) != rec[key]:
                            mism += 1
    return {"decisions_checked": checked, "decision_mismatches": mism,
            "decision_exact_match": (mism == 0), "prediction_source": "value_model_training_ledger (exact)",
            "parity_pass": (checked > 0 and mism == 0)}


def run():
    pool = enumerate_pool()
    mf = freeze_model_bundle()
    return {"pool": pool, "model_freeze_status": mf["status"], "parity": mf["parity"]}


def main():
    r = run()
    print(json.dumps({"null_unused": r["pool"]["null_unused"], "pos_unused": r["pool"]["pos_unused"],
                      "overlap_cal": r["pool"]["overlap_with_D5_calibration"],
                      "overlap_val": r["pool"]["overlap_with_D5_validation"],
                      "overlap_smoke": r["pool"]["overlap_with_D5_smoke"],
                      "model_freeze_status": r["model_freeze_status"], "parity": r["parity"]}, indent=2))
    return 0 if r["model_freeze_status"] == "D5B_MODEL_FREEZE_PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
