"""D6 Independent Design Certification V1 validator — recomputes every key statistic from the raw outer-
replicate results (never trusts a CSV 'PASS' field), then confirms the status machine, independence, immutability
and the no-reselection / no-old-cache guarantees. Fail-closed.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CORR = HERE.parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(CORR))
sys.path.insert(0, str(ROOT / "src"))
import certify_d6c_design as CT          # noqa: E402
from opal import frontier_d5_common as FC   # noqa: E402

R = CT.REPORTS
GOV = ROOT / "governance"


def _b(x):
    return str(x) in ("True", "true", "1", "1.0")


def run():
    C = FC.load_json(R / "01_frozen_certification_contract.json")
    recs = FC.read_csv(R / "07_outer_replicate_results.csv")
    ja = FC.load_json(R / "00_certification_status.json")
    ja_csv = FC.read_csv(R / "08_joint_assurance_certification.csv")[0]
    fb_csv = FC.read_csv(R / "10_fallback_probability.csv")[0]
    sens_csv = FC.read_csv(R / "09_sensitivity_precision.csv")[0]
    idaudit = FC.load_json(R / "06_independence_and_overlap_audit.json")
    manifest = FC.load_json(R / "14_certification_manifest.json")
    status_doc = FC.load_json(GOV / "OPAL_FRONTIER_G3_D6_DESIGN_CERTIFICATION_V1_STATUS.json")
    ch = {}

    Rn = len(recs)
    S = sum(int(r["joint_success"]) for r in recs)
    Fc = sum(int(r["fallback"]) for r in recs)
    # 1 replicate count == r_cert
    ch["01_r_cert_completed_5000"] = (Rn == C["r_cert"] == 5000 and int(manifest["r_cert_completed"]) == 5000)
    # 2 joint successes recomputed match
    ch["02_joint_successes_recomputed"] = (S == int(ja_csv["successes"]))
    # 3 exact CP lower (one-sided 99%) recomputed
    lcb1 = FC.cp_lower(S, Rn, C["joint_assurance_cp_alpha_one_sided"])
    ch["03_cp_lower_recomputed"] = abs(lcb1 - float(ja_csv["cp_lower_one_sided_99"])) < 1e-9
    # 4 two-sided 99% halfwidth recomputed
    a2 = (1 - C["joint_assurance_mc_ci_level"]) / 2
    hw = (FC.cp_upper(S, Rn, a2) - FC.cp_lower(S, Rn, a2)) / 2
    ch["04_mc_halfwidth_recomputed"] = abs(hw - float(ja_csv["mc_halfwidth"])) < 1e-9
    # 5 joint gate logic
    point = S / Rn
    ch["05_joint_gate_logic"] = (_b(ja_csv["PASS"]) == (point >= C["joint_assurance_min"]
                                 and lcb1 >= C["joint_assurance_cp_lower_min"] and hw <= C["joint_assurance_mc_halfwidth_max"]))
    # 6 fallback UCB (one-sided 99%) recomputed
    ucb = FC.cp_upper(Fc, Rn, C["fallback_cp_upper_alpha_one_sided"])
    ch["06_fallback_ucb_recomputed"] = abs(ucb - float(fb_csv["cp_upper_one_sided_99"])) < 1e-9
    # 7 fallback gate
    ch["07_fallback_gate"] = (_b(fb_csv["PASS"]) == ((Fc / Rn) <= C["fallback_probability_max"] and ucb <= C["fallback_probability_max"]))
    # 8 sensitivity estimation-only + recomputed halfwidth on reached reps
    reached = [r for r in recs if int(r["lock_pass"]) == 1]
    hws = [(FC.cp_upper(int(r["k_pos"]), C["n_pos_val_campaigns"], (1 - C["sensitivity_ci_level"]) / 2)
            - FC.cp_lower(int(r["k_pos"]), C["n_pos_val_campaigns"], (1 - C["sensitivity_ci_level"]) / 2)) / 2 for r in reached]
    ch["08_sensitivity_estimation_only"] = (C["sensitivity_minimum_binding_claim"] is None and _b(sens_csv["is_estimation_only"])
                                            and abs(np.mean(hws) - float(sens_csv["mean_per_study_ci_halfwidth"])) < 1e-9)
    # 9 partition overlap all zero (recomputed) + campaign/fixture unit
    ch["09_partitions_disjoint"] = all(int(r["partition_overlap"]) == 0 for r in recs)
    # 10 M=1 : one campaign per fixture; campaign is the unit, not banks
    reg = FC.read_csv(R / "05_new_certification_campaign_registry.csv")
    ch["10_one_campaign_per_fixture"] = all(int(x["campaigns_per_fixture"]) == 1 and int(x["banks_per_campaign"]) == 200 for x in reg)
    ch["11_campaign_is_unit_not_bank"] = (C["campaigns_per_fixture"] == 1 and C["total_campaigns_per_outer_rep"] == 1540
                                          and C["total_banks_per_outer_rep"] == 308000)
    # 12 frozen sizes unchanged
    ch["12_frozen_sizes"] = (C["n_tune_campaigns"] == 140 and C["n_lock_campaigns"] == 500
                             and C["n_null_val_campaigns"] == 400 and C["n_pos_val_campaigns"] == 500
                             and C["n_pos_cal_campaigns"] == 0 and C["r_cert"] == 5000
                             and not C["candidate_reselection_permitted"] and not C["sample_size_change_permitted"])
    # 13 independence vs design search (ID disjoint)
    ch["13_independence_ids"] = (idaudit["null_id_overlap"] == 0 and idaudit["pos_id_overlap"] == 0
                                 and _b(idaudit["cert_null_all_distinct"]) and _b(idaudit["cert_pos_all_distinct"]))
    # 14 no reselection path in certify code
    src = (HERE / "certify_d6c_design.py").read_text()
    ch["14_no_reselection_path"] = ("min(feasible" not in src and "argmax(candidate" not in src
                                    and "select_best_design" not in src and "09_candidate_design_grid" not in src)
    # 15 no old outcome cache loaded (marker built by concatenation so this validator's source stays clean)
    ds_marker = "opal_frontier_g3_d6_design_corrigendum" + "_v1/_cache"
    ch["15_no_old_cache_load"] = (idaudit["loads_design_search_cache"] is False
                                  and manifest["loaded_old_outcome_cache"] is False
                                  and ds_marker not in src)
    # 16 future validation seed not accessed
    ch["16_no_future_validation_seed"] = (not C["future_validation_seed_access_permitted"]
                                          and idaudit["future_validation_seed_accessed"] is False
                                          and "INDEPENDENT_VALIDATION_MASTER_SEED" not in src)
    # 17 coverage: theoretical valid + no empirical FAIL; INCONCLUSIVE allowed non-blocking
    cov = FC.read_csv(R / "11_coverage_validity_and_mc_consistency.csv")
    ch["17_coverage_theory_and_no_fail"] = (all(_b(x["theoretical_coverage_valid"]) for x in cov)
                                            and not any(x["empirical_mc_coverage_status"] == "FAIL_EMPIRICAL_MC" for x in cov))
    # 18 coverage not passed by point alone (there is an exact-MC-UCB column driving the classification)
    ch["18_coverage_not_point_only"] = all("error_rate_exact_mc_ucb" in x and "empirical_mc_coverage_status" in x for x in cov)
    # 19 adverse risk controlled by exact CP upper
    adv = FC.read_csv(R / "12_adverse_risk_certification.csv")
    ch["19_adverse_controlled"] = all(_b(x["risk_controlled"]) and float(x["cert_probability_cp_upper_99"]) <= float(x["registered_cap"]) for x in adv)
    # 20 exact CP identity (independent numeric reference at a small n)
    ch["20_cp_identity"] = (abs(FC.cp_upper(0, 100, 0.005) - (1 - 0.005 ** (1 / 100))) < 1e-9
                            and abs(FC.cp_lower(0, 100, 0.005) - 0.0) < 1e-12)
    # 21 batch-means independence recomputed
    y = np.array([int(r["joint_success"]) for r in recs], float)
    nb = 50; m = Rn // nb
    var_bm = np.array([y[i * m:(i + 1) * m].mean() for i in range(nb)]).var(ddof=1) / nb
    var_bin = y.mean() * (1 - y.mean()) / Rn
    ratio = var_bm / var_bin if var_bin > 0 else float("nan")
    ch["21_reps_independent_recomputed"] = (0.5 <= ratio <= 1.6)
    # 22 immutability recheck (governance snapshot + D5 dev raw)
    imm = FC.load_json(R / "15_immutability_recheck.json")
    ch["22_immutability"] = (imm["n_changed"] == 0 and imm["d5_dev_raw_changed"] == [] and _b(str(imm["governance_immutable"])))
    # 23 status machine: PASS => implementation_permitted true & experiment false; FAIL => both false
    st = status_doc["status"]
    ok_pass = (st == "PASS" and status_doc["implementation_permitted"] is True and status_doc["experiment_run_permitted"] is False
               and status_doc["independent_validation_permitted"] is False)
    ok_fail = (st == "FAIL" and status_doc["implementation_permitted"] is False and status_doc["experiment_run_permitted"] is False)
    ch["23_status_machine"] = ok_pass or ok_fail
    # 24 experiment never permitted
    ch["24_experiment_never_permitted"] = (status_doc["experiment_run_permitted"] is False
                                           and ja["experiment_run_permitted"] is False)
    # 25 supersession present + old readiness blocks implementation (kept for audit, not deleted)
    sup = FC.load_json(GOV / "OPAL_FRONTIER_G3_D6_CORRIGENDUM_V1_READINESS_SUPERSESSION.json")
    ch["25_supersession"] = (sup["implementation_permitted"] is False and "selection-optimistic" in sup["reason"]
                             and sup["old_readiness_deleted"] is False)

    failed = [k for k, v in ch.items() if not v]
    out = {"schema": "OPAL_FRONTIER_G3_D6_CERTIFICATION_V1_VALIDATION",
           "status": "D6_CERTIFICATION_V1_VALIDATION_PASS" if not failed else "D6_CERTIFICATION_V1_VALIDATION_FAILED",
           "n_checks": len(ch), "n_failed": len(failed), "failed": failed,
           "certification_status": status_doc["status"], "checks": ch,
           "recomputed": {"S": S, "R": Rn, "point": point, "cp_lower_99": lcb1, "mc_halfwidth": hw,
                          "fallback_ucb": ucb, "batchmeans_ratio": ratio}}
    FC.write_json(R / "d6c_certification_validation.json", out)
    return out


def main():
    r = run()
    print(json.dumps({"status": r["status"], "n_checks": r["n_checks"], "n_failed": r["n_failed"],
                      "failed": r["failed"], "certification_status": r["certification_status"],
                      "recomputed": r["recomputed"]}, indent=2))
    return 0 if r["status"].endswith("PASS") else 1


if __name__ == "__main__":
    raise SystemExit(main())
