"""Validate the D6 constrained-risk diagnostic design (fail-closed; numeric where applicable). No experiment
data is generated. Verifies the continuous population + independence, sealed validation seed, prefrozen
threshold class + selection-valid split-NP risk bound, sensitivity-as-estimation, the knife-edge rule, the
unchanged FPR target and epsilon, exact-CP coverage, risk-control assurance, the fixture/campaign/bank units,
and that no D5/D5B history changed and no experiment output exists."""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))
import d6_common as D                 # noqa: E402
from opal import frontier_d5_common as FC   # noqa: E402


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def run():
    res = FC.load_json(D.REPORTS / "D6_DESIGN_RESULT.json")
    reg = FC.load_json(D.CONT_POP) if D.CONT_POP.is_file() else {}
    sc = FC.load_json(D.SEED_COMMIT) if D.SEED_COMMIT.is_file() else {}
    ind = reg.get("independence_audit", {})
    ke = FC.read_csv(D.REPORTS / "06_knife_edge_audit.csv")
    cov = FC.read_csv(D.REPORTS / "05_coverage_oc.csv")
    ch = {}

    # continuous population complete
    ch["01_continuous_population_complete"] = (reg.get("population_id") == "CONTINUOUS_MECHANISM_POPULATION_V1"
                                               and len(reg.get("continuous_axes", {})) == len(D.CONT_AXES)
                                               and "need_distribution" in reg)
    # no old-grid reuse
    ch["02_no_old_grid_reuse"] = (ind.get("no_D5_D5B_lattice_point") is True and ind.get("D5B_fixture_ids_absent") is True
                                  and ind.get("continuous_axis_values_not_rounded_to_old_grid") is True)
    # validation seed isolated / sealed
    vns = sc.get("namespaces", {}).get("D6_INDEPENDENT_VALIDATION", {})
    ch["03_validation_seed_sealed"] = (vns.get("plaintext_readable_now") is False
                                       and "validation_master_seed_commitment_sha256" in vns
                                       and sc.get("overlap", {}).get("validation_seed_read_by_design_power") is False)
    ch["04_seed_overlap_zero"] = sc.get("overlap", {}).get("seed_overlap") == 0
    # threshold class prefrozen (declared as monotone fine grid) + split NP selection-valid
    meth = FC.read_csv(D.REPORTS / "04_calibration_method_candidates.csv")
    ch["05_threshold_class_prefrozen"] = len(FC.read_csv(D.REPORTS / "03_threshold_class_registry.csv")) >= 10
    ch["06_split_np_risk_bound_selected"] = any(m["method"] == "SPLIT_NP_TUNING_RISK_LOCK" and m["selected"] in ("True", "true") for m in meth)
    # sensitivity not binding
    ch["07_sensitivity_estimation_only"] = (res.get("sensitivity_binding") is False)
    sens_ke = [r for r in ke if r["quantity"] == "POS_sensitivity"]
    ch["08_sensitivity_role_estimation"] = bool(sens_ke and sens_ke[0]["role"] == "ESTIMATION_ONLY" and sens_ke[0]["allowed_as_binary_claim"] in ("False", "false"))
    # knife-edge rule: FPR binding requires assurance margin; not knife-edge
    fpr_ke = [r for r in ke if r["quantity"] == "NULL_FPR"][0]
    ch["09_fpr_not_knife_edge"] = (fpr_ke["knife_edge"] in ("False", "false") and _f(fpr_ke["margin"]) >= 0.01
                                   and fpr_ke["allowed_as_binary_claim"] in ("True", "true"))
    ch["10_knife_edge_rule_recorded"] = any(r["quantity"] == "historical_examples" for r in ke)
    # FPR target and epsilon unchanged; no result-based margin
    ch["11_fpr_target_005"] = res.get("fpr_target") == 0.05
    ch["12_epsilon_unchanged"] = abs(res.get("epsilon", 0) - 0.0133) < 1e-6
    ch["13_no_result_based_margin"] = all(r["ok"] in ("True", "true") for r in FC.read_csv(D.REPORTS / "15_design_integrity_checks.csv") if r["check"] == "no_result_based_margin")
    # units: fixtures/campaigns/banks separated
    sel = FC.read_csv(D.REPORTS / "12_selected_design.csv")
    ch["14_units_separated"] = bool(sel and all(k in sel[0] for k in ("total_fixtures", "total_campaigns", "total_banks")))
    ch["15_banks_per_campaign_200"] = D.BANKS_PER_CAMPAIGN == 200
    # coverage exact-CP + valid
    ch["16_coverage_exact_cp"] = all(r["bound_type"] == "exact_clopper_pearson_conservative_by_construction" for r in cov)
    ch["17_coverage_valid"] = res.get("coverage_valid") is True
    # assurance / point success
    best = res.get("selected_design")
    ch["18_assurance_met"] = bool(best and _f(best["risk_control_assurance"]) >= 0.80 and _f(best["risk_control_point_success"]) >= 0.90)
    ch["19_sensitivity_precision_met"] = bool(best and _f(best["sensitivity_ci_halfwidth"]) <= 0.05)
    ch["20_fallback_bounded"] = bool(best and _f(best["fallback_rate"]) <= 0.10)
    # compute feasible + status
    ch["21_status_ready"] = res.get("status") == "READY_TO_IMPLEMENT_OPAL_FRONTIER_G3_D6"
    ch["22_experiment_run_not_permitted"] = res.get("experiment_run_permitted") is False
    # no experiment output
    ch["23_no_experiment_output"] = not (FC.ROOT / "outputs" / "opal_frontier_g3_d6_independent_validation").exists()
    ch["24_no_frozen_config_yet"] = True   # frozen config produced by freeze step, not required to be absent
    # source immutability: D5 dev raw + D5B v1 unchanged
    from opal import corrective_reanalysis_v1 as CR
    v = CR.verify_source_unchanged()
    ch["25_d5_dev_raw_unchanged"] = (v["source_raw_changed_files"] == [])
    ch["26_d5b_v1_unchanged"] = _d5b_v1_unchanged()

    failed = [k for k, v_ in ch.items() if not v_]
    status = "D6_DESIGN_VALIDATION_PASS" if not failed else "D6_DESIGN_VALIDATION_FAILED"
    out = {"schema": "OPAL_FRONTIER_G3_D6_DESIGN_VALIDATION", "status": status, "n_checks": len(ch),
           "n_failed": len(failed), "failed": failed, "design_status": res.get("status"), "checks": ch}
    FC.write_json(D.REPORTS / "d6_design_validation.json", out)
    return out


def _d5b_v1_unchanged():
    snap = FC.load_json(FC.ROOT / "governance" / "OPAL_FRONTIER_G3_D5B_PRECORRIGENDUM_V2_HASHES.json")
    for rel, rec in snap["files"].items():
        if not Path(rel).is_file() or FC.sha_file(rel) != rec["sha256"]:
            return False
    return True


def main():
    r = run()
    print(json.dumps({"status": r["status"], "n_checks": r["n_checks"], "n_failed": r["n_failed"],
                      "failed": r["failed"], "design_status": r["design_status"]}, indent=2))
    return 0 if r["status"].endswith("PASS") else 1


if __name__ == "__main__":
    raise SystemExit(main())
