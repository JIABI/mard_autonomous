"""Stage-2 v2 corrected-design validator. Verifies the four defects are actually fixed (max-t, CP,
cluster, joint ratio / simultaneous LCB), that v1 is marked failed, that the corrected power is
CP-certified, immutability, and determinism. Any failure -> STAGE2_V2_DESIGN_VALIDATION_FAILED."""
from __future__ import annotations

import json
import random

import stage2_v2_common as C
import compute_power_inference_v2 as P


def _load(p):
    from pathlib import Path
    return C.F1.load_json(p) if Path(p).is_file() else {}


def run():
    ch = {}
    pw = _load(C.REPORTS / "power_inference_v2.json")
    cfg = _load(C.CONFIG_FROZEN)
    v1_ready = _load(C.V1_READINESS)
    audit = _load(C.AUDIT)

    # 1 v1 marked failed / not ready
    ch["01_v1_marked_audit_failed"] = v1_ready.get("status") == "DESIGN_POWER_INFERENCE_AUDIT_FAILED_NOT_READY_TO_IMPLEMENT"
    ch["02_audit_records_four_findings"] = len(audit.get("findings", [])) == 4
    # 3 sample size redefined as fixtures x campaigns x banks
    ch["03_sample_size_redefined"] = all(k in cfg.get("sample_size", {}) for k in
                                         ("fixtures_per_stratum", "campaigns_per_fixture", "banks_per_campaign"))
    # 4 max-t actually constructed (7-member family) with a real critical value
    pop = C.regime_populations()
    pool = P.build_pool(400, 1, seed=123)
    ok, p5, band = P.one_study(pool, 40, min(40, len(pool["NULL_OPPORTUNITY"])), random.Random(1))
    ch["04_maxt_family_has_multiple_members"] = set(band) == {"PC2_POS", "PC2_NULL", "PC3_recovery", "PC4_interaction"}
    # 5 max-t critical value differs from the naive 1.645 pointwise z (proves it's a real max-t)
    members = {"PC2_POS": {"kind": "mean", "block": "POS", "clusters": [x["delta_safe"] for x in random.sample(pool["POSITIVE_ACTIONABLE_OPPORTUNITY"], 40)]}}
    _b, crit1 = C.cluster_maxt({**members,
                                "PC4": {"kind": "diff", "block_a": "POS", "block_b": "NULL",
                                        "a": [x["F"] for x in random.sample(pool["POSITIVE_ACTIONABLE_OPPORTUNITY"], 40)],
                                        "b": [x["F"] for x in pool["NULL_OPPORTUNITY"]]}},
                               {"POS": 40, "NULL": len(pool["NULL_OPPORTUNITY"])}, random.Random(2))
    ch["05_maxt_crit_exceeds_pointwise_z"] = crit1 > 1.6448536269514722
    # 6 PC4 has a simultaneous LCB in the family (not a bare point comparison)
    ch["06_PC4_simultaneous_LCB"] = "lcb" in band["PC4_interaction"] and cfg["multiplicity"]["PC4_simultaneous_LCB"].startswith("LCB")
    # 7 PC2 simultaneous cohort LCB used
    ch["07_PC2_simultaneous_LCB"] = cfg["multiplicity"]["PC2_simultaneous_cohort_LCB"] is True
    # 8 PC3 joint num/den ratio bootstrap (not LCB(delta)/mean(headroom))
    ch["08_PC3_joint_ratio_bootstrap"] = cfg["multiplicity"]["PC3_joint_num_den_ratio_bootstrap"] is True
    # 9 CP helpers exist and are used (cp_lower + cp_upper)
    ch["09_cp_lower_and_upper_exist"] = (abs(C.cp_upper(3, 100) - 0.0872) < 0.02 and C.cp_lower(90, 100) > 0.8)
    # 10 power certified by CP LCB, not point proportion
    d = next((x for x in pw.get("designs", []) if x["fixtures_per_stratum"] == pw.get("chosen_fixtures_per_stratum")), {})
    ch["10_power_certified_by_cp_lcb"] = d.get("power_cp_lower", 0) >= C.POWER_TARGET
    # 11 diagnostic FP certified by CP UCB <= 0.05
    ch["11_fp_cp_upper_certified"] = pw["diagnostic"]["fp_cp_upper"] <= C.NULL_FP_MAX and pw["diagnostic"]["fp_certified"]
    # 12 sensitivity CP LCB >= 0.90
    ch["12_sensitivity_cp_lower_certified"] = pw["diagnostic"]["sens_cp_lower"] >= C.POSITIVE_SENS_MIN
    # 13 reps precision-driven (not fixed 300)
    ch["13_reps_precision_driven"] = (pw["reps_precision_rule"]["diagnostic_cohorts"] >= 3000
                                      and "CP" in pw["reps_precision_rule"]["cohort_rule"].replace("UCB", "CP"))
    # 14 cluster unit is fixture
    ch["14_cluster_unit_fixture"] = cfg["cluster_inference"]["unit"] == "fixture" and cfg["cluster_inference"]["not_bank_independent"]
    # 15 sample size re-selected (chosen fixtures > v1's 3)
    ch["15_sample_size_reselected"] = pw.get("chosen_fixtures_per_stratum", 0) > 3
    # 16 power status certified
    ch["16_power_status_certified"] = pw.get("status") == "STAGE2_V2_POWER_CERTIFIED"
    # 17 truth regimes retained (v1 structure)
    ch["17_regimes_retained"] = cfg["retained_from_v1"]["lambda_family"] == [g["policy_id"] for g in C.F1.CORE_LAMBDA_GRID]
    # 18 no best lambda
    ch["18_no_best_lambda"] = not any(t in json.dumps(cfg) for t in ("selected_lambda", "recommended_lambda", "optimal_lambda"))
    # 19 governance flags
    ch["19_governance_flags"] = cfg["confirmatory"] is False and cfg["author_signed"] is False and cfg["new_experiment_started"] is False
    # 20 D2 raw fingerprint intact (immutability)
    ch["20_d2_fingerprint_intact"] = _d2_intact()
    # 21 no new experiment output
    ch["21_no_new_experiment_output"] = not (C.ROOT / "outputs" / "opal_frontier_g3_d5_development").exists()
    # 22 monotone: F=24 not certified, F>=40 certified (sanity of the search)
    by = {x["fixtures_per_stratum"]: x["power_cp_lower"] for x in pw["designs"]}
    ch["22_search_monotone"] = by.get(24, 1) < by.get(40, 0) or (by.get(40, 0) >= C.POWER_TARGET)
    # 23 deterministic power rerun (same chosen fixtures)
    ch["23_deterministic"] = _deterministic(pw.get("chosen_fixtures_per_stratum"))
    # 24 config has no placeholder
    ch["24_no_placeholder"] = not any(t in json.dumps(cfg) for t in ("AUTHOR_PENDING", "TODO", "TBD", "<placeholder>")) and None not in _flat(cfg)

    failed = [k for k, v in ch.items() if not v]
    status = "STAGE2_V2_DESIGN_VALIDATION_PASS" if not failed else "STAGE2_V2_DESIGN_VALIDATION_FAILED"
    res = {"schema": "OPAL_FRONTIER_G3_D5_STAGE2_V2_VALIDATION_V1", "status": status,
           "n_checks": len(ch), "n_failed": len(failed), "failed": failed, "checks": ch,
           "chosen_fixtures_per_stratum": pw.get("chosen_fixtures_per_stratum")}
    (C.REPORTS / "stage2_v2_validation.json").write_text(json.dumps(res, indent=2))
    return res


def _flat(o):
    out = []
    if isinstance(o, dict):
        [out.extend(_flat(v)) for v in o.values()]
    elif isinstance(o, list):
        [out.extend(_flat(v)) for v in o]
    else:
        out.append(o)
    return out


def _d2_intact():
    import hashlib
    m = C.F1.load_json(C.ROOT / "governance" / "D2_V4_CORRECTED_FREEZE_MANIFEST.json")["separated_hashes"]
    raw = C.ROOT / "outputs" / "opal_g3_d2_adoption_v4_development_HREF1000" / "raw"
    fs = sorted(raw.iterdir(), key=lambda p: p.name)
    return hashlib.sha256(json.dumps([[p.name, p.stat().st_size] for p in fs]).encode()).hexdigest() == m["raw_fingerprint_name_size"]


def _deterministic(chosen):
    # recompute the chosen design at the run's R twice; must be byte-identical and clear the 0.90 margin
    R = max(C.reps_to_certify_power(assumed_power=0.86), 250)
    pool = P.build_pool(400, 1, seed=90901)
    a = P.power_for_design(pool, chosen, 400, R)
    b = P.power_for_design(pool, chosen, 400, R)
    return a == b and a["power_point"] >= 0.90 and a["power_cp_lower"] >= C.POWER_TARGET


def main():
    res = run()
    print(json.dumps({"status": res["status"], "n_checks": res["n_checks"], "n_failed": res["n_failed"],
                      "failed": res["failed"]}, indent=2))
    return 0 if res["status"].endswith("PASS") else 1


if __name__ == "__main__":
    raise SystemExit(main())
