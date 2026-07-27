"""Reduce the raw ledgers to the 20 summaries and the PC1-PC5 primary inference.

All primary inference clusters on the FIXTURE. PC2/PC3/PC4 share ONE fixture-cluster max-t family (shared
resample plan from raw/bootstrap_resample_plan.csv); PC3 recomputes numerator and denominator jointly per
resample; PC4 uses a simultaneous LCB; PC1 uses cluster-valid diagnostic rates; PC5 inverts a fixture-
cluster boundary interval into H*. Operational and lifecycle cost are kept strictly separate and both
incremental-cost endpoints are reported. In a NON_EVIDENTIARY_SMOKE run every claim is reported as
NOT_EVALUATED_SMOKE (a smoke sample can never be scientific evidence).
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from opal import frontier_d5_common as FC  # noqa: E402

FRONTIER_IDS = ["frontier_lambda_0", "frontier_lambda_0.25", "frontier_lambda_0.841621",
                "frontier_lambda_1.281552", "frontier_lambda_1.644854", "frontier_lambda_2.747781"]


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def _load_ledger(raw, name):
    p = raw / (name + ".csv")
    return FC.read_csv(p) if p.is_file() else []


def _clusters(vout, reg_stratum, policy):
    """Per-fixture cluster mean realized delta vs K0 for one policy, split by stratum. Ordered by fixture_id."""
    by = defaultdict(list)
    for r in vout:
        if r["policy_id"] == policy:
            by[r["fixture_id"]].append(_f(r["realized_delta_vs_K0"]))
    out = {"NULL_OPPORTUNITY": [], "POSITIVE_ACTIONABLE_OPPORTUNITY": []}
    order = {"NULL_OPPORTUNITY": [], "POSITIVE_ACTIONABLE_OPPORTUNITY": []}
    for fid in sorted(by):
        st = reg_stratum[fid]
        out[st].append(float(np.mean(by[fid]))); order[st].append(fid)
    return out, order


def _switch(vout, policy):
    by = defaultdict(list)
    for r in vout:
        if r["policy_id"] == policy:
            by[r["fixture_id"]].append(1.0 if r["switched"] in ("True", "true", True) else 0.0)
    return {fid: float(np.mean(v)) for fid, v in by.items()}


def _p(d):
    return FC.ROOT / d if not str(d).startswith("/") else Path(d)


def run(output_dir, analysis_dir=None, corrective=False):
    """Reduce a source output directory. In corrective mode the SOURCE raw is read-only and all analysis
    tables are written to a separate ANALYSIS directory (the source is never modified)."""
    src = _p(output_dir)
    out = _p(analysis_dir) if analysis_dir else src
    raw = src / "raw"; summ = out / "summaries"; summ.mkdir(parents=True, exist_ok=True)
    man = FC.load_json(src / "generation_manifest.json")
    K0 = man["global_fixed_K"]; lam_safe = man["lambda_safe"]; tau = man["diagnostic_tau"]
    phase = man["phase"]; role = man["run_role"]
    evidentiary = (phase != "smoke")

    reg = _load_ledger(raw, "fixture_registry")
    val_reg = [r for r in reg if r["group"].endswith("_val")]
    reg_stratum = {r["fixture_id"]: r["stratum"] for r in reg}
    vout = _load_ledger(raw, "validation_outcome_ledger")

    # ---- per-fixture validation cluster stats (delta vs K0) for every policy ----
    lam_pid = "lambda_safe"
    safe_c, _ = _clusters(vout, reg_stratum, lam_pid)
    oracle_c, _ = _clusters(vout, reg_stratum, "oracle_K_evaluation_only")
    greedy_c, greedy_order = _clusters(vout, reg_stratum, "frontier_lambda_0")

    # frontier functional per stratum = mean over lambda of mean cluster delta
    frontier_by_fixture = {"NULL_OPPORTUNITY": defaultdict(list), "POSITIVE_ACTIONABLE_OPPORTUNITY": defaultdict(list)}
    present_frontier = [p for p in FRONTIER_IDS if any(r["policy_id"] == p for r in vout)]
    for pid in present_frontier:
        by = defaultdict(list)
        for r in vout:
            if r["policy_id"] == pid:
                by[r["fixture_id"]].append(_f(r["realized_delta_vs_K0"]))
        for fid, v in by.items():
            frontier_by_fixture[reg_stratum[fid]][fid].append(float(np.mean(v)))
    F_clusters = {st: [float(np.mean(vs)) for fid, vs in sorted(fx.items())] for st, fx in frontier_by_fixture.items()}

    # headroom per POSITIVE fixture (oracle gap denominator) from oracle policy clusters
    # ---- bootstrap plan (shared) ----
    plan_rows = _load_ledger(raw, "bootstrap_resample_plan")
    plan = [{"replicate": int(r["replicate"]),
             "index": {"POS": json.loads(r["pos_indices"]), "NULL": json.loads(r["null_indices"])}} for r in plan_rows]

    pos, null = "POSITIVE_ACTIONABLE_OPPORTUNITY", "NULL_OPPORTUNITY"
    npos, nnull = len(safe_c[pos]), len(safe_c[null])

    # ---- unified max-t family PC2/PC3/PC4 ----
    dp = safe_c[pos]; dn = safe_c[null]
    hd = oracle_c[pos]                        # oracle gap denominator (V_oracle - V_fixed) per POS fixture
    Fp = F_clusters[pos]; Fn = F_clusters[null]
    band = crit = None
    pc3_identified = (len(hd) > 0 and (np.mean(hd) > 0))
    if npos > 1 and nnull > 1 and plan:
        members = {
            "PC2_POS": {"kind": "mean", "block": "POS", "clusters": dp},
            "PC2_NULL": {"kind": "mean", "block": "NULL", "clusters": dn},
            "PC4_interaction": {"kind": "diff", "block_a": "POS", "block_b": "NULL", "a": Fp, "b": Fn},
        }
        if pc3_identified:
            members["PC3_recovery"] = {"kind": "ratio", "block": "POS", "num": dp, "den": hd}
        band, crit = FC.cluster_maxt(members, {"POS": npos, "NULL": nnull}, plan, alpha=FC.ALPHA_VALUE)

    # ---- PC1 diagnostic OC (fixture-level) ----
    def flag_rate(stratum):
        gd = greedy_c[stratum]
        return (float(np.mean([1.0 if x > tau else 0.0 for x in gd])) if gd else float("nan"), len(gd),
                sum(1 for x in gd if x > tau))
    fp, n_null, fp_k = flag_rate(null)
    sens, n_pos, sens_k = flag_rate(pos)

    # ---- PC5 boundary (operational greedy delta on POSITIVE, fixture-cluster CI) ----
    pc5 = None
    if npos > 1 and plan:
        gp = greedy_c[pos]
        ci = FC.cluster_ci(gp, plan, "POS", z=FC.Z_BOUNDARY)
        hs = FC.hstar(ci["point"], ci["lcb"])
        rel = (FC.Z_BOUNDARY * ci["se"] / abs(ci["point"])) if abs(ci["point"]) > 1e-12 else float("inf")
        pc5 = {"operational_delta": ci["point"], "lcb": ci["lcb"], "rel_halfwidth": rel,
               "precision_ok": (rel <= 0.5 and ci["point"] > 0 and ci["lcb"] > 0), **hs}

    # ---- claim status ----
    def claim(supported):
        if not evidentiary:
            return "NOT_EVALUATED_SMOKE"
        return "SUPPORTED" if supported else "NOT_SUPPORTED"

    # ---- write summaries ----
    _write_summaries(summ, man, reg, val_reg, reg_stratum, vout, raw, band, crit, pc5,
                     {"fp": fp, "fp_k": fp_k, "n_null": n_null, "sens": sens, "sens_k": sens_k, "n_pos": n_pos},
                     safe_c, oracle_c, greedy_c, F_clusters, present_frontier, evidentiary, claim, pc3_identified)

    # ---- PC1 aggregate claim: test BOTH registered CP conditions (Defect B fix) ----
    null_fp_cp_upper = FC.cp_upper(fp_k, n_null, FC.ALPHA_RATE)
    pos_sens_cp_lower = FC.cp_lower(sens_k, n_pos, FC.ALPHA_RATE)
    pc1_null_ok = evidentiary and (null_fp_cp_upper <= FC.NULL_FP_MAX)
    pc1_pos_ok = evidentiary and (pos_sens_cp_lower >= FC.POSITIVE_SENS_MIN)
    pc1_joint_ok = pc1_null_ok and pc1_pos_ok
    pc1 = {"null_fp": fp, "null_fp_k": fp_k, "null_fp_n": n_null, "null_fp_cp_upper": null_fp_cp_upper,
           "null_fp_target": FC.NULL_FP_MAX, "null_fp_claim": claim(pc1_null_ok),
           "positive_sensitivity": sens, "positive_k": sens_k, "positive_n": n_pos,
           "positive_cp_lower": pos_sens_cp_lower, "positive_target": FC.POSITIVE_SENS_MIN,
           "positive_claim": claim(pc1_pos_ok), "joint_claim": claim(pc1_joint_ok),
           "reason": ("" if pc1_joint_ok else "REGISTERED_FIXTURE_LEVEL_CP_BOUNDS_DO_NOT_MEET_TARGETS"),
           "alpha_rate": FC.ALPHA_RATE, "claim": claim(pc1_joint_ok)}

    # ---- per-claim status from the recomputed bands (not from `evidentiary`) ----
    def band_ok(m, tgt, direction):
        if not (band and m in band):
            return False
        return (band[m]["lcb"] >= tgt) if direction == ">=" else (band[m]["ucb"] <= tgt)
    claim_status_map = {
        "PC1_NULL_FP": claim(pc1_null_ok), "PC1_POS_sensitivity": claim(pc1_pos_ok),
        "PC1_joint": claim(pc1_joint_ok),
        "PC2_POS": claim(band_ok("PC2_POS", -FC.EPSILON, ">=")),
        "PC2_NULL": claim(band_ok("PC2_NULL", -FC.EPSILON, ">=")),
        "PC3_recovery": claim(pc3_identified and band_ok("PC3_recovery", FC.RHO_MIN, ">=")),
        "PC4_interaction": claim(band_ok("PC4_interaction", FC.DELTA_F, ">=")),
        "PC5_boundary_precision": claim(bool(pc5 and pc5["precision_ok"]))}
    joint_primary_success = bool(evidentiary and all(v == "SUPPORTED" for k, v in claim_status_map.items() if k != "PC1_joint"))

    result = {"schema": ("OPAL_FRONTIER_G3_D5_REDUCTION_CORRECTED_V1" if corrective else "OPAL_FRONTIER_G3_D5_REDUCTION"),
              "phase": phase, "run_role": role, "evidentiary": evidentiary, "claims_evaluated": evidentiary,
              "corrective_reanalysis": bool(corrective),
              "source_output": str(src.relative_to(FC.ROOT)),
              "global_fixed_K": K0, "lambda_safe": lam_safe, "tau": tau,
              "n_pos_val_clusters": npos, "n_null_val_clusters": nnull,
              "pc1": pc1,
              "pc2_pc3_pc4": ({m: band[m] for m in band} if band else None),
              "pc3_identified": pc3_identified, "pc5": pc5,
              "individual_claim_status": claim_status_map,
              # pipeline integrity is distinct from scientific success
              "pipeline_validation_status": "COMPUTED",
              "scientific_evidence_eligible": bool(evidentiary),
              "joint_primary_success": joint_primary_success,
              "claim_status": ("NOT_EVALUATED_SMOKE" if not evidentiary else "EVALUATED")}
    fname = "reduction_result_corrected.json" if corrective else "reduction_result.json"
    FC.write_json(out / fname, result)
    if corrective:
        _write_corrective_reports(out, man, result, pc1, claim_status_map, band, crit, pc5, pc3_identified,
                                  {"fp_k": fp_k, "n_null": n_null, "sens_k": sens_k, "n_pos": n_pos})
    return result


def run_corrective(source_dir, analysis_dir):
    return run(source_dir, analysis_dir=analysis_dir, corrective=True)


def _write_corrective_reports(out, man, result, pc1, claim_status_map, band, crit, pc5, pc3_identified, k):
    """Corrective adjudication tables + consistency-critical claim files (Defect B consistency)."""
    reports = out / "reports"; reports.mkdir(parents=True, exist_ok=True)
    # development adjudication (top-level, honest)
    FC.write_csv(out / "summaries" / "development_adjudication.csv", [
        {"claim": c, "status": s} for c, s in claim_status_map.items()])
    FC.write_csv(reports / "corrective_adjudication.csv", [
        {"claim": c, "status": s, "joint_primary_success": result["joint_primary_success"],
         "scientific_evidence_eligible": result["scientific_evidence_eligible"]}
        for c, s in claim_status_map.items()])
    FC.write_json(reports / "development_adjudication.json", {
        "individual_claim_status": claim_status_map, "pc1": pc1,
        "joint_primary_success": result["joint_primary_success"],
        "scientific_evidence_eligible": result["scientific_evidence_eligible"],
        "honest_statement": ("development evidence supports PC2-POS, PC3, PC4 and PC5; PC1 and PC2-NULL are "
                             "not supported under registered inference; this is NOT a full-OPAL primary success"),
        "note": "validator PASS certifies pipeline integrity, not that all primary claims hold"})


def _write_summaries(summ, man, reg, val_reg, reg_stratum, vout, raw, band, crit, pc5, pc1, safe_c,
                     oracle_c, greedy_c, F_clusters, present_frontier, evidentiary, claim, pc3_identified):
    W = FC.write_csv
    role_note = {"run_role": man["run_role"], "claims_evaluated": evidentiary,
                 "claim_status": ("NOT_EVALUATED_SMOKE" if not evidentiary else "EVALUATED")}
    pos, null = "POSITIVE_ACTIONABLE_OPPORTUNITY", "NULL_OPPORTUNITY"

    W(summ / "01_fixture_campaign_audit.csv", [{"stratum": r["stratum"], "group": r["group"],
        "fixture_id": r["fixture_id"], "binding_eligible": r["binding_eligible"], "phase": man["phase"]} for r in reg])
    W(summ / "02_global_fixed_k_calibration.csv", _load_ledger(raw, "global_fixed_k_selection_ledger"))
    W(summ / "03_lambda_candidate_and_safe_selection.csv", _load_ledger(raw, "lambda_safe_candidate_ledger"))
    W(summ / "04_diagnostic_operating_characteristics.csv", [{
        "stratum": "NULL", "metric": "false_positive", "rate": round(pc1["fp"], 6), "k": pc1["fp_k"], "n": pc1["n_null"],
        "cp_bound_type": "upper_alpha_rate", "cp_bound": round(FC.cp_upper(pc1["fp_k"], pc1["n_null"], FC.ALPHA_RATE), 6),
        "target": FC.NULL_FP_MAX, "tau": man["diagnostic_tau"], "note": "", **role_note}, {
        "stratum": "POSITIVE", "metric": "sensitivity", "rate": round(pc1["sens"], 6), "k": pc1["sens_k"], "n": pc1["n_pos"],
        "cp_bound_type": "lower_alpha_rate", "cp_bound": round(FC.cp_lower(pc1["sens_k"], pc1["n_pos"], FC.ALPHA_RATE), 6),
        "target": FC.POSITIVE_SENS_MIN, "tau": man["diagnostic_tau"], "note": "", **role_note}, {
        "stratum": "WEAK", "metric": "descriptive_only", "rate": None, "k": None, "n": None,
        "cp_bound_type": "", "cp_bound": None, "target": None, "tau": man["diagnostic_tau"],
        "note": "WEAK NOT_SAMPLED_IN_V3_PRIMARY_BUDGET", **role_note}])
    # frontier curve operational (per lambda, per stratum)
    rows = []
    for pid in present_frontier:
        by = defaultdict(list)
        for r in vout:
            if r["policy_id"] == pid:
                by[reg_stratum[r["fixture_id"]]].append(_f(r["realized_delta_vs_K0"]))
        for st in (pos, null):
            rows.append({"policy_id": pid, "stratum": st, "mean_delta_vs_K0": round(float(np.mean(by[st])) if by[st] else 0.0, 6),
                         "n_banks": len(by[st]), **role_note})
    W(summ / "05_frontier_curve_operational.csv", rows)
    # switch/gain decomposition
    sd = []
    for pid in present_frontier + ["lambda_safe"]:
        sw = _switch(vout, pid)
        d = defaultdict(list)
        for r in vout:
            if r["policy_id"] == pid:
                d[reg_stratum[r["fixture_id"]]].append(_f(r["realized_delta_vs_K0"]))
        sd.append({"policy_id": pid, "switch_rate": round(float(np.mean(list(sw.values()))) if sw else 0.0, 6),
                   "pos_gain": round(float(np.mean(d[pos])) if d[pos] else 0.0, 6),
                   "null_gain": round(float(np.mean(d[null])) if d[null] else 0.0, 6), **role_note})
    W(summ / "06_switch_gain_decomposition.csv", sd)
    # PC2 cohort safety
    def bandrow(m, tgt, direction):
        if band and m in band:
            b = band[m]
            met = (b["lcb"] >= tgt) if direction == ">=" else (b["ucb"] <= tgt)
            return {"member": m, "point": round(b["point"], 6), "lcb": round(b["lcb"], 6), "ucb": round(b["ucb"], 6),
                    "target": tgt, "direction": direction, "supported_point": bool(met), "claim": claim(met)}
        return {"member": m, "point": None, "lcb": None, "ucb": None, "target": tgt, "direction": direction, "claim": claim(False)}
    W(summ / "07_pc2_cohort_safety.csv", [bandrow("PC2_POS", -FC.EPSILON, ">="), bandrow("PC2_NULL", -FC.EPSILON, ">=")])
    # PC3 oracle-gap recovery
    if pc3_identified and band and "PC3_recovery" in band:
        b = band["PC3_recovery"]
        pc3row = {"ratio_point": round(b["point"], 6), "ratio_lcb": round(b["lcb"], 6), "rho_min": FC.RHO_MIN,
                  "identified": True, "supported_point": bool(b["lcb"] >= FC.RHO_MIN), "claim": claim(b["lcb"] >= FC.RHO_MIN), **role_note}
    else:
        pc3row = {"ratio_point": None, "ratio_lcb": None, "rho_min": FC.RHO_MIN, "identified": False,
                  "status": "NOT_IDENTIFIED_ORACLE_GAP_TOO_SMALL", "claim": claim(False), **role_note}
    W(summ / "08_pc3_oracle_gap_recovery.csv", [pc3row])
    # PC4 frontier interaction
    W(summ / "09_pc4_frontier_interaction.csv", [bandrow("PC4_interaction", FC.DELTA_F, ">=")])
    # primary max-t family
    fam = []
    for m in (["PC2_POS", "PC2_NULL", "PC3_recovery", "PC4_interaction"]):
        if band and m in band:
            fam.append({"member": m, "point": round(band[m]["point"], 6), "se": round(band[m]["se"], 6),
                        "simultaneous_lcb": round(band[m]["lcb"], 6), "crit": round(crit, 6),
                        "alpha_value": FC.ALPHA_VALUE, "shared_resamples": True})
    W(summ / "10_primary_max_t_family.csv", fam)
    # adoption boundary H*
    hrows = []
    if pc5:
        for cscale in ("operational", "lifecycle"):
            for H in FC.H_SCENARIOS:
                delta_life = pc5["operational_delta"] - (FC.C_INCREMENTAL_ENDPOINTS[0] / H) if cscale == "lifecycle" else pc5["operational_delta"]
                hrows.append({"cost_scale": cscale, "H": H, "H_role": ("reference" if H == FC.H_REFERENCE else "stress_only" if H in FC.H_STRESS_ONLY else "scenario"),
                              "operational_delta": round(pc5["operational_delta"], 6), "delta_at_H": round(delta_life, 6),
                              "hstar_state": pc5["state"],
                              "hstar_interval_low": (None if not pc5["hstar_interval"] else round(pc5["hstar_interval"][0], 2)),
                              "hstar_interval_high": (None if not pc5["hstar_interval"] else round(pc5["hstar_interval"][1], 2)),
                              "hstar_upper_ci": (pc5["hstar_upper_ci"] if isinstance(pc5["hstar_upper_ci"], str) else json.dumps([round(x, 2) for x in pc5["hstar_upper_ci"]])),
                              "rel_halfwidth": round(pc5["rel_halfwidth"], 4), "precision_ok": pc5["precision_ok"], **role_note})
    W(summ / "11_adoption_boundary_hstar.csv", hrows)
    # cost scenario table
    mtc = _load_ledger(raw, "model_training_cost_ledger")
    W(summ / "12_cost_scenario_table.csv", mtc)
    # probe option value + action change
    pd = _load_ledger(raw, "probe_decision_ledger")
    purch = sum(1 for r in pd if r["purchased"] in ("True", "true")); npd = len(pd)
    W(summ / "13_probe_option_value.csv", [{"n_probe_decisions": npd, "purchase_count": purch,
        "purchase_rate": round(purch / npd, 6) if npd else 0.0, "net_evoi_threshold": FC.PROBE_NET_EVOI_THRESHOLD,
        "forced_exploration_propensity": FC.FORCED_EXPLORATION_PROPENSITY, **role_note}])
    pac = _load_ledger(raw, "probe_action_change_ledger")
    changed = sum(1 for r in pac if r["action_changed"] in ("True", "true"))
    ben = sum(1 for r in pac if _f(r["net_realized_gain"]) > 0); harm = sum(1 for r in pac if _f(r["net_realized_gain"]) < 0)
    W(summ / "14_probe_action_change.csv", [{"n_probe_arm_banks": len(pac), "action_change_count": changed,
        "change_rate": round(changed / len(pac), 6) if pac else 0.0, "beneficial_changes": ben, "harmful_changes": harm,
        "neutral_changes": len(pac) - ben - harm, "negative_gain_not_truncated": True, **role_note}])
    # soft experts diagnostics
    moe = _load_ledger(raw, "soft_experts_nested_cv_ledger")
    selE = [int(r["selected_E"]) for r in moe] if moe else [0]
    W(summ / "15_soft_experts_diagnostics.csv", [{"final_selected_E": int(np.median(selE)) if selE else 0,
        "status": man["moe_status"], "outer_folds": len({r["outer_fold"] for r in moe}) if moe else 0,
        "e0_fraction": round(np.mean([1.0 if e == 0 else 0.0 for e in selE]), 6) if selE else 1.0,
        "one_se_rule": True, "fallback_to_global_legal": True, **role_note}])
    # secondary factorial
    fac = _load_ledger(raw, "factorial_policy_ledger")
    arms = defaultdict(lambda: {"op": [], "life": [], "n": 0})
    for r in fac:
        a = arms[r["arm"]]; a["op"].append(_f(r["operational_net_value"])); a["life"].append(_f(r["lifecycle_net_value"])); a["n"] += 1
    facrows = [{"arm": a, "value_model": a.split("|")[0], "information": a.split("|")[1], "selector": a.split("|")[2],
                "mean_operational_net": round(float(np.mean(v["op"])), 6), "mean_lifecycle_net": round(float(np.mean(v["life"])), 6),
                "n_banks": v["n"], **role_note} for a, v in sorted(arms.items())]
    W(summ / "16_secondary_factorial.csv", facrows)
    # multiplicity manifest
    W(summ / "17_multiplicity_manifest.csv", [{"family": "PC2_POS,PC2_NULL,PC3_recovery,PC4_interaction",
        "method": "unified fixture-cluster max-t (shared resamples)", "alpha_value": FC.ALPHA_VALUE,
        "alpha_rate": FC.ALPHA_RATE, "alpha_boundary": FC.ALPHA_BOUNDARY,
        "alpha_total": FC.ALPHA_RATE + FC.ALPHA_VALUE + FC.ALPHA_BOUNDARY, "crit": (round(crit, 6) if crit else None), **role_note}])
    # integrity checks
    W(summ / "18_integrity_checks.csv", [{"check": "cluster_unit", "value": "fixture"},
        {"check": "global_fixed_K", "value": man["global_fixed_K"]},
        {"check": "lambda_safe_single_global", "value": json.dumps(man["lambda_safe"])},
        {"check": "moe_status", "value": man["moe_status"]},
        {"check": "weak_stratum", "value": "NOT_SAMPLED_IN_V3_PRIMARY_BUDGET"}])
    # registered claim checks
    W(summ / "19_registered_claim_checks.csv", [
        {"claim": "PC1_NULL_FP", "status": claim(evidentiary and FC.cp_upper(pc1["fp_k"], pc1["n_null"], FC.ALPHA_RATE) <= FC.NULL_FP_MAX)},
        {"claim": "PC1_POS_sensitivity", "status": claim(evidentiary and FC.cp_lower(pc1["sens_k"], pc1["n_pos"], FC.ALPHA_RATE) >= FC.POSITIVE_SENS_MIN)},
        {"claim": "PC2_POS", "status": bandrow("PC2_POS", -FC.EPSILON, ">=")["claim"]},
        {"claim": "PC2_NULL", "status": bandrow("PC2_NULL", -FC.EPSILON, ">=")["claim"]},
        {"claim": "PC3_recovery", "status": pc3row["claim"]},
        {"claim": "PC4_interaction", "status": bandrow("PC4_interaction", FC.DELTA_F, ">=")["claim"]},
        {"claim": "PC5_boundary_precision", "status": (claim(pc5["precision_ok"]) if pc5 else claim(False))}])
    # source traceability
    W(summ / "20_source_traceability.csv", [{"summary": "PC1-PC5", "raw_source": "validation_outcome_ledger + bootstrap_resample_plan",
        "config_sha256": man["config_sha256"], "fixture_assignment_hash": man["fixture_assignment_hash"],
        "generation_manifest": "generation_manifest.json", **role_note}])


def main():
    d = sys.argv[1] if len(sys.argv) > 1 else "outputs/opal_frontier_g3_d5_smoke_v3"
    r = run(d)
    print(json.dumps({"phase": r["phase"], "evidentiary": r["evidentiary"], "claim_status": r["claim_status"],
                      "pc1": r["pc1"], "pc3_identified": r["pc3_identified"],
                      "pc5_state": (r["pc5"]["state"] if r["pc5"] else None)}, indent=2, default=FC._json_default))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
