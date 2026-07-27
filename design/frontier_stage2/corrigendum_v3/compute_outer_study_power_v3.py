"""Sec. 6/9/10 — independent outer Monte-Carlo power, CP certification and cost-based sample-size search.

Coarse-screens the frozen design grid (F_cal=F_val in {24,40,60,80}, M_cal,M_val in {1,2}, N in {200,400,800})
with R_COARSE independent studies each, then certifies the CHEAPEST coarse-feasible design (real bank cost)
with >= 1000 fully independent outer studies and Clopper-Pearson bounds:
  primary value max-t power CP-LCB >= 0.80 with point >= 0.90 (stability buffer),
  PC1 NULL type-I CP-UCB <= 0.05, PC1 POSITIVE sensitivity CP-LCB >= 0.90,
  PC5 boundary-precision power CP-LCB >= 0.80, MC CP half-width <= 0.025.
Fail-closed (no fixed-pool reuse) with the appropriate STAGE2_V3_* marker if none certifies.

Emits reports 04-15 and outer_mc_power_v3.json.
"""
from __future__ import annotations

import hashlib
import json
import math

import numpy as np

import stage2_v3_common as C
import simulate_independent_outer_study as SIM

try:
    from multiprocessing import Pool, cpu_count
    _HAVE_MP = True
except Exception:                    # pragma: no cover
    _HAVE_MP = False


def _design_master(design):
    return int(hashlib.sha256(f"{C.MASTER_SEED}:{json.dumps(design, sort_keys=True)}".encode()).hexdigest()[:16], 16)


def _worker(task):
    design, r, md, maxt_reps = task
    res = SIM.outer_study(design, r, master_seed=md, maxt_reps=maxt_reps)
    return {k: res[k] for k in ("outer_rep", "seed_hash", "cal_fixture_set_hash", "val_fixture_set_hash",
                                "cal_campaign_hash", "val_campaign_hash", "overlap_count",
                                "stochastic_outcome_digest", "global_fixed_K", "lambda_safe", "tau",
                                "value_pass", "pc5_pass", "pc5_hstar_state", "pc1_null_type1", "pc1_pos_hit",
                                "pc2_pos_lcb", "pc2_null_lcb", "pc3_recovery_lcb", "pc4_interaction_lcb",
                                "pc3_recovery_point", "pc4_interaction_point", "pc5_rel_halfwidth",
                                "pc5_operational_delta")}


def run_design(design, R, pool=None, maxt_reps=400):
    md = _design_master(design)
    tasks = [(design, r, md, maxt_reps) for r in range(R)]
    if pool is not None:
        recs = pool.map(_worker, tasks, chunksize=max(1, R // (4 * (cpu_count() or 1))))
    else:
        recs = [_worker(t) for t in tasks]
    recs.sort(key=lambda x: x["outer_rep"])
    return recs


def summarize(design, recs):
    R = len(recs)
    vp = sum(r["value_pass"] for r in recs)
    p5 = sum(r["pc5_pass"] for r in recs)
    fp = sum(r["pc1_null_type1"] for r in recs)          # NULL type-I events
    sn = sum(r["pc1_pos_hit"] for r in recs)             # POSITIVE sensitivity hits
    return {
        "F_cal": design["F_cal"], "F_val": design["F_val"], "M_cal": design["M_cal"],
        "M_val": design["M_val"], "N": design["N"], "R": R,
        "total_campaigns_per_study": C.design_campaigns(design["F_cal"], design["F_val"], design["M_cal"], design["M_val"]),
        "total_banks_per_study": C.design_banks(design["F_cal"], design["F_val"], design["M_cal"], design["M_val"], design["N"]),
        "value_power_point": vp / R, "value_power_cp_lower": C.cp_lower(vp, R, C.ALPHA_MC),
        "value_power_halfwidth": C.cp_halfwidth(vp, R, C.ALPHA_MC / 2.0),
        "pc5_power_point": p5 / R, "pc5_power_cp_lower": C.cp_lower(p5, R, C.ALPHA_MC),
        # PC1 rate-block operating characteristics certified at the frozen block level alpha_rate (so the
        # alpha-spending ledger binds each block; a design whose diagnostic cannot achieve alpha_rate is rejected)
        "pc1_fp_point": fp / R, "pc1_fp_cp_upper": C.cp_upper(fp, R, C.ALPHA_RATE),
        "pc1_sens_point": sn / R, "pc1_sens_cp_lower": C.cp_lower(sn, R, C.ALPHA_RATE),
        "unique_outcome_digests": len({r["stochastic_outcome_digest"] for r in recs}),
        "max_overlap": max(r["overlap_count"] for r in recs),
    }


def coarse_feasible(s):
    return (s["value_power_point"] >= C.STABILITY_MARGIN and s["pc5_power_point"] >= C.STABILITY_MARGIN
            and s["pc1_fp_point"] <= C.NULL_FP_MAX and s["pc1_sens_point"] >= C.POSITIVE_SENS_MIN)


def fully_certified(s):
    return (s["value_power_point"] >= C.STABILITY_MARGIN and s["value_power_cp_lower"] >= C.POWER_TARGET
            and s["pc5_power_cp_lower"] >= C.POWER_TARGET and s["pc5_power_point"] >= C.STABILITY_MARGIN
            and s["pc1_fp_cp_upper"] <= C.NULL_FP_MAX and s["pc1_sens_cp_lower"] >= C.POSITIVE_SENS_MIN
            and s["value_power_halfwidth"] <= C.MC_HALFWIDTH_MAX and s["R"] >= C.MIN_OUTER_REPS)


def _candidate_designs():
    out = []
    for F in C.F_GRID:
        for mc in C.M_GRID:
            for mv in C.M_GRID:
                for N in C.N_GRID:
                    out.append({"F_cal": F, "F_val": F, "M_cal": mc, "M_val": mv, "N": N})
    return out


def run(coarse_R=C.R_COARSE, certify_R=None, maxt_reps=400, use_mp=True, screen_only=False):
    C.REPORTS.mkdir(parents=True, exist_ok=True)
    pool = None
    if use_mp and _HAVE_MP and (cpu_count() or 1) > 1:
        pool = Pool(processes=min(cpu_count(), 8))
    try:
        designs = _candidate_designs()
        screen_rows = []
        screened = {}
        for d in designs:
            recs = run_design(d, coarse_R, pool=pool, maxt_reps=maxt_reps)
            s = summarize(d, recs)
            s["coarse_feasible"] = coarse_feasible(s)
            screened[_key(d)] = s
            screen_rows.append({k: s[k] for k in ("F_cal", "F_val", "M_cal", "M_val", "N",
                                "total_campaigns_per_study", "total_banks_per_study", "value_power_point",
                                "pc5_power_point", "pc1_fp_point", "pc1_sens_point", "coarse_feasible")})
        C.write_csv(C.REPORTS / "06_power_by_candidate_design.csv", screen_rows)
        if screen_only:
            feas0 = [_key(d) for d in designs if screened[_key(d)]["coarse_feasible"]]
            out = {"status": "STAGE2_V3_POWER_SCREEN_COMPLETE", "n_designs": len(designs),
                   "coarse_feasible_designs": feas0, "coarse_R": coarse_R}
            (C.REPORTS / "outer_mc_power_screen_v3.json").write_text(json.dumps(out, indent=2))
            return out

        # cost-minimal coarse-feasible first (tie: more fixtures, fewer banks/fixture, fewer campaigns)
        feas = [d for d in designs if screened[_key(d)]["coarse_feasible"]]
        feas.sort(key=lambda d: (C.design_banks(d["F_cal"], d["F_val"], d["M_cal"], d["M_val"], d["N"]),
                                 -d["F_cal"], d["N"], d["M_cal"] + d["M_val"]))

        R_full = certify_R
        chosen = None; chosen_summary = None; chosen_recs = None; tried = []
        for d in feas:
            pt = screened[_key(d)]["value_power_point"]
            Rf = R_full or max(C.MIN_OUTER_REPS, C.reps_for_halfwidth(min(pt, 0.999)))
            recs = run_design(d, Rf, pool=pool, maxt_reps=maxt_reps)
            s = summarize(d, recs)
            tried.append({**{k: s[k] for k in ("F_cal", "F_val", "M_cal", "M_val", "N", "R",
                          "total_banks_per_study", "value_power_point", "value_power_cp_lower",
                          "value_power_halfwidth", "pc5_power_cp_lower", "pc1_fp_cp_upper",
                          "pc1_sens_cp_lower")}, "certified": fully_certified(s)})
            if fully_certified(s):
                chosen, chosen_summary, chosen_recs = d, s, recs
                break

        if chosen is None:
            status = _fail_status(designs, screened)
            out = {"status": status, "n_designs": len(designs), "coarse": screen_rows,
                   "coarse_feasible_designs": [_key(d) for d in feas], "certification_attempts": tried,
                   "alpha_spending": _alpha_ledger()}
            (C.REPORTS / "outer_mc_power_v3.json").write_text(json.dumps(out, indent=2))
            _write_partial_reports(tried)
            return out

        # ---- certified: full report suite ----
        _write_certified_reports(chosen, chosen_summary, chosen_recs, screen_rows, tried)
        out = {"status": "STAGE2_V3_POWER_CERTIFIED", "chosen_design": chosen,
               "chosen_summary": chosen_summary, "n_designs": len(designs),
               "coarse_feasible_designs": [_key(d) for d in feas], "certification_attempts": tried,
               "alpha_spending": _alpha_ledger(),
               "outer_reps": chosen_summary["R"], "mc_halfwidth": chosen_summary["value_power_halfwidth"]}
        (C.REPORTS / "outer_mc_power_v3.json").write_text(json.dumps(out, indent=2))
        return out
    finally:
        if pool is not None:
            pool.close(); pool.join()


def _key(d):
    return f"{d['F_cal']}_{d['F_val']}_{d['M_cal']}_{d['M_val']}_{d['N']}"


def _alpha_ledger():
    return [{"block": "PC1_diagnostic_rate", "claims": "PC1_NULL_FP,PC1_POSITIVE_sensitivity",
             "alpha": C.ALPHA_RATE, "mechanism": "tau at (1-alpha_rate) NULL-calibration percentile; CP OC over outer reps"},
            {"block": "PC2_PC4_value_maxt", "claims": "PC2_POS,PC2_NULL,PC3_recovery,PC4_interaction",
             "alpha": C.ALPHA_VALUE, "mechanism": "unified fixture-cluster max-t simultaneous LCB at 1-alpha_value"},
            {"block": "PC5_boundary", "claims": "PC5_boundary_precision",
             "alpha": C.ALPHA_BOUNDARY, "mechanism": "fixture-cluster boundary interval at alpha_boundary + band inversion"},
            {"block": "TOTAL", "claims": "FWER", "alpha": C.ALPHA_RATE + C.ALPHA_VALUE + C.ALPHA_BOUNDARY,
             "mechanism": "sum <= 0.05"}]


def _fail_status(designs, screened):
    # distinguish precision vs power infeasibility from the coarse screen
    any_pt_high = any(screened[_key(d)]["value_power_point"] >= C.STABILITY_MARGIN
                      and screened[_key(d)]["pc1_fp_point"] <= C.NULL_FP_MAX
                      and screened[_key(d)]["pc1_sens_point"] >= C.POSITIVE_SENS_MIN for d in designs)
    return ("STAGE2_V3_OUTER_MC_PRECISION_NOT_FEASIBLE" if any_pt_high
            else "STAGE2_V3_POWER_NOT_FEASIBLE_WITHIN_COMPUTE_BUDGET")


def _alpha_rows():
    return _alpha_ledger()


def _write_partial_reports(tried):
    C.write_csv(C.REPORTS / "14_alpha_spending_registry.csv", _alpha_ledger())
    if tried:
        C.write_csv(C.REPORTS / "07_final_design_outer_mc_power.csv", tried)


def _write_certified_reports(design, s, recs, screen_rows, tried):
    R = len(recs)
    # 04 seed registry (per rep integrity)
    C.write_csv(C.REPORTS / "04_outer_seed_registry.csv",
                [{"outer_rep": r["outer_rep"], "seed_hash": r["seed_hash"][:32],
                  "cal_fixture_set_hash": r["cal_fixture_set_hash"][:32],
                  "val_fixture_set_hash": r["val_fixture_set_hash"][:32],
                  "cal_campaign_hash": r["cal_campaign_hash"][:32], "val_campaign_hash": r["val_campaign_hash"][:32],
                  "overlap_count": r["overlap_count"], "stochastic_outcome_digest": r["stochastic_outcome_digest"][:32]}
                 for r in recs])
    # 05 split audit
    C.write_csv(C.REPORTS / "05_calibration_validation_fixture_split_audit.csv", [{
        "F_null_cal": design["F_cal"], "F_null_val": design["F_val"], "F_pos_cal": design["F_cal"],
        "F_pos_val": design["F_val"], "null_pool": len(C.binding_pool("NULL_OPPORTUNITY")),
        "pos_pool": len(C.binding_pool("POSITIVE_ACTIONABLE_OPPORTUNITY")),
        "without_replacement": True, "cross_stratum_leakage": False,
        "max_overlap_across_reps": max(r["overlap_count"] for r in recs),
        "all_overlaps_zero": all(r["overlap_count"] == 0 for r in recs)}])
    # 07 final design power
    C.write_csv(C.REPORTS / "07_final_design_outer_mc_power.csv", [{
        "F_cal": design["F_cal"], "F_val": design["F_val"], "M_cal": design["M_cal"], "M_val": design["M_val"],
        "N": design["N"], "R": R, "value_power_point": s["value_power_point"],
        "value_power_cp_lower": s["value_power_cp_lower"], "value_power_halfwidth": s["value_power_halfwidth"],
        "pc5_power_point": s["pc5_power_point"], "pc5_power_cp_lower": s["pc5_power_cp_lower"],
        "certified": True}])
    # 08 pc1 cp
    C.write_csv(C.REPORTS / "08_pc1_type1_sensitivity_cp.csv", [{
        "diagnostic_tau_percentile": C.DIAG_TAU_PCTL, "alpha_rate": C.ALPHA_RATE,
        "null_fp_point": s["pc1_fp_point"], "null_fp_cp_upper": s["pc1_fp_cp_upper"],
        "null_fp_target": C.NULL_FP_MAX, "null_fp_certified": s["pc1_fp_cp_upper"] <= C.NULL_FP_MAX,
        "pos_sens_point": s["pc1_sens_point"], "pos_sens_cp_lower": s["pc1_sens_cp_lower"],
        "pos_sens_target": C.POSITIVE_SENS_MIN, "pos_sens_certified": s["pc1_sens_cp_lower"] >= C.POSITIVE_SENS_MIN}])
    # 09 primary max-t family (mean member point/lcb + LCB pass fraction)
    fam = [("PC2_POS", "pc2_pos_lcb", -C.EPSILON, ">="), ("PC2_NULL", "pc2_null_lcb", -C.EPSILON, ">="),
           ("PC3_recovery", "pc3_recovery_lcb", C.RHO_MIN, ">="), ("PC4_interaction", "pc4_interaction_lcb", C.DELTA_F, ">=")]
    C.write_csv(C.REPORTS / "09_primary_maxt_family.csv",
                [{"member": nm, "mean_simultaneous_lcb": float(np.mean([r[key] for r in recs])),
                  "target": tgt, "direction": d, "lcb_pass_fraction": float(np.mean([r[key] >= tgt for r in recs])),
                  "alpha_block": C.ALPHA_VALUE, "shared_cluster_resamples": True} for nm, key, tgt, d in fam])
    # 10 pc3 joint ratio audit
    C.write_csv(C.REPORTS / "10_pc3_joint_ratio_audit.csv", [{
        "estimator": "sum(delta_safe)/sum(headroom) over POSITIVE validation clusters",
        "joint_numerator_denominator_resample": True,
        "mean_recovery_point": float(np.mean([r["pc3_recovery_point"] for r in recs])),
        "mean_recovery_lcb": float(np.mean([r["pc3_recovery_lcb"] for r in recs])),
        "rho_min": C.RHO_MIN, "lcb_pass_fraction": float(np.mean([r["pc3_recovery_lcb"] >= C.RHO_MIN for r in recs]))}])
    # 11 pc4 interaction
    C.write_csv(C.REPORTS / "11_pc4_interaction_inference.csv", [{
        "estimand": "LCB_sim(F_POS - F_NULL) > delta_F", "simultaneous_lcb": True,
        "mean_interaction_point": float(np.mean([r["pc4_interaction_point"] for r in recs])),
        "mean_interaction_lcb": float(np.mean([r["pc4_interaction_lcb"] for r in recs])),
        "delta_F": C.DELTA_F, "lcb_pass_fraction": float(np.mean([r["pc4_interaction_lcb"] >= C.DELTA_F for r in recs]))}])
    # 12 pc5 boundary
    from collections import Counter
    st = Counter(r["pc5_hstar_state"] for r in recs)
    C.write_csv(C.REPORTS / "12_pc5_boundary_precision.csv", [{
        "mean_operational_delta": float(np.mean([r["pc5_operational_delta"] for r in recs])),
        "mean_rel_halfwidth": float(np.mean([r["pc5_rel_halfwidth"] for r in recs])),
        "rel_halfwidth_target": C.PC5_REL_HALFWIDTH_TARGET, "alpha_boundary": C.ALPHA_BOUNDARY,
        "pc5_pass_fraction": s["pc5_power_point"], "pc5_power_cp_lower": s["pc5_power_cp_lower"],
        "hstar_state_FINITE": st.get("FINITE", 0), "hstar_state_NO_FINITE_BREAK_EVEN": st.get("NO_FINITE_BREAK_EVEN", 0),
        "c_incremental_endpoints": json.dumps(C.C_INCREMENTAL_ENDPOINTS),
        "lifecycle_positive_at_H1000_possible": (min(C.C_INCREMENTAL_ENDPOINTS) / C.F1.H_REFERENCE) <= C.SV}])
    # 13 true campaign/bank budget
    cpr = s["total_campaigns_per_study"]; bpr = s["total_banks_per_study"]
    C.write_csv(C.REPORTS / "13_true_campaign_bank_compute_budget.csv", [{
        "F_null_cal": design["F_cal"], "F_null_val": design["F_val"], "F_pos_cal": design["F_cal"],
        "F_pos_val": design["F_val"], "M_cal": design["M_cal"], "M_val": design["M_val"], "N": design["N"],
        "campaigns_per_outer_study": cpr, "banks_per_outer_study": bpr, "outer_reps": R,
        "screening_reps": C.R_COARSE, "total_certification_campaigns": cpr * R, "total_certification_banks": bpr * R,
        "calibration_campaigns_hidden": False}])
    # 14 alpha ledger
    C.write_csv(C.REPORTS / "14_alpha_spending_registry.csv", _alpha_ledger())
    # 15 final frozen params
    C.write_csv(C.REPORTS / "15_final_frozen_v3_parameters.csv", [{
        "estimand": "MECHANISM_GRID_REGIME_GENERALIZATION", "baseline_reservation_K": C.BASELINE_K,
        "F_cal": design["F_cal"], "F_val": design["F_val"], "M_cal": design["M_cal"], "M_val": design["M_val"],
        "N": design["N"], "outer_reps": R, "g0": C.G0, "g1": C.G1, "eta_min": C.ETA_MIN,
        "epsilon": C.EPSILON, "rho_min": C.RHO_MIN, "delta_F": C.DELTA_F, "null_fp_max": C.NULL_FP_MAX,
        "positive_sens_min": C.POSITIVE_SENS_MIN, "power_target": C.POWER_TARGET,
        "alpha_rate": C.ALPHA_RATE, "alpha_value": C.ALPHA_VALUE, "alpha_boundary": C.ALPHA_BOUNDARY,
        "lambda_safe_selected": json.dumps(recs[0]["lambda_safe"]), "diagnostic_tau_percentile": C.DIAG_TAU_PCTL}])


def main():
    import os
    out = run(screen_only=bool(os.environ.get("STAGE2_V3_SCREEN_ONLY")))
    print(json.dumps({"status": out["status"],
                      "chosen": out.get("chosen_design"),
                      "power": (out.get("chosen_summary") or {}).get("value_power_point"),
                      "power_cp_lower": (out.get("chosen_summary") or {}).get("value_power_cp_lower"),
                      "outer_reps": out.get("outer_reps")}, indent=2))
    return 0 if out["status"] == "STAGE2_V3_POWER_CERTIFIED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
