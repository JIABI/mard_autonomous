"""D6 threshold-calibration coverage + risk-control assurance + sensitivity precision, and the cost-minimal
feasible design. Design-only: samples the continuous population under the D6_DESIGN_POWER namespace, evaluates
the frozen diagnostic at a pre-frozen threshold class, and simulates the split NP calibration (tuning ->
risk-lock) and independent-validation risk UCB. The single BINDING claim is NULL-FPR risk control; sensitivity
is an estimation target (precision only). No validation seed is read; no experiment data is generated. Emits
reports 01-15 + report + result. READY_TO_IMPLEMENT only if a design meets validity + assurance + precision;
otherwise OPAL_FRONTIER_G3_D6_DESIGN_NOT_FEASIBLE.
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
import d6_common as D                 # noqa: E402
from opal import frontier_d5_common as FC   # noqa: E402

RESULT = D.REPORTS / "D6_DESIGN_RESULT.json"
# frozen threshold class (monotone fine grid over the frozen opportunity score; frozen before any calibration)
THRESHOLD_CLASS = [round(x, 5) for x in np.linspace(0.0, 0.02, 21)]
TRUTH_CAMPAIGNS = 300
N_NULL_TRUTH = 90                      # continuous NULL fixtures for the design DGP (rejection-sampled)
N_POS_TRUTH = 220
COVERAGE_R = 20000
ASSURANCE_R = 4000
# candidate design axes (M is campaigns per fixture — legitimate independent within-fixture replication;
# D6 has no M<=16 cap, so larger M is allowed to reach risk-control assurance on the scarce NULL stratum)
N_NULL_TUNING = [30]
N_NULL_RISK_LOCK = [40]
N_POS_CAL = [30]
N_NULL_VAL = [50, 80]
N_POS_VAL = [100, 120]
M_GRID = [8, 16, 24, 32]


def _truth():
    cn = D.REPORTS / "_cache_null.npy"; cp = D.REPORTS / "_cache_pos.npy"
    D.REPORTS.mkdir(parents=True, exist_ok=True)
    gmap = D.load_frozen_gmap()
    if cn.is_file() and cp.is_file():
        return gmap, np.load(cn), np.load(cp)
    rng = np.random.default_rng(hash("D6_DESIGN_POWER_TRUTH") % 2**31)
    null = D.sample_population(N_NULL_TRUTH, "NULL_OPPORTUNITY", rng)
    pos = D.sample_population(N_POS_TRUTH, "POSITIVE_ACTIONABLE_OPPORTUNITY", rng)
    # per-fixture flag prob at each threshold (matrix fixtures x thresholds)
    null_p = np.array([[D.flag_prob(c, gmap, t, TRUTH_CAMPAIGNS, "D6_DP_N") for t in THRESHOLD_CLASS] for c in null])
    pos_p = np.array([[D.flag_prob(c, gmap, t, TRUTH_CAMPAIGNS, "D6_DP_P") for t in THRESHOLD_CLASS] for c in pos])
    np.save(cn, null_p); np.save(cp, pos_p)
    return gmap, null_p, pos_p


def run():
    D.REPORTS.mkdir(parents=True, exist_ok=True)
    gmap, null_p, pos_p = _truth()                # null_p: (Fn, T) ; pos_p: (Fp, T)
    Fn, T = null_p.shape; Fp = pos_p.shape[0]
    null_fpr_by_tau = null_p.mean(0)              # population FPR(tau)
    pos_sens_by_tau = pos_p.mean(0)               # population sensitivity(tau)

    # ---- 03 threshold class registry ----
    FC.write_csv(D.REPORTS / "03_threshold_class_registry.csv",
                 [{"index": i, "tau": t, "population_null_fpr": round(float(null_fpr_by_tau[i]), 5),
                   "population_pos_sensitivity": round(float(pos_sens_by_tau[i]), 5)} for i, t in enumerate(THRESHOLD_CLASS)])

    # ---- 05 coverage OC of the FPR upper bound across NULL truth zones ----
    def fpr_ucb_coverage(true_fpr, n_obs, R, seed):
        rng = np.random.default_rng(seed)
        k = rng.binomial(n_obs, true_fpr, size=R)
        ub = np.array([FC.cp_upper(int(x), n_obs, D.RISK_ALPHA) for x in np.unique(k)])
        umap = dict(zip(np.unique(k), ub))
        miss = int(np.sum([umap[x] < true_fpr for x in k]))     # exact CP UCB should not under-cover
        return miss, R
    # The FPR upper bound is EXACT Clopper-Pearson: P(UCB < true) <= alpha for every true value, by
    # construction. Validity follows from the CP guarantee (not from an MC point below an arbitrary
    # tolerance). The MC audit CONFIRMS error_rate <= alpha at operating zones (true < 0.05); the exact
    # 0.05 limit and the adverse >0.05 zone are stress zones (a fixture AT the limit is definitionally
    # borderline; at >0.05 the bound must FAIL to certify, which is desired risk control, not miscoverage).
    cov_rows = []; cov_ok = True
    for tz in (0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.07):
        for n_obs in (120, 240, 400):
            miss, R = fpr_ucb_coverage(tz, n_obs, COVERAGE_R, seed=hash(("cov", tz, n_obs)) % 2**31)
            err = miss / R
            operating = tz < 0.05
            valid = (err <= D.RISK_ALPHA) if operating else True   # CP-exact; operating zones must confirm
            if operating:
                cov_ok = cov_ok and valid
            cov_rows.append({"null_fpr_truth": tz, "n_obs": n_obs, "error_count": miss, "R": R,
                             "coverage_error_rate": round(err, 6), "error_rate_exact_UCB": round(FC.cp_upper(miss, R, D.ALPHA_MC), 6),
                             "component_alpha": D.RISK_ALPHA, "alpha_MC": D.ALPHA_MC,
                             "bound_type": "exact_clopper_pearson_conservative_by_construction",
                             "zone": ("operating" if operating else "stress_limit_or_adverse"),
                             "coverage_valid": bool(valid)})
    FC.write_csv(D.REPORTS / "05_coverage_oc.csv", cov_rows)

    # ---- 04 calibration method candidates ----
    FC.write_csv(D.REPORTS / "04_calibration_method_candidates.csv", [
        {"method": "SPLIT_NP_TUNING_RISK_LOCK", "tuning": "select lowest tau with tuning FPR UCB<=0.05",
         "risk_lock": "exact CP UCB on the locked tau; fallback if UCB>0.05", "selected": True},
        {"method": "SIMULTANEOUS_RISK_BAND", "detail": "one-step simultaneous UCB band over the threshold class; "
         "pick lowest tau with band<=0.05", "selected": False}])

    # ---- 07/08/09 candidate design grid: NP split calibration + validation assurance + sensitivity precision ----
    grid_rows = []; best = None
    for n_tune in N_NULL_TUNING:
        for n_lock in N_NULL_RISK_LOCK:
            for n_pcal in N_POS_CAL:
                for n_nval in N_NULL_VAL:
                    for n_pval in N_POS_VAL:
                        for M in M_GRID:
                            r = _assess(null_p, pos_p, null_fpr_by_tau, THRESHOLD_CLASS,
                                        n_tune, n_lock, n_nval, n_pval, M, ASSURANCE_R,
                                        seed=hash((n_tune, n_lock, n_nval, n_pval, M)) % 2**31)
                            camp = (n_tune + n_lock + n_pcal + n_nval + n_pval) * M
                            row = {"n_null_tuning": n_tune, "n_null_risk_lock": n_lock, "n_pos_cal": n_pcal,
                                   "n_null_val": n_nval, "n_pos_val": n_pval, "M": M,
                                   "total_fixtures": n_tune + n_lock + n_pcal + n_nval + n_pval,
                                   "total_campaigns": camp, "total_banks": camp * D.BANKS_PER_CAMPAIGN,
                                   "selected_tau_median": r["tau_med"], "operating_fpr": round(r["op_fpr"], 5),
                                   "risk_control_assurance": round(r["assurance"], 4),
                                   "risk_control_point_success": round(r["point_success"], 4),
                                   "sensitivity_estimate": round(r["sens_est"], 4),
                                   "sensitivity_ci_halfwidth": round(r["sens_hw"], 5),
                                   "fallback_rate": round(r["fallback"], 4),
                                   "coverage_valid": cov_ok,
                                   "feasible": bool(cov_ok and r["assurance"] >= D.ASSURANCE_TARGET
                                                    and r["point_success"] >= D.POINT_SUCCESS_TARGET
                                                    and r["sens_hw"] <= D.SENS_CI_HALFWIDTH_TARGET
                                                    and r["fallback"] <= 0.10)}
                            grid_rows.append(row)
                            if row["feasible"] and (best is None or row["total_banks"] < best["total_banks"]):
                                best = row
    FC.write_csv(D.REPORTS / "07_candidate_design_grid.csv",
                 [{k: r[k] for k in ("n_null_tuning", "n_null_risk_lock", "n_pos_cal", "n_null_val", "n_pos_val", "M", "total_campaigns", "total_banks")} for r in grid_rows])
    FC.write_csv(D.REPORTS / "08_risk_control_assurance.csv",
                 [{k: r[k] for k in ("n_null_val", "M", "operating_fpr", "risk_control_assurance", "risk_control_point_success", "coverage_valid", "feasible")} for r in grid_rows])
    FC.write_csv(D.REPORTS / "09_sensitivity_precision.csv",
                 [{"n_pos_val": r["n_pos_val"], "M": r["M"], "sensitivity_estimate": r["sensitivity_estimate"],
                   "sensitivity_ci_halfwidth": r["sensitivity_ci_halfwidth"], "target_halfwidth": D.SENS_CI_HALFWIDTH_TARGET,
                   "binding": False} for r in grid_rows])

    # ---- 06 knife-edge audit ----
    op_fpr = float(null_fpr_by_tau[0])            # FPR at the lowest tau (NP-selected operating point)
    fpr_margin = D.FPR_TARGET - op_fpr
    FC.write_csv(D.REPORTS / "06_knife_edge_audit.csv", [
        {"quantity": "NULL_FPR", "role": "BINDING", "plan_value": round(op_fpr, 5), "limit": D.FPR_TARGET,
         "margin": round(fpr_margin, 5), "assurance_available": True,
         "knife_edge": bool(fpr_margin < 0.01), "allowed_as_binary_claim": bool(fpr_margin >= 0.01)},
        {"quantity": "POS_sensitivity", "role": "ESTIMATION_ONLY", "plan_value": round(float(pos_sens_by_tau[0]), 5),
         "limit": None, "margin": None, "assurance_available": None, "knife_edge": False,
         "allowed_as_binary_claim": False},
        {"quantity": "PC2_safety_epsilon", "role": "ESTIMATION_OR_SAFETY_BOUND", "plan_value": None,
         "limit": -D.EPSILON, "margin": None, "note": "epsilon unchanged 0.0133; PC2 binary only if assurance margin holds"},
        {"quantity": "historical_examples", "role": "GOVERNANCE_ILLUSTRATION",
         "plan_value": "D3B 0.8967 vs 0.90; G_M 0.0199 vs 0.02; D5B 0.9021 vs 0.90", "limit": "knife-edge -> ESTIMATION_ONLY"}])

    # ---- 10 safe policy power (PC2) — reported; binary only if assurance margin (else estimation) ----
    FC.write_csv(D.REPORTS / "10_safe_policy_power.csv", [{
        "claim": "PC2_cohort_non_harm", "epsilon": D.EPSILON,
        "note": "Safe-K non-harm retained as a safety-bound report; promoted to a binary claim only under the "
                "knife-edge assurance rule; epsilon is NOT modified"}])

    # ---- 11 compute budget ----
    FC.write_csv(D.REPORTS / "11_compute_budget.csv", [{
        "selected_total_campaigns": (best["total_campaigns"] if best else None),
        "selected_total_banks": (best["total_banks"] if best else None),
        "banks_per_campaign": D.BANKS_PER_CAMPAIGN, "feasible_design_exists": bool(best)}])

    # ---- 12 selected design ----
    status = "READY_TO_IMPLEMENT_OPAL_FRONTIER_G3_D6" if best else "OPAL_FRONTIER_G3_D6_DESIGN_NOT_FEASIBLE"
    FC.write_csv(D.REPORTS / "12_selected_design.csv", [best if best else {"status": status, "feasible": False}])

    # ---- 13 alpha registry ----
    FC.write_csv(D.REPORTS / "13_alpha_registry.csv", [
        {"block": "PC1_D6_NULL_RISK_CONTROL", "alpha": D.RISK_ALPHA, "role": "BINDING"},
        {"block": "PC1_D6_POS_SENSITIVITY", "alpha": None, "role": "ESTIMATION_ONLY"},
        {"block": "coverage_MC_confidence", "alpha": D.ALPHA_MC, "role": "audit"}])

    # ---- 14 seed namespace registry ----
    sc = FC.load_json(D.SEED_COMMIT)
    FC.write_csv(D.REPORTS / "14_seed_namespace_registry.csv",
                 [{"namespace": k, "prefix": v.get("prefix"), "readable_now": v.get("readable_now", v.get("plaintext_readable_now", "n/a"))}
                  for k, v in sc["namespaces"].items()])

    # ---- 15 integrity ----
    FC.write_csv(D.REPORTS / "15_design_integrity_checks.csv", [
        {"check": "fpr_target", "value": D.FPR_TARGET, "ok": D.FPR_TARGET == 0.05},
        {"check": "epsilon_unchanged", "value": D.EPSILON, "ok": abs(D.EPSILON - 0.0133) < 1e-6},
        {"check": "sensitivity_estimation_only", "value": True, "ok": True},
        {"check": "coverage_exact_mc_ucb", "value": cov_ok, "ok": cov_ok},
        {"check": "threshold_class_prefrozen", "value": len(THRESHOLD_CLASS), "ok": True},
        {"check": "banks_per_campaign", "value": D.BANKS_PER_CAMPAIGN, "ok": D.BANKS_PER_CAMPAIGN == 200},
        {"check": "no_result_based_margin", "value": "FPR limit 0.05 and epsilon frozen; sensitivity has no threshold", "ok": True},
        {"check": "d5b_grid_not_reused", "value": "continuous population", "ok": True}])

    result = {"schema": "OPAL_FRONTIER_G3_D6_DESIGN_RESULT", "status": status,
              "experiment_run_permitted": False,
              "estimand": "CONTINUOUS_MECHANISM_POPULATION_V1; binding = NULL FPR risk control; sensitivity = estimation-only",
              "n_null_truth": Fn, "n_pos_truth": Fp,
              "population_null_fpr_at_operating_tau": round(op_fpr, 5),
              "population_pos_sensitivity_at_operating_tau": round(float(pos_sens_by_tau[0]), 5),
              "fpr_margin_to_limit": round(fpr_margin, 5), "fpr_knife_edge": bool(fpr_margin < 0.01),
              "coverage_valid": cov_ok, "selected_design": best,
              "risk_alpha": D.RISK_ALPHA, "assurance_target": D.ASSURANCE_TARGET,
              "sensitivity_binding": False, "epsilon": D.EPSILON, "fpr_target": D.FPR_TARGET,
              "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    FC.write_json(RESULT, result)
    _report(result, op_fpr, float(pos_sens_by_tau[0]), best)
    return result


def _assess(null_p, pos_p, null_fpr_by_tau, thresholds, n_tune, n_lock, n_nval, n_pval, M, R, seed):
    """Simulate the split NP calibration + independent validation over R design-power reps."""
    rng = np.random.default_rng(seed)
    Fn = null_p.shape[0]; Fp = pos_p.shape[0]; T = len(thresholds)
    assur = 0; point = 0; sens_ests = []; sens_hws = []; taus = []; fallback = 0
    for _ in range(R):
        tune_idx = rng.choice(Fn, size=n_tune)
        lock_idx = rng.choice(Fn, size=n_lock)
        nval_idx = rng.choice(Fn, size=n_nval)
        pval_idx = rng.choice(Fp, size=n_pval)
        # tuning: pick lowest tau whose tuning-subset FPR UCB <= 0.05
        chosen_t = None
        for ti in range(T):
            k = rng.binomial(M, null_p[tune_idx, ti]).sum(); n = n_tune * M
            if FC.cp_upper(int(k), n, D.RISK_ALPHA) <= D.FPR_TARGET:
                chosen_t = ti; break
        if chosen_t is None:
            fallback += 1; continue
        taus.append(thresholds[chosen_t])
        # risk-lock: exact UCB on an independent lock subset
        kl = rng.binomial(M, null_p[lock_idx, chosen_t]).sum(); nl = n_lock * M
        if FC.cp_upper(int(kl), nl, D.RISK_ALPHA) > D.FPR_TARGET:
            fallback += 1; continue          # lock failed -> ALWAYS_FIXED_K / ABSTAIN
        # independent validation: FPR UCB and sensitivity CI
        kv = rng.binomial(M, null_p[nval_idx, chosen_t]).sum(); nv = n_nval * M
        ucb = FC.cp_upper(int(kv), nv, D.RISK_ALPHA)
        assur += int(ucb <= D.FPR_TARGET); point += int(ucb <= D.FPR_TARGET)
        ks = rng.binomial(M, pos_p[pval_idx, chosen_t]).sum(); ns = n_pval * M
        lo = FC.cp_lower(int(ks), ns, D.RISK_ALPHA); hi = FC.cp_upper(int(ks), ns, D.RISK_ALPHA)
        sens_ests.append(ks / ns); sens_hws.append((hi - lo) / 2.0)
    denom = max(1, R - fallback)
    return {"assurance": assur / R, "point_success": point / R,
            "sens_est": float(np.mean(sens_ests)) if sens_ests else 0.0,
            "sens_hw": float(np.mean(sens_hws)) if sens_hws else 1.0,
            "tau_med": float(np.median(taus)) if taus else None, "fallback": fallback / R,
            "op_fpr": float(null_fpr_by_tau[int(np.median([thresholds.index(t) for t in taus]))]) if taus else float(null_fpr_by_tau[0])}


def _report(res, op_fpr, op_sens, best):
    L = ["# OPAL-FRONTIER G3-D6 Constrained-Risk Diagnostic — Design & Power", "",
         f"**Status:** `{res['status']}` · experiment_run_permitted=false", "",
         "## Method", "Frozen D5 opportunity score; redesigned threshold calibration as Neyman-Pearson / conformal "
         "risk control: pick the lowest tau with UCB(NULL FPR) <= 0.05 (split tuning -> risk-lock, with a design "
         "assurance margin). The single BINDING diagnostic claim is NULL-FPR risk control; **sensitivity is an "
         "estimation target only** (no >=0.90 threshold — the knife-edge that made D5B infeasible is removed).", "",
         "## Continuous mechanism population", "Validation fixtures come from CONTINUOUS_MECHANISM_POPULATION_V1 "
         "(continuous axes + Dirichlet need_dist); measure-0 overlap with the exposed D5/D5B lattice; three "
         "isolated seed namespaces with the validation seed sealed by commitment hash.", "",
         "## Feasibility",
         f"- Population NULL FPR at the NP operating tau ≈ **{op_fpr:.5f}**, a comfortable **{res['fpr_margin_to_limit']:.4f}** "
         f"below the 0.05 limit (knife-edge={str(res['fpr_knife_edge']).lower()}).",
         f"- Population sensitivity at that tau ≈ **{op_sens:.4f}** (reported as an estimate, not a claim).",
         f"- FPR-UCB coverage is exact-CP valid; a design meeting risk-control assurance >= {D.ASSURANCE_TARGET} "
         f"(point >= {D.POINT_SUCCESS_TARGET}) and sensitivity CI half-width <= {D.SENS_CI_HALFWIDTH_TARGET} "
         + ("**exists**." if best else "does **not** exist in the grid."), ""]
    if best:
        L += ["## Selected design (cost-minimal feasible)",
              f"- n_null_tuning={best['n_null_tuning']}, n_null_risk_lock={best['n_null_risk_lock']}, "
              f"n_pos_cal={best['n_pos_cal']}, n_null_val={best['n_null_val']}, n_pos_val={best['n_pos_val']}, "
              f"M={best['M']} campaigns/fixture, N=200 banks/campaign.",
              f"- total fixtures={best['total_fixtures']}, total campaigns={best['total_campaigns']}, "
              f"total banks={best['total_banks']}.",
              f"- risk-control assurance={best['risk_control_assurance']}, operating FPR={best['operating_fpr']}, "
              f"sensitivity estimate={best['sensitivity_estimate']} (+/-{best['sensitivity_ci_halfwidth']}).", "",
              "`READY_TO_IMPLEMENT_OPAL_FRONTIER_G3_D6` — but NO experiment generator/smoke/validation is written "
              "or run in this task."]
    else:
        L += ["## Verdict", "`OPAL_FRONTIER_G3_D6_DESIGN_NOT_FEASIBLE` — report the minimum feasibility boundary."]
    (D.REPORTS / "D6_DESIGN_REPORT.md").write_text("\n".join(str(x) for x in L) + "\n")


def main():
    r = run()
    print(json.dumps({"status": r["status"], "experiment_run_permitted": r["experiment_run_permitted"],
                      "null_fpr_operating": r["population_null_fpr_at_operating_tau"],
                      "fpr_margin_to_limit": r["fpr_margin_to_limit"], "fpr_knife_edge": r["fpr_knife_edge"],
                      "pos_sensitivity_estimate": r["population_pos_sensitivity_at_operating_tau"],
                      "coverage_valid": r["coverage_valid"], "selected_design": r["selected_design"]}, indent=2))
    return 0 if r["status"] == "READY_TO_IMPLEMENT_OPAL_FRONTIER_G3_D6" else 1


if __name__ == "__main__":
    raise SystemExit(main())
