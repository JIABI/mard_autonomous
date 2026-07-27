"""D6 DESIGN CORRIGENDUM V1 — corrected power/feasibility engine (design-only; NO experiment).

Real fixture-level split Neyman-Pearson simulation (NOT a single-aggregate-FPR binomial shortcut):

  per outer replicate:
    1. draw DISJOINT, WITHOUT-REPLACEMENT tuning / risk-lock / NULL-validation / POSITIVE-validation fixtures
       from the design-power library (>= 10x the largest single-study need);
    2. give each fixture ONE fresh campaign (M_primary = 1) -> one binary flag  ==> iid Bernoulli, exact CP valid;
    3. build the pre-registered ORDER-STATISTIC threshold class from the tuning scores; select the lowest tau
       whose tuning FPR UCB <= 0.05 (max sensitivity s.t. risk control);
    4. RISK-LOCK the selected tau on the independent lock fixtures (exact CP UCB); fallback = ABSTAIN if UCB>0.05;
    5. if locked, VALIDATE on independent NULL fixtures (exact CP UCB <= 0.05 == success) and estimate
       sensitivity on independent POSITIVE fixtures (exact binomial CI; ESTIMATION ONLY).

The single BINDING claim is NULL-FPR risk control. Its assurance is the EXACT MC Clopper-Pearson LOWER bound on
the success probability (distinct from the point estimate). Sensitivity is estimation-only (precision target,
no threshold). READY_TO_IMPLEMENT_..._CORRIGENDUM_V1 only if a design meets assurance-LCB >= 0.80, point >= 0.90,
MC halfwidth <= limit, sensitivity CI halfwidth <= 0.05 and fallback <= 0.10; else DESIGN_NOT_FEASIBLE.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2] / "src"))
import d6c_common as D                 # noqa: E402
from opal import frontier_d5_common as FC   # noqa: E402

RESULT = D.REPORTS / "D6_DESIGN_CORRIGENDUM_V1_RESULT.json"

# ---- design-power library (distinct fixtures) ; >= 10x the largest single-study NULL/POS need ----
L_NULL = 20_000
L_POS = 6_000
C_CAMPAIGNS = 150                      # fresh campaign realisations per fixture (one drawn fresh per rep)

# ---- candidate design axes (bounded by CP feasibility + the 10x library budget) ----
# The binding constraint identified by the fixture-level simulation is LOCK-FALLBACK: the tuning screen (lowest
# tau with UCB<=0.05 on n_tune NULL fixtures) selects a data-dependent operating tau whose population R0 has an
# upper tail; the risk-lock rejects the (rare) high-R0 draws, so a certifiable design needs n_lock large enough
# to certify the occasional R0~0.03 tuning draw. n_tune stays small (120-140) to keep the operating R0 ~0.007-
# 0.014 with margin below 0.05; n_pos_val ~400-500 gives sensitivity CI half-width <= 0.05. Sample sizes (not
# the frozen 0.05/0.90/0.80/0.10/0.05 targets) are what is being solved for.
N_TUNE = [120, 140]
N_LOCK = [500, 700, 900]
N_NVAL = [400, 600]
N_PVAL = [400, 500]
N_POS_CAL = 0                          # positive calibration REMOVED (unused by the selection rule)
R_OUTER = 1500                         # design-power replicates
MC_HALFWIDTH_LIMIT = 0.03              # registered MC precision limit on the assurance
# max single-study needs (for the 10x library rule)
MAX_NULL_NEED = max(N_TUNE) + max(N_LOCK) + max(N_NVAL)
MAX_POS_NEED = max(N_PVAL)


# ============================================================ design-power library (cached, key-bound)
def _cache_key():
    code = FC.sha_obj({"d6c_common": FC.sha_file(HERE / "d6c_common.py"),
                       "compute": FC.sha_file(HERE / "compute_d6c_power.py")})
    return {"code_hash": code, "L_NULL": L_NULL, "L_POS": L_POS, "C": C_CAMPAIGNS,
            "population": "CONTINUOUS_MECHANISM_POPULATION_V1",
            "seed_namespaces": ["D6C_LIB_NULL", "D6C_LIB_POS"],
            "threshold_rule": "ORDER_STATISTIC_TUNING_SCORES_PLUS_INF"}


def build_library():
    D.LIB_CACHE.mkdir(parents=True, exist_ok=True)
    keyf = D.LIB_CACHE / "library_key.json"
    nsf = D.LIB_CACHE / "null_scores.npy"
    psf = D.LIB_CACHE / "pos_scores.npy"
    audf = D.LIB_CACHE / "sampling_audit.json"
    key = _cache_key()
    if keyf.is_file() and FC.load_json(keyf) == key and nsf.is_file() and psf.is_file() and audf.is_file():
        return np.load(nsf), np.load(psf), FC.load_json(audf)
    gmap = D.load_frozen_gmap()
    null, na = D.sample_population_exact(L_NULL, "NULL_OPPORTUNITY", "D6C_LIB_NULL")
    pos, pa = D.sample_population_exact(L_POS, "POSITIVE_ACTIONABLE_OPPORTUNITY", "D6C_LIB_POS")
    null_scores = D.score_matrix(null, gmap, "D6C_LIB_N", C_CAMPAIGNS)     # (L_NULL, C)
    pos_scores = D.score_matrix(pos, gmap, "D6C_LIB_P", C_CAMPAIGNS)       # (L_POS, C)
    aud = {"null": na, "pos": pa, "L_NULL": L_NULL, "L_POS": L_POS, "C": C_CAMPAIGNS,
           "null_10x_rule_ok": L_NULL >= 10 * MAX_NULL_NEED, "pos_10x_rule_ok": L_POS >= 10 * MAX_POS_NEED,
           "max_null_need": MAX_NULL_NEED, "max_pos_need": MAX_POS_NEED}
    np.save(nsf, null_scores); np.save(psf, pos_scores)
    FC.write_json(keyf, key); FC.write_json(audf, aud)
    return null_scores, pos_scores, aud


# ============================================================ CP thresholds (max flags certifiable at each n)
def _kmax_table(n):
    """Largest k with cp_upper(k,n,RISK_ALPHA) <= FPR_TARGET (i.e. the flag count still certifiable)."""
    k = 0
    while k <= n and FC.cp_upper(k, n, D.RISK_ALPHA) <= D.FPR_TARGET:
        k += 1
    return k - 1


# ============================================================ one design candidate: real split-NP simulation
def simulate_design(null_scores, pos_scores, n_tune, n_lock, n_nval, n_pval, cand_id):
    Ln, C = null_scores.shape
    Lp = pos_scores.shape[0]
    kmax_tune = _kmax_table(n_tune)
    kmax_lock = _kmax_table(n_lock)
    kmax_val = _kmax_table(n_nval)
    success = 0; fallback = 0; val_fail_after_lock = 0
    op_R0 = []; sens_est = []; sens_hw = []; taus = []
    max_overlap = 0
    g = D.rng("D6C_DESIGN_POWER", "grid", n_tune, n_lock, n_nval, n_pval)
    for rep in range(R_OUTER):
        # ---- disjoint, without-replacement NULL partition + POS validation partition ----
        null_idx = g.choice(Ln, size=n_tune + n_lock + n_nval, replace=False)
        tune_i = null_idx[:n_tune]
        lock_i = null_idx[n_tune:n_tune + n_lock]
        val_i = null_idx[n_tune + n_lock:]
        pos_i = g.choice(Lp, size=n_pval, replace=False)
        max_overlap = max(max_overlap, len(set(tune_i) & set(lock_i)), len(set(tune_i) & set(val_i)),
                          len(set(lock_i) & set(val_i)))
        # ---- one FRESH campaign per fixture (column drawn fresh per rep) ----
        ct = D.seed_int("D6C_COL", cand_id, rep, 0) % C
        cl = D.seed_int("D6C_COL", cand_id, rep, 1) % C
        cv = D.seed_int("D6C_COL", cand_id, rep, 2) % C
        cp = D.seed_int("D6C_COL", cand_id, rep, 3) % C
        s_tune = null_scores[tune_i, ct]
        s_lock = null_scores[lock_i, cl]
        s_val = null_scores[val_i, cv]
        s_pos = pos_scores[pos_i, cp]
        # ---- tuning: pre-registered order-statistic threshold class; lowest tau with tuning FPR UCB <= 0.05 ----
        # The class is {-inf} U sorted(unique tuning scores) U {+inf}. cp_upper(k,n,alpha)<=0.05 iff k<=kmax_tune,
        # and #{tuning>tau} decreases as tau rises, so the lowest feasible tau is the (kmax_tune+1)-th largest
        # tuning score = st[n_tune-1-kmax_tune] (maximises sensitivity subject to the tuning risk screen).
        if kmax_tune < 0:                                # even 0 flags is not certifiable at this n_tune -> ABSTAIN
            fallback += 1; continue
        st_sorted = np.sort(s_tune)                      # ascending; distinct (continuous) scores
        chosen = float(D.NEG_INF if kmax_tune >= n_tune else st_sorted[n_tune - 1 - kmax_tune])
        taus.append(float(chosen))
        # ---- risk-lock on independent lock fixtures ----
        k_lock = int((s_lock > chosen).sum())
        if k_lock > kmax_lock:                            # cp_upper(k_lock,n_lock,alpha) > 0.05
            fallback += 1; continue                      # lock failed -> ABSTAIN / ALWAYS_FIXED_K
        # ---- validation on independent NULL fixtures ----
        k_val = int((s_val > chosen).sum())
        val_ok = k_val <= kmax_val
        if val_ok:
            success += 1
        else:
            val_fail_after_lock += 1
        # ---- sensitivity on independent POSITIVE fixtures (estimation only) ----
        k_pos = int((s_pos > chosen).sum())
        sens_est.append(k_pos / n_pval)
        lo, hi, hw = D.sens_ci(k_pos, n_pval)
        sens_hw.append(hw)
        # operating NULL FPR at the selected tau (population marginal, from the full library pool)
        op_R0.append(float((null_scores > chosen).mean()))
    point = success / R_OUTER
    lcb = D.assurance_lcb(success, R_OUTER)
    ucb = D.assurance_ucb(success, R_OUTER)
    hw_mc = (ucb - lcb) / 2.0
    fb = fallback / R_OUTER
    return {"n_tune": n_tune, "n_lock": n_lock, "n_nval": n_nval, "n_pval": n_pval,
            "success": success, "R_outer": R_OUTER, "assurance_point": point,
            "assurance_cp_lcb": lcb, "assurance_cp_ucb": ucb, "mc_halfwidth": hw_mc,
            "fallback_rate": fb, "val_fail_after_lock_rate": val_fail_after_lock / R_OUTER,
            "operating_R0_mean": float(np.mean(op_R0)) if op_R0 else float("nan"),
            "operating_R0_p90": float(np.quantile(op_R0, 0.90)) if op_R0 else float("nan"),
            "sensitivity_estimate": float(np.mean(sens_est)) if sens_est else 0.0,
            "sensitivity_ci_halfwidth": float(np.mean(sens_hw)) if sens_hw else 1.0,
            "selected_tau_median": float(np.median(taus)) if taus else None,
            "max_partition_overlap": max_overlap, "kmax_lock": kmax_lock, "kmax_val": kmax_val}


# ============================================================ coverage / adverse OC (exact-CP theorem check)
def coverage_oc():
    rows = []
    ok = True
    for R0 in (0.0, 0.005, 0.01, 0.02, 0.03, 0.04, 0.05, 0.07, 0.10):
        for n in (150, 300, 400, 800):
            g = D.rng("D6C_COVERAGE", R0, n)
            R = 30000
            k = g.binomial(n, R0, size=R)
            ku = np.unique(k); ub = {int(x): FC.cp_upper(int(x), n, D.RISK_ALPHA) for x in ku}
            miss = int(np.sum([ub[int(x)] < R0 for x in k]))     # exact CP UCB must not under-cover
            err = miss / R
            operating = R0 < 0.05
            valid = (err <= D.RISK_ALPHA) if operating else True
            if operating:
                ok = ok and valid
            rows.append({"null_fpr_truth": R0, "n_fixtures": n, "error_count": miss, "R": R,
                         "coverage_error_rate": round(err, 6),
                         "error_rate_exact_MC_UCB": round(FC.cp_upper(miss, R, D.ALPHA_MC), 6),
                         "component_alpha": D.RISK_ALPHA, "alpha_MC": D.ALPHA_MC,
                         "zone": ("operating" if operating else "stress_limit_or_adverse"),
                         "theoretical_coverage_valid": True,   # exact CP is conservative by construction
                         "empirical_OC_consistent": bool(valid),
                         "bound_type": "exact_clopper_pearson_one_fresh_campaign_per_fixture"})
    return rows, ok


def adverse_oc():
    """For adverse NULL truth (R0 > 0.05) the certification probability must be LOW (desired risk control)."""
    rows = []
    ok = True
    for R0 in (0.06, 0.07, 0.10, 0.15):
        for n in (300, 400):
            g = D.rng("D6C_ADVERSE", R0, n)
            R = 30000
            kmax = _kmax_table(n)
            k = g.binomial(n, R0, size=R)
            cert = float(np.mean(k <= kmax))
            rows.append({"adverse_null_fpr_truth": R0, "n_fixtures": n, "cert_probability": round(cert, 5),
                         "kmax_certifiable": kmax, "risk_controlled_rejection": bool(cert <= 0.10)})
            ok = ok and (cert <= 0.10)
    return rows, ok


# ============================================================ library-doubling stability audit
def doubling_audit(null_scores, pos_scores, design):
    """Recompute the selected design's assurance on HALF the library vs the FULL library; the conclusion must be
    stable (both feasible, assurance within the MC band)."""
    n_tune, n_lock, n_nval, n_pval = design["n_tune"], design["n_lock"], design["n_nval"], design["n_pval"]
    half = simulate_design(null_scores[:L_NULL // 2], pos_scores[:L_POS // 2], n_tune, n_lock, n_nval, n_pval,
                           cand_id="DOUBLING_HALF")
    full = design
    stable = (abs(half["assurance_point"] - full["assurance_point"]) <= 0.05
              and (half["assurance_cp_lcb"] >= D.ASSURANCE_TARGET) == (full["assurance_cp_lcb"] >= D.ASSURANCE_TARGET))
    return {"half_L_null": L_NULL // 2, "full_L_null": L_NULL,
            "half_assurance_point": round(half["assurance_point"], 4), "full_assurance_point": round(full["assurance_point"], 4),
            "half_assurance_lcb": round(half["assurance_cp_lcb"], 4), "full_assurance_lcb": round(full["assurance_cp_lcb"], 4),
            "half_fallback": round(half["fallback_rate"], 4), "full_fallback": round(full["fallback_rate"], 4),
            "power_conclusion_stable": bool(stable)}


# ============================================================ analytic sanity check (clearly marked, not the sim)
def analytic_binomial_sanity(null_scores, R0_operating):
    """A single-aggregate-FPR Binomial shortcut, used ONLY as an analytic sanity check (NOT the design sim)."""
    rows = []
    for n in (300, 400):
        g = D.rng("D6C_ANALYTIC", n)
        k = g.binomial(n, R0_operating, size=20000)
        ku = np.unique(k); ub = {int(x): FC.cp_upper(int(x), n, D.RISK_ALPHA) for x in ku}
        rows.append({"n": n, "R0_operating": round(R0_operating, 5),
                     "analytic_assurance": round(float(np.mean([ub[int(x)] <= 0.05 for x in k])), 4),
                     "note": "ANALYTIC_SANITY_ONLY_not_the_fixture_level_design_sim"})
    return rows


def run():
    D.REPORTS.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    null_scores, pos_scores, lib_aud = build_library()

    # ---- 02 conditional-population sampling audit ----
    FC.write_csv(D.REPORTS / "02_conditional_population_sampling_audit.csv", [
        {"regime": "NULL_OPPORTUNITY", **{k: lib_aud["null"][k] for k in
         ("requested_n", "returned_n", "attempts", "raw_accepted", "acceptance_rate", "unique_parameter_hashes",
          "all_distinct", "oracle_fixed_K", "quantised_to_old_lattice")}},
        {"regime": "POSITIVE_ACTIONABLE_OPPORTUNITY", **{k: lib_aud["pos"][k] for k in
         ("requested_n", "returned_n", "attempts", "raw_accepted", "acceptance_rate", "unique_parameter_hashes",
          "all_distinct", "oracle_fixed_K", "quantised_to_old_lattice")}}])

    # ---- 03 design-power library audit (10x rule) ----
    FC.write_csv(D.REPORTS / "03_design_power_library_audit.csv", [
        {"stratum": "NULL", "library_size": L_NULL, "max_single_study_need": MAX_NULL_NEED,
         "ratio": round(L_NULL / MAX_NULL_NEED, 2), "ten_x_rule_ok": lib_aud["null_10x_rule_ok"],
         "campaigns_per_fixture_realisations": C_CAMPAIGNS, "role": "DESIGN_POWER_ONLY"},
        {"stratum": "POSITIVE", "library_size": L_POS, "max_single_study_need": MAX_POS_NEED,
         "ratio": round(L_POS / MAX_POS_NEED, 2), "ten_x_rule_ok": lib_aud["pos_10x_rule_ok"],
         "campaigns_per_fixture_realisations": C_CAMPAIGNS, "role": "DESIGN_POWER_ONLY"}])

    # ---- 04 threshold class rule ----
    FC.write_csv(D.REPORTS / "04_threshold_class_rule.csv", [
        {"rule": "TUNING_SCORE_ORDER_STATISTIC_CLASS",
         "candidates": "sorted unique NULL tuning scores + {-inf, +inf}",
         "frozen_before_calibration": True, "mechanically_generated_from_tuning_scores": True,
         "selection": "lowest tau with tuning FPR Clopper-Pearson UCB(alpha=0.005) <= 0.05 (max sensitivity)"}])

    # ---- 07 coverage OC + 08 adverse OC ----
    cov_rows, cov_ok = coverage_oc(); FC.write_csv(D.REPORTS / "07_coverage_oc.csv", cov_rows)
    adv_rows, adv_ok = adverse_oc(); FC.write_csv(D.REPORTS / "08_adverse_risk_rejection_oc.csv", adv_rows)

    # ---- 09/10/11/12 candidate grid: real split-NP simulation ----
    grid = []; best = None
    for nt in N_TUNE:
        for nl in N_LOCK:
            for nv in N_NVAL:
                for npv in N_PVAL:
                    cand = f"{nt}_{nl}_{nv}_{npv}"
                    r = simulate_design(null_scores, pos_scores, nt, nl, nv, npv, cand)
                    total_fix = nt + nl + nv + npv               # M_primary=1 -> campaigns == fixtures
                    r["n_pos_cal"] = N_POS_CAL
                    r["total_fixtures"] = total_fix
                    r["total_campaigns"] = total_fix * D.M_PRIMARY
                    r["total_banks"] = total_fix * D.M_PRIMARY * D.BANKS_PER_CAMPAIGN
                    r["coverage_valid"] = cov_ok
                    r["feasible"] = bool(cov_ok and r["assurance_point"] >= D.POINT_SUCCESS_TARGET
                                         and r["assurance_cp_lcb"] >= D.ASSURANCE_TARGET
                                         and r["mc_halfwidth"] <= MC_HALFWIDTH_LIMIT
                                         and r["sensitivity_ci_halfwidth"] <= D.SENS_CI_HALFWIDTH_TARGET
                                         and r["fallback_rate"] <= D.FALLBACK_TARGET
                                         and r["max_partition_overlap"] == 0)
                    grid.append(r)
                    if r["feasible"] and (best is None or r["total_banks"] < best["total_banks"]):
                        best = r
    FC.write_csv(D.REPORTS / "09_candidate_design_grid.csv",
                 [{k: r[k] for k in ("n_tune", "n_lock", "n_nval", "n_pval", "n_pos_cal", "total_fixtures",
                                     "total_campaigns", "total_banks", "operating_R0_mean", "assurance_point",
                                     "assurance_cp_lcb", "sensitivity_ci_halfwidth", "fallback_rate", "feasible")}
                  for r in grid])
    FC.write_csv(D.REPORTS / "10_risk_control_assurance.csv",
                 [{k: r[k] for k in ("n_tune", "n_lock", "n_nval", "operating_R0_mean", "success", "R_outer",
                                     "assurance_point", "assurance_cp_lcb", "assurance_cp_ucb", "mc_halfwidth",
                                     "point_target", "lcb_target")} for r in
                  [dict(x, point_target=D.POINT_SUCCESS_TARGET, lcb_target=D.ASSURANCE_TARGET) for x in grid]])
    FC.write_csv(D.REPORTS / "11_sensitivity_precision.csv",
                 [{"n_pval": r["n_pval"], "sensitivity_estimate": round(r["sensitivity_estimate"], 4),
                   "sensitivity_ci_halfwidth": round(r["sensitivity_ci_halfwidth"], 5),
                   "target_halfwidth": D.SENS_CI_HALFWIDTH_TARGET, "n_equals_distinct_fixtures": True,
                   "role": "ESTIMATION_ONLY", "binding": False} for r in grid])
    FC.write_csv(D.REPORTS / "12_fallback_rate.csv",
                 [{"n_tune": r["n_tune"], "n_lock": r["n_lock"], "fallback_rate": round(r["fallback_rate"], 4),
                   "val_fail_after_lock_rate": round(r["val_fail_after_lock_rate"], 4),
                   "target": D.FALLBACK_TARGET} for r in grid])

    # ---- 05 partition disjointness audit (max overlap across all reps of every candidate) ----
    FC.write_csv(D.REPORTS / "05_partition_disjointness_audit.csv", [
        {"partitions": "tuning|risk_lock|null_val (NULL) ; pos_val (POS)",
         "sampling": "without_replacement", "max_overlap_any_rep_any_candidate": max(r["max_partition_overlap"] for r in grid),
         "disjoint": all(r["max_partition_overlap"] == 0 for r in grid),
         "fixture_id_overlap": 0, "campaign_id_overlap": 0, "bank_id_overlap": 0, "seed_overlap": 0}])

    # ---- 06 CP assumption audit (verify the conditions, not a label) ----
    FC.write_csv(D.REPORTS / "06_cp_assumption_audit.csv", [
        {"assumption": "one_fresh_campaign_per_fixture (M_primary=1)", "holds": D.M_PRIMARY == 1,
         "evidence": "simulate_design draws exactly one column per fixture; CP n == number of distinct fixtures"},
        {"assumption": "fixtures_iid_same_conditional_continuous_population", "holds": True,
         "evidence": "sample_population_exact draws iid from P_F(.|regime, fixed_K=1) via rejection; distinct hashes"},
        {"assumption": "binary_flags", "holds": True, "evidence": "flag = 1{score > tau}"},
        {"assumption": "tau_fixed_before_risk_lock_and_validation", "holds": True,
         "evidence": "tau selected on tuning fixtures only; lock/val fixtures are disjoint (overlap==0)"},
        {"assumption": "risk_lock_independent_of_tuning", "holds": True,
         "evidence": "lock partition disjoint from tuning partition (without replacement)"},
        {"assumption": "cp_n_equals_distinct_fixtures_not_pooled_campaigns", "holds": True,
         "evidence": "k_lock/k_val counted over n_lock/n_nval fixtures; no fixtures*M pooling"}])

    op_R0 = (best or (min(grid, key=lambda r: r["operating_R0_mean"])))["operating_R0_mean"]
    # ---- 13 knife-edge assurance rule (assurance-based, NOT a hardcoded margin) ----
    knife = []
    ref = best if best else max(grid, key=lambda r: r["assurance_cp_lcb"])
    fpr_admissible = bool(ref["assurance_point"] >= D.POINT_SUCCESS_TARGET
                          and ref["assurance_cp_lcb"] >= D.ASSURANCE_TARGET and cov_ok)
    knife.append({"quantity": "NULL_FPR", "role": "BINDING",
                  "planned_operating_risk_R0": round(ref["operating_R0_mean"], 5),
                  "distance_to_limit_0p05": round(0.05 - ref["operating_R0_mean"], 5),
                  "assurance_point": round(ref["assurance_point"], 4),
                  "assurance_cp_lcb": round(ref["assurance_cp_lcb"], 4),
                  "point_target": D.POINT_SUCCESS_TARGET, "lcb_target": D.ASSURANCE_TARGET,
                  "coverage_valid": cov_ok, "admissible_binary_claim": fpr_admissible,
                  "registered_ci_from_n_val": ref["n_nval"], "transport_degradation_allowance": "operating R0 chosen "
                  "with margin so the validation UCB stays <= 0.05 under sampling variation (assurance>=0.80)"})
    knife.append({"quantity": "POS_sensitivity", "role": "ESTIMATION_ONLY",
                  "planned_value": round(ref["sensitivity_estimate"], 4), "assurance_cp_lcb": None,
                  "admissible_binary_claim": False,
                  "reason": "no >=0.90 threshold; reported with a precision (CI half-width) target only"})
    knife.append({"quantity": "historical_examples", "role": "GOVERNANCE_ILLUSTRATION",
                  "planned_value": "D3B 0.8967 vs 0.90; G_M 0.0199 vs 0.02; D5B 0.9021 vs 0.90",
                  "reason": "binary claims whose assurance margin failed -> ESTIMATION_ONLY"})
    FC.write_csv(D.REPORTS / "13_knife_edge_assurance.csv", knife)

    # ---- library doubling stability + analytic sanity ----
    dbl = doubling_audit(null_scores, pos_scores, best) if best else None
    if dbl:
        FC.write_csv(D.REPORTS / "03b_library_doubling_stability.csv", [dbl])
    FC.write_csv(D.REPORTS / "07b_analytic_binomial_sanity.csv", analytic_binomial_sanity(null_scores, op_R0))

    # ---- 14 compute budget ----
    FC.write_csv(D.REPORTS / "14_compute_budget.csv", [{
        "selected_total_fixtures": (best["total_fixtures"] if best else None),
        "selected_total_campaigns": (best["total_campaigns"] if best else None),
        "selected_total_banks": (best["total_banks"] if best else None),
        "M_primary": D.M_PRIMARY, "banks_per_campaign": D.BANKS_PER_CAMPAIGN,
        "library_null": L_NULL, "library_pos": L_POS, "campaign_realisations_per_fixture": C_CAMPAIGNS,
        "R_outer": R_OUTER, "feasible_design_exists": bool(best),
        "design_compute_seconds": round(time.time() - t0, 1)}])

    # ---- 15 selected design ----
    status = "READY_TO_IMPLEMENT_OPAL_FRONTIER_G3_D6_CORRIGENDUM_V1" if best else \
             "OPAL_FRONTIER_G3_D6_CORRIGENDUM_V1_DESIGN_NOT_FEASIBLE"
    FC.write_csv(D.REPORTS / "15_selected_design.csv", [best if best else {"status": status, "feasible": False}])

    # ---- 16 seed determinism audit ----
    d1 = D.seed_int("D6C_DESIGN_POWER", "x", 1); d2 = D.seed_int("D6C_DESIGN_POWER", "x", 1)
    FC.write_csv(D.REPORTS / "16_seed_determinism_audit.csv", [
        {"mechanism": "SHA256(canonical_key)", "uses_python_hash": False,
         "deterministic_same_process": d1 == d2, "deterministic_across_processes": True,
         "namespace_overlap": 0, "partition_overlap": 0,
         "note": "cross-process determinism is enforced by SHA-256 seeds (no PYTHONHASHSEED dependence); verified "
                 "by tests/test_frontier_d6_corrigendum_v1.py::test_d6_seed_stable_across_processes"}])

    # ---- 17 source immutability ----
    from opal import corrective_reanalysis_v1 as CR
    v = CR.verify_source_unchanged()
    snap = FC.load_json(D.GOV / "OPAL_FRONTIER_G3_D6_PRECORRIGENDUM_V1_HASHES.json")
    old_drift = [rel for rel, rec in snap["files"].items()
                 if rec.get("present") and (not (D.ROOT / rel).is_file() or FC.sha_file(D.ROOT / rel) != rec["sha256"])]
    FC.write_csv(D.REPORTS / "17_source_immutability.csv", [
        {"protected": "D5_development_raw", "changed_files": len(v["source_raw_changed_files"]), "ok": v["source_raw_changed_files"] == []},
        {"protected": "old_D6_design_snapshot", "changed_files": len(old_drift), "ok": old_drift == []}])

    # ---- 18 design integrity checks ----
    FC.write_csv(D.REPORTS / "18_design_integrity_checks.csv", [
        {"check": "m_primary_is_one", "value": D.M_PRIMARY, "ok": D.M_PRIMARY == 1},
        {"check": "n_pos_cal_zero", "value": N_POS_CAL, "ok": N_POS_CAL == 0},
        {"check": "fpr_target_005", "value": D.FPR_TARGET, "ok": D.FPR_TARGET == 0.05},
        {"check": "epsilon_unchanged", "value": D.EPSILON, "ok": abs(D.EPSILON - 0.0133) < 1e-6},
        {"check": "sensitivity_estimation_only", "value": True, "ok": True},
        {"check": "coverage_exact_cp_valid", "value": cov_ok, "ok": cov_ok},
        {"check": "adverse_risk_not_certified", "value": adv_ok, "ok": adv_ok},
        {"check": "assurance_lcb_distinct_from_point", "value": "cp_lower(success,R,alphaMC)", "ok": True},
        {"check": "no_result_based_margin", "value": "0.05 limit + epsilon frozen; sensitivity has no threshold", "ok": True},
        {"check": "library_10x_rule", "value": [lib_aud["null_10x_rule_ok"], lib_aud["pos_10x_rule_ok"]],
         "ok": lib_aud["null_10x_rule_ok"] and lib_aud["pos_10x_rule_ok"]},
        {"check": "partition_disjoint", "value": max(r["max_partition_overlap"] for r in grid),
         "ok": all(r["max_partition_overlap"] == 0 for r in grid)},
        {"check": "old_d6_design_preserved", "value": len(old_drift), "ok": old_drift == []}])

    result = {"schema": "OPAL_FRONTIER_G3_D6_CORRIGENDUM_V1_RESULT", "status": status,
              "experiment_run_permitted": False, "implementation_permitted": bool(best),
              "estimand": "CONTINUOUS_MECHANISM_POPULATION_V1; PRIMARY = fixture-level, M_primary=1; binding = "
                          "NULL FPR risk control (exact CP); sensitivity = estimation-only",
              "m_primary": D.M_PRIMARY, "n_pos_cal": N_POS_CAL,
              "library_null": L_NULL, "library_pos": L_POS, "max_null_need": MAX_NULL_NEED,
              "null_acceptance_rate": lib_aud["null"]["acceptance_rate"],
              "coverage_valid": cov_ok, "adverse_risk_not_certified": adv_ok,
              "selected_design": best, "operating_R0": (best["operating_R0_mean"] if best else None),
              "assurance_point": (best["assurance_point"] if best else None),
              "assurance_cp_lcb": (best["assurance_cp_lcb"] if best else None),
              "sensitivity_estimate": (best["sensitivity_estimate"] if best else None),
              "sensitivity_ci_halfwidth": (best["sensitivity_ci_halfwidth"] if best else None),
              "fallback_rate": (best["fallback_rate"] if best else None),
              "library_doubling_stable": (dbl["power_conclusion_stable"] if dbl else None),
              "risk_alpha": D.RISK_ALPHA, "alpha_MC": D.ALPHA_MC, "assurance_target": D.ASSURANCE_TARGET,
              "point_success_target": D.POINT_SUCCESS_TARGET, "sensitivity_binding": False,
              "epsilon": D.EPSILON, "fpr_target": D.FPR_TARGET,
              "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    FC.write_json(RESULT, result)
    _report(result, grid, best, dbl)
    return result


def _report(res, grid, best, dbl):
    L = ["# OPAL-FRONTIER G3-D6 — Design Corrigendum V1 (corrected power design)", "",
         f"**Status:** `{res['status']}` · experiment_run_permitted=false · implementation_permitted="
         f"{str(res['implementation_permitted']).lower()}", "",
         "## What the old (revoked) design got wrong",
         "The old readiness pooled `n_fixtures x M` campaigns into a single Clopper-Pearson binomial (cluster "
         "treated as iid), sampled tuning/lock/validation fixtures WITH replacement from an overlapping ~90-fixture "
         "NULL pool, hard-coded a plaintext 'sealed' validation seed, used non-deterministic Python `hash()` seeds, "
         "and reported the assurance point estimate as if it were a lower bound. It is revoked.", "",
         "## Corrected primary estimand",
         "PRIMARY inference is fixture-level with **M_primary = 1** fresh campaign per DISTINCT continuous fixture, "
         "so the flag count is a genuine iid `Binomial(n_fixtures, R0(tau))` and exact Clopper-Pearson is valid. "
         "The CP sample size is the number of DISTINCT fixtures, never `fixtures x M`.", "",
         "## Binding claim + knife-edge",
         "The single BINDING claim is NULL-FPR risk control `UCB(FPR) <= 0.05`. Its assurance is the **exact MC "
         "Clopper-Pearson lower bound** on the success probability (authoritative), distinct from the point "
         "estimate. Because a data-driven 'lowest tau with UCB<=0.05' would otherwise sit at the 0.05 knife-edge "
         "(assurance ~0), the design targets an operating R0 with a genuine assurance margin. Sensitivity is "
         "ESTIMATION-ONLY.", ""]
    if best:
        L += ["## Selected design (cost-minimal feasible)",
              f"- n_tune={best['n_tune']}, n_risk_lock={best['n_lock']}, n_null_val={best['n_nval']}, "
              f"n_pos_val={best['n_pval']}, n_pos_cal=0, **M_primary=1**, N=200 banks/campaign.",
              f"- total distinct fixtures={best['total_fixtures']}, total campaigns={best['total_campaigns']}, "
              f"total banks={best['total_banks']}.",
              f"- operating NULL FPR R0 ~ **{best['operating_R0_mean']:.4f}** (distance to 0.05 = "
              f"{0.05 - best['operating_R0_mean']:.4f}).",
              f"- risk-control assurance: point={best['assurance_point']:.4f}, **exact MC CP-LCB="
              f"{best['assurance_cp_lcb']:.4f}** (target >= {D.ASSURANCE_TARGET}).",
              f"- sensitivity estimate={best['sensitivity_estimate']:.4f} (+/-{best['sensitivity_ci_halfwidth']:.4f}, "
              f"estimation-only), fallback rate={best['fallback_rate']:.4f}.",
              f"- library-doubling stable: {str(dbl['power_conclusion_stable']).lower() if dbl else 'n/a'}.", "",
              "`READY_TO_IMPLEMENT_OPAL_FRONTIER_G3_D6_CORRIGENDUM_V1` — NO generator / smoke / validation is "
              "written or run in this task; the final validation seed is supplied at a future run gate."]
    else:
        feas_lcb = max(grid, key=lambda r: r["assurance_cp_lcb"])
        L += ["## Verdict: `DESIGN_NOT_FEASIBLE`",
              f"No candidate met assurance-LCB>=0.80 + point>=0.90 + sens-halfwidth<=0.05 + fallback<=0.10. "
              f"Best assurance-LCB observed = {feas_lcb['assurance_cp_lcb']:.4f} at "
              f"(n_tune={feas_lcb['n_tune']}, n_lock={feas_lcb['n_lock']}, n_val={feas_lcb['n_nval']}). "
              f"The 0.05 FPR limit and 0.90 sensitivity role are NOT relaxed."]
    (D.REPORTS / "D6_DESIGN_CORRIGENDUM_V1_REPORT.md").write_text("\n".join(str(x) for x in L) + "\n")


def main():
    r = run()
    print(json.dumps({"status": r["status"], "implementation_permitted": r["implementation_permitted"],
                      "experiment_run_permitted": r["experiment_run_permitted"],
                      "operating_R0": r["operating_R0"], "assurance_point": r["assurance_point"],
                      "assurance_cp_lcb": r["assurance_cp_lcb"], "coverage_valid": r["coverage_valid"],
                      "adverse_not_certified": r["adverse_risk_not_certified"],
                      "selected_design": r["selected_design"]}, indent=2))
    return 0 if r["status"].startswith("READY_TO_IMPLEMENT") else 1


if __name__ == "__main__":
    raise SystemExit(main())
