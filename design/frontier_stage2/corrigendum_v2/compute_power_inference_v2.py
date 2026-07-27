"""Corrected Stage-2 power/inference. Fixture-level cluster resampling, unified max-t across the primary
family, Clopper-Pearson certification of all rates/power, PC3 joint numerator/denominator ratio
bootstrap, PC4 simultaneous LCB, precision-driven Monte-Carlo reps. Re-selects the sample size
(fixtures/stratum x campaigns/fixture x banks/campaign). Fail-closed if no design is CP-certifiable."""
from __future__ import annotations

import json
import math
import random
import statistics

import stage2_v2_common as C
import frontier_stage2_common as F1

N_BANKS = 400            # banks per campaign (retained; the corrected lever is fixtures/stratum)
M_CAMPAIGNS = 1


def build_pool(N, M, seed=90901):
    """Per-fixture cluster statistics for the whole NULL and POSITIVE regime populations (computed once).
    Each fixture's statistic carries its within-fixture campaign noise; the fixture is the cluster."""
    rng = random.Random(seed)
    pop = C.regime_populations()
    pool = {}
    for reg in ("NULL_OPPORTUNITY", "POSITIVE_ACTIONABLE_OPPORTUNITY"):
        pool[reg] = [dict(C.fixture_stats(oq, N, M, rng), fixture_id=oq["fixture_id"], G_M=oq["G_M"])
                     for oq in pop[reg]]
    return pool


def diagnostic_oc(pool, N, n_cohorts, seed=70707):
    """Conservative diagnostic threshold on NULL calibration cohorts; certify CP-UCB(FP)<=0.05 and
    CP-LCB(sensitivity)>=0.90 on independent validation cohorts."""
    rng = random.Random(seed)
    pop = C.regime_populations()
    NUL = pop["NULL_OPPORTUNITY"]; POS = pop["POSITIVE_ACTIONABLE_OPPORTUNITY"]

    def greedy_stat(oq):
        banks = F1.simulate_cohort(oq, N, rng)
        return F1.mean(F1.cohort_realized_delta(banks, F1.SIGMA_PLAN, 0.0, False, None, rng))

    null_calib = [greedy_stat(NUL[i % len(NUL)]) for i in range(n_cohorts)]
    tau = sorted(null_calib)[min(n_cohorts - 1, int(C.DIAGNOSTIC_TAU_PCTL * n_cohorts))]
    null_val = [greedy_stat(NUL[i % len(NUL)]) for i in range(n_cohorts)]
    pos_val = [greedy_stat(POS[i % len(POS)]) for i in range(n_cohorts)]
    fp_k = sum(1 for t in null_val if t > tau); sens_k = sum(1 for t in pos_val if t > tau)
    fp = fp_k / n_cohorts; sens = sens_k / n_cohorts
    return {"tau": tau, "n_cohorts": n_cohorts, "fp_point": fp, "fp_cp_upper": C.cp_upper(fp_k, n_cohorts),
            "sens_point": sens, "sens_cp_lower": C.cp_lower(sens_k, n_cohorts),
            "fp_certified": C.cp_upper(fp_k, n_cohorts) <= C.NULL_FP_MAX,
            "sens_certified": C.cp_lower(sens_k, n_cohorts) >= C.POSITIVE_SENS_MIN}


def one_study(pool, F_pos, F_null, rng):
    """Draw F fixtures/stratum, build the unified max-t family, return whether the simultaneous claim passes."""
    Ppos = pool["POSITIVE_ACTIONABLE_OPPORTUNITY"]; Pnul = pool["NULL_OPPORTUNITY"]
    pos = rng.sample(Ppos, F_pos) if F_pos <= len(Ppos) else [Ppos[rng.randrange(len(Ppos))] for _ in range(F_pos)]
    nul = list(Pnul) if F_null >= len(Pnul) else rng.sample(Pnul, F_null)
    dp = [x["delta_safe"] for x in pos]; hn = [x["headroom"] for x in pos]
    Fp = [x["F"] for x in pos]; dn = [x["delta_safe"] for x in nul]; Fn = [x["F"] for x in nul]
    members = {
        "PC2_POS": {"kind": "mean", "block": "POS", "clusters": dp},
        "PC2_NULL": {"kind": "mean", "block": "NULL", "clusters": dn},
        "PC3_recovery": {"kind": "ratio", "block": "POS", "num": dp, "den": hn},
        "PC4_interaction": {"kind": "diff", "block_a": "POS", "block_b": "NULL", "a": Fp, "b": Fn},
    }
    block_sizes = {"POS": len(pos), "NULL": len(nul)}
    band, crit = C.cluster_maxt(members, block_sizes, rng)
    ok = (band["PC2_POS"]["lcb"] >= -C.EPSILON and band["PC2_NULL"]["lcb"] >= -C.EPSILON
          and band["PC3_recovery"]["lcb"] >= C.RHO_MIN and band["PC4_interaction"]["lcb"] >= C.DELTA_F)
    # PC5 precision: relative CI half-width of the greedy operational Delta on the POSITIVE cohort (cluster)
    gp = [x["greedy"] for x in pos]; gm = F1.mean(gp)
    gse = statistics.pstdev(gp) / math.sqrt(len(gp)) if len(gp) > 1 else 0.0
    rel = (C.F1.Z975 * gse / abs(gm)) if abs(gm) > 1e-12 else float("inf")
    return ok, (rel <= 0.5), band


def power_for_design(pool, F, N, R, seed=50505):
    rng = random.Random(seed)
    F_null = min(F, len(pool["NULL_OPPORTUNITY"]))
    passes = 0; pc5_ok = 0
    for _ in range(R):
        ok, p5, _ = one_study(pool, F, F_null, rng)
        passes += ok; pc5_ok += p5
    return {"fixtures_per_stratum": F, "fixtures_null": F_null, "banks_per_campaign": N, "R": R,
            "power_point": passes / R, "power_cp_lower": C.cp_lower(passes, R),
            "pc5_point": pc5_ok / R, "pc5_cp_lower": C.cp_lower(pc5_ok, R),
            "power_certified": C.cp_lower(passes, R) >= C.POWER_TARGET,
            "pc5_certified": C.cp_lower(pc5_ok, R) >= C.POWER_TARGET}


def run():
    C.REPORTS.mkdir(parents=True, exist_ok=True)
    R = max(C.reps_to_certify_power(assumed_power=0.86), 250)     # larger R -> stable power CP-LCB
    n_cohorts = max(C.reps_to_certify_fp(target_fp=0.02), 3000)   # robust to 12-fixture NULL heterogeneity
    STABILITY_MARGIN = 0.90                                       # chosen design point-power must clear this
    pool = build_pool(N_BANKS, M_CAMPAIGNS)
    diag = diagnostic_oc(pool, N_BANKS, n_cohorts)
    designs = []
    for F in (24, 40, 60, 80):
        designs.append(power_for_design(pool, F, N_BANKS, R))
    # certified AND comfortably clear of the boundary (avoids selecting an unstable borderline design)
    feasible = [d for d in designs if d["power_certified"] and d["pc5_certified"]
                and d["power_point"] >= STABILITY_MARGIN
                and diag["fp_certified"] and diag["sens_certified"]]
    chosen = min((d["fixtures_per_stratum"] for d in feasible), default=None)
    status = ("STAGE2_V2_POWER_CERTIFIED" if chosen else "STAGE2_POWER_NOT_FEASIBLE_WITHIN_COMPUTE_BUDGET")
    out = {"status": status, "reps_precision_rule": {"study_reps_R": R, "diagnostic_cohorts": n_cohorts,
                                                     "R_rule": "smallest R with CP-LCB(0.92R,R)>=0.80",
                                                     "cohort_rule": "smallest n with CP-UCB(0.02n,n)<=0.05"},
           "diagnostic": diag, "designs": designs, "chosen_fixtures_per_stratum": chosen,
           "banks_per_campaign": N_BANKS, "campaigns_per_fixture": M_CAMPAIGNS,
           "cluster_unit": "fixture", "multiplicity": "unified max-t over PC2_POS/PC2_NULL/PC3/PC4",
           "targets": {"epsilon": C.EPSILON, "rho_min": C.RHO_MIN, "delta_F": C.DELTA_F,
                       "null_fp_max": C.NULL_FP_MAX, "positive_sens_min": C.POSITIVE_SENS_MIN,
                       "power_target": C.POWER_TARGET, "alpha_fwer": C.ALPHA_FWER}}
    (C.REPORTS / "power_inference_v2.json").write_text(json.dumps(out, indent=2))
    F1.write_csv(C.REPORTS / "01_corrected_power_by_design.csv", designs)
    F1.write_csv(C.REPORTS / "02_diagnostic_oc_cp.csv", [{k: diag[k] for k in
                 ("tau", "n_cohorts", "fp_point", "fp_cp_upper", "fp_certified", "sens_point", "sens_cp_lower", "sens_certified")}])
    return out


def main():
    out = run()
    print(json.dumps({"status": out["status"], "chosen_fixtures_per_stratum": out["chosen_fixtures_per_stratum"],
                      "study_reps": out["reps_precision_rule"]["study_reps_R"],
                      "diagnostic": {k: out["diagnostic"][k] for k in ("fp_point", "fp_cp_upper", "fp_certified", "sens_cp_lower", "sens_certified")},
                      "designs": [{k: d[k] for k in ("fixtures_per_stratum", "power_point", "power_cp_lower", "power_certified", "pc5_cp_lower")} for d in out["designs"]]}, indent=2))
    return 0 if out["status"] == "STAGE2_V2_POWER_CERTIFIED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
