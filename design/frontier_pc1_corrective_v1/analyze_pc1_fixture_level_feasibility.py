"""PC1 fixture-level feasibility audit (DESIGN ONLY — generates no experiment data).

Proves that the registered single-study PC1 certification cannot be met at the executed fixture-level
sample size (n=24 per stratum), separates three layers (mathematical minimum under perfect outcomes;
power under frozen planning rates; exploratory using development-observed rates), and lays out the
finite-registered-grid vs superpopulation estimand choice (D5B_PC1_ESTIMAND_DECISION_REQUIRED). Numbers
are computed, never hard-coded, and NEVER used to retro-fit a sample size that guarantees the current
claim passes.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

from scipy.stats import binom, hypergeom

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
from opal import frontier_d5_common as FC          # noqa: E402

REPORTS = FC.ROOT / "reports" / "opal_frontier_g3_d5_pc1_corrective_v1"
ALPHA = FC.ALPHA_RATE                 # 0.01
FP_MAX = FC.NULL_FP_MAX               # 0.05
SENS_MIN = FC.POSITIVE_SENS_MIN       # 0.90
NULL_POOL = len(FC.binding_pool("NULL_OPPORTUNITY"))          # 180
POS_POOL = len(FC.binding_pool("POSITIVE_ACTIONABLE_OPPORTUNITY"))  # 1176
N_EXEC = 24


def _null_kmax(n):
    """largest k with binomial CP-upper(k,n,alpha) <= FP_MAX (else -1)."""
    best = -1
    for k in range(0, n + 1):
        if FC.cp_upper(k, n, ALPHA) <= FP_MAX:
            best = k
    return best


def _pos_kmin(n):
    """smallest k with binomial CP-lower(k,n,alpha) >= SENS_MIN (else n+1)."""
    for k in range(0, n + 1):
        if FC.cp_lower(k, n, ALPHA) >= SENS_MIN:
            return k
    return n + 1


def min_n_perfect_null():
    n = 1
    while not (FC.cp_upper(0, n, ALPHA) <= FP_MAX):
        n += 1
    return n


def min_n_perfect_pos():
    n = 1
    while not (FC.cp_lower(n, n, ALPHA) >= SENS_MIN):
        n += 1
    return n


def power_min_n_null(true_fp, target_power=0.80, nmax=400):
    for n in range(1, nmax + 1):
        km = _null_kmax(n)
        if km < 0:
            continue
        if binom.cdf(km, n, true_fp) >= target_power:
            return n
    return None


def power_min_n_pos(true_sens, target_power=0.80, nmax=400):
    for n in range(1, nmax + 1):
        km = _pos_kmin(n)
        if km > n:
            continue
        if (1 - binom.cdf(km - 1, n, true_sens)) >= target_power:
            return n
    return None


def finite_min_n_null(pool=NULL_POOL):
    """finite-population (hypergeometric, without replacement) min n so that observing 0 flags certifies
    the population-flaggable fraction <= FP_MAX at level alpha: upper bound M_ucb = max M with
    P(0 flags | M flaggable of pool, draw n) >= alpha; require M_ucb/pool <= FP_MAX."""
    M_target = int(math.floor(FP_MAX * pool))     # <= this many flaggable in the pool
    for n in range(1, pool + 1):
        # M_ucb = largest M with hypergeom.pmf(0, pool, M, n) >= alpha
        M_ucb = 0
        for M in range(0, pool + 1):
            if hypergeom.pmf(0, pool, M, n) >= ALPHA:
                M_ucb = M
            else:
                break
        if M_ucb <= M_target:
            return n, M_ucb, M_target
    return None, None, M_target


def finite_min_n_pos(pool=POS_POOL):
    """finite-population min n so that observing n hits (all sampled positive fixtures flagged) certifies
    the population sensitivity >= SENS_MIN: lower bound on flaggable count M_lcb = min M with
    P(all n hit | M of pool, draw n) >= alpha; require M_lcb/pool >= SENS_MIN."""
    M_target = int(math.ceil(SENS_MIN * pool))
    for n in range(1, pool + 1):
        M_lcb = pool + 1
        for M in range(pool, -1, -1):
            # P(all n drawn are among the M flaggable) = C(M,n)/C(pool,n) = hypergeom.pmf(n,pool,M,n)
            if hypergeom.pmf(n, pool, M, n) >= ALPHA:
                M_lcb = M
            else:
                break
        if M_lcb >= M_target:
            return n, M_lcb, M_target
    return None, None, M_target


def run():
    REPORTS.mkdir(parents=True, exist_ok=True)
    W = FC.write_csv
    nn = min_n_perfect_null(); npos = min_n_perfect_pos()

    # 01 estimand mismatch
    W(REPORTS / "01_pc1_estimand_mismatch.csv", [
        {"quantity": "outer_MC_repetitions_R", "value": 1000,
         "role": "Monte-Carlo operating-characteristic precision of the diagnostic across hypothetical repeated whole studies",
         "is_single_study_fixture_n": False},
        {"quantity": "single_study_fixture_n_per_stratum", "value": N_EXEC,
         "role": "independent fixture-level sample size for a single formal development run's CP interval",
         "is_single_study_fixture_n": True},
        {"quantity": "mismatch", "value": "PLANNING_TO_ANALYSIS_ESTIMAND_MISMATCH",
         "role": "design power certified outer-study OC MC precision; it did NOT certify single-study fixture-level CP can meet targets",
         "is_single_study_fixture_n": False}])

    # 02 exact CP feasibility by n
    rows = []
    for n in range(16, 101, 2):
        km = _null_kmax(n); kmin = _pos_kmin(n)
        rows.append({"n": n, "null_cp_upper_at_k0": round(FC.cp_upper(0, n, ALPHA), 6),
                     "null_certifiable_perfect": FC.cp_upper(0, n, ALPHA) <= FP_MAX,
                     "pos_cp_lower_at_kn": round(FC.cp_lower(n, n, ALPHA), 6),
                     "pos_certifiable_perfect": FC.cp_lower(n, n, ALPHA) >= SENS_MIN,
                     "null_max_flags_allowed": km, "pos_min_hits_required": kmin})
    W(REPORTS / "02_exact_cp_feasibility_by_n.csv", rows)

    # 03 minimum n under perfect outcomes
    W(REPORTS / "03_minimum_n_under_perfect_outcomes.csv", [
        {"stratum": "NULL", "condition": "k=0 perfect", "target": "cp_upper<=%.2f" % FP_MAX,
         "min_n": nn, "executed_n": N_EXEC, "executed_feasible_even_if_perfect": N_EXEC >= nn,
         "executed_cp_upper_at_k0": round(FC.cp_upper(0, N_EXEC, ALPHA), 6)},
        {"stratum": "POSITIVE", "condition": "k=n perfect", "target": "cp_lower>=%.2f" % SENS_MIN,
         "min_n": npos, "executed_n": N_EXEC, "executed_feasible_even_if_perfect": N_EXEC >= npos,
         "executed_cp_lower_at_kn": round(FC.cp_lower(N_EXEC, N_EXEC, ALPHA), 6)}])

    # 04 power-based fixture requirements (frozen planning + exploratory observed)
    prows = []
    for label, fp, sens in [("POWER_REQUIREMENT_UNDER_FROZEN_PLANNING_RATES", 0.01, 0.99),
                            ("EXPLORATORY_SENSITIVITY_USING_DEVELOPMENT_OBSERVED_RATES", 0.0, 23 / 24)]:
        for pw in (0.80, 0.90):
            prows.append({"layer": label, "target_power": pw, "assumed_true_null_fp": fp,
                          "assumed_true_pos_sens": round(sens, 6),
                          "min_n_null": power_min_n_null(fp, pw), "min_n_pos": power_min_n_pos(sens, pw),
                          "descriptive_only": label.startswith("EXPLORATORY")})
    W(REPORTS / "04_power_based_fixture_requirements.csv", prows)

    # 05 binding pool feasibility
    W(REPORTS / "05_binding_pool_feasibility.csv", [
        {"stratum": "NULL", "binding_pool": NULL_POOL, "perfect_min_n": nn, "pool_supports_min_n": NULL_POOL >= nn,
         "executed_n": N_EXEC},
        {"stratum": "POSITIVE", "binding_pool": POS_POOL, "perfect_min_n": npos, "pool_supports_min_n": POS_POOL >= npos,
         "executed_n": N_EXEC}])

    # 06 finite vs superpopulation
    fnn, fm, fmt = finite_min_n_null(); fpn, flm, flmt = finite_min_n_pos()
    W(REPORTS / "06_finite_vs_superpopulation_estimand.csv", [
        {"estimand": "A_FINITE_REGISTERED_MECHANISM_GRID", "stratum": "NULL",
         "inference": "hypergeometric without-replacement (FPC)", "population": NULL_POOL,
         "min_n_perfect": fnn, "note": "target flaggable <= %d of %d" % (fmt, NULL_POOL)},
        {"estimand": "A_FINITE_REGISTERED_MECHANISM_GRID", "stratum": "POSITIVE",
         "inference": "hypergeometric without-replacement (FPC)", "population": POS_POOL,
         "min_n_perfect": fpn, "note": "target flaggable >= %d of %d" % (flmt, POS_POOL)},
        {"estimand": "B_SUPERPOPULATION_FIXTURE_GENERALIZATION", "stratum": "NULL",
         "inference": "binomial / beta-binomial Clopper-Pearson", "population": "infinite",
         "min_n_perfect": nn, "note": "binding grid is a sample of a larger fixture superpopulation"},
        {"estimand": "B_SUPERPOPULATION_FIXTURE_GENERALIZATION", "stratum": "POSITIVE",
         "inference": "binomial / beta-binomial Clopper-Pearson", "population": "infinite",
         "min_n_perfect": npos, "note": "requires independent fixture count under the superpopulation model"}])

    result = {
        "schema": "OPAL_FRONTIER_G3_D5_PC1_CORRECTIVE_DESIGN_RESULT_V1",
        "status": "D5B_PC1_ESTIMAND_DECISION_REQUIRED",
        "blocks_current_corrective_reanalysis": False,
        "executed_n_per_stratum": N_EXEC,
        "min_n_perfect": {"null": nn, "positive": npos},
        "executed_cannot_certify_even_if_perfect": {"null": N_EXEC < nn, "positive": N_EXEC < npos},
        "finite_population_min_n": {"null": fnn, "positive": fpn},
        "estimand_choice": {"A_finite_registered_grid": "hypergeometric/FPC; binding pool is the target population",
                            "B_superpopulation": "binomial/beta-binomial; independent fixture count required"},
        "must_not_retrofit": "the 0/24 and 23/24 development results must NOT be used to back out a passing n and call it preregistered",
        "estimand": "MECHANISM_GRID_REGIME_GENERALIZATION still requires an explicit A-vs-B decision",
    }
    FC.write_json(REPORTS / "PC1_CORRECTIVE_DESIGN_RESULT.json", result)
    _report(result, nn, npos, fnn, fpn)
    return result


def _report(result, nn, npos, fnn, fpn):
    L = ["# PC1 Fixture-Level Feasibility Audit (design-only; no new experiment data)", "",
         "**Status:** `D5B_PC1_ESTIMAND_DECISION_REQUIRED` (does NOT block the current corrective reanalysis).", "",
         "## Estimand / inference-unit mismatch (Defect C)",
         "- Outer Monte Carlo `R=1000` measures the diagnostic's Monte-Carlo operating characteristic across "
         "hypothetical repeated whole studies; it is NOT the single-study independent fixture count.",
         "- A single formal development run has fixture-level effective `n=24` per stratum.",
         "- The design power report certified the outer-study OC's MC precision, not that a single study's "
         "fixture-level CP interval can reach the registered thresholds.", "",
         "## Mathematical minimum under PERFECT outcomes (one-sided alpha_rate=0.01)",
         f"- NULL false-positive (k=0): CP-upper <= {FP_MAX} needs **n_null >= {nn}**.",
         f"- POSITIVE sensitivity (k=n): CP-lower >= {SENS_MIN} needs **n_positive >= {npos}**.",
         f"- Executed **n=24** per stratum therefore **cannot** certify PC1 jointly even with perfect outcomes "
         f"(24 < {nn} and 24 < {npos}).", "",
         "## Three layers (kept separate)",
         "1. `MATHEMATICAL_FEASIBILITY_MINIMUM` — perfect outcomes (above).",
         "2. `POWER_REQUIREMENT_UNDER_FROZEN_PLANNING_RATES` — see 04 (larger n than the perfect minimum).",
         "3. `EXPLORATORY_SENSITIVITY_USING_DEVELOPMENT_OBSERVED_RATES` — descriptive only; the 0/24 and 23/24 "
         "results must not be used to retro-fit a 'preregistered' n.", "",
         "## Finite-population vs superpopulation",
         f"- **A. finite registered mechanism-grid** (pool NULL={NULL_POOL}, POS={POS_POOL}): hypergeometric/FPC "
         f"without-replacement inference; perfect-outcome min n_null={fnn}, n_pos={fpn}.",
         "- **B. superpopulation fixture generalization**: binomial/beta-binomial; the binding grid is a sample "
         f"and needs n_null>={nn}, n_pos>={npos} (or a hierarchical-model equivalent).",
         "- The estimand `MECHANISM_GRID_REGIME_GENERALIZATION` still requires an explicit A-vs-B decision; the "
         "author must choose it (not the analyst, and not from the results).", "",
         "## Bottom line",
         "PC1 at n=24 is mathematically infeasible under the registered single-study alpha/targets. This is a "
         "planning-to-analysis mismatch, not a Clopper-Pearson error. Any future D5B must (a) choose the "
         "finite vs superpopulation estimand and (b) size the fixture count accordingly, before unblinding."]
    (REPORTS / "PC1_CORRECTIVE_DESIGN_REPORT.md").write_text("\n".join(L) + "\n")


def main():
    r = run()
    print(json.dumps({"status": r["status"], "min_n_perfect": r["min_n_perfect"],
                      "executed_cannot_certify_even_if_perfect": r["executed_cannot_certify_even_if_perfect"],
                      "finite_population_min_n": r["finite_population_min_n"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
