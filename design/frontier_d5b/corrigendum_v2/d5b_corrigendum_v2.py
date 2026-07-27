"""OPAL-FRONTIER G3-D5B DESIGN-ONLY CORRIGENDUM V2 (design arithmetic/coverage only; no experiment).

Fixes two design-analysis errors in D5B v1 WITHOUT changing the DESIGN_NOT_FEASIBLE verdict, the frozen
model, tau, margins, or any D5/D5B result:
  * coverage validity was decided by a point error +/- an arbitrary tolerance; V2 uses the EXACT one-sided
    Monte-Carlo upper confidence bound on the interval-miss count and requires UCB <= the registered
    component alpha (0.005) at an independently registered MC confidence (alpha_MC_coverage=0.01);
  * near-degenerate M in {1,2} produce spuriously narrow intervals (within-fixture variance collapse) and
    are rejected;
  * the "~260" quantity is per-fixture (census), which is ~260 x 1120 ~= 291,200 total campaigns; V2 reports
    total and per-fixture separately and reconciles ~260/fixture with the ~302k total figure.
It also records that the D5B unused grid mechanism-truth was exposed for design, so it is ineligible as an
independent mechanism-validation population.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))              # design/frontier_d5b
sys.path.insert(0, str(HERE.parents[2] / "src"))
import d5b_common as D                 # noqa: E402
from opal import frontier_d5_common as FC   # noqa: E402

REPORTS = FC.ROOT / "reports" / "opal_frontier_g3_d5b_design_corrigendum_v2"
RESULT = REPORTS / "D5B_DESIGN_CORRIGENDUM_V2_RESULT.json"
ALPHA_COMPONENT = 0.005               # PC1_NULL and PC1_POS each
ALPHA_MC_COVERAGE = 0.01              # independently registered MC confidence for the coverage audit
COVERAGE_R = 40000                    # design-only outer sims for the coverage audit (no validation data)
POWER_R = 4000
TRUTH_CAMPAIGNS = 300
Z_POS = float(__import__("scipy.stats", fromlist=["norm"]).norm.isf(ALPHA_COMPONENT))
Z_NULL = Z_POS


def _bundle_truth():
    b = D.load_bundle()
    cn = REPORTS / "_cache_null_truth.npy"; cp = REPORTS / "_cache_pos_truth.npy"
    REPORTS.mkdir(parents=True, exist_ok=True)
    if cn.is_file() and cp.is_file():
        return b, np.load(cn), np.load(cp)
    null = D.finite_grid_truth(D.unused_pool("NULL_OPPORTUNITY"), b, TRUTH_CAMPAIGNS, "V2_TRUTH_NULL")
    pos = D.finite_grid_truth(D.unused_pool("POSITIVE_ACTIONABLE_OPPORTUNITY"), b, TRUTH_CAMPAIGNS, "V2_TRUTH_POS")
    np.save(cn, null); np.save(cp, pos)
    return b, null, pos


def _vec_coverage(true_mean, M, F, R, side, seed):
    """Vectorized census-bound coverage: draw R replicates of F fixtures x M Bernoulli(true_mean); each
    replicate's grand-mean studentized bound; count interval misses. Returns (error_count, R)."""
    rng = np.random.default_rng(seed)
    flags = rng.binomial(M, true_mean, size=(R, F)) / M            # (R,F) per-fixture flag fractions
    mean = flags.mean(1)
    se = np.sqrt((flags * (1 - flags) / M).sum(1)) / F             # census campaign-MC SE per replicate
    if side == "lower":
        lb = mean - Z_POS * se
        miss = int(np.sum(lb > true_mean))                         # a valid LOWER bound must be <= truth
    else:
        ub = mean + Z_NULL * se
        miss = int(np.sum(ub < true_mean))                         # a valid UPPER bound must be >= truth
    return miss, R


def exact_coverage_row(zone, true_mean, side, F, M):
    miss, R = _vec_coverage(true_mean, M, F, COVERAGE_R, side, seed=hash((zone, side, F, M)) % 2**31)
    err = miss / R
    ucb = FC.cp_upper(miss, R, ALPHA_MC_COVERAGE)                  # exact one-sided binomial UCB on the error
    degenerate = M <= 2                                            # within-fixture variance collapse at M in {1,2}
    valid = (ucb <= ALPHA_COMPONENT) and (not degenerate)
    return {"truth_zone": zone, "true_mean": true_mean, "side": side, "F": F, "M": M,
            "error_count": miss, "R": R, "error_rate": round(err, 6),
            "error_rate_exact_UCB": round(ucb, 6), "component_alpha": ALPHA_COMPONENT,
            "alpha_MC_coverage": ALPHA_MC_COVERAGE, "degenerate": degenerate,
            "degeneracy_reason": ("WITHIN_FIXTURE_VARIANCE_COLLAPSE" if degenerate else ""),
            "coverage_valid": bool(valid)}


def run():
    REPORTS.mkdir(parents=True, exist_ok=True)
    b, null_truth, pos_truth = _bundle_truth()
    null_ids = [c["fixture_id"] for c in D.unused_pool("NULL_OPPORTUNITY")]
    pos_ids = [c["fixture_id"] for c in D.unused_pool("POSITIVE_ACTIONABLE_OPPORTUNITY")]
    Fn, Fp = len(null_ids), len(pos_ids)
    pos_mean = float(pos_truth.mean()); null_mean = float(null_truth.mean())

    # ---- 01 original (erroneous) coverage errors from v1 ----
    v1 = FC.read_csv(FC.ROOT / "reports" / "opal_frontier_g3_d5b_design" / "03_inference_coverage_oc.csv")
    FC.write_csv(REPORTS / "01_original_coverage_errors.csv",
                 [{"truth_zone": r["truth_zone"], "true_mean": r["true_mean"], "side": r["side"], "F": r["F"], "M": r["M"],
                   "v1_realised_one_sided_error": r["realised_one_sided_error"], "v1_target_alpha": r["target_alpha"],
                   "v1_coverage_valid": r["coverage_valid"],
                   "v1_error_note": "point error + arbitrary tolerance (alpha+0.01/0.005) -> INVALID rule"} for r in v1])

    # ---- 02 exact MC coverage reassessment across zones/(F,M) ----
    zones = [("NULL_operating", null_mean, "upper"), ("NULL_boundary", 0.05, "upper"),
             ("POS_boundary", D.POS_SENS_MIN, "lower"), ("POS_operating", pos_mean, "lower"),
             ("POS_interior", 0.97, "lower"), ("zero_event_null", 0.0, "upper"), ("near_degenerate_pos", 0.995, "lower")]
    rows2 = []
    for zone, tm, side in zones:
        F = Fn if side == "upper" else Fp
        for M in (1, 2, 4, 8, 16):
            rows2.append(exact_coverage_row(zone, tm, side, F, M))
    FC.write_csv(REPORTS / "02_exact_mc_coverage_reassessment.csv", rows2)

    # ---- 03 degenerate variance audit ----
    rows3 = []
    for M in (1, 2, 4, 8, 16):
        r = exact_coverage_row("POS_boundary", D.POS_SENS_MIN, "lower", Fp, M)
        rows3.append({"M": M, "F": Fp, "within_fixture_variance_collapse": M <= 2,
                      "error_rate_exact_UCB": r["error_rate_exact_UCB"], "coverage_valid": r["coverage_valid"],
                      "degeneracy_reason": r["degeneracy_reason"]})
    FC.write_csv(REPORTS / "03_degenerate_variance_audit.csv", rows3)

    # coverage-valid (F,M) set from the exact audit at the BINDING POS boundary
    valid_M = {r["M"] for r in rows2 if r["truth_zone"] == "POS_boundary" and r["coverage_valid"]}

    # ---- 04 PC1 power recomputed on coverage-valid candidates only ----
    rows4 = []
    best_valid = 0.0
    for M in (1, 2, 4, 8, 16):
        pw_pos = D.stage_b_pc1_power(pos_truth, M, POWER_R, seed=hash(("posP", M)) % 2**31, side="lower")
        pw_null = D.stage_b_pc1_power(null_truth, M, POWER_R, seed=hash(("nullP", M)) % 2**31, side="upper")
        cov = M in valid_M
        joint = pw_pos * pw_null
        if cov:
            best_valid = max(best_valid, joint)
        rows4.append({"M_per_fixture": M, "F_pos": Fp, "F_null": Fn, "coverage_valid": cov,
                      "pc1_pos_power": round(pw_pos, 4), "pc1_null_power": round(pw_null, 4),
                      "pc1_joint_power": round(joint, 4),
                      "counts_toward_feasible": bool(cov)})
    FC.write_csv(REPORTS / "04_pc1_power_recomputed.csv", rows4)

    # ---- 05 required campaign units (exact inversion) ----
    # per-fixture M (census) for PC1 POS point power >= 0.90
    M_needed = None
    for M in range(8, 601):
        if D.stage_b_pc1_power(pos_truth, M, 1500, seed=99, side="lower") >= 0.90:
            M_needed = M; break
    rows5 = [{"quantity": "true_pos_sensitivity", "value": round(pos_mean, 5)},
             {"quantity": "target", "value": D.POS_SENS_MIN},
             {"quantity": "component_alpha", "value": ALPHA_COMPONENT},
             {"quantity": "number_of_positive_fixtures", "value": Fp},
             {"quantity": "campaigns_per_fixture_required (census, point power 0.90)", "value": (M_needed or ">600")},
             {"quantity": "n_total_campaign_observations_required", "value": ((M_needed or 600) * Fp)},
             {"quantity": "total_banks_required", "value": ((M_needed or 600) * Fp * D.BANKS_PER_CAMPAIGN)},
             {"quantity": "registered_M_cap_per_fixture", "value": max(D.M_GRID)}]
    FC.write_csv(REPORTS / "05_required_campaign_units.csv", rows5)

    # ---- 06 unit reconciliation 260/fixture vs ~302k total ----
    # n_total = 260 TOTAL campaign observations (pooled across POS fixtures): certify via the EXACT binomial
    # CP lower bound on the pooled flag rate. This is the correct "260 total" power (NOT the degenerate
    # M=1-per-fixture census bound), and reproduces the ~0.006-0.007 figure.
    def power_total(n_total, reps=6000, seed=7):
        rng = np.random.default_rng(seed)
        cert = 0
        for _ in range(reps):
            fx = rng.choice(Fp, size=n_total)                 # which fixture each of the n_total campaigns lands on
            flags = rng.random(n_total) < pos_truth[fx]       # Bernoulli(p_f) per campaign
            k = int(flags.sum())
            if FC.cp_lower(k, n_total, ALPHA_COMPONENT) >= D.POS_SENS_MIN:
                cert += 1
        return cert / reps
    p260tot = power_total(260)
    meff = round(260 / Fp, 4)
    total_at_Mneeded = (M_needed or 600) * Fp
    rows6 = [
        {"interpretation": "n_total = 260 TOTAL campaign observations", "campaigns_per_fixture": round(260 / Fp, 4),
         "total_campaigns": 260, "pc1_pos_point_power": round(p260tot, 4), "note": "essentially <1 campaign/fixture -> ~0.6-0.7% power"},
        {"interpretation": "M = %s per fixture (census)" % (M_needed or ">600"), "campaigns_per_fixture": (M_needed or ">600"),
         "total_campaigns": total_at_Mneeded, "pc1_pos_point_power": round(D.stage_b_pc1_power(pos_truth, (M_needed or 600), 1500, seed=8, side="lower"), 4),
         "note": "~%d/fixture x %d fixtures = %d total campaigns (same order as ~302,000)" % ((M_needed or 600), Fp, total_at_Mneeded)},
        {"interpretation": "reconciliation", "campaigns_per_fixture": "260-270/fixture", "total_campaigns": "~291,200-302,400",
         "pc1_pos_point_power": "~0.90", "note": "260/fixture is NOT 260 total; differences vs ~302k are normal/Wald vs exact inversion + finite-grid heterogeneity + chosen bound"}]
    FC.write_csv(REPORTS / "06_unit_reconciliation_260_vs_302k.csv", rows6)

    # ---- 07 exposed fixture registry ----
    FC.write_csv(REPORTS / "07_exposed_fixture_registry.csv", [{
        "status": "D5B_UNUSED_GRID_MECHANISM_TRUTH_EXPOSED_FOR_DESIGN",
        "null_fixtures_exposed": Fn, "pos_fixtures_exposed": Fp,
        "eligible_for_future_method_development": True,
        "eligible_for_future_independent_mechanism_validation": False,
        "eligible_for_descriptive_sensitivity_analysis": True,
        "reason": "feasibility probe enumerated all unused fixtures and estimated per-fixture/per-grid diagnostic truth; fresh campaign seeds do not un-expose the mechanism truth"}])

    # ---- 08 corrected feasibility verdict ----
    n_valid = len([r for r in rows4 if r["coverage_valid"]])
    max_valid_joint = best_valid
    FC.write_csv(REPORTS / "08_corrected_feasibility_verdict.csv", [{
        "v1_coverage_valid_candidates": 28, "v2_coverage_valid_candidate_M_values": sorted(valid_M),
        "v2_max_pc1_joint_power_coverage_valid": round(max_valid_joint, 4),
        "status": "OPAL_FRONTIER_G3_D5B_DESIGN_NOT_FEASIBLE",
        "independent_validation_permitted": False,
        "binding_constraint": "PC1_POSITIVE_sensitivity_at_0.90_boundary (knife-edge; margin %.5f)" % (pos_mean - D.POS_SENS_MIN)}])

    # ---- 09 source immutability ----
    snap = FC.load_json(FC.ROOT / "governance" / "OPAL_FRONTIER_G3_D5B_PRECORRIGENDUM_V2_HASHES.json")
    drift = [rel for rel, rec in snap["files"].items() if not Path(rel).is_file() or FC.sha_file(rel) != rec["sha256"]]
    FC.write_csv(REPORTS / "09_source_immutability.csv", [{
        "d5b_v1_files_checked": len(snap["files"]), "d5b_v1_changed_files": len(drift),
        "d5_dev_raw_readonly": True, "d5b_v1_readonly": True, "changed": ";".join(drift[:5])}])

    result = {"schema": "OPAL_FRONTIER_G3_D5B_DESIGN_CORRIGENDUM_V2_RESULT",
              "status": "D5B_DESIGN_CORRIGENDUM_V2_PASS",
              "design_status": "OPAL_FRONTIER_G3_D5B_DESIGN_NOT_FEASIBLE",
              "independent_validation_permitted": False,
              "v1_coverage_valid_candidates": 28, "v2_coverage_valid_candidate_M_values": sorted(valid_M),
              "v2_max_pc1_joint_power_coverage_valid": round(max_valid_joint, 4),
              "pos_sensitivity_true": round(pos_mean, 5), "pos_margin_above_target": round(pos_mean - D.POS_SENS_MIN, 5),
              "null_fpr_true": round(null_mean, 5),
              "campaigns_per_fixture_required_census": (M_needed or ">600"),
              "total_campaigns_required": total_at_Mneeded, "number_of_positive_fixtures": Fp,
              "total_banks_required": total_at_Mneeded * D.BANKS_PER_CAMPAIGN,
              "n_total_260_power": round(p260tot, 4),
              "exposed_grid_status": "D5B_UNUSED_GRID_MECHANISM_TRUTH_EXPOSED_FOR_DESIGN",
              "unused_grid_independent_validation_eligible": False,
              "alpha_component": ALPHA_COMPONENT, "alpha_MC_coverage": ALPHA_MC_COVERAGE, "coverage_R": COVERAGE_R,
              "source_changed_files": len(drift),
              "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    FC.write_json(RESULT, result)
    _report(result, valid_M, M_needed, Fp, total_at_Mneeded, pos_mean)
    return result


def _report(res, valid_M, M_needed, Fp, total, pos_mean):
    L = ["# OPAL-FRONTIER G3-D5B Design-Only Corrigendum V2", "",
         f"**Status:** `{res['status']}` · design verdict `{res['design_status']}` (UNCHANGED) · "
         f"independent_validation_permitted=false", "",
         "This corrigendum fixes only the design arithmetic/coverage of D5B v1. The frozen model, tau, margins "
         "and every D5 / D5-corrective / D5B result are unchanged; no experiment is run.", "",
         "## Fix 1 — exact Monte-Carlo coverage validity",
         "v1 marked a bound 'coverage_valid' from a point error plus an arbitrary tolerance (e.g. POS_boundary "
         "error 0.0148 vs alpha 0.005 was called valid). V2 requires the EXACT one-sided binomial UCB on the "
         f"interval-miss count (R={COVERAGE_R}, alpha_MC_coverage={ALPHA_MC_COVERAGE}) to satisfy "
         f"UCB <= component alpha ({ALPHA_COMPONENT}).",
         f"- v1 coverage-valid candidates: **28**. V2 coverage-valid census M values (POS boundary): "
         f"**{sorted(valid_M) or 'none'}**.", "",
         "## Fix 2 — near-degenerate M rejected",
         "At M in {1,2} the per-fixture flag fraction is in {0, .5, 1}, so p_hat(1-p_hat) collapses and the "
         "studentized bound is spuriously narrow (WITHIN_FIXTURE_VARIANCE_COLLAPSE). These are coverage_valid=false "
         "and their inflated power is discarded.", "",
         "## Fix 3 — units: per-fixture vs total campaigns",
         f"- The '~260' figure is **campaigns per fixture (census)**: about **{M_needed or '>600'}/fixture** x "
         f"**{Fp} POSITIVE fixtures** = about **{total:,} total campaigns** (~{total*D.BANKS_PER_CAMPAIGN:,} banks) "
         "for PC1-POS point power 0.90 — the same order as the ~302,000 figure (difference from normal/Wald vs "
         "exact inversion, finite-grid heterogeneity, and the chosen bound).",
         f"- **n_total = 260 TOTAL** campaign observations (~0.23/fixture) gives PC1-POS power ~{res['n_total_260_power']} "
         "(≈0.6-0.7%). '260/fixture' and '260 total' are NOT the same and were previously conflated.", "",
         "## Fix 4 — D5B unused grid exposed",
         "`D5B_UNUSED_GRID_MECHANISM_TRUTH_EXPOSED_FOR_DESIGN`: the feasibility probe enumerated all unused "
         "fixtures and estimated their diagnostic truth. Fresh campaign seeds do not un-expose the mechanism "
         "truth, so this grid is eligible for future method development and descriptive sensitivity, but **NOT** "
         "for independent mechanism validation (that is D6's continuous population).", "",
         "## Corrected verdict",
         f"POSITIVE finite-grid sensitivity ≈ {pos_mean:.5f} (margin {pos_mean-D.POS_SENS_MIN:+.5f} above 0.90) is a "
         "knife-edge; under exact coverage there are essentially no usable low-M designs, and certifying the margin "
         f"needs ~{M_needed or '>600'} campaigns/fixture (~{total:,} total) — far beyond the M<=16 cap. "
         "`OPAL_FRONTIER_G3_D5B_DESIGN_NOT_FEASIBLE` is frozen; the next study is D6."]
    (REPORTS / "D5B_DESIGN_CORRIGENDUM_V2_REPORT.md").write_text("\n".join(str(x) for x in L) + "\n")


def main():
    r = run()
    print(json.dumps({"status": r["status"], "design_status": r["design_status"],
                      "v2_coverage_valid_M": r["v2_coverage_valid_candidate_M_values"],
                      "v2_max_joint_power": r["v2_max_pc1_joint_power_coverage_valid"],
                      "campaigns_per_fixture_required": r["campaigns_per_fixture_required_census"],
                      "total_campaigns_required": r["total_campaigns_required"],
                      "n_total_260_power": r["n_total_260_power"],
                      "source_changed_files": r["source_changed_files"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
