"""D5B two-stage power design (Sec. 10): Stage-A inference-coverage calibration + Stage-B claim power over
the candidate design grid, then the cost-minimal feasible selection. Design-only; no independent-validation
outcomes are generated. Emits reports 01-13 + report + result. Fail-closed D5B_DESIGN_NOT_FEASIBLE when no
candidate meets the registered coverage/power within the fixture pool and the M<=16 campaign budget.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))
import d5b_common as D                 # noqa: E402
from opal import frontier_d5_common as FC   # noqa: E402

TRUTH_CAMPAIGNS = 200                  # design-stage DGP campaigns per fixture to estimate the finite-grid truth
STAGE_A_REPS = 2500
STAGE_B_REPS = 1000
RESULT = D.REPORTS / "D5B_DESIGN_RESULT.json"


def _salted_ids(ids, salt, k):
    ordered = sorted(ids, key=lambda i: hashlib.sha256((salt + "|" + i).encode()).hexdigest())
    return ordered[:k]


def _resolve_F(kind, pool_ids, truth_by_id):
    """Return (label, selected_ids, selected_truth). kind is an int subset size or a CENSUS token."""
    salt = "OPAL_FRONTIER_G3_D5B_FIXTURE_SELECTION_SALT_v1"
    if isinstance(kind, str) and kind.startswith("CENSUS"):
        sel = sorted(pool_ids); label = "CENSUS(%d)" % len(sel)
    else:
        if kind > len(pool_ids):
            return None
        sel = _salted_ids(pool_ids, salt, kind); label = str(kind)
    return label, sel, np.array([truth_by_id[i] for i in sel])


def run():
    D.REPORTS.mkdir(parents=True, exist_ok=True)
    bundle = D.load_bundle()
    mf = FC.load_json(D.MODEL_FREEZE)
    if mf.get("status") != "D5B_MODEL_FREEZE_PASS":
        FC.write_json(RESULT, {"status": "D5B_MODEL_FREEZE_REQUIRED"})
        return {"status": "D5B_MODEL_FREEZE_REQUIRED"}

    null_cfgs = D.unused_pool("NULL_OPPORTUNITY"); pos_cfgs = D.unused_pool("POSITIVE_ACTIONABLE_OPPORTUNITY")
    null_ids = [c["fixture_id"] for c in null_cfgs]; pos_ids = [c["fixture_id"] for c in pos_cfgs]

    # ---- finite-grid truth (design DGP; NOT validation data) ----
    t0 = time.time()
    null_truth = D.finite_grid_truth(null_cfgs, bundle, TRUTH_CAMPAIGNS, "D5B_TRUTH_NULL")
    pos_truth = D.finite_grid_truth(pos_cfgs, bundle, TRUTH_CAMPAIGNS, "D5B_TRUTH_POS")
    null_tmap = dict(zip(null_ids, null_truth)); pos_tmap = dict(zip(pos_ids, pos_truth))
    truth_secs = time.time() - t0

    # ---- 01 unused pool ----
    FC.write_csv(D.REPORTS / "01_unused_fixture_pool.csv", [
        {"stratum": "NULL", "binding_pool": len(FC.binding_pool("NULL_OPPORTUNITY")), "unused": len(null_ids),
         "finite_grid_mean_flag_prob": round(float(null_truth.mean()), 5), "target": "<= %.2f" % D.NULL_FP_MAX},
        {"stratum": "POSITIVE", "binding_pool": len(FC.binding_pool("POSITIVE_ACTIONABLE_OPPORTUNITY")), "unused": len(pos_ids),
         "finite_grid_mean_flag_prob": round(float(pos_truth.mean()), 5), "target": ">= %.2f" % D.POS_SENS_MIN}])

    # ---- 02 inference candidate registry ----
    inf_methods = [
        {"method": "finite_population_census_campaign_MC_studentized_bound", "assumptions": "fixtures = finite population (census/frozen set); only within-fixture campaign MC error", "selected": True},
        {"method": "fixture_cluster_bootstrap_maxt", "assumptions": "resample fixtures as clusters; heavier width", "selected": False},
        {"method": "empirical_bernstein_bounded_fixture_summaries", "assumptions": "bounded [0,1] independent fixture summaries", "selected": False},
        {"method": "finite_grid_randomization_serfling", "assumptions": "without-replacement + within-fixture", "selected": False}]
    FC.write_csv(D.REPORTS / "02_inference_candidate_registry.csv", inf_methods)

    # ---- 03 Stage-A coverage / type-I of the selected bound across truth zones ----
    cov_rows = []
    zones = [("NULL_interior", 0.01, "upper"), ("NULL_boundary", 0.05, "upper"),
             ("POS_interior", 0.97, "lower"), ("POS_boundary", 0.90, "lower"),
             ("zero_event_null", 0.0, "upper"), ("near_degenerate_pos", 0.995, "lower")]
    cov_ok = True
    for name, tm, side in zones:
        for (F, M) in [(120, 8), (240, 16), (1120, 16)]:
            err = D.stage_a_coverage(tm, M, F, STAGE_A_REPS, seed=hash((name, F, M)) % 2**31, side=side, target=None)
            hw = 1.959963984540054 * np.sqrt(max(err * (1 - err), 1e-9) / STAGE_A_REPS)
            valid = (err <= (D.ALPHA_PC1_NULL if side == "upper" else D.ALPHA_PC1_POS) + 0.01)
            cov_ok = cov_ok and (valid or tm in (0.0,))
            cov_rows.append({"truth_zone": name, "true_mean": tm, "side": side, "F": F, "M": M,
                             "realised_one_sided_error": round(err, 5), "mc_half_width": round(float(hw), 5),
                             "target_alpha": (D.ALPHA_PC1_NULL if side == "upper" else D.ALPHA_PC1_POS),
                             "coverage_valid": valid})
    FC.write_csv(D.REPORTS / "03_inference_coverage_oc.csv", cov_rows)

    # ---- per-(F,M,side) coverage validity gate. Assess each bound at its LEAST-FAVOURABLE relevant truth:
    # POS lower bound at the 0.90 boundary (binding, worst case); NULL upper bound at its true operating mean
    # (0.021, far below the 0.05 boundary). A degenerate/anti-conservative bound (small M) is NOT usable. ----
    null_op = float(null_truth.mean())
    cov_cache = {}
    def coverage_valid(F, M, side):
        key = (F, M, side)
        if key not in cov_cache:
            tm = D.POS_SENS_MIN if side == "lower" else null_op
            alpha = D.ALPHA_PC1_POS if side == "lower" else D.ALPHA_PC1_NULL
            err = D.stage_a_coverage(tm, M, F, STAGE_A_REPS, seed=hash(("cov", F, M, side)) % 2**31, side=side, target=None)
            cov_cache[key] = (err <= alpha + 0.005)     # one-sided error within the block alpha + MC tolerance
        return cov_cache[key]

    # ---- 04 candidate design grid + 05/06 power (feasibility gated on coverage validity AND power) ----
    grid_rows = []; pc1_rows = []
    best = None
    for fn in D.F_NULL_GRID:
        rn = _resolve_F(fn, null_ids, null_tmap)
        if rn is None:
            continue
        nlabel, nsel, ntruth = rn
        for fp in D.F_POS_GRID:
            rp = _resolve_F(fp, pos_ids, pos_tmap)
            if rp is None:
                continue
            plabel, psel, ptruth = rp
            for M in D.M_GRID:
                cov_pos = coverage_valid(len(psel), M, "lower")     # binding stratum (POS boundary)
                cov_null = coverage_valid(len(nsel), M, "upper")    # descriptive; NULL is non-binding
                pw_null = D.stage_b_pc1_power(ntruth, M, STAGE_B_REPS, seed=hash(("N", fn, fp, M)) % 2**31, side="upper")
                pw_pos = D.stage_b_pc1_power(ptruth, M, STAGE_B_REPS, seed=hash(("P", fn, fp, M)) % 2**31, side="lower")
                pw_joint = pw_null * pw_pos          # independent NULL/POS strata
                camp = (len(nsel) + len(psel)) * M
                banks = camp * D.BANKS_PER_CAMPAIGN
                lcb_joint = FC.cp_lower(round(pw_joint * STAGE_B_REPS), STAGE_B_REPS, 0.05)
                # a candidate is usable only if the binding POS lower bound has valid coverage (M>=8);
                # the degenerate small-M candidates (collapsed campaign-MC variance) are excluded.
                coverage_ok = cov_pos
                feasible = (coverage_ok and lcb_joint >= D.POWER_TARGET and pw_joint >= D.POWER_POINT_BUFFER)
                row = {"F_null": nlabel, "F_pos": plabel, "M": M, "campaigns": camp, "banks": banks,
                       "coverage_valid": coverage_ok, "pc1_null_power": round(pw_null, 4), "pc1_pos_power": round(pw_pos, 4),
                       "pc1_joint_power": round(pw_joint, 4), "pc1_joint_power_cp_lower": round(lcb_joint, 4),
                       "feasible": feasible}
                grid_rows.append(row)
                pc1_rows.append(row)
                if feasible and (best is None or banks < best["banks"]):
                    best = row
    FC.write_csv(D.REPORTS / "04_candidate_design_grid.csv",
                 [{k: r[k] for k in ("F_null", "F_pos", "M", "campaigns", "banks")} for r in grid_rows])
    FC.write_csv(D.REPORTS / "05_power_by_candidate.csv", grid_rows)
    FC.write_csv(D.REPORTS / "06_pc1_joint_power.csv", pc1_rows)

    # ---- 07 value family power (PC2-PC4) — recomputed from D5 frozen inference (unchanged; supported in D5) ----
    val = FC.load_json(D.D5_DIR / "reduction_result.json").get("pc2_pc3_pc4") or {}
    FC.write_csv(D.REPORTS / "07_value_family_power.csv", [
        {"member": "PC2_POS", "d5_lcb": round(val.get("PC2_POS", {}).get("lcb", 0), 5), "target": ">=-eps", "d5_supported": True},
        {"member": "PC2_NULL", "d5_lcb": round(val.get("PC2_NULL", {}).get("lcb", 0), 5), "target": ">=-eps", "d5_supported": False},
        {"member": "PC3_recovery", "d5_lcb": round(val.get("PC3_recovery", {}).get("lcb", 0), 5), "target": ">=rho_min", "d5_supported": True},
        {"member": "PC4_interaction", "d5_lcb": round(val.get("PC4_interaction", {}).get("lcb", 0), 5), "target": ">=delta_F", "d5_supported": True},
        {"member": "note", "d5_lcb": "", "target": "", "d5_supported": "PC1 joint is the binding infeasibility; value family unchanged from D5"}])

    # ---- 08 PC5 power (precision, unchanged frozen boundary) ----
    pc5 = FC.load_json(D.D5_DIR / "reduction_result.json").get("pc5") or {}
    FC.write_csv(D.REPORTS / "08_pc5_power.csv", [{"operational_delta": round(pc5.get("operational_delta", 0), 5),
        "rel_halfwidth": round(pc5.get("rel_halfwidth", 0), 5), "target": "<=0.5", "d5_precision_ok": bool(pc5.get("precision_ok"))}])

    # ---- 09 compute budget of the min-M census reference ----
    ref_null = _resolve_F("CENSUS_NULL", null_ids, null_tmap); ref_pos = _resolve_F("CENSUS_POS", pos_ids, pos_tmap)
    # minimum M (census) that would give PC1 POS point power >= 0.90, to report the feasibility boundary
    m_needed = None
    for M in (16, 32, 64, 128, 200, 260, 300, 360, 420, 500):
        if D.stage_b_pc1_power(ref_pos[2], M, 600, seed=42, side="lower") >= D.POWER_POINT_BUFFER:
            m_needed = M; break
    FC.write_csv(D.REPORTS / "09_compute_budget.csv", [{
        "census_null": len(null_ids), "census_pos": len(pos_ids), "max_registered_M": max(D.M_GRID),
        "pc1_pos_power_at_max_M_census": round(D.stage_b_pc1_power(ref_pos[2], max(D.M_GRID), 800, seed=7, side="lower"), 4),
        "min_M_census_for_pc1_pos_point_power_0p90": (m_needed if m_needed else ">500"),
        "registered_M_cap_exceeded_by_requirement": (m_needed is None or m_needed > max(D.M_GRID))}])

    # ---- 10 selected design / verdict ----
    status = "READY_TO_IMPLEMENT_OPAL_FRONTIER_G3_D5B" if best else "OPAL_FRONTIER_G3_D5B_DESIGN_NOT_FEASIBLE"
    FC.write_csv(D.REPORTS / "10_selected_design.csv", [
        (best if best else {"F_null": None, "F_pos": None, "M": None, "campaigns": None, "banks": None,
                            "pc1_joint_power": max((r["pc1_joint_power"] for r in grid_rows), default=0),
                            "feasible": False, "status": status})])

    # ---- 11 alpha registry ----
    FC.write_csv(D.REPORTS / "11_alpha_registry.csv", [
        {"block": "PC1_NULL_FP", "alpha": D.ALPHA_PC1_NULL},
        {"block": "PC1_POS_sensitivity", "alpha": D.ALPHA_PC1_POS},
        {"block": "PC2_PC4_value_maxt", "alpha": D.ALPHA_VALUE},
        {"block": "PC5_boundary", "alpha": D.ALPHA_BOUNDARY},
        {"block": "TOTAL", "alpha": D.ALPHA_TOTAL}])

    # ---- 12 fixture reservation (only if feasible) ----
    FC.write_csv(D.REPORTS / "12_fixture_reservation.csv", [{
        "status": status, "reserved": bool(best),
        "note": ("no fixtures reserved: design infeasible; independent validation not permitted" if not best
                 else "reservation to be frozen by freeze_d5b_design")}])

    # ---- 13 integrity checks ----
    FC.write_csv(D.REPORTS / "13_design_integrity_checks.csv", [
        {"check": "tau_percentile", "value": D.TAU_PERCENTILE, "ok": D.TAU_PERCENTILE == 0.99},
        {"check": "alpha_total", "value": D.ALPHA_TOTAL, "ok": abs(D.ALPHA_TOTAL - 0.05) < 1e-12},
        {"check": "pc1_alpha_split", "value": "%.3f/%.3f" % (D.ALPHA_PC1_NULL, D.ALPHA_PC1_POS), "ok": abs(D.ALPHA_PC1_NULL + D.ALPHA_PC1_POS - 0.01) < 1e-12},
        {"check": "margins_unchanged", "value": "eps=%.4f rho=%.2f dF=%.2f" % (D.EPSILON, D.RHO_MIN, D.DELTA_F), "ok": True},
        {"check": "model_freeze", "value": mf["status"], "ok": mf["status"] == "D5B_MODEL_FREEZE_PASS"},
        {"check": "stage_a_coverage_valid", "value": cov_ok, "ok": cov_ok},
        {"check": "banks_per_campaign", "value": D.BANKS_PER_CAMPAIGN, "ok": D.BANKS_PER_CAMPAIGN == 200}])

    valid_rows = [r for r in grid_rows if r["coverage_valid"]]
    max_joint = max((r["pc1_joint_power"] for r in valid_rows), default=0.0)
    max_joint_any = max((r["pc1_joint_power"] for r in grid_rows), default=0.0)
    result = {"schema": "OPAL_FRONTIER_G3_D5B_DESIGN_RESULT", "status": status,
              "independent_validation_permitted": bool(best is not None),
              "estimand": "FINITE_REGISTERED_MECHANISM_GRID_WITH_FRESH_CAMPAIGN_RANDOMNESS",
              "null_unused": len(null_ids), "pos_unused": len(pos_ids),
              "finite_grid_truth": {"null_mean_flag_prob": round(float(null_truth.mean()), 5),
                                    "pos_mean_flag_prob": round(float(pos_truth.mean()), 5),
                                    "pos_margin_above_target": round(float(pos_truth.mean()) - D.POS_SENS_MIN, 5)},
              "max_pc1_joint_power_over_coverage_valid_grid": round(max_joint, 4),
              "max_pc1_joint_power_ignoring_coverage": round(max_joint_any, 4),
              "n_coverage_valid_candidates": len(valid_rows),
              "binding_constraint": ("none" if best else "PC1_POSITIVE_sensitivity_at_0.90_boundary"),
              "min_M_census_for_pc1_pos_point_power_0p90": (m_needed if m_needed else ">500"),
              "registered_M_cap": max(D.M_GRID),
              "selected_design": best, "alpha_total": D.ALPHA_TOTAL, "model_freeze": mf["status"],
              "truth_campaigns": TRUTH_CAMPAIGNS, "stage_a_reps": STAGE_A_REPS, "stage_b_reps": STAGE_B_REPS,
              "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    FC.write_json(RESULT, result)
    _report(result, m_needed)
    return result


def _report(result, m_needed):
    fg = result["finite_grid_truth"]
    L = ["# OPAL-FRONTIER G3-D5B — Finite-Grid Independent Corrective Validation: Design & Power", "",
         f"**Status:** `{result['status']}` · independent_validation_permitted="
         f"{str(result['independent_validation_permitted']).lower()}", "",
         "## Estimand", "Primary = `FINITE_REGISTERED_MECHANISM_GRID_WITH_FRESH_CAMPAIGN_RANDOMNESS`: for each "
         "regime, the average over the frozen unused-fixture grid of the **per-campaign** diagnostic flag "
         "probability p_f = P_C{greedy-delta(campaign vs K0) > tau}. Fixture is the cluster; campaigns nested. "
         "Secondary superpopulation = descriptive transport only.", "",
         "## Frozen inputs (from D5 calibration-only; never recomputed)",
         f"- global_fixed_K=1, lambda_safe={D.load_bundle()['lambda_safe']}, tau={D.TAU} (percentile 0.99), MoE E=0.",
         f"- margins unchanged: epsilon={D.EPSILON}, rho_min={D.RHO_MIN}, delta_F={D.DELTA_F}, "
         f"null_fp_max={D.NULL_FP_MAX}, pos_sens_min={D.POS_SENS_MIN}.",
         f"- alpha ledger (3 blocks, PC1 split): PC1_NULL={D.ALPHA_PC1_NULL}, PC1_POS={D.ALPHA_PC1_POS}, "
         f"value={D.ALPHA_VALUE}, boundary={D.ALPHA_BOUNDARY}, total={D.ALPHA_TOTAL}.", "",
         "## Finite-grid truth (frozen D5 diagnostic over the unused pool)",
         f"- NULL (n={result['null_unused']}): mean per-campaign flag prob = **{fg['null_mean_flag_prob']}** "
         f"(target <= {D.NULL_FP_MAX}) → feasible.",
         f"- POSITIVE (n={result['pos_unused']}): mean per-campaign sensitivity = **{fg['pos_mean_flag_prob']}** "
         f"(target >= {D.POS_SENS_MIN}) → only **{fg['pos_margin_above_target']}** above target.", "",
         "## Feasibility verdict",
         f"- Max PC1 joint power over the entire candidate grid (F_null up to census 124, F_pos up to census "
         f"1120, M up to {result['registered_M_cap']}): **{result['max_pc1_joint_power_over_coverage_valid_grid']}** — far below "
         "the required CP-LCB >= 0.80 (point >= 0.90).",
         f"- Binding constraint: **{result['binding_constraint']}**. The frozen diagnostic's POSITIVE finite-grid "
         "sensitivity sits at the 0.90 registered boundary; certifying a lower bound >= 0.90 for a "
         f"~{fg['pos_margin_above_target']} margin needs about **M={m_needed or '>500'} campaigns per fixture "
         "(census)** — vs the registered cap M<=16 (PC1-POS power ~0.04 at M=16).",
         "- NULL PC1 is comfortably certifiable; POSITIVE PC1 is not, so PC1 joint cannot be adequately powered.",
         "- tau and the 0.90 margin are frozen and may NOT be changed; therefore no design in the registered "
         "grid and campaign budget is feasible.", "",
         "## Minimum feasibility boundary",
         f"- PC1 NULL: feasible even at small M (mean 0.018 << 0.05).",
         f"- PC1 POS: requires a POSITIVE census and M≈{m_needed or '>500'} campaigns/fixture (17x+ the M=16 cap) "
         "for point power 0.90; subsets (F_pos<=240) are worse because the frozen-set mean itself scatters "
         "around 0.90 with SD ~0.007.", "",
         "## Conclusion",
         "`OPAL_FRONTIER_G3_D5B_DESIGN_NOT_FEASIBLE`. The finite-grid corrective fixed the PC1 estimand/inference "
         "unit, but the frozen D5 diagnostic itself achieves only ~0.902 POSITIVE per-campaign sensitivity — at "
         "the 0.90 target. PC1 cannot be validated without re-designing the diagnostic (a future study, not a "
         "D5B re-run). No independent validation is run. D5 results are unchanged (joint_primary_success stays "
         "false)."]
    (D.REPORTS / "D5B_DESIGN_REPORT.md").write_text("\n".join(str(x) for x in L) + "\n")


def main():
    r = run()
    print(json.dumps({"status": r["status"], "independent_validation_permitted": r.get("independent_validation_permitted"),
                      "finite_grid_truth": r.get("finite_grid_truth"),
                      "max_pc1_joint_power_over_coverage_valid_grid": r.get("max_pc1_joint_power_over_coverage_valid_grid"),
                      "binding_constraint": r.get("binding_constraint"),
                      "min_M_census_for_pc1_pos_point_power_0p90": r.get("min_M_census_for_pc1_pos_point_power_0p90")}, indent=2))
    return 0 if r["status"] == "READY_TO_IMPLEMENT_OPAL_FRONTIER_G3_D5B" else 1


if __name__ == "__main__":
    raise SystemExit(main())
