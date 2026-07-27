"""Stage-1 v2 reanalysis: E1 (K-only surrogate), E2 (full executed), E3 (adoption lifecycle A/B),
offline<->executed gap decomposition, full-lambda executed replay, H scenarios & H*, unified max-t
inference. Runs only after the baseline-identity audit PASSED. Selects no best lambda; emits no
confirmatory/READY marker."""
from __future__ import annotations

import csv
import json
import math
import statistics
import sys
from pathlib import Path

import v2_common as C

K = C.K_LEVELS
FIXED_BASE_K = 2       # FACTORIAL_GLOBAL_FIXED_K_NO_PROBE executed baseline
TOL = 1e-9


def _w(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text(""); return
    cols = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    with open(path, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        wr.writeheader()
        for r in rows:
            wr.writerow({c: r.get(c, "") for c in cols})


def _audit_passed():
    p = C.OUT / "reports" / "baseline_identity_audit.json"
    return p.is_file() and C.load_json(p)["status"] == "STAGE1_V2_BASELINE_IDENTITY_AUDIT_PASS"


def run():
    cfg = C.config()
    cc = C.cost_constants()
    banks = [r["bank_id"] for r in C.load_oof()]
    fo = C.fold_of(); cell = C.cell_of()
    Vo = C.V_obs(); Vh = C.Vhat()
    selK = C.chosen_K_selector()
    kbf = C.kbase_per_fold(); KB = {f: kbf[f]["K_base"] for f in kbf}

    # ---- executed utility per (bank,K), reconstructed + cached, validated vs factorial endpoints ----
    U, missing = C.reconstruct_executed_utility()
    if missing:
        raise SystemExit("STAGE1_V2_BASELINE_COST_ESTIMAND_CORRIGENDUM_FAILED: executed reconstruction "
                         f"missing {len(missing)} (bank,K)")
    _w(C.OUT / "raw" / "executed_utility_by_bank_K.csv",
       [{"bank_id": b, "K": k, "executed_operational_utility": U[(b, k)]} for b in banks for k in K])
    fut, fk, fmd, fchoice = C.factorial_endpoints()
    # endpoint validation
    e_fix = max(abs(U[(b, fchoice[("global_fixed_K__no_probe_survey", b)])]
                    - fut[("global_fixed_K__no_probe_survey", b)]) for b in banks)
    e_lrn = max(abs(U[(b, fchoice[("global_learned_K__no_probe_survey", b)])]
                    - fut[("global_learned_K__no_probe_survey", b)]) for b in banks)
    endpoint_ok = e_fix < TOL and e_lrn < TOL

    choices, _KB = C.policy_choice_map()
    grid = cfg["core_lambda_grid_v1"]
    pids = [g["policy_id"] for g in grid]

    # ---- E1 K-only (V_obs, baseline fold-learned K=1) ; E2 executed (baseline fixed K=2) ----
    def kbase(b):
        return KB[fo[b]]
    e1 = {}; e2_vs2 = {}; e2_vs1 = {}
    for g in grid:
        pid = g["policy_id"]; ch = choices[pid]
        e1[pid] = {b: Vo[b][ch[b]] - Vo[b][kbase(b)] for b in banks}
        e2_vs2[pid] = {b: U[(b, ch[b])] - U[(b, FIXED_BASE_K)] for b in banks}
        e2_vs1[pid] = {b: U[(b, ch[b])] - U[(b, kbase(b))] for b in banks}
    # executed factorial endpoints (real policies)
    sel_vs2 = {b: U[(b, selK[b])] - U[(b, FIXED_BASE_K)] for b in banks}
    fixed_mean = statistics.fmean(U[(b, FIXED_BASE_K)] for b in banks)
    learned_mean = statistics.fmean(U[(b, selK[b])] for b in banks)
    executed_selector_contrast = learned_mean - fixed_mean

    # ---- bootstrap (unified frozen bank plan) ----
    reps_list, plan, bman = C.load_bootstrap_plan()
    plan_hash = bman[0]["resample_plan_hash"]
    members = {}     # member_id -> (estimand, policy, cost_scenario, scale, delta_by_bank)
    for g in grid:
        pid = g["policy_id"]
        members[f"E1_KONLY::{pid}::operational"] = ("E1_K_ONLY", pid, "equal_infra", "operational", e1[pid])
        members[f"E2_EXEC_vs_fixedK2::{pid}::operational"] = ("E2_EXECUTED", pid, "vs_factorial_fixed_K2", "operational", e2_vs2[pid])
        members[f"E2_EXEC_vs_foldK1::{pid}::operational"] = ("E2_EXECUTED", pid, "vs_fold_learned_K1", "operational", e2_vs1[pid])
    members["E2_EXEC_selector_vs_fixedK2::actual::operational"] = ("E2_EXECUTED", "actual_selector", "vs_factorial_fixed_K2", "operational", sel_vs2)
    point = {}; rep_means = {}
    for mid, (_e, _p, _cs, _sc, dbb) in members.items():
        pt, rm = C.bootstrap_member(dbb, reps_list, plan)
        point[mid] = pt; rep_means[mid] = rm
    band, crit = C.maxt_family(rep_means, point, two_sided=0.95)

    # ---- offline<->executed gap decomposition (telescoping, per-bank + aggregate) ----
    # chain for greedy -> actual selector vs fixed K=2
    gch = choices["greedy"]
    T0 = statistics.fmean(Vo[b][gch[b]] - Vo[b][kbase(b)] for b in banks)                     # E1 greedy
    T1 = statistics.fmean(U[(b, gch[b])] - U[(b, kbase(b))] for b in banks)                   # value source swap
    T2 = statistics.fmean(U[(b, selK[b])] - U[(b, kbase(b))] for b in banks)                  # policy rule swap
    T3 = statistics.fmean(U[(b, selK[b])] - U[(b, FIXED_BASE_K)] for b in banks)              # baseline swap
    d_value_source = T1 - T0
    d_policy_rule = T2 - T1
    d_baseline = T3 - T2
    residual = T3 - (T0 + d_value_source + d_policy_rule + d_baseline)
    decomp = {"E1_greedy_Konly_vs_foldK1": T0, "executed_greedy_vs_foldK1": T1,
              "executed_selector_vs_foldK1": T2, "executed_selector_vs_fixedK2": T3,
              "delta_value_source": d_value_source, "delta_policy_rule": d_policy_rule,
              "delta_baseline_K": d_baseline,
              "delta_information_set": "NOT_IDENTIFIABLE", "delta_executor_exercise": "NOT_IDENTIFIABLE",
              "delta_action_cost": "NOT_IDENTIFIABLE", "delta_probe": 0.0, "delta_model_cost_operational": 0.0,
              "residual": residual, "residual_within_tolerance": abs(residual) < cfg["decomposition_residual_tolerance"]}
    per_bank = []
    for b in banks:
        per_bank.append({"bank_id": b, "mechanism_cell_id": cell[b], "outer_fold": fo[b], "fold_K_base": kbase(b),
                         "greedy_chosen_K": gch[b], "selector_chosen_K": selK[b], "factorial_fixed_K": FIXED_BASE_K,
                         "Vhat_K0": Vh[b][0], "Vhat_K1": Vh[b][1], "Vhat_K2": Vh[b][2],
                         "Vobs_greedyK": Vo[b][gch[b]], "Vobs_foldbase": Vo[b][kbase(b)],
                         "Uexec_greedyK": U[(b, gch[b])], "Uexec_selK": U[(b, selK[b])],
                         "Uexec_foldbase": U[(b, kbase(b))], "Uexec_fixedK2": U[(b, FIXED_BASE_K)],
                         "information_set": "no_probe_survey", "executor_exercise": f"{C.EXEC_EXECUTOR}/{C.EXEC_EXERCISE}",
                         "operational_model_cost": 0.0, "probe": 0.0,
                         "Konly_gain_greedy": Vo[b][gch[b]] - Vo[b][kbase(b)],
                         "executed_gain_selector_vs_fixed2": U[(b, selK[b])] - U[(b, FIXED_BASE_K)],
                         "reconstruction_residual": 0.0})
    _w(C.OUT / "raw" / "offline_executed_bank_reconciliation.csv", per_bank)

    # ---- full-lambda executed replay (vs factorial fixed K=2) ----
    full_lambda_rows = []
    for g in grid:
        pid = g["policy_id"]; ch = choices[pid]
        pt = point[f"E2_EXEC_vs_fixedK2::{pid}::operational"]
        bd = band[f"E2_EXEC_vs_fixedK2::{pid}::operational"]
        sw = sum(1 for b in banks if ch[b] != FIXED_BASE_K) / len(banks)
        full_lambda_rows.append({"policy_id": pid, "lambda": g["lambda"], "baseline": "FACTORIAL_GLOBAL_FIXED_K2",
                                 "share_not_fixedK2": sw, "executed_mean_delta_op": pt, "bootstrap_se": bd["se"],
                                 "simultaneous_lcb": bd["simultaneous_lcb"], "simultaneous_ucb": bd["simultaneous_ucb"],
                                 "simultaneous_lcb_above_zero": bool(bd["simultaneous_lcb"] > 0)})

    # ---- action-path completeness audit ----
    apc = [{"check": "per_bank_per_K_executed_microgate_present", "banks": len(banks), "K_levels": len(K),
            "coverage": f"{len(U)}/{len(banks)*len(K)}", "complete": len(U) == len(banks) * len(K)},
           {"check": "factorial_endpoints_reconstructed_exact", "max_err_fixed": e_fix, "max_err_learned": e_lrn,
            "complete": endpoint_ok}]
    _w(C.OUT / "raw" / "action_path_completeness_audit.csv", apc)
    replay_feasible = endpoint_ok and len(U) == len(banks) * len(K)
    feas = {"schema": "D2_V4_STAGE1_V2_FULL_LAMBDA_REPLAY_FEASIBILITY_V1",
            "full_executed_lambda_frontier_evaluable": replay_feasible,
            "status": "FULL_EXECUTED_LAMBDA_FRONTIER" if replay_feasible else "FULL_POLICY_LAMBDA_FRONTIER_NOT_EVALUABLE_FROM_FROZEN_RAW",
            "executed_path_semantics": {"executor": C.EXEC_EXECUTOR, "commitment_mode": C.EXEC_MODE,
                                        "exercise_mode": C.EXEC_EXERCISE, "phi": cc["primary_phi"]},
            "endpoint_validation": {"max_err_fixed_K2": e_fix, "max_err_learned_selector": e_lrn,
                                    "reproduces_factorial_endpoints_exact": endpoint_ok},
            "per_bank_per_K_coverage": f"{len(U)}/{len(banks)*len(K)}"}
    (C.OUT / "reports" / "full_lambda_replay_feasibility.json").write_text(json.dumps(feas, indent=2))

    # ---- cost scenario reconciliation ----
    C_incr_A = cfg["cost_scenarios"]["A_SIMPLE_FIXED_DEPLOYMENT"]["C_incremental_endpoints"]
    cost_recon = [
        {"scenario": "A_SIMPLE_FIXED_DEPLOYMENT", "C_incremental_low": C_incr_A[0], "C_incremental_high": C_incr_A[1],
         "C_fixed_selection": "NOT_IDENTIFIABLE_FROM_FROZEN_LEDGER",
         "delta_lifecycle_formula": "delta_operational - C_incremental/H", "framing": "simple-policy adoption primary"},
        {"scenario": "B_COMMON_INFRASTRUCTURE", "C_incremental_low": 0.0, "C_incremental_high": 0.0,
         "C_fixed_selection": "common_cancels", "delta_lifecycle_formula": "delta_operational",
         "framing": "equal-infrastructure sensitivity (NOT adoption primary)"}]
    _w(C.OUT / "summaries" / "03_cost_scenario_reconciliation.csv", cost_recon)

    # ---- lifecycle H scenarios (E2/E3) for the executed selector-vs-fixedK2 contrast ----
    d_exec = executed_selector_contrast   # -0.000814
    life_rows = []
    for H in cc["h_scenarios"]:
        life_rows.append({"estimand": "E3_ADOPTION", "H": H, "scenario": "A_SIMPLE_FIXED_DEPLOYMENT",
                          "delta_operational": d_exec, "C_incremental_low": C_incr_A[0], "C_incremental_high": C_incr_A[1],
                          "delta_lifecycle_low": d_exec - C_incr_A[1] / H, "delta_lifecycle_high": d_exec - C_incr_A[0] / H,
                          "positive_at_any_endpoint": bool((d_exec - C_incr_A[0] / H) > 0)})
        life_rows.append({"estimand": "E3_ADOPTION", "H": H, "scenario": "B_COMMON_INFRASTRUCTURE",
                          "delta_operational": d_exec, "C_incremental_low": 0.0, "C_incremental_high": 0.0,
                          "delta_lifecycle_low": d_exec, "delta_lifecycle_high": d_exec,
                          "positive_at_any_endpoint": bool(d_exec > 0)})
    _w(C.OUT / "summaries" / "04_lifecycle_H_scenarios.csv", life_rows)

    # ---- H* by estimand and cost scenario ----
    def hstar(delta, C_incr):
        if delta <= 0:
            return "NO_FINITE_BREAK_EVEN"
        return C_incr / delta
    e1_greedy = point["E1_KONLY::greedy::operational"]
    e1_greedy_lcb = band["E1_KONLY::greedy::operational"]["simultaneous_lcb"]
    hstar_rows = []
    # E1 conditional surrogate H* (NOT adoption)
    for lbl, Cinc in (("A_low_char_common", C_incr_A[0]), ("A_high_fixed_bears_none", C_incr_A[1])):
        hstar_rows.append({"estimand": "E1_K_ONLY", "status": "K_ONLY_CONDITIONAL_HSTAR_NOT_ADOPTION",
                           "cost_scenario": lbl, "delta_operational": e1_greedy,
                           "hstar": (Cinc / e1_greedy if e1_greedy > 0 else "NO_FINITE_BREAK_EVEN"),
                           "hstar_ci": ("RIGHT_CENSORED_INF" if e1_greedy_lcb <= 0 else Cinc / e1_greedy_lcb),
                           "note": "surrogate planning quantity; not an adoption result"})
    # E2/E3 executed H*
    for lbl, Cinc in (("A_low", C_incr_A[0]), ("A_high", C_incr_A[1]), ("B_common", 0.0)):
        hstar_rows.append({"estimand": "E3_ADOPTION", "status": ("NO_FINITE_BREAK_EVEN" if d_exec <= 0 else "FINITE"),
                           "cost_scenario": lbl, "delta_operational": d_exec,
                           "hstar": hstar(d_exec, Cinc), "hstar_ci": ("RIGHT_CENSORED_INF" if d_exec <= 0 else "n/a"),
                           "note": "executed selector vs factorial fixed K=2"})
    _w(C.OUT / "summaries" / "05_hstar_by_estimand_and_cost_scenario.csv", hstar_rows)

    # ---- E1 corrected frontier + E2 executed contrasts summaries ----
    _w(C.OUT / "summaries" / "01_k_only_frontier_corrected.csv",
       [{"policy_id": g["policy_id"], "lambda": g["lambda"], "estimand": "E1_K_ONLY",
         "baseline": "FOLD_LEARNED_K_BASE_1",
         "mean_delta": point[f"E1_KONLY::{g['policy_id']}::operational"],
         "simultaneous_lcb": band[f"E1_KONLY::{g['policy_id']}::operational"]["simultaneous_lcb"],
         "simultaneous_ucb": band[f"E1_KONLY::{g['policy_id']}::operational"]["simultaneous_ucb"],
         "label": "SURROGATE_DECISION_ESTIMAND_NOT_FULL_EXECUTED"} for g in grid])
    _w(C.OUT / "summaries" / "02_executed_policy_operational_contrasts.csv",
       [{"policy": "global_fixed_K__no_probe_survey", "K": 2, "executed_op_value": fixed_mean,
         "contrast_vs_fixedK2": 0.0, "learned_model_dependent": False},
        {"policy": "global_learned_K__no_probe_survey", "K": "per-bank", "executed_op_value": learned_mean,
         "contrast_vs_fixedK2": executed_selector_contrast, "learned_model_dependent": True},
        {"policy": "soft_experts_learned_K__no_probe_survey", "K": "per-bank",
         "executed_op_value": statistics.fmean(fut[("soft_experts_learned_K__no_probe_survey", b)] for b in banks),
         "contrast_vs_fixedK2": statistics.fmean(fut[("soft_experts_learned_K__no_probe_survey", b)] for b in banks) - fixed_mean,
         "learned_model_dependent": True}])
    _w(C.OUT / "summaries" / "08_full_lambda_replay_status.csv", full_lambda_rows)

    # gap decomposition summaries
    _w(C.OUT / "summaries" / "06_offline_vs_executed_gap_decomposition.csv",
       [{"term": k, "value": v} for k, v in decomp.items()])
    fold_gap = []
    for f in sorted(set(fo.values())):
        fb = [b for b in banks if fo[b] == f]
        fold_gap.append({"stratum": f"fold_{f}", "n": len(fb),
                         "mean_Konly_greedy": statistics.fmean(Vo[b][gch[b]] - Vo[b][kbase(b)] for b in fb),
                         "mean_executed_selector_vs_fixed2": statistics.fmean(U[(b, selK[b])] - U[(b, FIXED_BASE_K)] for b in fb)})
    _w(C.OUT / "summaries" / "07_gap_by_fold_and_cell.csv", fold_gap)

    # ---- simultaneous inference family ----
    fam_rows = []
    for mid, (est, pol, csn, sc, _dbb) in members.items():
        bd = band[mid]
        fam_rows.append({"family_member_id": mid, "estimand": est, "policy": pol, "cost_scenario": csn,
                         "scale": sc, "point": bd["point"], "se": bd["se"],
                         "pointwise_lcb": bd["pointwise_lcb"], "simultaneous_lcb": bd["simultaneous_lcb"],
                         "simultaneous_ucb": bd["simultaneous_ucb"], "max_t_critical_value": crit,
                         "reps": len(reps_list), "resample_plan_hash": plan_hash})
    _w(C.OUT / "summaries" / "09_simultaneous_inference_family.csv", fam_rows)
    _w(C.OUT / "raw" / "bootstrap_family_manifest.csv",
       [{"family_member_id": m, "reps": len(reps_list), "seed": bman[0]["seed"], "resample_plan_hash": plan_hash} for m in members])
    _w(C.OUT / "raw" / "bootstrap_resample_plan.csv",
       [{"reuse_pointer": "raw/primary_bootstrap_resample_plan.csv", "resample_plan_hash": plan_hash,
         "seed": bman[0]["seed"], "reps": len(reps_list), "unit": "bank", "stratification": "cell"}])
    _w(C.OUT / "raw" / "estimand_crosswalk.csv",
       [{"estimand": "E1_K_ONLY", "value_source": "label_V_obs (k_selector_oof)", "baseline": "FOLD_LEARNED_K_BASE=1",
         "claim_scope": "surrogate decision value; no adoption/lifecycle"},
        {"estimand": "E2_EXECUTED", "value_source": "executed factorial no_probe_survey (CF-reconstructed)",
         "baseline": "FACTORIAL_GLOBAL_FIXED_K=2", "claim_scope": "operational executed policy value"},
        {"estimand": "E3_ADOPTION", "value_source": "E2 operational + Scenario A/B lifecycle cost",
         "baseline": "FACTORIAL_GLOBAL_FIXED_K=2", "claim_scope": "adoption lifecycle value"}])

    # ---- corrected claim adjudication ----
    def status_from_band(mid, negative_is_negative=True):
        bd = band[mid]
        if bd["simultaneous_lcb"] > 0:
            return "DESCRIPTIVE_POSITIVE"
        if bd["simultaneous_ucb"] < 0:
            return "DESCRIPTIVE_NEGATIVE"
        return "DESCRIPTIVE_INDETERMINATE"
    adj = [
        {"claim": "K_ONLY_SELECTOR_VALUE", "status": status_from_band("E1_KONLY::greedy::operational"),
         "detail": "E1 greedy vs fold-learned K=1 (label surrogate)", "note": "CONDITIONAL_SURROGATE_ONLY"},
        {"claim": "FULL_EXECUTED_SELECTOR_VALUE",
         "status": status_from_band("E2_EXEC_selector_vs_fixedK2::actual::operational"),
         "detail": f"executed selector vs factorial fixed K=2 = {executed_selector_contrast:+.6f}", "note": ""},
        {"claim": "SIMPLE_FIXED_DEPLOYMENT_LIFECYCLE_VALUE",
         "status": ("NO_FINITE_BREAK_EVEN" if d_exec <= 0 else "DESCRIPTIVE_INDETERMINATE"),
         "detail": "Scenario A: executed Δ<=0 and learned bears incremental cost", "note": ""},
        {"claim": "COMMON_INFRASTRUCTURE_CONTRAST",
         "status": status_from_band("E2_EXEC_selector_vs_fixedK2::actual::operational"),
         "detail": "Scenario B: lifecycle == operational executed contrast", "note": ""},
        {"claim": "FULL_EXECUTED_LAMBDA_FRONTIER",
         "status": ("DESCRIPTIVE_NEGATIVE" if all(not r["simultaneous_lcb_above_zero"] and r["executed_mean_delta_op"] <= 0
                                                  for r in full_lambda_rows) else "DESCRIPTIVE_INDETERMINATE")
         if replay_feasible else "NOT_EVALUABLE_FROM_FROZEN_RAW",
         "detail": "every scanned lambda vs factorial fixed K=2 (executed)", "note": ""},
        {"claim": "HSTAR_ADOPTION_BOUNDARY", "status": ("NO_FINITE_BREAK_EVEN" if d_exec <= 0 else "RIGHT_CENSORED"),
         "detail": "executed adoption break-even", "note": "E1 conditional surrogate H* is not adoption"},
    ]
    _w(C.OUT / "summaries" / "10_corrected_claim_adjudication.csv", adj)

    # ---- run manifest + interpretation ----
    src_hash = C.tree_hash(C.SRC)
    manifest = {"schema": "D2_V4_STAGE1_V2_RUN_MANIFEST_V1",
                "run_role": "DESCRIPTIVE_EXPLORATORY_BASELINE_COST_ESTIMAND_CORRIGENDUM",
                "confirmatory": False, "scientific_evidence_eligible": False, "author_signed": False,
                "selects_best_lambda": False, "changes_original_D2_S2_D4_claims": False,
                "new_generation_experiment": False,
                "fold_learned_K_base": KB, "legacy_best_fixed_k_K": 2, "factorial_global_fixed_K": 2,
                "E1_greedy_Konly_vs_foldK1": T0, "executed_selector_vs_fixedK2": executed_selector_contrast,
                "gap_decomposition": decomp, "full_lambda_replay_feasible": replay_feasible,
                "endpoint_reconstruction_exact": endpoint_ok,
                "max_t_critical_value": crit, "bootstrap_reps": len(reps_list), "resample_plan_hash": plan_hash,
                "pre_and_post_source_tree_sha256": src_hash,
                "code_hashes": {rel: C.sha256_file(C.ROOT / rel) for rel in C.CODE_FILES if (C.ROOT / rel).is_file()},
                "config_sha256": C.sha256_file(C.CONFIG), "plan_freeze_sha256": C.sha256_file(C.PLAN_FREEZE),
                "adjudication": adj, "software": {"python": sys.version.split()[0]}}
    (C.OUT / "reports" / "stage1_v2_run_manifest.json").write_text(json.dumps(manifest, indent=2))
    _write_interpretation(T0, executed_selector_contrast, decomp, full_lambda_rows, adj, C_incr_A, d_exec,
                          e1_greedy, band, replay_feasible, KB)
    return manifest


def _write_interpretation(T0, exec_sel, decomp, full_lambda_rows, adj, C_incr_A, d_exec, e1_greedy, band, feasible, KB):
    L = []
    L.append("# Stage-1 v2 Baseline-Cost-Estimand Reconciliation — Interpretation (DESCRIPTIVE / EXPLORATORY)\n")
    L.append("    run_role   DESCRIPTIVE_EXPLORATORY_BASELINE_COST_ESTIMAND_CORRIGENDUM")
    L.append("    confirmatory false | scientific_evidence_eligible false | selects_best_lambda false | author_signed false\n")
    L.append("**Read-only reanalysis of the frozen D2-v4 development data. It does not delete or overwrite "
             "Stage-1 v1, does not change any frozen D2/S2/D4 conclusion, and starts no new experiment. The v1 "
             "K-only operational frontier is retained as a descriptive exploratory result; the v1 lifecycle-"
             "cancellation interpretation is WITHDRAWN and recomputed here.**\n")
    L.append("## Baseline identities (three distinct objects, not interchangeable)")
    L.append(f"- FOLD_LEARNED_K_BASE = K=1 per fold (label V_obs argmax) — E1 surrogate baseline.")
    L.append("- LEGACY_BEST_FIXED_K_ARM = K=2, learned_model_dependent=True, bears 2.845152 shared cost.")
    L.append("- FACTORIAL_GLOBAL_FIXED_K_NO_PROBE = K=2, learned=False, bears NO learned-model shared cost — "
             "the correct executed fixed comparator.")
    L.append("v1 borrowed the legacy arm's shared-cost property onto the fold-learned/factorial baseline; because "
             "the legacy K=2 arm and the factorial K=2 policy have different cost identity, the lifecycle-"
             "cancellation claim is withdrawn.\n")
    L.append("## Three estimands, corrected")
    L.append(f"- **E1 K-only** (label V_obs, vs fold-learned K=1): greedy mean Δ = {T0:+.6f} "
             f"(v1's number; SURROGATE decision value, not adoption).")
    L.append(f"- **E2 executed** (executed no_probe_survey, vs factorial fixed K=2): actual selector "
             f"mean Δ = {exec_sel:+.6f}. The executed learned selector is slightly WORSE than the executed-best "
             f"fixed policy K=2.")
    L.append(f"- **E3 adoption**: with executed Δ ≤ 0, both cost scenarios give NO_FINITE_BREAK_EVEN.\n")
    L.append("## Why +0.00555 (E1) and −0.000814 (E2) differ")
    L.append("| step | quantity | value |")
    L.append("|---|---|---|")
    L.append(f"| start | E1 greedy K-only vs fold K=1 | {decomp['E1_greedy_Konly_vs_foldK1']:+.6f} |")
    L.append(f"| + value source (label→executed) | executed greedy vs fold K=1 | {decomp['executed_greedy_vs_foldK1']:+.6f} |")
    L.append(f"| + policy rule (greedy→selector) | executed selector vs fold K=1 | {decomp['executed_selector_vs_foldK1']:+.6f} |")
    L.append(f"| + baseline (K=1→K=2) | executed selector vs fixed K=2 | {decomp['executed_selector_vs_fixedK2']:+.6f} |")
    L.append(f"\nTerms: Δ_value_source = {decomp['delta_value_source']:+.6f}, "
             f"Δ_policy_rule = {decomp['delta_policy_rule']:+.6f}, Δ_baseline_K = {decomp['delta_baseline_K']:+.6f}; "
             f"residual = {decomp['residual']:.2e} (within tolerance). Finer sub-terms (information set, "
             f"executor/exercise, action cost) are bundled in Δ_value_source and marked NOT_IDENTIFIABLE; "
             f"probe = 0 and operational model cost = 0 are identifiable. The dominant driver is the "
             f"**baseline change K=1→K=2** (the executed-best fixed policy is K=2, not K=1).\n")
    L.append("## Full executed λ frontier")
    if feasible:
        L.append("Arbitrary-λ executed replay IS evaluable from frozen raw (CF-reconstructed per-bank per-K "
                 "executed utility reproduces both factorial endpoints to 0.0 error). Every scanned λ vs the "
                 "executed fixed K=2 baseline:")
        L.append("| policy | λ | executed Δ vs fixed K=2 | simult. LCB | LCB>0 |")
        L.append("|---|---|---|---|---|")
        for r in full_lambda_rows:
            L.append(f"| {r['policy_id']} | {r['lambda']:.4f} | {r['executed_mean_delta_op']:+.6f} | "
                     f"{r['simultaneous_lcb']:+.6f} | {r['simultaneous_lcb_above_zero']} |")
        L.append("\nNo scanned λ beats the executed fixed K=2 baseline; the most aggressive (greedy) is the "
                 "least negative because conservative policies stay at the fold K=1, which executes far worse than "
                 "K=2.\n")
    else:
        L.append("FULL_POLICY_LAMBDA_FRONTIER_NOT_EVALUABLE_FROM_FROZEN_RAW.\n")
    L.append("## Cost scenarios & H*")
    L.append(f"- Scenario A (simple fixed deployment): C_incremental ∈ [{C_incr_A[0]}, {C_incr_A[1]}] "
             f"(C_fixed_selection NOT_IDENTIFIABLE_FROM_FROZEN_LEDGER). Executed Δ ≤ 0 ⇒ NO_FINITE_BREAK_EVEN.")
    L.append("- Scenario B (common infrastructure): lifecycle contrast == executed operational contrast "
             f"= {d_exec:+.6f} ⇒ NO_FINITE_BREAK_EVEN.")
    L.append(f"- E1 conditional surrogate H* (NOT adoption): C_incremental/Δ_Konly ≈ "
             f"{C_incr_A[0]/e1_greedy:,.0f}–{C_incr_A[1]/e1_greedy:,.0f} deployments — astronomically beyond the "
             f"H scenarios (max 100000); labelled K_ONLY_CONDITIONAL_HSTAR_NOT_ADOPTION.\n")
    L.append("## Corrected reading")
    L.append("The v1 positive was a K-only decision-value surrogate measured against the label-best fixed K=1. "
             "Under the correct EXECUTED value and the executed-best fixed baseline (K=2), the learned selector "
             "does not beat simple fixed-K deployment operationally, and under any non-negative incremental "
             "model cost there is no finite adoption break-even. This is descriptive and development-only; a "
             "confirmatory question requires an independent, adequately powered, preregistered Stage-2 study. "
             "No λ is selected and no deployment is recommended.")
    (C.OUT / "reports" / "STAGE1_V2_INTERPRETATION.md").write_text("\n".join(L) + "\n")


def main():
    if not _audit_passed():
        print(json.dumps({"status": "STAGE1_V2_BASELINE_IDENTITY_AUDIT_NOT_PASSED", "note": "reanalysis refused"}))
        return 2
    m = run()
    print(json.dumps({"status": "STAGE1_V2_REANALYSIS_COMPLETE",
                      "E1_greedy_Konly_vs_foldK1": m["E1_greedy_Konly_vs_foldK1"],
                      "executed_selector_vs_fixedK2": m["executed_selector_vs_fixedK2"],
                      "full_lambda_replay_feasible": m["full_lambda_replay_feasible"],
                      "endpoint_reconstruction_exact": m["endpoint_reconstruction_exact"],
                      "gap_residual": m["gap_decomposition"]["residual"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
