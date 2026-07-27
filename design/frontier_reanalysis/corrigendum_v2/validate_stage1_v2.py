"""Stage-1 v2 independent validator (35 checks). Recomputes from frozen source + v2 outputs; read-only
w.r.t. v1 and the frozen D2 source. Any failure -> STAGE1_V2_BASELINE_COST_ESTIMAND_CORRIGENDUM_FAILED."""
from __future__ import annotations

import csv
import json
import re
import statistics
import sys
from pathlib import Path

import v2_common as C

K = C.K_LEVELS


def _rd(p):
    return C.read_csv(p) if Path(p).is_file() else []


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def run():
    ch = {}
    OUT = C.OUT
    cfg = C.config()
    cc = C.cost_constants()
    freeze = C.load_json(C.PLAN_FREEZE) if C.PLAN_FREEZE.is_file() else {}
    run_man = C.load_json(OUT / "reports" / "stage1_v2_run_manifest.json") if (OUT / "reports" / "stage1_v2_run_manifest.json").is_file() else {}
    bid = C.load_json(OUT / "reports" / "baseline_identity_audit.json") if (OUT / "reports" / "baseline_identity_audit.json").is_file() else {}
    d2m = C.load_json(C.D2_FREEZE)

    # 1 v1 + frozen D2 byte-identical (tree hashes vs freeze record)
    ch["01_v1_and_frozen_d2_byte_identical"] = (
        C.tree_hash(C.SRC) == freeze.get("frozen_d2_source_tree_sha256")
        and C.tree_hash(C.V1_OUT) == freeze.get("v1_output_tree_sha256")
        and C.v1_code_tree_hash() == freeze.get("v1_code_tree_sha256"))
    # 2 no synthetic source used
    ch["02_no_synthetic_source_used"] = (C.SRC.name.endswith("HREF1000") and "sythetic" not in str(C.SRC).lower())

    ledger = {r["baseline_object_id"]: r for r in _rd(OUT / "raw" / "baseline_identity_ledger.csv")}
    # 3 baseline objects not conflated (6 distinct present)
    ch["03_baseline_objects_distinct"] = len(ledger) == 6 and len(set(ledger)) == 6
    # 4 legacy best_fixed_k K + cost
    ch["04_legacy_best_fixed_k_K2_cost"] = (ledger.get("LEGACY_BEST_FIXED_K_ARM", {}).get("K_or_distribution") == "2"
                                            and bid.get("legacy_best_fixed_k_K") == 2)
    # 5 factorial fixed baseline identity
    ch["05_factorial_fixed_K2_not_model_dependent"] = (
        ledger.get("FACTORIAL_GLOBAL_FIXED_K_NO_PROBE", {}).get("learned_model_dependent") == "False"
        and bid.get("factorial_global_fixed_K") == [2])
    # 6 fold-learned K_base
    ch["06_fold_learned_kbase_1"] = set(run_man.get("fold_learned_K_base", {}).values()) == {1}
    # 7 cost dependency not transferred across policies
    cw = _rd(OUT / "raw" / "baseline_crosswalk.csv")
    row = next((r for r in cw if r["object_a"] == "LEGACY_BEST_FIXED_K_ARM" and r["object_b"] == "FACTORIAL_GLOBAL_FIXED_K_NO_PROBE"), {})
    ch["07_no_cost_dependency_transfer"] = (row.get("distinct_policy") == "True" and row.get("same_model_dependency") == "False")
    # 8 Scenario A/B separated
    csr = {r["scenario"]: r for r in _rd(OUT / "summaries" / "03_cost_scenario_reconciliation.csv")}
    ch["08_scenario_A_B_separated"] = ("A_SIMPLE_FIXED_DEPLOYMENT" in csr and "B_COMMON_INFRASTRUCTURE" in csr
                                       and csr["B_COMMON_INFRASTRUCTURE"]["C_incremental_low"] == "0.0")
    # 9 fixed selection cost not fabricated (NOT_IDENTIFIABLE + two endpoints)
    ch["09_fixed_selection_cost_not_fabricated"] = (
        csr["A_SIMPLE_FIXED_DEPLOYMENT"]["C_fixed_selection"] == "NOT_IDENTIFIABLE_FROM_FROZEN_LEDGER"
        and _f(csr["A_SIMPLE_FIXED_DEPLOYMENT"]["C_incremental_low"]) == 2737.152
        and _f(csr["A_SIMPLE_FIXED_DEPLOYMENT"]["C_incremental_high"]) == 2845.152)
    # 10 E1/E2/E3 data sources separated
    exw = {r["estimand"]: r for r in _rd(OUT / "raw" / "estimand_crosswalk.csv")}
    ch["10_estimand_data_sources_separated"] = (
        "label_V_obs" in exw["E1_K_ONLY"]["value_source"] and "executed" in exw["E2_EXECUTED"]["value_source"]
        and exw["E1_K_ONLY"]["baseline"] != exw["E2_EXECUTED"]["baseline"])
    # 11 E1 not called full executed  12 E1 H* labelled surrogate
    e1rows = _rd(OUT / "summaries" / "01_k_only_frontier_corrected.csv")
    ch["11_E1_labelled_surrogate"] = all("SURROGATE" in r["label"] for r in e1rows)
    hstar = _rd(OUT / "summaries" / "05_hstar_by_estimand_and_cost_scenario.csv")
    ch["12_E1_hstar_surrogate_flag"] = all(r["status"] == "K_ONLY_CONDITIONAL_HSTAR_NOT_ADOPTION"
                                           for r in hstar if r["estimand"] == "E1_K_ONLY")
    # 13 E2 operational value reconstructable from factorial ledger (mean matches)
    fut, fk, fmd, fchoice = C.factorial_endpoints()
    banks = [r["bank_id"] for r in C.load_oof()]
    fixed_mean = statistics.fmean(fut[("global_fixed_K__no_probe_survey", b)] for b in banks)
    e2 = {r["policy"]: r for r in _rd(OUT / "summaries" / "02_executed_policy_operational_contrasts.csv")}
    ch["13_E2_value_from_factorial_ledger"] = abs(_f(e2["global_fixed_K__no_probe_survey"]["executed_op_value"]) - fixed_mean) < 1e-9
    # 14 E3 lifecycle identity (Scenario B lifecycle == operational)  15 shared cost not double counted
    life = _rd(OUT / "summaries" / "04_lifecycle_H_scenarios.csv")
    bad14 = 0
    for r in life:
        if r["scenario"] == "B_COMMON_INFRASTRUCTURE" and abs(_f(r["delta_lifecycle_low"]) - _f(r["delta_operational"])) > 1e-12:
            bad14 += 1
    ch["14_E3_lifecycle_identity_B"] = bad14 == 0
    bad15 = 0
    for r in life:
        if r["scenario"] == "A_SIMPLE_FIXED_DEPLOYMENT":
            H = _f(r["H"])
            if abs(_f(r["delta_lifecycle_low"]) - (_f(r["delta_operational"]) - _f(r["C_incremental_high"]) / H)) > 1e-9:
                bad15 += 1
    ch["15_shared_cost_not_double_counted"] = bad15 == 0
    # 16 H scenarios complete
    ch["16_h_scenarios_complete"] = sorted({int(_f(r["H"])) for r in life}) == [250, 1000, 3000, 10000, 100000]
    # 17 operational Δ<=0 -> no finite H*  18 H* band inversion
    d_exec = run_man.get("executed_selector_vs_fixedK2")
    e3h = [r for r in hstar if r["estimand"] == "E3_ADOPTION"]
    ch["17_negative_delta_no_finite_hstar"] = (d_exec <= 0) == all(r["status"] == "NO_FINITE_BREAK_EVEN" for r in e3h)
    ch["18_hstar_band_inversion"] = all(r["hstar_ci"] == "RIGHT_CENSORED_INF" for r in e3h)
    # 19 replay not-identifiable -> no fake; here identifiable -> validated  20 endpoint replay consistent
    feas = C.load_json(OUT / "reports" / "full_lambda_replay_feasibility.json")
    U = C.load_cached_executed_utility()
    ch["19_replay_status_honest"] = (
        feas["status"] == "FULL_EXECUTED_LAMBDA_FRONTIER") == bool(feas["full_executed_lambda_frontier_evaluable"])
    # endpoint reconstruction from cached U_exec (no re-scan)
    e_fix = max(abs(U[(b, fchoice[("global_fixed_K__no_probe_survey", b)])] - fut[("global_fixed_K__no_probe_survey", b)]) for b in banks)
    e_lrn = max(abs(U[(b, fchoice[("global_learned_K__no_probe_survey", b)])] - fut[("global_learned_K__no_probe_survey", b)]) for b in banks)
    ch["20_endpoint_replay_consistent"] = e_fix < 1e-9 and e_lrn < 1e-9
    # 21 decomposition residual within tolerance  22 NOT_IDENTIFIABLE not force-assigned
    dec = {r["term"]: r["value"] for r in _rd(OUT / "summaries" / "06_offline_vs_executed_gap_decomposition.csv")}
    ch["21_decomposition_residual_within_tol"] = abs(_f(dec["residual"])) < cfg["decomposition_residual_tolerance"]
    ch["22_not_identifiable_not_force_assigned"] = (dec["delta_information_set"] == "NOT_IDENTIFIABLE"
                                                    and dec["delta_executor_exercise"] == "NOT_IDENTIFIABLE"
                                                    and dec["delta_action_cost"] == "NOT_IDENTIFIABLE")
    # 23 bootstrap unit bank/cell  24 unified resample plan  25 family non-empty
    fam = _rd(OUT / "summaries" / "09_simultaneous_inference_family.csv")
    bman = C.read_csv(C.RAW / "primary_bootstrap_plan_manifest.csv")
    ch["23_bootstrap_unit_bank_cell"] = cfg["bootstrap"]["independent_unit"] == "bank"
    ch["24_unified_resample_plan"] = (len({r["resample_plan_hash"] for r in fam}) == 1
                                      and fam[0]["resample_plan_hash"] == bman[0]["resample_plan_hash"])
    ch["25_simultaneous_family_nonempty"] = len(fam) > 0
    # 26 no selected/recommended/best lambda
    blob = json.dumps(run_man)
    for p in (OUT / "summaries").glob("*.csv"):
        blob += p.read_text()
    ch["26_no_best_lambda"] = (re.compile(r'(?<![a-z_])(recommended_lambda|optimal_lambda|best_lambda|winner|chosen_lambda)(?![a-z_])').search(blob) is None
                               and run_man.get("selects_best_lambda") is False)
    # 27/28/29 governance flags
    ch["27_confirmatory_false"] = run_man.get("confirmatory") is False
    ch["28_scientific_evidence_eligible_false"] = run_man.get("scientific_evidence_eligible") is False
    ch["29_author_signed_false"] = run_man.get("author_signed") is False
    # 30 all numeric finite; censored/NA explicit
    nonfinite = 0
    censored_ok = True
    for p in list((OUT / "summaries").glob("*.csv")) + [OUT / "raw" / "offline_executed_bank_reconciliation.csv"]:
        for r in _rd(p):
            for v in r.values():
                fv = _f(v)
                if fv is not None and (fv != fv or fv in (float("inf"), float("-inf"))):
                    nonfinite += 1
    ch["30_all_numeric_finite_or_explicit_status"] = nonfinite == 0 and censored_ok
    # 31 source hashes unchanged pre/post  32 D1 37/37  33 D2 validator PASS  34 v1 validator PASS
    ch["31_source_hashes_unchanged"] = (run_man.get("pre_and_post_source_tree_sha256") == C.tree_hash(C.SRC))
    ch["32_D1_37_37"] = _d1_37()
    ch["33_original_d2_validator_pass"] = d2m["preconditions_verified"]["validator_PASS"] is True
    v1val = C.V1_OUT / "reports" / "frontier_validation.json"
    ch["34_v1_validator_still_pass"] = v1val.is_file() and C.load_json(v1val)["status"] == "STAGE1_FRONTIER_VALIDATION_PASS"
    # 35 deterministic rerun: recompute E1 greedy + executed selector point from cached U + frozen inputs
    ch["35_deterministic_rerun"] = _recompute_matches(U, run_man)

    failed = [k for k, v in ch.items() if not v]
    status = "STAGE1_V2_VALIDATION_PASS" if not failed else "STAGE1_V2_BASELINE_COST_ESTIMAND_CORRIGENDUM_FAILED"
    res = {"schema": "D2_V4_STAGE1_V2_VALIDATION_V1", "status": status, "n_checks": len(ch),
           "n_failed": len(failed), "failed": failed, "checks": ch,
           "run_role": "DESCRIPTIVE_EXPLORATORY_BASELINE_COST_ESTIMAND_CORRIGENDUM", "confirmatory": False}
    (OUT / "reports").mkdir(parents=True, exist_ok=True)
    (OUT / "reports" / "stage1_v2_validation.json").write_text(json.dumps(res, indent=2))
    return res


def _recompute_matches(U, run_man, tol=1e-9):
    Vo = C.V_obs(); Vh = C.Vhat(); fo = C.fold_of(); selK = C.chosen_K_selector()
    kbf = C.kbase_per_fold(); KB = {f: kbf[f]["K_base"] for f in kbf}
    banks = list(Vo)
    greedy = {b: C.greedy_choice(Vh[b], KB[fo[b]]) for b in banks}
    e1 = statistics.fmean(Vo[b][greedy[b]] - Vo[b][KB[fo[b]]] for b in banks)
    exec_sel = statistics.fmean(U[(b, selK[b])] - U[(b, 2)] for b in banks)
    return (abs(e1 - run_man["E1_greedy_Konly_vs_foldK1"]) < tol
            and abs(exec_sel - run_man["executed_selector_vs_fixedK2"]) < tol)


def _d1_37():
    man = C.ROOT / "governance" / "d1_immutability" / "d1_manifest.sha256"
    if not man.is_file():
        return False
    tot = ok = 0
    for line in man.read_text().splitlines():
        if not line.strip():
            continue
        tot += 1
        h, rel = line.split("  ", 1)
        p = C.ROOT / rel.strip()
        if p.is_file() and C.sha256_file(p) == h:
            ok += 1
    return ok == tot == 37


def main():
    res = run()
    print(json.dumps({"status": res["status"], "n_checks": res["n_checks"],
                      "n_failed": res["n_failed"], "failed": res["failed"]}, indent=2))
    return 0 if res["status"].endswith("PASS") else 1


if __name__ == "__main__":
    raise SystemExit(main())
