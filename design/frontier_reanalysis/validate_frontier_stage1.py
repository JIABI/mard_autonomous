"""Stage-1 independent validator (30 checks). Recomputes from frozen source + Stage-1 outputs; never
trusts a status flag. Any failure -> STAGE1_FRONTIER_VALIDATION_FAILED, nonzero exit, no completion marker.
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import frontier_common as FC

K = FC.K_LEVELS


def _rd(p):
    return FC.read_csv(p) if Path(p).is_file() else []


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def run():
    ch = {}
    OUT = FC.OUT
    cfg = FC.stage1_config()
    cc = FC.cost_constants()
    shared = cc["shared_model_cost_per_deployment"]

    # pre/post source integrity (recomputed live)
    src_hash, _ = FC.source_tree_hash()
    audit = FC.load_json(OUT / "reports" / "frontier_input_audit.json") if (OUT / "reports" / "frontier_input_audit.json").is_file() else {}
    run_man = FC.load_json(OUT / "reports" / "stage1_run_manifest.json") if (OUT / "reports" / "stage1_run_manifest.json").is_file() else {}

    # 1 frozen source hashes identical to the freeze manifest record (recompute fingerprint + count)
    fm = FC.load_json(FC.FREEZE_MANIFEST)
    raw_files = sorted((p for p in FC.RAW.iterdir() if p.is_file()), key=lambda p: p.name)
    fp = FC.sha256_bytes(json.dumps([[p.name, p.stat().st_size] for p in raw_files]).encode())
    ch["01_frozen_source_fingerprint_unchanged"] = (
        fp == fm["separated_hashes"]["raw_fingerprint_name_size"]
        and len(raw_files) == int(fm["separated_hashes"]["raw_file_count"]))
    # pre==post source tree hash (audit recorded pre; recompute now)
    ch["01b_source_tree_hash_stable"] = (audit.get("pre_run_source_tree_sha256") == src_hash)

    # 2 output_sythetic not read (structural: frozen root identity)
    ch["02_no_synthetic_source_used"] = (
        FC.SRC.name == "opal_g3_d2_adoption_v4_development_HREF1000"
        and "sythetic" not in str(FC.SRC).lower())

    # 3 audit PASS gates scan outputs
    scan_present = (OUT / "raw" / "frontier_bank_contributions.csv").is_file()
    ch["03_scan_outputs_only_after_audit_pass"] = (audit.get("status") == "STAGE1_FRONTIER_INPUT_AUDIT_PASS") == scan_present or (not scan_present)

    contrib = _rd(OUT / "raw" / "frontier_bank_contributions.csv")
    oof = FC.load_oof()
    banks = sorted(r["bank_id"] for r in oof)
    fold_of = FC.load_fold_of()
    V = FC.value_by_bank_k(); Vhat = FC.vhat_by_bank_k()
    kbf = FC.kbase_per_fold(); Kbase = {f: kbf[f]["K_base"] for f in kbf}
    grid = cfg["core_lambda_grid_v1"]
    pids = [g["policy_id"] for g in grid]

    # 4 all bank/action/fold complete: each policy has a row per bank
    by_pid = defaultdict(dict)
    for r in contrib:
        by_pid[r["policy_id"]][r["bank_id"]] = r
    ch["04_all_bank_action_fold_complete"] = all(
        set(by_pid[p]) == set(banks) for p in pids) and len(banks) == 720

    # 5 OOF test exclusion (replay reproduces Vhat) 6 deployable-info-only
    me, mse, npred, nb = FC.replay_vhat_fixture(n_banks=120)
    ch["05_oof_test_exclusion_replay"] = me < 1e-9 and mse < 1e-9
    bundle = FC.load_json(FC.ART / "k_selector_oof_policy_manifest.json")
    feats = list(bundle["obs_features"]) + list(bundle["belief_features"])
    ch["06_deployable_information_only"] = not any(
        t in f.lower() for f in feats for t in ("oracle", "true_coord", "future", "eval", "actual_value", "label_p"))

    # 7 K_base provenance correct 8 externally-frozen vs learned not confused
    ch["07_kbase_provenance_outer_fold_learned"] = run_man.get("K_base_provenance") == "OUTER_FOLD_LEARNED"
    prov = _rd(OUT / "raw" / "fold_baseline_provenance.csv")
    learned = [r for r in prov if r["provenance"] == "OUTER_FOLD_LEARNED"]
    desc = [r for r in prov if "DESCRIPTIVE" in r["provenance"]]
    ch["08_fold_learned_and_descriptive_not_conflated"] = (
        len(learned) == len(Kbase) and len(desc) == 1
        and all(int(r["n_train"]) < 720 for r in learned) and int(desc[0]["n_train"]) == 720)

    # 9 every lambda uses identical Vhat/SE/cost info: recompute predicted_delta & value from frozen
    bad9 = 0
    for r in contrib:
        b = r["bank_id"]; kb = Kbase[fold_of[b]]; ch_k = int(r["chosen_K"])
        if abs(_f(r["Vhat_base"]) - Vhat[b][kb]) > 1e-9 or abs(_f(r["Vhat_chosen"]) - Vhat[b][ch_k]) > 1e-9:
            bad9 += 1
        if abs(_f(r["actual_value_base"]) - V[b][kb]) > 1e-9 or abs(_f(r["actual_value_chosen"]) - V[b][ch_k]) > 1e-9:
            bad9 += 1
    ch["09_identical_vhat_se_cost_across_lambda"] = bad9 == 0

    # 10 lambda grid matches freeze manifest 11 no extra lambda
    pf = FC.load_json(FC.PLAN_FREEZE)
    grid_pids = [g["policy_id"] for g in pf["lambda_grid"]]
    ch["10_lambda_grid_matches_freeze"] = grid_pids == pids
    ch["11_no_extra_lambda"] = set(by_pid) == set(pids)

    # 12 switch rate non-increasing in lambda (locate violation)
    sr = {}
    for p in pids:
        sr[p] = sum(1 for b in banks if int(by_pid[p][b]["switched"])) / len(banks)
    ordered = sorted(grid, key=lambda g: g["lambda"])
    viol12 = []
    for i in range(1, len(ordered)):
        a = ordered[i - 1]["policy_id"]; b = ordered[i]["policy_id"]
        if sr[b] > sr[a] + 1e-12:
            viol12.append((a, b, sr[a], sr[b]))
    ch["12_switch_rate_monotone_nonincreasing"] = not viol12

    # 13 greedy not subject to SE degeneracy fallback 14 gated SE degeneracy -> fallback
    greedy_degen = sum(1 for b in banks if int(by_pid["greedy"][b]["degenerate_se_fallback"]))
    ch["13_greedy_no_se_degeneracy_fallback"] = greedy_degen == 0
    # simulate a degenerate SE and confirm gated_choice falls back to K_base
    fb, sw, dg, reason, *_ = FC.gated_choice({0: 0.5, 1: 0.6, 2: 0.9}, K_base=1, lam=0.5,
                                             se_of_K={0: 0.0, 1: float("nan"), 2: 0.0}, epsilon_se=1e-9,
                                             min_support=8, support_of_K={0: 500, 1: 0, 2: 500})
    ch["14_gated_se_degeneracy_forces_fallback"] = (fb == 1 and not sw and dg)

    # 15 CRN paired gain reconstructable 16 actual value reconstruction identity
    bad15 = 0
    for r in contrib[:2000]:
        b = r["bank_id"]; kb = Kbase[fold_of[b]]; ck = int(r["chosen_K"])
        if abs(_f(r["paired_realized_gain_operational"]) - (V[b][ck] - V[b][kb])) > 1e-9:
            bad15 += 1
    ch["15_crn_paired_gain_reconstructable"] = bad15 == 0
    ok_rec, e0, e2, nrec = FC.reconstruct_check_actual_value(tol=1e-9)
    ch["16_actual_value_reconstruction_identity"] = ok_rec

    # 17 operational/lifecycle cost identity 18 shared cost not double counted
    bad17 = 0
    for r in contrib[:2000]:
        if abs((_f(r["V_op_chosen"]) - shared) - _f(r["V_life_chosen"])) > 1e-9:
            bad17 += 1
        if abs(_f(r["paired_realized_gain_lifecycle"]) - _f(r["paired_realized_gain_operational"])) > 1e-12:
            bad17 += 1
    ch["17_operational_lifecycle_cost_identity"] = bad17 == 0
    recon = _rd(OUT / "summaries" / "07_operational_lifecycle_reconciliation.csv")
    ch["18_shared_cost_not_double_counted"] = all(r["contrast_scale_invariant"] == "True" for r in recon)

    # 19 legacy selector replay explained (0 mismatch) 20 bootstrap unit is bank/cell
    legacy = _rd(OUT / "raw" / "legacy_selector_replay.csv")
    ch["19_legacy_replay_reproduced"] = (len(legacy) == 720
                                         and sum(1 for r in legacy if r["match"] == "True") == 720)
    fam = _rd(OUT / "raw" / "frontier_bootstrap_family_manifest.csv")
    plan_hashes = set(r["resample_plan_hash"] for r in fam)
    bman = _rd(FC.RAW / "primary_bootstrap_plan_manifest.csv")
    ch["20_bootstrap_unit_bank_cell_stratified"] = (
        plan_hashes == {bman[0]["resample_plan_hash"]}
        and all(str(r["seed"]) == str(bman[0]["seed"]) for r in fam))

    # 21 all family members share one resample plan 22 family complete non-empty
    ch["21_unified_resample_plan_all_members"] = len(plan_hashes) == 1
    members_expected = {(g["policy_id"], sc) for g in grid for sc in ("operational", "lifecycle")}
    members_have = {(r["policy_id"], r["cost_scale"]) for r in fam}
    ch["22_simultaneous_family_complete_nonempty"] = members_have == members_expected and len(members_have) == 12

    # 23 no field that SELECTS/RECOMMENDS a best lambda (the governance flag selects_best_lambda:false
    # is the correct DECLARATION that we do not; the legacy per-fold provenance field selected_lambda
    # in raw/ belongs to the frozen D2 selector, not a Stage-1 choice).
    import re
    blob = json.dumps(run_man) + json.dumps(FC.load_json(OUT / "reports" / "stage1_reduction.json"))
    for p in (OUT / "summaries").glob("*.csv"):
        blob += p.read_text()
    # banned as an emitted KEY/COLUMN choosing a lambda, with word boundary so selects_best_lambda and
    # sup_lambda_mean_delta_op do not match
    banned_re = re.compile(r'(?<![a-z_])(recommended_lambda|optimal_lambda|best_lambda|winner|'
                           r'chosen_lambda|selected_best_lambda)(?![a-z_])')
    ch["23_no_selected_recommended_optimal_lambda"] = (
        banned_re.search(blob) is None and run_man.get("selects_best_lambda") is False)

    # 24 run_role correct 25 confirmatory/evidence flags false 26 no READY/SUPPORT markers
    ch["24_run_role_correct"] = run_man.get("run_role") == "DESCRIPTIVE_EXPLORATORY_RISK_RETURN_FRONTIER"
    ch["25_confirmatory_and_evidence_flags_false"] = (
        run_man.get("confirmatory") is False and run_man.get("scientific_evidence_eligible") is False
        and run_man.get("selects_best_lambda") is False and run_man.get("author_signed") is False)
    allblob = blob + (OUT / "reports" / "STAGE1_INTERPRETATION.md").read_text()
    ch["26_no_ready_or_support_primary_marker"] = not any(
        t in allblob for t in ("READY_TO_CONFIRM", "SUPPORT_PRIMARY", "READY_TO_RUN"))

    # 27 all numeric finite (no NaN/inf) in summaries + contributions
    nonfinite = 0
    for p in list((OUT / "summaries").glob("*.csv")) + [OUT / "raw" / "frontier_bank_contributions.csv"]:
        for r in _rd(p):
            for v in r.values():
                fv = _f(v)
                if fv is not None and (fv != fv or fv in (float("inf"), float("-inf"))):
                    nonfinite += 1
    ch["27_all_numeric_finite"] = nonfinite == 0

    # 28 source/protocol/config/code hashes recorded in manifest
    ch["28_hashes_recorded_in_manifest"] = bool(
        run_man.get("code_hashes") and run_man.get("config_sha256") and run_man.get("plan_freeze_sha256")
        and run_man.get("pre_and_post_source_tree_sha256") == src_hash)

    # 29 deterministic rerun: recompute the frontier point estimates and compare
    ch["29_deterministic_rerun"] = _recompute_matches(contrib, OUT, V, Vhat, fold_of, Kbase, banks, grid, shared)

    # 30 original D2 validator still PASS + D1 37/37
    ch["30_original_d2_validator_and_D1_intact"] = _d2_and_d1_intact(fm)

    failed = [k for k, v in ch.items() if not v]
    status = "STAGE1_FRONTIER_VALIDATION_PASS" if not failed else "STAGE1_FRONTIER_VALIDATION_FAILED"
    res = {"schema": "D2_V4_SELECTOR_FRONTIER_STAGE1_VALIDATION_V1", "status": status,
           "n_checks": len(ch), "n_failed": len(failed), "failed": failed, "checks": ch,
           "switch_rate_violations": viol12,
           "run_role": "DESCRIPTIVE_EXPLORATORY_RISK_RETURN_FRONTIER", "confirmatory": False}
    (OUT / "reports").mkdir(parents=True, exist_ok=True)
    (OUT / "reports" / "frontier_validation.json").write_text(json.dumps(res, indent=2))
    return res


def _recompute_matches(contrib, OUT, V, Vhat, fold_of, Kbase, banks, grid, shared, tol=1e-9):
    """Recompute each policy's mean operational delta and compare to summary 01."""
    cfg = FC.stage1_config()
    eps = cfg["epsilon_se"]; min_sup = cfg["min_calibration_support"]; ttol = cfg["tie_tolerance"]
    se_tab = {}
    for f in sorted(set(fold_of.values())):
        kb = Kbase[f]
        for k in K:
            if k != kb:
                se_tab[(f, k)] = FC.paired_contrast_se(k, kb, f, V, Vhat, fold_of)
    fr = {(r["policy_id"], r["cost_scale"]): r
          for r in FC.read_csv(OUT / "summaries" / "01_selector_aggressiveness_frontier.csv")}
    for g in grid:
        pid = g["policy_id"]; lam = float(g["lambda"]); gated = bool(g["gated"])
        tot = 0.0
        for b in banks:
            f = fold_of[b]; kb = Kbase[f]
            if not gated:
                chosen, _ = FC.greedy_choice(Vhat[b], kb, ttol)
            else:
                se_of = {k: (se_tab[(f, k)][0] if k != kb else float("nan")) for k in K}
                sup_of = {k: (se_tab[(f, k)][1] if k != kb else 0) for k in K}
                chosen, *_ = FC.gated_choice(Vhat[b], kb, lam, se_of, eps, min_sup, sup_of, ttol)
            tot += V[b][chosen] - V[b][kb]
        mean = tot / len(banks)
        if abs(mean - float(fr[(pid, "operational")]["mean_delta"])) > tol:
            return False
    return True


def _d2_and_d1_intact(fm):
    # D1 37/37 from immutability manifest
    man = FC.ROOT / "governance" / "d1_immutability" / "d1_manifest.sha256"
    if not man.is_file():
        return False
    total = ok = 0
    for line in man.read_text().splitlines():
        if not line.strip():
            continue
        total += 1
        h, rel = line.split("  ", 1)
        p = FC.ROOT / rel.strip()
        if p.is_file() and FC.sha256_file(p) == h:
            ok += 1
    # D2 reducer/validator hashes still match the freeze record
    sh = fm["separated_hashes"]
    d2_ok = (FC.sha256_file(FC.ROOT / "src/opal/reduce_d2.py") == sh["corrected_reducer"]
             and FC.sha256_file(FC.ROOT / "src/opal/validate_d2.py") == sh["corrected_validator"])
    return ok == total == 37 and d2_ok


def main():
    res = run()
    print(json.dumps({"status": res["status"], "n_checks": res["n_checks"],
                      "n_failed": res["n_failed"], "failed": res["failed"]}, indent=2))
    return 0 if res["status"].endswith("PASS") else 1


if __name__ == "__main__":
    raise SystemExit(main())
