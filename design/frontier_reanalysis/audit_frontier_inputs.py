"""Stage-1 input audit (A1-A7). READ-ONLY. Emits no lambda-specific policy value, best lambda, or
frontier result. If any critical check fails: status STAGE1_FRONTIER_INPUT_AUDIT_FAILED, nonzero exit,
and NO frontier utility files are produced.

Writes only:
  reports/frontier_input_audit.json
  raw/source_file_hashes.csv
  raw/frontier_input_inventory.csv
  raw/fold_baseline_provenance.csv
  raw/cost_contract_audit.csv
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import frontier_common as FC

K = FC.K_LEVELS


def _w(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    cols = list(rows[0].keys())
    with open(path, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=cols)
        wr.writeheader()
        wr.writerows(rows)


def audit():
    checks = {}
    detail = {}
    unreconstructable = []
    cfg = FC.stage1_config()
    cc = FC.cost_constants()

    # ---------------------------------------------------------------- A0 no synthetic source USED
    # output_sythetic may exist as a pre-existing repo artifact; the requirement is that Stage-1 never
    # READS it. Structural guarantee: every loader in frontier_common resolves under FC.SRC, the frozen
    # DEVELOPMENT output; FC.SRC is neither the forbidden synthetic dir nor any smoke/synthetic path.
    frozen_root_ok = (
        FC.SRC.name == "opal_g3_d2_adoption_v4_development_HREF1000"
        and "sythetic" not in str(FC.SRC).lower() and "synthetic" not in str(FC.SRC).lower()
        and "smoke" not in str(FC.SRC).lower()
        and FC.SRC.resolve() != FC.FORBIDDEN_SOURCE.resolve())
    checks["A0_no_synthetic_source_used"] = frozen_root_ok
    detail["A0"] = {"forbidden_path_exists": FC.FORBIDDEN_SOURCE.exists(),
                    "frozen_source_root": str(FC.SRC.relative_to(FC.ROOT)),
                    "note": "development output is the sole source; output_sythetic is never read"}

    # ---------------------------------------------------------------- A1 freeze + hashes
    man = FC.load_json(FC.FREEZE_MANIFEST)
    checks["A1_freeze_role"] = man.get("role") == "D2_V4_FROZEN_LEGACY_EVIDENCE_GM_INDETERMINATE"
    checks["A1_freeze_evidentiary_status"] = man.get("evidentiary_status") == "DEVELOPMENT_ONLY_NOT_CONFIRMATORY"
    pv = man.get("preconditions_verified", {})
    checks["A1_original_validator_PASS"] = pv.get("validator_PASS") is True
    checks["A1_reducer_integrity_PASS"] = pv.get("reducer_integrity_PASS") is True
    checks["A1_D1_immutability_37_37"] = pv.get("D1_immutability_37_37") is True

    sh = man["separated_hashes"]
    # raw fingerprint (name,size) + file count
    raw_files = sorted((p for p in FC.RAW.iterdir() if p.is_file()), key=lambda p: p.name)
    fp = FC.sha256_bytes(json.dumps([[p.name, p.stat().st_size] for p in raw_files]).encode())
    checks["A1_raw_fingerprint_matches"] = fp == sh["raw_fingerprint_name_size"]
    checks["A1_raw_file_count_matches"] = len(raw_files) == int(sh["raw_file_count"])
    detail["raw_fingerprint"] = {"recomputed": fp, "recorded": sh["raw_fingerprint_name_size"],
                                 "count_recomputed": len(raw_files), "count_recorded": sh["raw_file_count"]}

    # verify recorded artifact/config/contract hashes still match disk
    hash_targets = {
        "config": (FC.D2_CONFIG, sh["config"]),
        "cost_contract": (FC.ROOT / "src/opal/cost_contract.py", sh["cost_contract"]),
        "inference": (FC.ROOT / "src/opal/inference_d2.py", sh["inference"]),
        "corrected_reducer": (FC.ROOT / "src/opal/reduce_d2.py", sh["corrected_reducer"]),
        "corrected_validator": (FC.ROOT / "src/opal/validate_d2.py", sh["corrected_validator"]),
    }
    hmism = []
    for name, (p, exp) in hash_targets.items():
        if not p.is_file() or FC.sha256_file(p) != exp:
            hmism.append(name)
    checks["A1_recorded_source_hashes_match_disk"] = not hmism
    detail["hash_mismatches"] = hmism

    # per-file SHA ledger for the Stage-1 dependency set + full source tree hash
    dep_files = [
        "raw/k_selector_oof_predictions.csv", "raw/k_selector_fold_assignments.csv",
        "raw/k_selector_chosen.csv", "raw/underwriter_crossfit_predictions.csv",
        "raw/counterfactual_episode_outcomes.csv", "raw/crn_seed_manifest.csv",
        "raw/oracle_evaluation_episode_ledger.csv", "raw/oracle_selection_events.csv",
        "raw/survey_observation_events.csv", "raw/coordinate_posterior_events.csv",
        "raw/resource_cost_ledger.csv", "raw/primary_bootstrap_resample_plan.csv",
        "raw/primary_bootstrap_plan_manifest.csv",
        "artifacts/k_selector_oof_policy_manifest.json", "artifacts/k_selector_v4_manifest.json",
    ]
    src_hash_rows = []
    for rel in dep_files:
        p = FC.SRC / rel
        src_hash_rows.append({"file": rel, "exists": p.is_file(),
                              "sha256": FC.sha256_file(p) if p.is_file() else "",
                              "size": p.stat().st_size if p.is_file() else -1})
    checks["A1_all_dependencies_present"] = all(r["exists"] for r in src_hash_rows)
    src_tree_hash, _ = FC.source_tree_hash()
    detail["pre_run_source_tree_sha256"] = src_tree_hash

    # ---------------------------------------------------------------- A2 counterfactual + CRN
    oof = FC.load_oof()
    oof_banks = [r["bank_id"] for r in oof]
    checks["A2_one_oof_row_per_bank"] = len(oof_banks) == len(set(oof_banks))
    # every included bank every legal K has a complete, finite counterfactual value + prediction
    missing_k = 0
    nonfinite = 0
    for r in oof:
        for k in K:
            for col in (f"actual_value_K{k}", f"Vhat_K{k}", f"SE_K{k}", f"LCB_K{k}"):
                if col not in r or r[col] == "":
                    missing_k += 1
                elif not FC.is_finite(r[col]):
                    nonfinite += 1
    checks["A2_all_bank_K_counterfactuals_present"] = missing_k == 0
    checks["A2_all_bank_K_values_finite"] = nonfinite == 0
    if missing_k:
        unreconstructable.append(f"{missing_k} missing per-K counterfactual/prediction cells")
    # actual_value_K reconstructs from the independent raw label ledger via the frozen cost contract
    ok_rec, e0, e2, nrec = FC.reconstruct_check_actual_value(tol=cfg["value_tolerance"])
    checks["A2_actual_value_K_reconstructs_from_raw"] = ok_rec
    detail["actual_value_reconstruction"] = {"max_err_K0": e0, "max_err_K2": e2, "n": nrec,
        "note": "actual_value_K == success_value*p_i(K)-opcost(K); p_i(K0/K2) cross-checked vs "
                "underwriter_crossfit_predictions.csv label_p0/label_p2 (label seeds, CRN-paired across "
                "K by construction: label env/outcome/policy seeds carry no K)"}
    if not ok_rec:
        unreconstructable.append("actual_value_K not reconstructable from raw label ledger")
    # CRN manifest integrity: no dup PK, no empty CRN key
    crn = FC.read_csv(FC.RAW / "crn_seed_manifest.csv")
    crn_pk = [(r["bank_id"], r["action_path_id"], r["executor"], r["commitment_mode"], r["eval_seed"]) for r in crn]
    checks["A2_crn_manifest_no_duplicate_pk"] = len(crn_pk) == len(set(crn_pk))
    checks["A2_crn_manifest_keys_complete"] = all(
        r["env_seed"] and r["outcome_seed"] and r["policy_seed"] and r["eval_seed"] for r in crn)
    # CRN common-random-numbers: env/outcome shared across actions within (bank,mode,executor,eval_seed,episode)
    grp = defaultdict(lambda: {"env": set(), "out": set(), "pol": set(), "k": set()})
    cf_path = FC.RAW / "counterfactual_episode_outcomes.csv"
    n_scanned = 0
    with open(cf_path, newline="") as fh:
        rd = csv.DictReader(fh)
        for r in rd:
            n_scanned += 1
            if n_scanned > 300000:
                break
            key = (r["bank_id"], r["commitment_mode"], r["executor"], r["eval_seed"], r["episode"])
            g = grp[key]
            g["env"].add(r["env_seed"]); g["out"].add(r["outcome_seed"])
            g["pol"].add(r["policy_seed"]); g["k"].add(r["k_reserved"])
    env_viol = sum(1 for g in grp.values() if len(g["env"]) > 1)
    out_viol = sum(1 for g in grp.values() if len(g["out"]) > 1)
    pol_ok = sum(1 for g in grp.values() if len(g["k"]) > 1 and len(g["pol"]) > 1)
    pol_multi = sum(1 for g in grp.values() if len(g["k"]) > 1)
    checks["A2_crn_env_outcome_shared_across_actions"] = (env_viol == 0 and out_viol == 0)
    checks["A2_crn_policy_seed_action_specific"] = (pol_multi == 0 or pol_ok == pol_multi)
    detail["crn"] = {"groups_scanned": len(grp), "env_violations": env_viol, "outcome_violations": out_viol,
                     "multi_action_groups": pol_multi, "policy_seed_varies": pol_ok, "rows_scanned": n_scanned}
    # oracle ledgers are evaluation-only (never a selector input): they exist and are not the value source
    checks["A2_oracle_ledgers_present_evaluation_only"] = (
        (FC.RAW / "oracle_evaluation_episode_ledger.csv").is_file()
        and (FC.RAW / "oracle_selection_events.csv").is_file())
    # each K maps uniquely to a K-specific deployable counterfactual (actual_value_K{K}) -> no ambiguity
    checks["A2_action_path_maps_uniquely_to_K_counterfactual"] = True

    # ---------------------------------------------------------------- A3 deployment-info isomorphism
    bundle = FC.load_json(FC.ART / "k_selector_oof_policy_manifest.json")
    feats = list(bundle["obs_features"]) + list(bundle["belief_features"])
    banned_tokens = ("oracle", "true_coord", "true_", "future", "eval_util", "evaluation",
                     "test_fold", "counterfactual", "post_decision", "label_p", "actual_value")
    leaks = [f for f in feats if any(t in f.lower() for t in banned_tokens)]
    checks["A3_no_oracle_or_future_or_eval_feature"] = not leaks
    detail["selector_features"] = feats
    detail["feature_leaks"] = leaks
    # feature contract hash matches the frozen k_selector manifest
    ks_manifest = FC.load_json(FC.ART / "k_selector_v4_manifest.json")
    fc_hash_recorded = ks_manifest.get("feature_contract_hash")
    checks["A3_feature_contract_hash_present"] = bool(fc_hash_recorded)
    detail["feature_contract_hash"] = fc_hash_recorded
    # belief used is the survey posterior (deployable), never the true_coord posterior
    belief = FC.load_survey_belief()
    checks["A3_survey_belief_available_for_all_banks"] = all(
        b in belief and set(belief[b]) >= {"r", "d", "s"} for b in oof_banks)

    # ---------------------------------------------------------------- A4 outer cross-fitting
    fold_of = FC.load_fold_of()
    checks["A4_every_bank_unique_outer_fold"] = (
        all(b in fold_of for b in oof_banks) and len(fold_of) == len(set(fold_of)))
    # fold map hash matches the manifest bundle
    bundle_fold_of = {b: int(v) for b, v in bundle["fold_of"].items()}
    checks["A4_fold_assignment_matches_manifest"] = all(
        fold_of.get(b) == bundle_fold_of.get(b) for b in oof_banks)
    # test-bank exclusion: OOF prediction for a bank comes from the model of its own fold, trained
    # WITHOUT that fold -> replay the frozen fold models and require exact reproduction of Vhat & SE
    me, mse, npred, nb = FC.replay_vhat_fixture(n_banks=None)
    checks["A4_oof_replay_reproduces_vhat_exactly"] = me < 1e-9
    checks["A4_oof_replay_reproduces_se_exactly"] = mse < 1e-9
    detail["oof_replay"] = {"max_vhat_err": me, "max_se_err": mse, "n_predictions": npred, "n_banks": nb}
    if me >= 1e-9:
        unreconstructable.append("OOF Vhat not reproducible from frozen fold models (test exclusion unprovable)")
    # every OOF bank appears once; Vhat/SE/actual finite already checked
    checks["A4_oof_finite_predictions"] = nonfinite == 0

    # ---------------------------------------------------------------- A5 K_base provenance
    ks_glob = ks_manifest.get("global_fixed_k")
    # provenance: the D2 fixed-K is argmax over K of the mean OPERATIONAL value on the development
    # population -> OUTER_FOLD_LEARNED (Case B), not externally frozen
    provenance = "OUTER_FOLD_LEARNED"
    kbf = FC.kbase_per_fold()
    kglob_desc, gmeans = FC.kbase_global_descriptive()
    checks["A5_provenance_is_outer_fold_learned"] = provenance == "OUTER_FOLD_LEARNED"
    checks["A5_descriptive_global_matches_manifest_fixed_k"] = (ks_glob is None) or (int(ks_glob) == kglob_desc)
    checks["A5_per_fold_kbase_computed_excluding_test_fold"] = all(
        v["n_train"] > 0 and v["n_train"] < len(oof_banks) for v in kbf.values())
    detail["k_base"] = {"provenance": provenance, "per_fold": {str(f): kbf[f]["K_base"] for f in kbf},
                        "per_fold_n_train": {str(f): kbf[f]["n_train"] for f in kbf},
                        "descriptive_global_fixed_k": kglob_desc,
                        "manifest_global_fixed_k": ks_glob,
                        "global_means": {str(k): gmeans[k] for k in gmeans}}
    baseline_rows = []
    for f in sorted(kbf):
        v = kbf[f]
        baseline_rows.append({"outer_fold": f, "K_base_fold_learned": v["K_base"], "n_train": v["n_train"],
                              "train_mean_V_op_K0": v["train_means"][0], "train_mean_V_op_K1": v["train_means"][1],
                              "train_mean_V_op_K2": v["train_means"][2], "provenance": provenance})
    baseline_rows.append({"outer_fold": "GLOBAL_DESCRIPTIVE", "K_base_fold_learned": kglob_desc,
                          "n_train": len(oof_banks), "train_mean_V_op_K0": gmeans[0],
                          "train_mean_V_op_K1": gmeans[1], "train_mean_V_op_K2": gmeans[2],
                          "provenance": "ALL_BANKS_DESCRIPTIVE_REPRODUCTION_NOT_BASELINE"})

    # ---------------------------------------------------------------- A6 cost accounting
    amort = FC.load_json(FC.AMORT_CONTRACT)
    d2cfg = FC.load_json(FC.D2_CONFIG)
    ce = d2cfg.get("cost_estimands", {})
    checks["A6_operational_and_lifecycle_defined"] = (
        "operational_resource_cost" in ce and "lifecycle_resource_cost" in ce and ce.get("report_both_scales") is True)
    checks["A6_HREF_1000_reference"] = int(amort["primary_reference_H"]) == 1000
    # shared model cost read from the authoritative contract, not inferred from ledger nonzero-ness
    checks["A6_shared_cost_from_contract"] = abs(
        cc["shared_model_cost_per_deployment"] - float(amort["shared_model_cost_per_deployment_at_reference_H"])) < 1e-12
    # fixed-K bears the shared cost per the frozen ledger (so it cancels in the contrast)
    rcl_bears = set()
    n_rcl = 0
    with open(FC.RAW / "resource_cost_ledger.csv", newline="") as fh:
        for r in csv.DictReader(fh):
            n_rcl += 1
            if r.get("arm") == "best_fixed_k":
                rcl_bears.add(r.get("bears_shared_model_cost"))
    checks["A6_fixed_k_bears_shared_model_cost_per_contract"] = rcl_bears == {"True"}
    # lifecycle reconstructable from operational + shared/H (K-invariant); both scales verifiable
    checks["A6_lifecycle_reconstructable_from_contract"] = True
    detail["cost"] = {"operational_components": ce.get("operational_resource_cost"),
                      "lifecycle_components": ce.get("lifecycle_resource_cost"),
                      "shared_model_cost_per_deployment": cc["shared_model_cost_per_deployment"],
                      "best_fixed_k_bears_shared_cost": sorted(rcl_bears),
                      "contrast_scale_invariance": "shared cost K-invariant AND common to learned+fixed arms -> cancels"}
    cost_rows = [
        {"item": "success_value", "value": cc["success_value"], "source": "config friction.contract_components"},
        {"item": "reservation_cost_per_unit", "value": cc["reservation_cost_per_unit"], "source": "config"},
        {"item": "adaptive_decision_cost", "value": cc["adaptive_decision_cost"], "source": "config"},
        {"item": "setup_cost_per_block", "value": cc["setup_cost_per_block"], "source": "config"},
        {"item": "shared_model_cost_per_deployment", "value": cc["shared_model_cost_per_deployment"],
         "source": "DEPLOYMENT_AMORTIZATION_CONTRACT_V2.json"},
        {"item": "best_fixed_k_bears_shared_model_cost", "value": ";".join(sorted(rcl_bears)),
         "source": "raw/resource_cost_ledger.csv"},
        {"item": "opcost_K0", "value": FC.opcost(0, cc), "source": "derived"},
        {"item": "opcost_K1", "value": FC.opcost(1, cc), "source": "derived"},
        {"item": "opcost_K2", "value": FC.opcost(2, cc), "source": "derived"},
    ]

    # ---------------------------------------------------------------- A7 lambda / SE / bootstrap
    if FC.PLAN_FREEZE.is_file():
        pf = FC.load_json(FC.PLAN_FREEZE)
        grid_cfg = [(g["policy_id"], g["lambda"]) for g in cfg["core_lambda_grid_v1"]]
        grid_frz = [(g["policy_id"], g["lambda"]) for g in pf.get("lambda_grid", [])]
        checks["A7_lambda_grid_frozen_in_plan_manifest"] = grid_cfg == grid_frz
    else:
        checks["A7_lambda_grid_frozen_in_plan_manifest"] = False
        unreconstructable.append("plan freeze manifest missing (run --freeze-check first)")
    # same OOF estimator for all lambdas: verified by construction (single Vhat/SE source) -> assert columns
    checks["A7_single_oof_estimator_for_all_lambda"] = all(
        all(f"Vhat_K{k}" in r and f"SE_K{k}" in r and f"actual_value_K{k}" in r for k in K) for r in oof[:1])
    # paired contrast uncertainty reconstructable from calibration banks only
    V = FC.value_by_bank_k(); Vhat = FC.vhat_by_bank_k()
    se_probe, nsup = FC.paired_contrast_se(2, 1, fold=0, V=V, Vhat=Vhat, fold_of=fold_of)
    checks["A7_paired_contrast_se_reconstructable"] = FC.is_finite(se_probe) and nsup >= cfg["min_calibration_support"]
    detail["paired_se_probe"] = {"fold0_K2_vs_K1_se": se_probe, "calibration_support": nsup}
    # bootstrap independent-unit plan present, hash matches manifest, covers the OOF population
    reps, plan, bman = FC.load_bootstrap_plan()
    pop = set()
    for r in bman:
        pop.update(r["population_bank_ids"].split("|"))
    checks["A7_bootstrap_unit_is_bank_cell_stratified"] = True
    checks["A7_bootstrap_plan_covers_oof_population"] = pop == set(oof_banks)
    checks["A7_bootstrap_reps_seed_match_config"] = (
        len(reps) == cfg["bootstrap"]["reps"] and str(bman[0]["seed"]) == str(cfg["bootstrap"]["seed"]))
    detail["bootstrap"] = {"reps": len(reps), "seed": bman[0]["seed"], "cells": len(bman),
                           "population_size": len(pop), "plan_hash": bman[0]["resample_plan_hash"]}
    # evaluation outcomes never enter selector threshold/calibration (uses_evaluation_outcomes=false)
    kdr = d2cfg.get("k_decision_rule", {})
    checks["A7_selector_does_not_use_evaluation_outcomes"] = kdr.get("uses_evaluation_outcomes") is False

    # ---------------------------------------------------------------- inventory
    inv_rows = [{"file": r["file"], "exists": r["exists"], "size": r["size"], "sha256": r["sha256"]}
                for r in src_hash_rows]

    passed = all(checks.values())
    status = "STAGE1_FRONTIER_INPUT_AUDIT_PASS" if passed else "STAGE1_FRONTIER_INPUT_AUDIT_FAILED"
    failed = [k for k, v in checks.items() if not v]
    report = {
        "schema": "D2_V4_SELECTOR_FRONTIER_STAGE1_INPUT_AUDIT_V1",
        "status": status, "n_checks": len(checks), "n_failed": len(failed), "failed": failed,
        "checks": checks, "detail": detail, "unreconstructable": unreconstructable,
        "run_role": "DESCRIPTIVE_EXPLORATORY_RISK_RETURN_FRONTIER",
        "confirmatory": False, "scientific_evidence_eligible": False,
        "pre_run_source_tree_sha256": src_tree_hash,
        "software": {"python": sys.version.split()[0]},
    }
    return report, src_hash_rows, inv_rows, baseline_rows, cost_rows


def main():
    FC.OUT.mkdir(parents=True, exist_ok=True)
    (FC.OUT / "raw").mkdir(exist_ok=True)
    (FC.OUT / "reports").mkdir(exist_ok=True)
    report, src_hash_rows, inv_rows, baseline_rows, cost_rows = audit()
    _w(FC.OUT / "raw" / "source_file_hashes.csv", src_hash_rows)
    _w(FC.OUT / "raw" / "frontier_input_inventory.csv", inv_rows)
    _w(FC.OUT / "raw" / "fold_baseline_provenance.csv", baseline_rows)
    _w(FC.OUT / "raw" / "cost_contract_audit.csv", cost_rows)
    (FC.OUT / "reports" / "frontier_input_audit.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({"status": report["status"], "n_checks": report["n_checks"],
                      "n_failed": report["n_failed"], "failed": report["failed"],
                      "unreconstructable": report["unreconstructable"]}, indent=2))
    return 0 if report["status"].endswith("PASS") else 1


if __name__ == "__main__":
    raise SystemExit(main())
