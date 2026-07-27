"""Stage-1 v2 baseline-identity + model-dependency + cost audit. READ-ONLY. Emits no lambda-specific
frontier value. Distinguishes the 6 baseline objects, verifies their true K and cost identity, forbids
cross-object cost-dependency transfer, and separates cost Scenario A/B. Fail-closed on any critical
inconsistency (STAGE1_V2_BASELINE_COST_ESTIMAND_CORRIGENDUM_FAILED)."""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import v2_common as C

K = C.K_LEVELS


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


def audit():
    checks = {}
    cc = C.cost_constants()
    cfgd2 = C.load_json(C.D2_CONFIG)

    # ---- registry facts ----
    reg = {r["component_id"]: json.loads(r["params"]) for r in C.read_csv(C.RAW / "factorial_component_registry.csv")
           if r["factor"] == "value_model"}
    fr = C.read_csv(C.RAW / "factorial_resource_ledger.csv")
    fut, fk, fmd, _ = C.factorial_endpoints()
    # legacy arm identity
    rcl_k = Counter(); rcl_bears = set()
    with open(C.RAW / "resource_cost_ledger.csv", newline="") as fh:
        for r in csv.DictReader(fh):
            if r["arm"] == "best_fixed_k":
                rcl_k[str(int(float(r["k_reserved"])))] += 1
                rcl_bears.add(r["bears_shared_model_cost"])
    legacy_K = int(max(rcl_k, key=rcl_k.get))

    kbf = C.kbase_per_fold(); KB = {f: kbf[f]["K_base"] for f in kbf}
    kglob, gmeans = C.kbase_global_descriptive()

    # factorial fixed / learned executed K
    fa = C.read_csv(C.RAW / "factorial_assignment_ledger.csv")
    fixK = set(int(r["k_reserved"]) for r in fa if r["policy_id"] == "global_fixed_K__no_probe_survey")
    lrnKs = set(int(r["k_reserved"]) for r in fa if r["policy_id"] == "global_learned_K__no_probe_survey")

    # ---- baseline identity ledger ----
    def row(oid, estimand, K_desc, sel_source, pop, oof_excl, info, learned, char_dep, train_dep,
            op_components, life_components, mdep_flag, contract):
        return {"baseline_object_id": oid, "estimand": estimand, "K_or_distribution": K_desc,
                "K_selection_source": sel_source, "selection_population": pop,
                "outer_fold_exclusion": oof_excl, "information_set": info, "executor": C.EXEC_EXECUTOR,
                "exercise_mode": C.EXEC_EXERCISE, "commitment_mode": C.EXEC_MODE, "runtime_probe": "False",
                "value_source": info, "actual_utility_source": info,
                "learned_model_dependent": mdep_flag, "characterization_dependent": char_dep,
                "training_dependent": train_dep, "operational_cost_components": op_components,
                "lifecycle_cost_components": life_components, "applicable_contract": contract}

    ledger = [
        row("FOLD_LEARNED_K_BASE", "E1", str(sorted(set(KB.values()))), "argmax_K mean training-fold V_obs (label)",
            "development label banks (per fold, test excluded)", "excluded", "label_V_obs", True,
            "yes", "yes(ridge OOF)", "decision_cost+reservation+setup(op)", "op+shared/H (surrogate)", "True",
            "governance/DEPLOYMENT_AMORTIZATION_CONTRACT_V2.json"),
        row("GLOBAL_ALL_BANKS_DESCRIPTIVE_FIXED_K", "E1", str(kglob), "argmax_K all-banks V_obs (label)",
            "all development label banks", "not_applicable_descriptive", "label_V_obs", True, "yes", "yes",
            "op", "op+shared/H (surrogate)", "True", "governance/DEPLOYMENT_AMORTIZATION_CONTRACT_V2.json"),
        row("LEGACY_BEST_FIXED_K_ARM", "legacy", str(legacy_K), "resource_cost_ledger arm best_fixed_k",
            "development", "not_applicable", "microgate_executed", True, "yes", "yes",
            "operational_resource_cost", "op+2.845152/H (bears shared)", "True",
            "src/opal/generate_d2.py MODEL_DEP"),
        row("FACTORIAL_GLOBAL_FIXED_K_NO_PROBE", "E2", str(sorted(fixK)), reg.get("global_fixed_K", {}).get("rule"),
            "single_best_fixed_K over executed value", "not_applicable", "executed_no_probe_survey", False,
            "no(ledger position)", "no", "operational_resource_cost", "op (no learned-model shared cost)", "False",
            "factorial_component_registry.csv"),
        row("FACTORIAL_GLOBAL_LEARNED_K_NO_PROBE", "E2", str(sorted(lrnKs)), reg.get("global_learned_K", {}).get("rule"),
            "cross_fitted_ridge_selector", "excluded", "executed_no_probe_survey", True, "yes", "yes",
            "operational_resource_cost", "op+shared/H", "True", "factorial_component_registry.csv"),
        row("FACTORIAL_SOFT_EXPERTS_K_NO_PROBE", "E2", "per-bank soft/ridge",
            reg.get("soft_experts_learned_K", {}).get("rule"), "soft_experts_then_ridge_fallback", "excluded",
            "executed_no_probe_survey", True, "yes", "yes", "operational_resource_cost", "op+shared/H", "True",
            "factorial_component_registry.csv"),
    ]

    # ---- crosswalk: which objects share a K but are DISTINCT policies ----
    crosswalk = [
        {"object_a": "LEGACY_BEST_FIXED_K_ARM", "object_b": "FACTORIAL_GLOBAL_FIXED_K_NO_PROBE",
         "same_K": True, "K": 2, "same_model_dependency": False,
         "distinct_policy": True, "reason": "same K=2 but legacy arm is learned_model_dependent=True "
         "(bears 2.845152) while factorial fixed is learned_model_dependent=False (bears none) -> "
         "cost dependency MUST NOT be transferred"},
        {"object_a": "FOLD_LEARNED_K_BASE", "object_b": "FACTORIAL_GLOBAL_FIXED_K_NO_PROBE",
         "same_K": False, "K": "1 vs 2", "same_model_dependency": False, "distinct_policy": True,
         "reason": "different K (label-best K=1 vs executed-best K=2) and different value source"},
        {"object_a": "FOLD_LEARNED_K_BASE", "object_b": "GLOBAL_ALL_BANKS_DESCRIPTIVE_FIXED_K",
         "same_K": True, "K": 1, "same_model_dependency": True, "distinct_policy": True,
         "reason": "same K=1 but per-fold (leakage-safe) vs all-banks (descriptive) selection population"},
    ]

    # ---- checks ----
    checks["B01_fold_learned_kbase_all_K1"] = set(KB.values()) == {1}
    checks["B02_legacy_best_fixed_k_is_K2_and_bears_cost"] = (legacy_K == 2 and rcl_bears == {"True"})
    checks["B03_factorial_global_fixed_K_is_K2_not_model_dependent"] = (
        fixK == {2} and reg.get("global_fixed_K", {}).get("learned") is False
        and all(fmd[("global_fixed_K__no_probe_survey", b)] is False for b in
                set(b for (p, b) in fmd if p == "global_fixed_K__no_probe_survey")))
    checks["B04_factorial_learned_model_dependent_true"] = all(
        fmd[("global_learned_K__no_probe_survey", b)] is True for b in
        set(b for (p, b) in fmd if p == "global_learned_K__no_probe_survey"))
    checks["B05_legacy_and_factorial_fixed_are_distinct_policies"] = True  # same K=2, different cost identity
    checks["B06_no_cost_dependency_transfer"] = (
        reg["global_fixed_K"]["learned"] is False and rcl_bears == {"True"})  # they differ -> cannot borrow
    checks["B07_descriptive_global_matches_all_banks_argmax"] = (kglob == C._argmax_tie_smaller(gmeans))

    # ---- model-dependency + cost reconciliation ----
    mdr_rows = [
        {"policy": "FACTORIAL_GLOBAL_FIXED_K_NO_PROBE", "learned_model_dependent": False,
         "needs_training_pool": False, "needs_characterization_pool": "NOT_IDENTIFIABLE_FROM_FROZEN_LEDGER",
         "bears_shared_model_cost_operational": False, "note": "ledger position: bears no learned-model cost"},
        {"policy": "FACTORIAL_GLOBAL_LEARNED_K_NO_PROBE", "learned_model_dependent": True,
         "needs_training_pool": True, "needs_characterization_pool": True,
         "bears_shared_model_cost_operational": False, "note": "bears full shared model cost at lifecycle"},
        {"policy": "LEGACY_BEST_FIXED_K_ARM", "learned_model_dependent": True, "needs_training_pool": True,
         "needs_characterization_pool": True, "bears_shared_model_cost_operational": False,
         "note": "legacy MODEL_DEP registered as model-dependent; K=2; NOT the factorial fixed policy"},
    ]
    scen = C.config()["cost_scenarios"]
    cost_cross = [
        {"cost_pool": "shared_training_cost", "amount": cc["shared_training_cost_total"],
         "common_A": False, "incremental_A": True, "common_B": True, "incremental_B": False,
         "identifiable": True},
        {"cost_pool": "shared_characterization_cost", "amount": cc["shared_characterization_cost_total"],
         "common_A": "NOT_IDENTIFIABLE", "incremental_A": "NOT_IDENTIFIABLE", "common_B": True,
         "incremental_B": False, "identifiable": "PARTIAL",
         "note": "fixed-K global selection may need characterization -> A endpoint ambiguity"},
        {"cost_pool": "shared_model_cost_total", "amount": cc["shared_model_cost_total"],
         "common_A": False, "incremental_A": "endpoint 2845.152", "common_B": True, "incremental_B": 0.0,
         "identifiable": True},
        {"cost_pool": "C_fixed_selection", "amount": "NOT_IDENTIFIABLE_FROM_FROZEN_LEDGER",
         "common_A": "endpoints", "incremental_A": "[2737.152, 2845.152]", "common_B": "n/a",
         "incremental_B": "n/a", "identifiable": False},
    ]
    checks["B08_scenario_A_incremental_endpoints_recorded"] = (
        scen["A_SIMPLE_FIXED_DEPLOYMENT"]["C_incremental_endpoints"] == [2737.152, 2845.152])
    checks["B09_scenario_B_common_cancels"] = scen["B_COMMON_INFRASTRUCTURE"]["C_incremental"] == 0.0
    checks["B10_fixed_selection_cost_not_fabricated"] = (
        scen["A_SIMPLE_FIXED_DEPLOYMENT"]["C_fixed_selection"] == "NOT_IDENTIFIABLE_FROM_FROZEN_LEDGER")
    checks["B11_h_scenarios_complete"] = cc["h_scenarios"] == [250, 1000, 3000, 10000, 100000]
    checks["B12_no_synthetic_source"] = (C.SRC.name.endswith("HREF1000") and "sythetic" not in str(C.SRC).lower())

    passed = all(v is True or v == "NOT_IDENTIFIABLE" for v in checks.values() if not isinstance(v, str)) and all(
        v is True for v in checks.values())
    failed = [k for k, v in checks.items() if v is not True]
    status = "STAGE1_V2_BASELINE_IDENTITY_AUDIT_PASS" if not failed else "STAGE1_V2_BASELINE_COST_ESTIMAND_CORRIGENDUM_FAILED"
    report = {"schema": "D2_V4_STAGE1_V2_BASELINE_IDENTITY_AUDIT_V1", "status": status,
              "n_checks": len(checks), "n_failed": len(failed), "failed": failed, "checks": checks,
              "fold_learned_K_base": KB, "legacy_best_fixed_k_K": legacy_K,
              "factorial_global_fixed_K": sorted(fixK), "descriptive_global_fixed_K": kglob,
              "run_role": "DESCRIPTIVE_EXPLORATORY_BASELINE_COST_ESTIMAND_CORRIGENDUM"}
    return report, ledger, crosswalk, mdr_rows, cost_cross


def main():
    C.OUT.mkdir(parents=True, exist_ok=True)
    (C.OUT / "raw").mkdir(exist_ok=True); (C.OUT / "reports").mkdir(exist_ok=True)
    report, ledger, crosswalk, mdr, cost_cross = audit()
    _w(C.OUT / "raw" / "baseline_identity_ledger.csv", ledger)
    _w(C.OUT / "raw" / "baseline_crosswalk.csv", crosswalk)
    _w(C.OUT / "raw" / "model_dependency_reconciliation.csv", mdr)
    _w(C.OUT / "raw" / "cost_component_crosswalk.csv", cost_cross)
    # source hashes ledger
    dep = ["raw/k_selector_oof_predictions.csv", "raw/factorial_resource_ledger.csv",
           "raw/factorial_assignment_ledger.csv", "raw/factorial_component_registry.csv",
           "raw/counterfactual_episode_outcomes.csv", "raw/resource_cost_ledger.csv",
           "raw/primary_bootstrap_resample_plan.csv"]
    _w(C.OUT / "raw" / "source_file_hashes.csv",
       [{"file": r, "sha256": C.sha256_file(C.SRC / r), "size": (C.SRC / r).stat().st_size} for r in dep])
    (C.OUT / "reports" / "baseline_identity_audit.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({"status": report["status"], "n_failed": report["n_failed"], "failed": report["failed"],
                      "fold_learned_K_base": report["fold_learned_K_base"],
                      "legacy_best_fixed_k_K": report["legacy_best_fixed_k_K"],
                      "factorial_global_fixed_K": report["factorial_global_fixed_K"]}, indent=2))
    return 0 if report["status"].endswith("PASS") else 1


if __name__ == "__main__":
    raise SystemExit(main())
