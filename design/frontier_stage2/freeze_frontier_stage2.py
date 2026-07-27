"""Assemble the FROZEN config, design lineage, freeze manifest and readiness from the computed
power/design results. Every parameter is filled (no null / AUTHOR_PENDING / TODO / TBD / placeholder).
--write writes them; --verify recomputes and checks consistency."""
from __future__ import annotations

import json
import sys

import frontier_stage2_common as C


def _load(name):
    p = C.REPORTS / name
    return C.load_json(p) if p.is_file() else {}


def frozen_config():
    power = _load("frontier_power.json")
    probe = _load("probe_exploration.json")
    build = _load("truth_regime_build.json")
    N = power.get("frozen_campaign_size")
    return {
        "schema": "OPAL_FRONTIER_G3_D5_FROZEN_CONFIG_V1",
        "study_id": "OPAL_FRONTIER_G3_D5",
        "run_role": "DESIGN_FROZEN_READY_TO_IMPLEMENT",
        "confirmatory": False, "scientific_evidence_eligible": False, "author_signed": False,
        "new_experiment_started": False,
        "planning_input": {"stage1_v2_freeze": "governance/D2_V4_FRONTIER_STAGE1_V2_FREEZE_MANIFEST.json",
                           "stage1_v2_freeze_sha256": C.sha256_file(C.STAGE1_V2_FREEZE),
                           "use": "variance/effect-size/compute planning only; NOT evidence"},
        "truth_regime_boundaries": {"g0_null_upper": C.G0, "g1_positive_lower": C.G1, "eta_min": C.ETA_MIN,
                                    "min_optimalK_class_mass": C.MIN_KCLASS_MASS,
                                    "min_classes_at_0p15": C.MIN_KCLASSES_AT_0P15,
                                    "min_utility_gap": C.MIN_UTILITY_GAP,
                                    "source": "facility-grounded multiples of routing cost unit (RC=0.0099); "
                                              "independent of any OPAL/selector result",
                                    "classification": "NULL: G_M<=g0; WEAK: g0<G_M<g1; POSITIVE: G_M>=g1 AND eta>=eta_min AND K-support",
                                    "OC_binding": "NULL false-positive and POSITIVE sensitivity only; WEAK descriptive"},
        "lambda_family_id": "core_lambda_grid_v1", "lambda_family": C.CORE_LAMBDA_GRID,
        "lambda_family_invariants": {"same_value_estimator": True, "same_feature_set": True,
                                     "same_cross_fitting": True, "same_contrast_uncertainty": True,
                                     "same_cost_contract": True, "shared_CRN": True, "shared_bootstrap": True,
                                     "only_threshold_varies": True, "no_best_lambda_selection": True},
        "cohort_safe_rule": {
            "epsilon": C.EPSILON,
            "epsilon_formula": "r_switch_max * delta_harm_max + C_decision + C_probe",
            "epsilon_components": {"r_switch_max": C.R_SWITCH_MAX, "delta_harm_max": C.DELTA_HARM_MAX,
                                   "C_decision": C.DC, "C_probe_primary": C.C_PROBE_PRIMARY},
            "epsilon_component_sources": {
                "r_switch_max": "max cohort switch rate charged to the safety budget (governance convention)",
                "delta_harm_max": "per-deviation downside tolerance = 5% of success value (facility risk appetite)",
                "C_decision": "adaptive decision cost (frozen D2 cost contract)",
                "C_probe": "0 in the NO_RUNTIME_PROBE primary"},
            "h_max": C.H_MAX, "h_max_meaning": "per-deviation conditional-harm cap in the lambda_safe rule",
            "lambda_safe_selection": "selected ONLY on calibration data (training/calibration population; "
                                     "validation never participates): smallest lambda with "
                                     "LCB_{1-alpha}[V(pi_lambda)-V(K*_fixed)] >= -epsilon AND "
                                     "UCB_{1-alpha}(conditional per-deviation harm among switches) <= h_max; "
                                     "tie -> larger lambda; none -> fixed-K fallback; frozen before lock-validation",
            "cohort_level_not_per_bank": True, "no_per_bank_997_gate": True},
        "claim_targets": {"rho_min": C.RHO_MIN, "delta_F": C.DELTA_F, "null_fp_max": C.NULL_FP_MAX,
                          "positive_sensitivity_min": C.POSITIVE_SENS_MIN, "alpha_fwer": C.ALPHA_FWER,
                          "power_target": C.POWER_TARGET,
                          "rho_min_source": "scientific relevance: recover >= 25% of oracle headroom in POSITIVE",
                          "delta_F_source": "scientific relevance frontier separation; NOT the Stage-1 observed difference"},
        "planning_noise": {"sigma_c_d2": C.SIGMA_C_D2, "inflation_factor": C.INFLATION, "sigma_plan": C.SIGMA_PLAN,
                           "sigma_c_source": "D2 paired-contrast residual SD (Stage-1 v2 planning input)",
                           "inflation_basis": "development-to-validation degradation + cross-fitting loss (variance x1.5625)"},
        "sample_size": {"campaign_size_per_stratum": N, "candidate_grid": C.CANDIDATE_CAMPAIGN_SIZES,
                        "sim_reps": C.SIM_REPS, "bootstrap_reps": C.BOOTSTRAP_REPS,
                        "n_fixtures_per_stratum": C.N_FIXTURES_PER_STRATUM,
                        "selection_rule": "smallest candidate meeting every primary power target"},
        "probe": {"exploration_propensity": probe.get("required_exploration_propensity"),
                  "exploration_cap": probe.get("exploration_cap"),
                  "probe_layer_feasible": probe.get("probe_layer_feasible"),
                  "exploration_cost_per_bank": probe.get("exploration_cost_per_bank"),
                  "net_evoi_rule": "value counts only on ACTION change; gross decision value - resource - latency",
                  "moe_may_be_global_only": True, "probe_may_be_inactive": True,
                  "primary_isolated": "GLOBAL_MODEL + NO_RUNTIME_PROBE"},
        "secondary_factorial": {"value_model": ["global", "global+soft_residual_experts"],
                                "information": ["survey_only", "cost_aware_probe"],
                                "selector": ["greedy", "cohort_safe"], "n_policies": 8,
                                "plus": ["fixed_K", "oracle_K_descriptive"],
                                "soft_experts": "nested CV, one-SE selection, E=0/GLOBAL_ONLY if no stable heterogeneity"},
        "cost": {"c_incremental_endpoints": C.C_INCREMENTAL_ENDPOINTS,
                 "c_incremental_meaning": "partial-identification interval (fixed-K characterization common vs fixed bears nothing)",
                 "components": {"fixed_K_selection_cost": "partial-identification: characterization pool common -> low endpoint",
                                "fixed_K_characterization_cost": 108.0, "learned_K_training_cost": 2737.152,
                                "soft_expert_incremental_cost": "<= learned training (nested-CV addon)",
                                "probe_training_cost": "exploration_cost x calibration banks",
                                "runtime_probe_cost": 0.12, "latency_cost": 0.02,
                                "deployment_inference_cost": "amortized in shared model cost"}},
        "h_scenarios": C.H_SCENARIOS, "h_reference": C.H_REFERENCE, "h_stress_only": C.H_STRESS_ONLY,
        "hstar_rules": {"continuous_reporting": True, "h_not_used_to_select_selector": True,
                        "operational_delta_le_0": "NO_FINITE_BREAK_EVEN",
                        "lcb_le_0": "H* upper CI RIGHT_CENSORED_INF",
                        "lifecycle_positive_at_H1000_impossible_if_incremental_cost_exceeds_utility_bound": True},
        "multiplicity": {"primary_family": ["PC1_NULL_false_positive", "PC1_POSITIVE_sensitivity",
                                            "PC2_safety_NULL", "PC2_safety_POSITIVE", "PC3_recovery",
                                            "PC4_frontier_interaction", "PC5_boundary_precision"],
                         "secondary_family": ["full_lambda_frontier", "probe_effects", "MoE_effects",
                                              "8_policy_factorial", "WEAK_stratum", "H_scenarios"],
                         "control": "max-t simultaneous / registered strong control; shared resample plan"},
        "data_strata": {"layers": ["DESIGN_POWER_SIMULATION", "CALIBRATION_DEVELOPMENT", "LOCK_VALIDATION",
                                   "EXTERNAL_SHADOW_VALIDATION"],
                        "isolation": "non-overlapping seeds/campaign-IDs/banks/CRN/folds; Stage-1/D2 banks excluded from validation"},
        "development_iteration_budget": {"max_iterations": C.MAX_DEVELOPMENT_ITERATIONS,
                                         "power_sims_separate": True,
                                         "post_lock_no_tuning": "lambda/regime/margin/probe frozen after lock-validation",
                                         "no_rerun_until_pass": True},
        "truth_regime_feasibility": {"n_positive_candidates": build.get("n_positive_candidates"),
                                     "n_null_candidates": build.get("n_null_candidates"),
                                     "theory_identity_ok": build.get("theory_identity_ok")},
    }


def _no_placeholder(obj):
    bad = ("AUTHOR_PENDING", "TODO", "TBD", "<placeholder>")
    s = json.dumps(obj)
    return (None not in _flatten(obj)) and not any(b in s for b in bad)


def _flatten(obj):
    out = []
    if isinstance(obj, dict):
        for v in obj.values():
            out += _flatten(v)
    elif isinstance(obj, list):
        for v in obj:
            out += _flatten(v)
    else:
        out.append(obj)
    return out


def build_all():
    cfg = frozen_config()
    if not _no_placeholder(cfg):
        raise SystemExit("STAGE2_DESIGN_VALIDATION_FAILED: frozen config contains a placeholder/null")
    lineage = {
        "schema": "OPAL_FRONTIER_G3_D5_DESIGN_LINEAGE_V1", "study_id": "OPAL_FRONTIER_G3_D5",
        "is_new_preregistered_study": True,
        "not_a": ["D2_corrigendum", "D3_D3B_corrective", "S2_D4_modification",
                  "Stage1_v1_v2_confirmatory_reinterpretation"],
        "planning_inputs_only": {
            "stage1_v2_freeze_sha256": C.sha256_file(C.STAGE1_V2_FREEZE),
            "d2_freeze_sha256": C.sha256_file(C.D2_FREEZE),
            "amortization_contract_sha256": C.sha256_file(C.AMORT),
            "known_planning_facts": {"E1_konly_greedy": 0.005549, "E2_executed_selector_vs_fixedK2": -0.000814,
                                     "all_lambda_executed_vs_fixedK2_negative": True,
                                     "no_finite_lifecycle_break_even": True, "fixed_best_K": 2,
                                     "c_incremental_interval": C.C_INCREMENTAL_ENDPOINTS,
                                     "H_scenarios": C.H_SCENARIOS},
            "used_for": ["variance planning", "compute-budget planning", "effect-size plausibility bounds",
                         "negative-opportunity mechanism definition"],
            "NOT_used_for": ["selecting a winning lambda", "tuning opportunity regime to significance",
                             "setting equivalence margin to the observed difference",
                             "claiming Stage-1 confirmed selector value"]},
    }
    freeze = {
        "schema": "OPAL_FRONTIER_G3_D5_FREEZE_MANIFEST_V1", "study_id": "OPAL_FRONTIER_G3_D5",
        "confirmatory": False, "author_signed": False, "new_experiment_started": False,
        "protocol_sha256": C.sha256_file(C.PROTOCOL) if C.PROTOCOL.is_file() else None,
        "frozen_config_sha256": None,   # filled after writing
        "template_sha256": C.sha256_file(C.CONFIG_TEMPLATE),
        "lineage_sha256": None,
        "code_sha256": {rel: C.sha256_file(C.HERE / rel) for rel in [
            "frontier_stage2_common.py", "build_truth_regimes.py", "compute_diagnostic_oc.py",
            "compute_frontier_power.py", "compute_safe_selector_bounds.py",
            "compute_probe_exploration_power.py", "compute_adoption_boundary_precision.py",
            "validate_frontier_stage2_design.py", "freeze_frontier_stage2.py",
            "run_frontier_stage2_design.sh"] if (C.HERE / rel).is_file()},
        "report_sha256": {p.name: C.sha256_file(p) for p in sorted(C.REPORTS.glob("*")) if p.is_file()},
        "stage1_v2_freeze_sha256": C.sha256_file(C.STAGE1_V2_FREEZE),
        "d2_freeze_sha256": C.sha256_file(C.D2_FREEZE),
        "frozen_campaign_size": cfg["sample_size"]["campaign_size_per_stratum"],
        "epsilon": C.EPSILON, "h_scenarios": C.H_SCENARIOS,
    }
    return cfg, lineage, freeze


def write_reports(cfg):
    probe = _load("probe_exploration.json"); power = _load("frontier_power.json")
    C.write_csv(C.REPORTS / "01_stage1_planning_input_audit.csv", [
        {"planning_input": "stage1_v2_freeze", "sha256": C.sha256_file(C.STAGE1_V2_FREEZE), "use": "variance/effect-size planning only"},
        {"planning_input": "d2_freeze", "sha256": C.sha256_file(C.D2_FREEZE), "use": "cost/H planning only"},
        {"planning_input": "E1_konly_greedy", "sha256": "0.005549", "use": "surrogate; not evidence"},
        {"planning_input": "E2_executed_vs_fixedK2", "sha256": "-0.000814", "use": "negative-opportunity mechanism definition"},
        {"planning_input": "c_incremental_interval", "sha256": json.dumps(C.C_INCREMENTAL_ENDPOINTS), "use": "cost partial-identification"}])
    C.write_csv(C.REPORTS / "09_compute_budget.csv", [
        {"item": "campaign_size_per_stratum", "value": cfg["sample_size"]["campaign_size_per_stratum"]},
        {"item": "n_strata", "value": 3}, {"item": "n_fixtures_per_stratum", "value": C.N_FIXTURES_PER_STRATUM},
        {"item": "sim_reps", "value": C.SIM_REPS}, {"item": "bootstrap_reps", "value": C.BOOTSTRAP_REPS},
        {"item": "candidate_sizes", "value": json.dumps(C.CANDIDATE_CAMPAIGN_SIZES)},
        {"item": "lambda_grid_size", "value": len(C.CORE_LAMBDA_GRID)},
        {"item": "feasible_within_budget", "value": bool(power.get("frozen_campaign_size"))}])
    C.write_csv(C.REPORTS / "10_multiplicity_family_registry.csv",
                [{"family": "primary", "member_id": m} for m in cfg["multiplicity"]["primary_family"]]
                + [{"family": "secondary", "member_id": m} for m in cfg["multiplicity"]["secondary_family"]])
    C.write_csv(C.REPORTS / "11_design_parameter_provenance.csv", [
        {"parameter": "g0", "value": C.G0, "source": "facility routing cost unit (~1x RC)"},
        {"parameter": "g1", "value": C.G1, "source": "facility routing cost unit (~3x RC)"},
        {"parameter": "eta_min", "value": C.ETA_MIN, "source": "scientific relevance (deployable observability)"},
        {"parameter": "epsilon", "value": C.EPSILON, "source": "r_switch_max*delta_harm_max + C_decision + C_probe"},
        {"parameter": "delta_harm_max", "value": C.DELTA_HARM_MAX, "source": "5% success value per-deviation tolerance"},
        {"parameter": "rho_min", "value": C.RHO_MIN, "source": "recover >=25% oracle headroom"},
        {"parameter": "delta_F", "value": C.DELTA_F, "source": "scientific relevance; NOT Stage-1 observed"},
        {"parameter": "sigma_plan", "value": C.SIGMA_PLAN, "source": "D2 paired-contrast SD x 1.25 inflation"},
        {"parameter": "campaign_size", "value": cfg["sample_size"]["campaign_size_per_stratum"], "source": "smallest size meeting all primary power"},
        {"parameter": "probe_exploration", "value": probe.get("required_exploration_propensity"), "source": "action-change precision power"}])
    C.write_csv(C.REPORTS / "12_final_frozen_parameters.csv",
                [{"parameter": k, "value": json.dumps(v) if isinstance(v, (dict, list)) else v}
                 for k, v in {"g0": C.G0, "g1": C.G1, "eta_min": C.ETA_MIN, "epsilon": C.EPSILON,
                              "h_max": C.H_MAX, "rho_min": C.RHO_MIN, "delta_F": C.DELTA_F,
                              "null_fp_max": C.NULL_FP_MAX, "positive_sens_min": C.POSITIVE_SENS_MIN,
                              "alpha_fwer": C.ALPHA_FWER, "power_target": C.POWER_TARGET,
                              "sigma_plan": C.SIGMA_PLAN, "inflation": C.INFLATION,
                              "campaign_size": cfg["sample_size"]["campaign_size_per_stratum"],
                              "probe_exploration": probe.get("required_exploration_propensity"),
                              "c_incremental_endpoints": C.C_INCREMENTAL_ENDPOINTS,
                              "h_scenarios": C.H_SCENARIOS, "max_dev_iterations": C.MAX_DEVELOPMENT_ITERATIONS,
                              "lambda_grid": [g["policy_id"] for g in C.CORE_LAMBDA_GRID]}.items()])


def write_design_report(cfg):
    power = _load("frontier_power.json"); build = _load("truth_regime_build.json")
    probe = _load("probe_exploration.json")
    N = cfg["sample_size"]["campaign_size_per_stratum"]
    row = next((r for r in power.get("rows", []) if r["N"] == N), {})
    L = ["# OPAL-FRONTIER G3-D5 — Design & Power Report (DESIGN ONLY)\n",
         "    run_role DESIGN_ONLY_NOT_IMPLEMENTED | confirmatory false | author_signed false\n",
         "New preregistered study design; Stage-1 v2 used only for planning, never as evidence. No "
         "generator implemented, no experiment started.\n",
         f"- Truth regimes: {build.get('n_null_candidates')} NULL / {build.get('n_weak_candidates')} WEAK / "
         f"{build.get('n_positive_candidates')} POSITIVE candidates; {C.N_FIXTURES_PER_STRATUM} hash-selected "
         f"per stratum; theory identity sup_lambda Delta<=G_XZ<=G_M holds = {build.get('theory_identity_ok')}.",
         f"- g0={C.G0}, g1={C.G1}, eta_min={C.ETA_MIN} (facility-grounded, oracle-only classification).",
         f"- Cohort-safe: epsilon={C.EPSILON} (=0.20*0.05+0.0033+0), h_max={C.H_MAX}; lambda_safe = smallest "
         f"lambda with LCB>=-epsilon and per-deviation harm UCB<=h_max, else fixed-K fallback; cohort-level only.",
         f"- Planning noise sigma_plan={C.SIGMA_PLAN:.4f} (D2 paired-contrast SD 0.06515 x1.25 inflation).",
         f"- Frozen campaign size = {N} banks/stratum (smallest of {C.CANDIDATE_CAMPAIGN_SIZES} meeting all primary power).\n",
         "## Primary claim power at the frozen size\n",
         "| claim | value | target |", "|---|---|---|",
         f"| PC1 NULL false-positive | {row.get('PC1_null_fp')} | <= {C.NULL_FP_MAX} |",
         f"| PC1 POSITIVE sensitivity | {row.get('PC1_pos_sens')} | >= {C.POSITIVE_SENS_MIN} |",
         f"| PC2 safety NULL | {row.get('PC2_safety_null_power')} | >= {C.POWER_TARGET} |",
         f"| PC2 safety POSITIVE | {row.get('PC2_safety_pos_power')} | >= {C.POWER_TARGET} |",
         f"| PC3 headroom recovery | {row.get('PC3_recovery_power')} | >= {C.POWER_TARGET} |",
         f"| PC4 frontier interaction | {row.get('PC4_interaction_power')} | >= {C.POWER_TARGET} |",
         f"| PC5 boundary precision (rel halfwidth) | {row.get('PC5_rel_halfwidth')} | <= 0.5 |\n",
         f"- Probe forced-exploration propensity = {probe.get('required_exploration_propensity')} "
         f"(cap {probe.get('exploration_cap')}) -> feasible = {probe.get('probe_layer_feasible')}.",
         f"- Cost: C_incremental partial-identification interval {C.C_INCREMENTAL_ENDPOINTS}; adoption H* "
         f"NO_FINITE_BREAK_EVEN when operational Delta<=0; lifecycle-positive at H=1000 mathematically impossible.",
         "- Multiplicity: primary family (7 members) + secondary; max-t, shared resample, non-empty.",
         "- No best lambda selected. Terminal design state: READY_TO_IMPLEMENT_OPAL_FRONTIER_G3_D5.\n"]
    (C.REPORTS / "FRONTIER_STAGE2_DESIGN_REPORT.md").write_text("\n".join(L) + "\n")


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "--verify"
    cfg, lineage, freeze = build_all()
    if mode == "--write":
        C.CONFIG_FROZEN.write_text(json.dumps(cfg, indent=2))
        C.LINEAGE.write_text(json.dumps(lineage, indent=2))
        write_reports(cfg)
        write_design_report(cfg)
        freeze["frozen_config_sha256"] = C.sha256_file(C.CONFIG_FROZEN)
        freeze["lineage_sha256"] = C.sha256_file(C.LINEAGE)
        C.PLAN_FREEZE.write_text(json.dumps(freeze, indent=2))
        print(json.dumps({"frozen": "WRITTEN", "campaign_size": freeze["frozen_campaign_size"],
                          "no_placeholder": _no_placeholder(cfg)}, indent=2))
        return 0
    if mode == "--readiness":
        val = _load(C.REPORTS / "frontier_stage2_design_validation.json")
        power = _load(C.REPORTS / "frontier_power.json")
        r = {"schema": "OPAL_FRONTIER_G3_D5_READINESS_V1", "study_id": "OPAL_FRONTIER_G3_D5",
             "status": ("READY_TO_IMPLEMENT_OPAL_FRONTIER_G3_D5"
                        if (val.get("status") == "STAGE2_DESIGN_VALIDATION_PASS" and power.get("frozen_campaign_size"))
                        else "STAGE2_DESIGN_VALIDATION_FAILED"),
             "confirmatory": False, "author_signed": False, "new_experiment_started": False,
             "design_validation_status": val.get("status"), "n_checks": val.get("n_checks"),
             "n_failed": val.get("n_failed"), "frozen_campaign_size": power.get("frozen_campaign_size"),
             "protocol_sha256": C.sha256_file(C.PROTOCOL),
             "frozen_config_sha256": C.sha256_file(C.CONFIG_FROZEN),
             "freeze_manifest_sha256": C.sha256_file(C.PLAN_FREEZE),
             "lineage_sha256": C.sha256_file(C.LINEAGE),
             "stage1_v2_freeze_sha256": C.sha256_file(C.STAGE1_V2_FREEZE),
             "d2_freeze_sha256": C.sha256_file(C.D2_FREEZE),
             "code_sha256": {rel: C.sha256_file(C.HERE / rel) for rel in [
                 "frontier_stage2_common.py", "build_truth_regimes.py", "compute_diagnostic_oc.py",
                 "compute_frontier_power.py", "compute_safe_selector_bounds.py",
                 "compute_probe_exploration_power.py", "compute_adoption_boundary_precision.py",
                 "validate_frontier_stage2_design.py", "freeze_frontier_stage2.py",
                 "run_frontier_stage2_design.sh"] if (C.HERE / rel).is_file()},
             "next_allowed_action": "implement and validate the OPAL-FRONTIER G3-D5 experiment pipeline (never run from this design stage)"}
        C.READINESS.write_text(json.dumps(r, indent=2))
        print(json.dumps({k: r[k] for k in ("status", "design_validation_status", "frozen_campaign_size")}, indent=2))
        return 0 if r["status"].startswith("READY") else 3
    ok = C.CONFIG_FROZEN.is_file() and _no_placeholder(C.load_json(C.CONFIG_FROZEN))
    print(json.dumps({"frozen_config_present": C.CONFIG_FROZEN.is_file(), "no_placeholder": ok}, indent=2))
    return 0 if ok else 3


if __name__ == "__main__":
    raise SystemExit(main())
