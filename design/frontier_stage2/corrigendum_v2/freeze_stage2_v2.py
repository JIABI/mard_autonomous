"""Stage-2 v2 governance: v1 audit record, corrected frozen config, freeze manifest, readiness v2.
READY_TO_IMPLEMENT_OPAL_FRONTIER_G3_D5_V2 is emitted only if the corrected validator PASSES and the
power is CP-certified. --audit / --write / --readiness."""
from __future__ import annotations

import json
import sys

import stage2_v2_common as C


def _load(p):
    from pathlib import Path
    return C.F1.load_json(p) if Path(p).is_file() else {}


def write_audit():
    audit = {
        "schema": "OPAL_FRONTIER_G3_D5_STAGE2_V1_POWER_INFERENCE_AUDIT_V1",
        "status": "DESIGN_POWER_INFERENCE_AUDIT_FAILED_NOT_READY_TO_IMPLEMENT",
        "audited": "Stage-2 v1 (design/frontier_stage2, config/opal_frontier_g3_d5_frozen.json)",
        "v1_retained": True, "v1_not_overwritten": True,
        "findings": [
            {"id": "F1_maxt_not_implemented",
             "detail": "config declares max-t but compute_frontier_power used pointwise 1.645*SE LCB; PC4 "
                       "(F_pos-F_null>delta_F) had NO confidence interval and was not in the 7-member family; "
                       "PC2/PC3 also pointwise -> the claimed strong control never entered the power decision"},
            {"id": "F2_point_proportion_power",
             "detail": "power certified by 300-sim point proportions with no Monte-Carlo CP interval; NULL FP "
                       "reported 0.020/0.0367/0.047 -> 0.0367~11/300 has a one-sided 95% CP upper bound > 0.05, "
                       "so NULL FP was not certified; cp_lower existed but was unused and no cp_upper existed"},
            {"id": "F3_bank_independence",
             "detail": "boot_ci documented 'Cluster-agnostic bank bootstrap'; 400 banks treated as independent "
                       "while the protocol claims campaign/fixture clustering, with only 3 fixtures/stratum -> "
                       "cross-fixture/campaign uncertainty severely understated"},
            {"id": "F4_unreliable_N400",
             "detail": "N=400 selected under pointwise/non-cluster/non-max-t criteria; PC5 used ~100 sims"}],
        "resolution": "OPAL_FRONTIER_G3_D5_STAGE2_POWER_INFERENCE_CORRIGENDUM_V2 (this corrigendum)",
        "v1_readiness_marked": "DESIGN_POWER_INFERENCE_AUDIT_FAILED_NOT_READY_TO_IMPLEMENT",
    }
    C.AUDIT.write_text(json.dumps(audit, indent=2))
    return audit


def frozen_config():
    p = _load(C.REPORTS / "power_inference_v2.json")
    chosen = p.get("chosen_fixtures_per_stratum")
    diag = p.get("diagnostic", {})
    d40 = next((d for d in p.get("designs", []) if d["fixtures_per_stratum"] == chosen), {})
    return {
        "schema": "OPAL_FRONTIER_G3_D5_STAGE2_V2_FROZEN_CONFIG_V1",
        "study_id": "OPAL_FRONTIER_G3_D5", "corrigendum": "STAGE2_POWER_INFERENCE_V2",
        "run_role": "DESIGN_FROZEN_READY_TO_IMPLEMENT_V2",
        "confirmatory": False, "scientific_evidence_eligible": False, "author_signed": False,
        "supersedes_v1": "power/multiplicity/clustering inference (truth regimes + study structure retained)",
        "retained_from_v1": {"truth_regime_boundaries": {"g0": C.F1.G0, "g1": C.F1.G1, "eta_min": C.F1.ETA_MIN},
                             "lambda_family": [g["policy_id"] for g in C.F1.CORE_LAMBDA_GRID],
                             "cohort_safe_epsilon": C.EPSILON, "h_scenarios": C.F1.H_SCENARIOS,
                             "cost_c_incremental_endpoints": C.F1.C_INCREMENTAL_ENDPOINTS},
        "estimand": "REGIME_GENERALIZATION (NULL/POSITIVE regimes; the fixture is the cluster/independent unit)",
        "sample_size": {"fixtures_per_stratum": chosen, "fixtures_null": d40.get("fixtures_null"),
                        "campaigns_per_fixture": p.get("campaigns_per_fixture"),
                        "banks_per_campaign": p.get("banks_per_campaign"),
                        "candidate_fixtures_grid": [d["fixtures_per_stratum"] for d in p.get("designs", [])],
                        "selection_rule": "smallest fixtures/stratum with CP-LCB(power)>=0.80 AND CP-UCB(FP)<=0.05 "
                                          "AND CP-LCB(sensitivity)>=0.90 AND PC5 precision certified"},
        "cluster_inference": {"unit": "fixture", "bootstrap": "fixture-level cluster resample with replacement",
                              "not_bank_independent": True,
                              "note": "v1 treated banks as independent; corrected to fixture clustering"},
        "multiplicity": {"family": ["PC2_POS", "PC2_NULL", "PC3_recovery", "PC4_interaction"],
                         "rate_members_certified_separately_by_CP": ["PC1_NULL_FP", "PC1_POSITIVE_sensitivity"],
                         "precision_member": "PC5_boundary_precision",
                         "method": "unified max-t simultaneous critical value over the value family (shared "
                                   "fixture-cluster resamples); PC1 rates by Clopper-Pearson; PC5 by within-study "
                                   "cluster CI half-width",
                         "PC2_simultaneous_cohort_LCB": True,
                         "PC3_joint_num_den_ratio_bootstrap": True,
                         "PC4_simultaneous_LCB": "LCB[F_pos - F_null] > delta_F"},
        "monte_carlo_power": {"study_reps_R": p.get("reps_precision_rule", {}).get("study_reps_R"),
                              "diagnostic_cohorts": p.get("reps_precision_rule", {}).get("diagnostic_cohorts"),
                              "cluster_boot_reps": C.CLUSTER_BOOT_REPS,
                              "reps_precision_rule": p.get("reps_precision_rule", {}),
                              "power_certified_by": "Clopper-Pearson LCB on the study pass-count (not point proportion)"},
        "certified_results": {"chosen_design_power_point": d40.get("power_point"),
                              "chosen_design_power_cp_lower": d40.get("power_cp_lower"),
                              "diagnostic_fp_point": diag.get("fp_point"), "diagnostic_fp_cp_upper": diag.get("fp_cp_upper"),
                              "diagnostic_sens_cp_lower": diag.get("sens_cp_lower"),
                              "pc5_cp_lower": d40.get("pc5_cp_lower")},
        "targets": p.get("targets", {}),
        "diagnostic_tau_percentile": C.DIAGNOSTIC_TAU_PCTL,
        "new_experiment_started": False,
    }


def build_readiness():
    val = _load(C.REPORTS / "stage2_v2_validation.json")
    p = _load(C.REPORTS / "power_inference_v2.json")
    ready = (val.get("status") == "STAGE2_V2_DESIGN_VALIDATION_PASS"
             and p.get("status") == "STAGE2_V2_POWER_CERTIFIED" and p.get("chosen_fixtures_per_stratum"))
    return {
        "schema": "OPAL_FRONTIER_G3_D5_STAGE2_V2_READINESS_V1", "study_id": "OPAL_FRONTIER_G3_D5",
        "status": "READY_TO_IMPLEMENT_OPAL_FRONTIER_G3_D5_V2" if ready else "STAGE2_DESIGN_VALIDATION_FAILED",
        "confirmatory": False, "author_signed": False, "new_experiment_started": False,
        "power_status": p.get("status"), "validation_status": val.get("status"),
        "chosen_fixtures_per_stratum": p.get("chosen_fixtures_per_stratum"),
        "banks_per_campaign": p.get("banks_per_campaign"), "campaigns_per_fixture": p.get("campaigns_per_fixture"),
        "supersedes": {"v1_readiness": "DESIGN_POWER_INFERENCE_AUDIT_FAILED_NOT_READY_TO_IMPLEMENT",
                       "v1_freeze_sha256": C.F1.sha256_file(C.V1_FREEZE) if C.V1_FREEZE.is_file() else None},
        "frozen_config_sha256": C.F1.sha256_file(C.CONFIG_FROZEN) if C.CONFIG_FROZEN.is_file() else None,
        "audit_sha256": C.F1.sha256_file(C.AUDIT) if C.AUDIT.is_file() else None,
        "code_sha256": {f.name: C.F1.sha256_file(f) for f in sorted(C.HERE.glob("*.py")) if f.is_file()},
        "next_allowed_action": "implement and validate the OPAL-FRONTIER G3-D5 pipeline against the corrected "
                               "v2 design (fixtures=40/stratum, fixture-cluster max-t, CP-certified); never run from design stage",
    }


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "--verify"
    if mode == "--audit":
        a = write_audit(); print(json.dumps({"audit": a["status"]}, indent=2)); return 0
    if mode == "--write":
        write_audit()
        C.CONFIG_FROZEN.write_text(json.dumps(frozen_config(), indent=2))
        p = _load(C.REPORTS / "power_inference_v2.json")
        freeze = {"schema": "OPAL_FRONTIER_G3_D5_STAGE2_V2_FREEZE_MANIFEST_V1",
                  "power_status": p.get("status"), "chosen_fixtures_per_stratum": p.get("chosen_fixtures_per_stratum"),
                  "frozen_config_sha256": C.F1.sha256_file(C.CONFIG_FROZEN),
                  "audit_sha256": C.F1.sha256_file(C.AUDIT),
                  "power_report_sha256": C.F1.sha256_file(C.REPORTS / "power_inference_v2.json"),
                  "v1_freeze_sha256": C.F1.sha256_file(C.V1_FREEZE),
                  "code_sha256": {f.name: C.F1.sha256_file(f) for f in sorted(C.HERE.glob("*.py"))}}
        C.FREEZE_V2.write_text(json.dumps(freeze, indent=2))
        print(json.dumps({"frozen_config": "WRITTEN", "chosen_fixtures": p.get("chosen_fixtures_per_stratum")}, indent=2))
        return 0
    if mode == "--readiness":
        r = build_readiness(); C.READINESS_V2.write_text(json.dumps(r, indent=2))
        print(json.dumps({k: r[k] for k in ("status", "power_status", "validation_status", "chosen_fixtures_per_stratum")}, indent=2))
        return 0 if r["status"].startswith("READY") else 3
    print("usage: --audit|--write|--readiness"); return 2


if __name__ == "__main__":
    raise SystemExit(main())
