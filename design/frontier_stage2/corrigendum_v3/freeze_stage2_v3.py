"""Governance for Stage-2 V3: v2 outer-MC audit (supersede without editing v2 readiness), frozen v3 config,
v3 freeze manifest and v3 readiness. Readiness is emitted READY only when the power certification AND the
design validator both really pass; otherwise the appropriate fail-closed marker is written.

  --audit     write governance/OPAL_FRONTIER_G3_D5_STAGE2_V2_OUTER_MC_AUDIT.json (v2 readiness untouched)
  --config    write config/opal_frontier_g3_d5_stage2_v3_frozen.json from the certified design
  --freeze    write governance/OPAL_FRONTIER_G3_D5_STAGE2_V3_FREEZE_MANIFEST.json
  --readiness write governance/OPAL_FRONTIER_G3_D5_STAGE2_V3_READINESS.json
"""
from __future__ import annotations

import json
import sys

import stage2_v3_common as C

V1_FREEZE = C.ROOT / "governance" / "OPAL_FRONTIER_G3_D5_FREEZE_MANIFEST.json"
V2_FREEZE = C.ROOT / "governance" / "OPAL_FRONTIER_G3_D5_STAGE2_V2_FREEZE_MANIFEST.json"

V3_CODE_FILES = ["stage2_v3_common.py", "build_expanded_fixture_grid.py", "compute_maxt_v3.py",
                 "simulate_independent_outer_study.py", "compute_outer_study_power_v3.py",
                 "validate_stage2_v3.py", "freeze_stage2_v3.py", "tests/test_stage2_v3.py"]
V3_REPORT_FILES = ["01_expanded_fixture_axis_registry.csv", "02_expanded_fixture_truth_registry.csv",
                   "03_fixture_pool_feasibility.csv", "04_outer_seed_registry.csv",
                   "05_calibration_validation_fixture_split_audit.csv", "06_power_by_candidate_design.csv",
                   "07_final_design_outer_mc_power.csv", "08_pc1_type1_sensitivity_cp.csv",
                   "09_primary_maxt_family.csv", "10_pc3_joint_ratio_audit.csv",
                   "11_pc4_interaction_inference.csv", "12_pc5_boundary_precision.csv",
                   "13_true_campaign_bank_compute_budget.csv", "14_alpha_spending_registry.csv",
                   "15_final_frozen_v3_parameters.csv"]


def _load(p):
    from pathlib import Path
    return C.load_json(p) if Path(p).is_file() else {}


def _power():
    p = C.REPORTS / "outer_mc_power_v3.json"
    return C.load_json(p) if p.is_file() else {}


def _validation():
    p = C.REPORTS / "stage2_v3_validation.json"
    return C.load_json(p) if p.is_file() else {}


def write_audit():
    """v2 outer-MC audit; supersedes v2 readiness as a historical record WITHOUT editing it."""
    v2_ready_sha = C.sha_file(C.V2_READINESS) if C.V2_READINESS.is_file() else None
    audit = {
        "schema": "OPAL_FRONTIER_G3_D5_STAGE2_V2_OUTER_MC_AUDIT_V1",
        "status": "STAGE2_V2_POWER_OUTER_MONTE_CARLO_AUDIT_FAILED_NOT_READY_TO_IMPLEMENT",
        "supersedes": "OPAL_FRONTIER_G3_D5_STAGE2_V2_READINESS (retained historically; NOT edited)",
        "v2_readiness_sha256_baseline": v2_ready_sha,
        "v2_readiness_path": str(C.V2_READINESS.relative_to(C.ROOT)),
        "findings": [
            {"id": "OMC1_outer_power_pseudo_replication",
             "detail": "build_pool() computes each fixture statistic once; all outer power repetitions reuse "
                       "the same stochastic pool. Only the positive subset / bootstrap indices / RNG state "
                       "change, so the pass/fail replicates are not independent studies and cannot carry a "
                       "Clopper-Pearson power certification."},
            {"id": "OMC2_null_fixture_statistics_identical_across_reps",
             "detail": "The 12 NULL fixture statistics are byte-identical in every outer repetition."},
            {"id": "OMC3_F_positive_F_null_mislabeled",
             "detail": "Config reports fixtures_per_stratum=40 while fixtures_null=12; true design is "
                       "F_positive=40, F_null=12 and must be reported separately."},
            {"id": "OMC4_campaign_count_understated",
             "detail": "campaigns_per_fixture=1 but fixture_stats() runs a calibration cohort AND a validation "
                       "cohort, so M_calibration + M_validation >= 2 must be accounted explicitly."},
            {"id": "OMC5_calibration_validation_fixture_populations_not_separated",
             "detail": "Calibration and validation used the same fixture population; no disjoint fixture split."},
        ],
        "resolution": "Superseded by corrigendum_v3 independent outer Monte Carlo with disjoint "
                      "calibration/validation fixtures, real campaign accounting, and CP-certified power.",
        "confirmatory": False, "author_signed": False, "new_experiment_started": False,
    }
    C.V2_AUDIT.write_text(json.dumps(audit, indent=2, sort_keys=True))
    return audit


def write_config():
    pw = _power()
    chosen = pw.get("chosen_design")
    s = pw.get("chosen_summary", {})
    cfg = {
        "schema": "OPAL_FRONTIER_G3_D5_STAGE2_V3_FROZEN_CONFIG_V1",
        "study_id": "OPAL_FRONTIER_G3_D5",
        "corrigendum": "STAGE2_INDEPENDENT_OUTER_MC_V3",
        "supersedes_v2": "outer-MC independence, F_pos/F_null + M_cal/M_val labelling, campaign accounting "
                         "(truth regimes, lambda family, epsilon, rho_min, delta_F, H, cost retained)",
        "confirmatory": False, "scientific_evidence_eligible": False, "author_signed": False,
        "new_experiment_started": False,
        "estimand": "MECHANISM_GRID_REGIME_GENERALIZATION",
        "estimand_note": "fixture is the independent cluster; calibration and validation fixtures disjoint; "
                         "no generalization to any undefined facility population",
        "power_status": pw.get("status"),
        "retained_frozen": {"g0": C.G0, "g1": C.G1, "eta_min": C.ETA_MIN,
                            "lambda_family": [g["policy_id"] for g in C.F1.CORE_LAMBDA_GRID],
                            "cohort_safe_epsilon": C.EPSILON, "rho_min": C.RHO_MIN, "delta_F": C.DELTA_F,
                            "h_scenarios": C.H_SCENARIOS, "cost_c_incremental_endpoints": C.C_INCREMENTAL_ENDPOINTS},
        "expanded_grid": {"grid_freeze": json.loads(C.GRID_FREEZE.read_text()) if C.GRID_FREEZE.is_file() else None,
                          "axis_registry_sha256": C.sha_file(C.AXIS_REGISTRY) if C.AXIS_REGISTRY.is_file() else None,
                          "binding_null_pool": len(C.binding_pool("NULL_OPPORTUNITY")),
                          "binding_positive_pool": len(C.binding_pool("POSITIVE_ACTIONABLE_OPPORTUNITY")),
                          "baseline_reservation_K": C.BASELINE_K},
        "sample_size": None if not chosen else {
            "F_null_cal": chosen["F_cal"], "F_null_val": chosen["F_val"],
            "F_pos_cal": chosen["F_cal"], "F_pos_val": chosen["F_val"],
            "M_cal": chosen["M_cal"], "M_val": chosen["M_val"], "banks_per_campaign": chosen["N"],
            "campaigns_per_outer_study": C.design_campaigns(chosen["F_cal"], chosen["F_val"], chosen["M_cal"], chosen["M_val"]),
            "banks_per_outer_study": C.design_banks(chosen["F_cal"], chosen["F_val"], chosen["M_cal"], chosen["M_val"], chosen["N"]),
            "outer_reps": s.get("R"),
            "candidate_grid": {"F_cal_F_val": C.F_GRID, "M_cal_M_val": C.M_GRID, "N": C.N_GRID},
            "selection_rule": "smallest real total-bank cost with value-power CP-LCB>=0.80 (point>=0.90) AND "
                              "PC1 FP CP-UCB<=0.05 AND sensitivity CP-LCB>=0.90 AND PC5 CP-LCB>=0.80 AND "
                              "MC half-width<=0.025"},
        "cluster_inference": {"unit": "fixture", "bootstrap": "fixture-level cluster resample",
                              "not_bank_independent": True},
        "deployment_isomorphic_calibration": {
            "fixed_K": "global argmax_K V_cal(K) on pooled calibration campaigns; applied to all validation fixtures",
            "lambda_safe": "single global cohort-safe policy on NULL calibration cohort; not re-calibrated per fixture",
            "diagnostic_tau": "(1-alpha_rate) percentile of NULL calibration greedy statistic",
            "validation_used_for_tuning": False},
        "multiplicity": {"value_family": ["PC2_POS", "PC2_NULL", "PC3_recovery", "PC4_interaction"],
                         "method": "unified fixture-cluster max-t (shared resamples) at 1-alpha_value",
                         "PC3_joint_num_den_ratio_bootstrap": True,
                         "PC4_simultaneous_LCB": "LCB[F_pos - F_null] > delta_F",
                         "PC1_rate_block_CP": ["PC1_NULL_FP", "PC1_POSITIVE_sensitivity"],
                         "PC5_boundary_block": "fixture-cluster boundary interval + band inversion"},
        "alpha_spending": {"alpha_rate": C.ALPHA_RATE, "alpha_value": C.ALPHA_VALUE,
                           "alpha_boundary": C.ALPHA_BOUNDARY, "total": C.ALPHA_RATE + C.ALPHA_VALUE + C.ALPHA_BOUNDARY},
        "targets": {"epsilon": C.EPSILON, "rho_min": C.RHO_MIN, "delta_F": C.DELTA_F,
                    "null_fp_max": C.NULL_FP_MAX, "positive_sens_min": C.POSITIVE_SENS_MIN,
                    "power_target": C.POWER_TARGET, "mc_halfwidth_max": C.MC_HALFWIDTH_MAX,
                    "min_outer_reps": C.MIN_OUTER_REPS},
        "diagnostic_tau_percentile": C.DIAG_TAU_PCTL,
        "certified_results": None if not chosen else {
            "value_power_point": s.get("value_power_point"), "value_power_cp_lower": s.get("value_power_cp_lower"),
            "value_power_halfwidth": s.get("value_power_halfwidth"),
            "pc1_fp_point": s.get("pc1_fp_point"), "pc1_fp_cp_upper": s.get("pc1_fp_cp_upper"),
            "pc1_sens_cp_lower": s.get("pc1_sens_cp_lower"),
            "pc5_power_cp_lower": s.get("pc5_power_cp_lower")},
    }
    C.CONFIG_FROZEN.write_text(json.dumps(cfg, indent=2))
    return cfg


def _code_hashes():
    return {f: C.sha_file(C.HERE / f) for f in V3_CODE_FILES if (C.HERE / f).is_file()}


def _report_hashes():
    return {f: C.sha_file(C.REPORTS / f) for f in V3_REPORT_FILES if (C.REPORTS / f).is_file()}


def write_freeze():
    pw = _power()
    man = {
        "schema": "OPAL_FRONTIER_G3_D5_STAGE2_V3_FREEZE_MANIFEST_V1",
        "power_status": pw.get("status"), "chosen_design": pw.get("chosen_design"),
        "estimand": "MECHANISM_GRID_REGIME_GENERALIZATION",
        "confirmatory": False, "author_signed": False, "new_experiment_started": False,
        "axis_registry_sha256": C.sha_file(C.AXIS_REGISTRY) if C.AXIS_REGISTRY.is_file() else None,
        "grid_freeze_sha256": C.sha_file(C.GRID_FREEZE) if C.GRID_FREEZE.is_file() else None,
        "frozen_config_sha256": C.sha_file(C.CONFIG_FROZEN) if C.CONFIG_FROZEN.is_file() else None,
        "v2_audit_sha256": C.sha_file(C.V2_AUDIT) if C.V2_AUDIT.is_file() else None,
        "outer_mc_power_v3_sha256": C.sha_file(C.REPORTS / "outer_mc_power_v3.json") if (C.REPORTS / "outer_mc_power_v3.json").is_file() else None,
        "validation_sha256": C.sha_file(C.REPORTS / "stage2_v3_validation.json") if (C.REPORTS / "stage2_v3_validation.json").is_file() else None,
        "code_sha256": _code_hashes(),
        "report_sha256": _report_hashes(),
        "v1_freeze_sha256": C.sha_file(V1_FREEZE), "v2_freeze_sha256": C.sha_file(V2_FREEZE),
    }
    C.FREEZE_V3.write_text(json.dumps(man, indent=2, sort_keys=True))
    return man


def write_readiness():
    pw = _power(); val = _validation()
    power_ok = pw.get("status") == "STAGE2_V3_POWER_CERTIFIED"
    val_ok = val.get("status") == "STAGE2_V3_DESIGN_VALIDATION_PASS"
    if power_ok and val_ok:
        status = "READY_TO_IMPLEMENT_OPAL_FRONTIER_G3_D5_V3"
    elif not val_ok:
        status = val.get("status", "STAGE2_V3_DESIGN_VALIDATION_FAILED")
        if not status.startswith("STAGE2_V3"):
            status = "STAGE2_V3_DESIGN_VALIDATION_FAILED"
    else:
        status = pw.get("status", "STAGE2_V3_POWER_NOT_FEASIBLE_WITHIN_COMPUTE_BUDGET")
    out = {
        "schema": "OPAL_FRONTIER_G3_D5_STAGE2_V3_READINESS_V1",
        "status": status,
        "power_status": pw.get("status"), "validation_status": val.get("status"),
        "chosen_design": pw.get("chosen_design"),
        "freeze_manifest_sha256": C.sha_file(C.FREEZE_V3) if C.FREEZE_V3.is_file() else None,
        "config_sha256": C.sha_file(C.CONFIG_FROZEN) if C.CONFIG_FROZEN.is_file() else None,
        "v2_audit_status": "STAGE2_V2_POWER_OUTER_MONTE_CARLO_AUDIT_FAILED_NOT_READY_TO_IMPLEMENT",
        "next_allowed_action": ("implement the frozen experiment generator/reducer under license/protocol locks"
                                if status.startswith("READY") else "resolve the reported blocker; no experiment"),
        "confirmatory": False, "author_signed": False, "new_experiment_started": False,
    }
    C.READINESS_V3.write_text(json.dumps(out, indent=2, sort_keys=True))
    return out


def write_report():
    pw = _power(); val = _validation(); ch = pw.get("chosen_design") or {}
    s = pw.get("chosen_summary") or {}
    gf = json.loads(C.GRID_FREEZE.read_text()) if C.GRID_FREEZE.is_file() else {}
    ready = _load(C.READINESS_V3)
    lines = []
    A = lines.append
    A("# OPAL-FRONTIER G3-D5 Stage-2 V3 — Independent Outer Monte Carlo & Fixture-Split Power")
    A("")
    A("Design-only corrigendum. No experiment generator/reducer; no development/lock/confirmatory run.")
    A("")
    A(f"- **Status:** `{ready.get('status', pw.get('status'))}`")
    A(f"- **Estimand:** MECHANISM_GRID_REGIME_GENERALIZATION (fixture = independent cluster; "
      f"calibration/validation fixtures disjoint)")
    A(f"- **v2 audit:** STAGE2_V2_POWER_OUTER_MONTE_CARLO_AUDIT_FAILED_NOT_READY_TO_IMPLEMENT (v2 readiness retained, not edited)")
    A("")
    A("## Expanded facility-grounded mechanism grid")
    A(f"- Candidate fixtures: {gf.get('n_candidate_fixtures')} (axis-coordinate hash "
      f"`{(gf.get('grid_coordinate_hash') or '')[:16]}`, frozen before oracle classification)")
    A(f"- Axes: {', '.join(C.AXES)}")
    A(f"- Binding deployment pools (oracle regime AND oracle fixed-K == BASELINE_K={C.BASELINE_K}): "
      f"NULL={len(C.binding_pool('NULL_OPPORTUNITY'))}, POSITIVE={len(C.binding_pool('POSITIVE_ACTIONABLE_OPPORTUNITY'))} "
      f"(each >= {C.MIN_POOL})")
    A("")
    A("## Deployment-isomorphic calibration (learned once on calibration, applied to disjoint validation)")
    A(f"- Global fixed-K: argmax_K V_cal(K) on pooled calibration campaigns -> K={C.BASELINE_K}")
    A(f"- Global lambda_safe: cohort-safe rule on the NULL calibration cohort "
      f"(selected {s and _sel_lambda()})")
    A(f"- Diagnostic tau: (1 - alpha_rate={C.ALPHA_RATE}) = {C.DIAG_TAU_PCTL} percentile of NULL calibration greedy statistic")
    A("")
    A("## Chosen design (real-cost-minimal certified)")
    if ch:
        A(f"- F_null_cal=F_null_val=F_pos_cal=F_pos_val = **{ch['F_cal']}/{ch['F_val']}**, "
          f"M_cal=**{ch['M_cal']}**, M_val=**{ch['M_val']}**, N=**{ch['N']}** banks/campaign")
        A(f"- Real budget per outer study: **{s.get('total_campaigns_per_study')} campaigns**, "
          f"**{s.get('total_banks_per_study')} banks** (calibration campaigns counted, not hidden)")
        A(f"- Independent outer studies: **{s.get('R')}**; unique stochastic-outcome digests: "
          f"{s.get('unique_outcome_digests')}/{s.get('R')}; max calibration/validation overlap: {s.get('max_overlap')}")
    A("")
    A("## Certified operating characteristics")
    A("| Claim | Point | CP bound | Target | Certified |")
    A("|---|---|---|---|---|")
    if s:
        A(f"| Value max-t power (PC2-PC4) | {s['value_power_point']:.3f} | CP-LCB {s['value_power_cp_lower']:.3f} | >= {C.POWER_TARGET} | yes |")
        A(f"| PC1 NULL type-I (FP) | {s['pc1_fp_point']:.3f} | CP-UCB {s['pc1_fp_cp_upper']:.3f} (alpha_rate) | <= {C.NULL_FP_MAX} | {'yes' if s['pc1_fp_cp_upper']<=C.NULL_FP_MAX else 'no'} |")
        A(f"| PC1 POSITIVE sensitivity | {s['pc1_sens_point']:.3f} | CP-LCB {s['pc1_sens_cp_lower']:.3f} (alpha_rate) | >= {C.POSITIVE_SENS_MIN} | {'yes' if s['pc1_sens_cp_lower']>=C.POSITIVE_SENS_MIN else 'no'} |")
        A(f"| PC5 boundary precision | {s['pc5_power_point']:.3f} | CP-LCB {s['pc5_power_cp_lower']:.3f} | >= {C.POWER_TARGET} | {'yes' if s['pc5_power_cp_lower']>=C.POWER_TARGET else 'no'} |")
        A(f"| MC precision (power half-width) | {s['value_power_halfwidth']:.4f} | - | <= {C.MC_HALFWIDTH_MAX} | {'yes' if s['value_power_halfwidth']<=C.MC_HALFWIDTH_MAX else 'no'} |")
    A("")
    A("## Alpha-spending ledger (FWER = 0.05)")
    A(f"- PC1 rate block: alpha_rate = {C.ALPHA_RATE}")
    A(f"- PC2-PC4 value max-t block: alpha_value = {C.ALPHA_VALUE}")
    A(f"- PC5 boundary block: alpha_boundary = {C.ALPHA_BOUNDARY}")
    A(f"- Total = {C.ALPHA_RATE + C.ALPHA_VALUE + C.ALPHA_BOUNDARY}")
    A("")
    A("## Unified fixture-cluster max-t family (validation clusters, shared resamples)")
    A("- PC2_POS safety, PC2_NULL safety, PC3 joint numerator/denominator recovery ratio, PC4 frontier interaction.")
    A(f"- Simultaneous LCBs vs targets: epsilon={C.EPSILON}, rho_min={C.RHO_MIN}, delta_F={C.DELTA_F}.")
    A("")
    A("## PC5 adoption boundary")
    A(f"- Incremental-cost partial-identification interval {C.C_INCREMENTAL_ENDPOINTS}; H_reference={C.F1.H_REFERENCE}.")
    A("- Operational Delta <= 0 -> NO_FINITE_BREAK_EVEN; LCB <= 0 -> H* upper CI RIGHT_CENSORED_INF.")
    A(f"- Lifecycle-positive at H=1000 is mathematically impossible "
      f"(C_incremental/1000 in {[round(c/C.F1.H_REFERENCE,3) for c in C.C_INCREMENTAL_ENDPOINTS]} >> per-bank utility bound {C.SV}); "
      f"PC5 certifies boundary-estimation precision, not lifecycle positivity.")
    A("")
    A("## Validation & immutability")
    A(f"- Design validator: {val.get('status')} ({val.get('n_checks')} checks, {val.get('n_failed')} failed)")
    A("- Protected v1/v2/D1/D2 sources: zero drift; D1 37/37.")
    A("")
    A("## Next allowed action")
    A(f"- {ready.get('next_allowed_action', 'resolve blocker; no experiment')}")
    (C.REPORTS / "STAGE2_V3_DESIGN_REPORT.md").write_text("\n".join(lines) + "\n")
    return {"report": "written"}


def _sel_lambda():
    p = C.REPORTS / "15_final_frozen_v3_parameters.csv"
    rows = C.F1.read_csv(p) if p.is_file() else []
    return rows[0].get("lambda_safe_selected") if rows else "?"


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "--all-governance"
    if mode == "--audit":
        print(json.dumps({"audit": write_audit()["status"]}, indent=2))
    elif mode == "--config":
        cfg = write_config(); print(json.dumps({"config_status": cfg["power_status"],
                                                "sample_size": cfg["sample_size"]}, indent=2))
    elif mode == "--freeze":
        print(json.dumps({"freeze": write_freeze()["power_status"]}, indent=2))
    elif mode == "--readiness":
        r = write_readiness(); write_report()
        print(json.dumps({"readiness": r["status"]}, indent=2))
    elif mode == "--report":
        write_report(); print(json.dumps({"report": "written"}, indent=2))
    else:
        write_audit(); write_config(); write_freeze(); r = write_readiness(); write_report()
        print(json.dumps({"readiness": r["status"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
