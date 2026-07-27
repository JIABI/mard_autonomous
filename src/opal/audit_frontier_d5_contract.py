"""Step 0 — implementation contract audit (read-only, fail-closed).

Compares the frozen protocol, frozen config, v3 readiness, v3 freeze manifest and v3 design reports and
verifies the six binding interpretations REQUIRED before any scientific implementation is written:
  2.1 fixed-K is a SINGLE GLOBAL baseline (calibration-learned), applied to all validation fixtures;
  2.2 lambda_safe is a SINGLE GLOBAL value from NULL calibration only;
  2.3 diagnostic tau from NULL calibration at the (1-alpha_rate) percentile;
  2.4 formal fixtures come from the binding pools (regime AND oracle fixed_K == 1), each pool >= 160;
  2.5 WEAK stratum is NOT sampled in the v3 primary budget;
  2.6 all frozen numbers agree across artifacts.
Emits governance/OPAL_FRONTIER_G3_D5_IMPLEMENTATION_CONTRACT_AUDIT.json. On any inconsistency the status is
a precise fail-closed marker (e.g. IMPLEMENTATION_CONTRACT_INCONSISTENT_GLOBAL_FIXED_K).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from opal import frontier_d5_common as FC  # noqa: E402

OUT = FC.ROOT / "governance" / "OPAL_FRONTIER_G3_D5_IMPLEMENTATION_CONTRACT_AUDIT.json"


def run():
    cfg = FC.load_json(FC.CONFIG_FROZEN)
    proto = FC.PROTOCOL.read_text()
    ready = FC.load_json(FC.V3_READINESS)
    freeze = FC.load_json(FC.V3_FREEZE)
    checks = {}
    conflicts = []

    dep = cfg.get("deployment_isomorphic_calibration", {})
    ss = cfg.get("sample_size", {})

    # 2.1 global fixed-K
    fk = dep.get("fixed_K", "")
    fk_global = ("global" in fk.lower()) and ("all validation fixtures" in fk.lower())
    proto_fk_global = ("argmax_K V(K)" in proto and "only" in proto and "validation never" in proto.lower())
    checks["2_1_global_fixed_K"] = bool(fk_global and proto_fk_global
                                        and "fixture-specific" not in fk.lower()
                                        and "per fixture" not in fk.lower()
                                        and cfg["expanded_grid"]["baseline_reservation_K"] == FC.BASELINE_K)
    if not checks["2_1_global_fixed_K"]:
        conflicts.append(("IMPLEMENTATION_CONTRACT_INCONSISTENT_GLOBAL_FIXED_K",
                          "config.deployment_isomorphic_calibration.fixed_K", fk,
                          "config/protocol do not unambiguously specify a single global calibration-learned fixed-K"))

    # 2.2 single global lambda_safe on NULL calibration
    ls = dep.get("lambda_safe", "")
    checks["2_2_global_lambda_safe_null_cal"] = bool(
        "single global" in ls.lower() and "null calibration" in ls.lower()
        and "not re-calibrated per fixture" in ls.lower()
        and "λ_safe" in proto and "only" in proto)
    if not checks["2_2_global_lambda_safe_null_cal"]:
        conflicts.append(("IMPLEMENTATION_CONTRACT_INCONSISTENT_LAMBDA_SAFE",
                          "config.deployment_isomorphic_calibration.lambda_safe", ls,
                          "lambda_safe must be one global value selected on NULL calibration only"))

    # 2.3 tau from NULL calibration at (1-alpha_rate)
    tau = dep.get("diagnostic_tau", "")
    checks["2_3_tau_null_cal_percentile"] = bool(
        "null calibration" in tau.lower() and "percentile" in tau.lower()
        and abs(cfg.get("diagnostic_tau_percentile", 0) - (1 - cfg["alpha_spending"]["alpha_rate"])) < 1e-12)
    if not checks["2_3_tau_null_cal_percentile"]:
        conflicts.append(("IMPLEMENTATION_CONTRACT_INCONSISTENT_TAU",
                          "config.deployment_isomorphic_calibration.diagnostic_tau", tau,
                          "tau must be the (1-alpha_rate) NULL-calibration percentile"))

    # 2.4 binding pools (regime AND oracle fixed_K == 1) each >= 160, and equal to config record
    nb = len(FC.binding_pool("NULL_OPPORTUNITY")); pb = len(FC.binding_pool("POSITIVE_ACTIONABLE_OPPORTUNITY"))
    checks["2_4_binding_pool"] = bool(nb >= 160 and pb >= 160
                                      and cfg["expanded_grid"]["binding_null_pool"] == nb
                                      and cfg["expanded_grid"]["binding_positive_pool"] == pb)
    if not checks["2_4_binding_pool"]:
        conflicts.append(("IMPLEMENTATION_CONTRACT_INCONSISTENT_BINDING_POOL",
                          "config.expanded_grid.binding_*_pool", f"NULL={nb},POS={pb}",
                          "binding pools must match the frozen config and be >= 160"))

    # 2.5 WEAK not sampled in primary budget (only NULL and POSITIVE strata carry formal fixtures)
    checks["2_5_weak_not_sampled"] = bool(
        all(k in ss for k in ("F_null_cal", "F_null_val", "F_pos_cal", "F_pos_val"))
        and not any("weak" in str(k).lower() for k in ss)
        and "WEAK" in proto)   # weak defined in protocol as descriptive only
    if not checks["2_5_weak_not_sampled"]:
        conflicts.append(("IMPLEMENTATION_CONTRACT_INCONSISTENT_WEAK",
                          "config.sample_size", str(ss),
                          "WEAK must not be sampled in the v3 primary budget"))

    # 2.6 numeric agreement across artifacts
    num_ok = (ss.get("F_null_cal") == ss.get("F_null_val") == ss.get("F_pos_cal") == ss.get("F_pos_val") == 24
              and ss.get("M_cal") == 1 and ss.get("M_val") == 2 and ss.get("banks_per_campaign") == 200
              and ss.get("campaigns_per_outer_study") == 144 and ss.get("banks_per_outer_study") == 28800
              and cfg["alpha_spending"]["alpha_rate"] == FC.ALPHA_RATE
              and cfg["alpha_spending"]["alpha_value"] == FC.ALPHA_VALUE
              and cfg["alpha_spending"]["alpha_boundary"] == FC.ALPHA_BOUNDARY
              and abs(cfg["targets"]["epsilon"] - FC.EPSILON) < 1e-15
              and cfg["targets"]["rho_min"] == FC.RHO_MIN and cfg["targets"]["delta_F"] == FC.DELTA_F
              and cfg["targets"]["null_fp_max"] == FC.NULL_FP_MAX
              and cfg["targets"]["positive_sens_min"] == FC.POSITIVE_SENS_MIN
              and cfg["retained_frozen"]["cost_c_incremental_endpoints"] == FC.C_INCREMENTAL_ENDPOINTS
              and cfg["retained_frozen"]["h_scenarios"] == FC.H_SCENARIOS
              and [pid for pid, _l, _g in FC.CORE_LAMBDA_GRID] == cfg["retained_frozen"]["lambda_family"])
    checks["2_6_numeric_agreement"] = bool(num_ok)
    if not num_ok:
        conflicts.append(("IMPLEMENTATION_CONTRACT_NUMERIC_MISMATCH", "config vs engine constants",
                          "see sample_size/alpha/targets", "frozen numbers disagree across artifacts"))

    # readiness / freeze coherence
    checks["ready_status"] = ready.get("status") == "READY_TO_IMPLEMENT_OPAL_FRONTIER_G3_D5_V3"
    checks["freeze_binds_config"] = freeze.get("frozen_config_sha256") == FC.sha_file(FC.CONFIG_FROZEN)
    checks["estimand_generalization"] = cfg.get("estimand") == "MECHANISM_GRID_REGIME_GENERALIZATION"

    # documentation-vs-machine-contract conflicts (Sec. 5): reported, NOT blocking (machine contract is authoritative)
    proto_flat = " ".join(proto.split())
    doc_conflicts = []
    if "97th percentile" in proto_flat and abs(cfg.get("diagnostic_tau_percentile", 0) - 0.99) < 1e-12:
        doc_conflicts.append({"id": "tau_percentile", "protocol_prose": "97th percentile",
                              "machine_contract": "diagnostic_tau_percentile=0.99 (=1-alpha_rate)",
                              "classification": "DOCUMENTATION_INCONSISTENCY",
                              "executed_value": 0.99, "tau_recomputed": False,
                              "future_requirement": "protocol amendment to 99th percentile before lock-validation"})
    if "one multiplicity family" in proto_flat and len([cfg["alpha_spending"][k] for k in ("alpha_rate", "alpha_value", "alpha_boundary")]) == 3:
        doc_conflicts.append({"id": "multiplicity", "protocol_prose": "one multiplicity family (7 members)",
                              "machine_contract": "three preallocated alpha blocks 0.01/0.035/0.005 (total 0.05)",
                              "classification": "DOCUMENTATION_TO_MACHINE_CONTRACT_INCONSISTENCY",
                              "multiplicity_reconstructed_from_results": False,
                              "future_requirement": "revise and re-freeze protocol text before lock-validation"})
    checks["doc_conflicts_detected_and_reported"] = (len(doc_conflicts) == 2)

    all_ok = all(checks.values()) and not conflicts
    if all_ok:
        status = "IMPLEMENTATION_CONTRACT_AUDIT_PASS"
    else:
        status = conflicts[0][0] if conflicts else "IMPLEMENTATION_CONTRACT_AUDIT_FAILED"
    out = {"schema": "OPAL_FRONTIER_G3_D5_IMPLEMENTATION_CONTRACT_AUDIT_V1", "status": status,
           "checks": checks, "conflicts": [{"marker": c[0], "field": c[1], "value": c[2], "reason": c[3]}
                                           for c in conflicts],
           "authoritative_interpretation": {
               "fixed_K": "SINGLE GLOBAL argmax_K V_cal(K) on pooled calibration; applied to all validation fixtures",
               "lambda_safe": "SINGLE GLOBAL cohort-safe lambda on NULL calibration fixtures only",
               "diagnostic_tau": "(1-alpha_rate)=0.99 percentile of NULL-calibration greedy statistic",
               "weak_stratum": "NOT_SAMPLED_IN_V3_PRIMARY_BUDGET",
               "note": "config/protocol are authoritative; any fixture-specific K_base wording in design-stage "
                       "comments is NOT adopted"},
           "binding_pools": {"NULL": nb, "POSITIVE": pb},
           "documentation_conflicts": doc_conflicts,
           "config_sha256": FC.sha_file(FC.CONFIG_FROZEN), "protocol_sha256": FC.sha_file(FC.PROTOCOL)}
    FC.write_json(OUT, out)
    return out


def main():
    out = run()
    print(json.dumps({"status": out["status"], "checks_failed": [k for k, v in out["checks"].items() if not v],
                      "conflicts": out["conflicts"]}, indent=2))
    return 0 if out["status"] == "IMPLEMENTATION_CONTRACT_AUDIT_PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
