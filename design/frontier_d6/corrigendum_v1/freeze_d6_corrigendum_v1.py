"""D6 CORRIGENDUM V1 — freeze + readiness.

Writes (only if the corrected design is genuinely feasible AND the validator passed) the frozen config, the
freeze manifest, and the corrigendum readiness. The old (revoked) D6 readiness/config are NOT touched. No
experiment is run and no final validation seed is created (it is required at the future run gate).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2] / "src"))
import d6c_common as D                 # noqa: E402
import compute_d6c_power as P          # noqa: E402
from opal import frontier_d5_common as FC   # noqa: E402

GOV = D.GOV
FROZEN_CFG = D.ROOT / "config" / "opal_frontier_g3_d6_corrigendum_v1_frozen.json"
FREEZE = GOV / "OPAL_FRONTIER_G3_D6_CORRIGENDUM_V1_FREEZE_MANIFEST.json"
READINESS = GOV / "OPAL_FRONTIER_G3_D6_CORRIGENDUM_V1_READINESS.json"
SRC = ["d6c_common.py", "compute_d6c_power.py", "register_v1.py", "snapshot_and_revoke.py",
       "validate_d6_corrigendum_v1.py", "freeze_d6_corrigendum_v1.py"]


def _sf(p):
    return FC.sha_file(p) if Path(p).is_file() else None


def _write_revoked_readiness_audit():
    """Report 01: the revoked old-D6 readiness + its 10 defects (kept with the corrigendum report set)."""
    rr = FC.load_json(GOV / "OPAL_FRONTIER_G3_D6_DESIGN_READINESS_REVOCATION_V1.json")
    sr = FC.load_json(GOV / "OPAL_FRONTIER_G3_D6_VALIDATION_SEED_REVOCATION_V1.json")
    rows = [{"revoked_readiness": "READY_TO_IMPLEMENT_OPAL_FRONTIER_G3_D6",
             "revocation_status": rr["status"], "implementation_permitted": rr["implementation_permitted"],
             "experiment_run_permitted": rr["experiment_run_permitted"],
             "old_validation_seed_status": sr["old_validation_seed_status"], "defect_index": i, "defect": d}
            for i, d in enumerate(rr["defects"], 1)]
    FC.write_csv(D.REPORTS / "01_revoked_readiness_audit.csv", rows)


def run():
    _write_revoked_readiness_audit()
    res = FC.load_json(P.RESULT)
    valf = D.REPORTS / "d6_corrigendum_v1_validation.json"
    val = FC.load_json(valf) if valf.is_file() else {}
    best = res.get("selected_design")
    feasible = (res.get("status") == "READY_TO_IMPLEMENT_OPAL_FRONTIER_G3_D6_CORRIGENDUM_V1"
                and val.get("status") == "D6_CORRIGENDUM_V1_VALIDATION_PASS" and best is not None)

    if feasible:
        cfg = {"schema": "OPAL_FRONTIER_G3_D6_CORRIGENDUM_V1_FROZEN_CONFIG", "study_id": "OPAL_FRONTIER_G3_D6_CORRIGENDUM_V1",
               "status": "READY_TO_IMPLEMENT", "experiment_run_permitted": False, "implementation_permitted": True,
               "supersedes_revoked": "OPAL_FRONTIER_G3_D6_DESIGN_READINESS (revoked)",
               "method": "NEYMAN_PEARSON_CONFORMAL_RISK_CONTROL_FIXTURE_LEVEL",
               "population": "CONTINUOUS_MECHANISM_POPULATION_V1", "primary_unit": "distinct_fixture_one_fresh_campaign",
               "m_primary": D.M_PRIMARY, "banks_per_campaign": D.BANKS_PER_CAMPAIGN, "n_pos_cal": 0,
               "binding_claim": "PC1_D6_NULL_RISK_CONTROL: exact-CP UCB(NULL FPR, alpha=0.005) <= 0.05",
               "sensitivity_role": "ESTIMATION_ONLY", "fpr_target": D.FPR_TARGET, "risk_alpha": D.RISK_ALPHA,
               "alpha_MC": D.ALPHA_MC, "assurance_target_cp_lcb": D.ASSURANCE_TARGET,
               "point_success_target": D.POINT_SUCCESS_TARGET, "sensitivity_ci_halfwidth_target": D.SENS_CI_HALFWIDTH_TARGET,
               "fallback_rate_target": D.FALLBACK_TARGET, "epsilon": D.EPSILON,
               "threshold_calibration": "TUNING_SCORE_ORDER_STATISTIC_CLASS; lowest tau with tuning CP-UCB(0.005)<=0.05; "
                                        "independent risk-lock; independent validation; fallback ABSTAIN/ALWAYS_FIXED_K",
               "selected_design": {k: best[k] for k in ("n_tune", "n_lock", "n_nval", "n_pval", "total_fixtures",
                                                        "total_campaigns", "total_banks")},
               "planned_operating_R0": best["operating_R0_mean"],
               "planned_assurance_point": best["assurance_point"], "planned_assurance_cp_lcb": best["assurance_cp_lcb"],
               "planned_sensitivity_estimate": best["sensitivity_estimate"],
               "planned_sensitivity_ci_halfwidth": best["sensitivity_ci_halfwidth"],
               "planned_fallback_rate": best["fallback_rate"],
               "validation_seed_required_at_future_run_gate": True, "author_signed": False, "confirmatory": False}
        FC.write_json(FROZEN_CFG, cfg)

    manifest = {"schema": "OPAL_FRONTIER_G3_D6_CORRIGENDUM_V1_FREEZE_MANIFEST", "design_status": res.get("status"),
                "validation_status": val.get("status"), "feasible": bool(feasible),
                "result_sha256": _sf(P.RESULT), "validation_sha256": _sf(valf),
                "population_registry_sha256": _sf(D.CONT_POP), "seed_registry_sha256": _sf(D.SEED_REGISTRY),
                "readiness_revocation_sha256": _sf(GOV / "OPAL_FRONTIER_G3_D6_DESIGN_READINESS_REVOCATION_V1.json"),
                "seed_revocation_sha256": _sf(GOV / "OPAL_FRONTIER_G3_D6_VALIDATION_SEED_REVOCATION_V1.json"),
                "precorrigendum_snapshot_sha256": _sf(GOV / "OPAL_FRONTIER_G3_D6_PRECORRIGENDUM_V1_HASHES.json"),
                "preregistration_sha256": _sf(D.ROOT / "protocol" / "OPAL_FRONTIER_G3_D6_PREREGISTRATION_CORRIGENDUM_V1.md"),
                "template_config_sha256": _sf(D.ROOT / "config" / "opal_frontier_g3_d6_corrigendum_v1.template.json"),
                "frozen_config_sha256": _sf(FROZEN_CFG),
                "design_code_sha256": {f: _sf(HERE / f) for f in SRC if (HERE / f).is_file()},
                "report_sha256": {p.name: _sf(p) for p in sorted(D.REPORTS.glob("*.csv"))},
                "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    FC.write_json(FREEZE, manifest)

    readiness = {"schema": "OPAL_FRONTIER_G3_D6_CORRIGENDUM_V1_READINESS",
                 "status": ("READY_TO_IMPLEMENT_OPAL_FRONTIER_G3_D6_CORRIGENDUM_V1" if feasible
                            else "OPAL_FRONTIER_G3_D6_CORRIGENDUM_V1_DESIGN_NOT_FEASIBLE"),
                 "implementation_permitted": bool(feasible), "experiment_run_permitted": False,
                 "smoke_permitted": False, "validation_permitted": False,
                 "supersedes": "OPAL_FRONTIER_G3_D6_DESIGN_READINESS_REVOCATION_V1",
                 "validation_status": val.get("status"),
                 "validation_seed_required_at_future_run_gate": True,
                 "freeze_manifest_sha256": _sf(FREEZE), "frozen_config_sha256": _sf(FROZEN_CFG),
                 "binding_claim": "PC1_D6_NULL_RISK_CONTROL", "sensitivity_role": "ESTIMATION_ONLY",
                 "selected_design": best,
                 "next_allowed_action": ("implement the D6 pipeline under this frozen design and validate it with a "
                                         "run-gate-supplied secret validation seed (NOT in this task)" if feasible
                                         else "STOP: report the minimum feasibility boundary; do not relax 0.05 or "
                                              "restore a sensitivity threshold"),
                 "author_signed": False}
    FC.write_json(READINESS, readiness)
    return {"design_status": res.get("status"), "validation_status": val.get("status"),
            "readiness": readiness["status"], "implementation_permitted": readiness["implementation_permitted"],
            "experiment_run_permitted": readiness["experiment_run_permitted"], "frozen_config": FROZEN_CFG.is_file()}


def main():
    print(json.dumps(run(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
