"""Freeze the D6 design and emit readiness. On READY_TO_IMPLEMENT this writes the frozen config (selected
design), the design-freeze manifest and the design-readiness marker with experiment_run_permitted=false. No
experiment generator/smoke/validation is written or run."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))
import d6_common as D                 # noqa: E402
from opal import frontier_d5_common as FC   # noqa: E402

GOV = FC.ROOT / "governance"
FREEZE = GOV / "OPAL_FRONTIER_G3_D6_DESIGN_FREEZE_MANIFEST.json"
READINESS = GOV / "OPAL_FRONTIER_G3_D6_DESIGN_READINESS.json"
FROZEN_CFG = FC.ROOT / "config" / "opal_frontier_g3_d6_frozen.json"
DESIGN_FILES = ["d6_common.py", "continuous_population.py", "compute_d6_power.py", "validate_d6_design.py",
                "freeze_d6_design.py"]


def _sf(p):
    return FC.sha_file(p) if Path(p).is_file() else None


def run():
    res = FC.load_json(D.REPORTS / "D6_DESIGN_RESULT.json")
    val = FC.load_json(D.REPORTS / "d6_design_validation.json") if (D.REPORTS / "d6_design_validation.json").is_file() else {}
    feasible = (res.get("status") == "READY_TO_IMPLEMENT_OPAL_FRONTIER_G3_D6") and (val.get("status") == "D6_DESIGN_VALIDATION_PASS")
    best = res.get("selected_design")

    if feasible and best:
        cfg = {"schema": "OPAL_FRONTIER_G3_D6_FROZEN_CONFIG_V1", "study_id": "OPAL_FRONTIER_G3_D6",
               "status": "READY_TO_IMPLEMENT", "experiment_run_permitted": False,
               "method": "NEYMAN_PEARSON_CONFORMAL_RISK_CONTROL",
               "binding_claim": "PC1_D6_NULL_RISK_CONTROL: independent-validation UCB(NULL FPR) <= 0.05",
               "sensitivity_role": "ESTIMATION_ONLY", "fpr_target": 0.05, "risk_alpha": D.RISK_ALPHA,
               "alpha_MC_coverage": D.ALPHA_MC, "assurance_target": D.ASSURANCE_TARGET,
               "point_success_target": D.POINT_SUCCESS_TARGET, "sensitivity_ci_halfwidth_target": D.SENS_CI_HALFWIDTH_TARGET,
               "epsilon": D.EPSILON, "banks_per_campaign": D.BANKS_PER_CAMPAIGN,
               "population": "CONTINUOUS_MECHANISM_POPULATION_V1", "threshold_calibration": "SPLIT_NP_TUNING_RISK_LOCK",
               "fallback": "ALWAYS_FIXED_K / ABSTAIN",
               "selected_design": {k: best[k] for k in ("n_null_tuning", "n_null_risk_lock", "n_pos_cal",
                                                         "n_null_val", "n_pos_val", "M", "total_fixtures",
                                                         "total_campaigns", "total_banks")},
               "planned_operating_fpr": best["operating_fpr"], "planned_risk_control_assurance": best["risk_control_assurance"],
               "planned_sensitivity_estimate": best["sensitivity_estimate"], "planned_sensitivity_ci_halfwidth": best["sensitivity_ci_halfwidth"],
               "author_signed": False, "confirmatory": False}
        FC.write_json(FROZEN_CFG, cfg)

    manifest = {"schema": "OPAL_FRONTIER_G3_D6_DESIGN_FREEZE_MANIFEST", "design_status": res.get("status"),
                "design_validation_status": val.get("status"), "feasible": bool(feasible),
                "design_result_sha256": _sf(D.REPORTS / "D6_DESIGN_RESULT.json"),
                "design_validation_sha256": _sf(D.REPORTS / "d6_design_validation.json"),
                "continuous_population_sha256": _sf(D.CONT_POP), "seed_commitment_sha256": _sf(D.SEED_COMMIT),
                "preregistration_sha256": _sf(FC.ROOT / "protocol" / "OPAL_FRONTIER_G3_D6_PREREGISTRATION.md"),
                "template_config_sha256": _sf(FC.ROOT / "config" / "opal_frontier_g3_d6.template.json"),
                "frozen_config_sha256": _sf(FROZEN_CFG),
                "design_code_sha256": {f: _sf(HERE / f) for f in DESIGN_FILES if (HERE / f).is_file()},
                "report_sha256": {p.name: _sf(p) for p in sorted(D.REPORTS.glob("*.csv"))},
                "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    FC.write_json(FREEZE, manifest)

    readiness = {"schema": "OPAL_FRONTIER_G3_D6_DESIGN_READINESS",
                 "status": ("READY_TO_IMPLEMENT_OPAL_FRONTIER_G3_D6" if feasible else "OPAL_FRONTIER_G3_D6_DESIGN_NOT_FEASIBLE"),
                 "experiment_run_permitted": False,
                 "design_validation_status": val.get("status"),
                 "freeze_manifest_sha256": _sf(FREEZE), "frozen_config_sha256": _sf(FROZEN_CFG),
                 "binding_claim": "PC1_D6_NULL_RISK_CONTROL", "sensitivity_role": "ESTIMATION_ONLY",
                 "selected_design": best,
                 "next_allowed_action": ("implement + independently validate the D6 pipeline under the frozen design "
                                         "(NOT in this task)" if feasible else "STOP: report minimum feasibility boundary"),
                 "author_signed": False}
    FC.write_json(READINESS, readiness)
    return {"design_status": res.get("status"), "readiness": readiness["status"],
            "experiment_run_permitted": readiness["experiment_run_permitted"], "frozen_config": FROZEN_CFG.is_file()}


def main():
    r = run()
    print(json.dumps(r, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
