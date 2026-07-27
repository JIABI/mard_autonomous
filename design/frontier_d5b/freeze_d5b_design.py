"""Freeze the D5B design stage and write the terminal adjudication. Because the design is NOT feasible, this
writes the design-freeze manifest, a DESIGN readiness marker with independent_validation_permitted=false, and
the final adjudication. No frozen experiment config, model deployment run, smoke, or validation is produced."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))
import d5b_common as D                 # noqa: E402
from opal import frontier_d5_common as FC   # noqa: E402

GOV = FC.ROOT / "governance"
FREEZE = GOV / "OPAL_FRONTIER_G3_D5B_DESIGN_FREEZE_MANIFEST.json"
READINESS = GOV / "OPAL_FRONTIER_G3_D5B_DESIGN_READINESS.json"
FINAL = GOV / "OPAL_FRONTIER_G3_D5B_FINAL_ADJUDICATION.json"
DESIGN_FILES = ["d5b_common.py", "enumerate_unused_fixture_pool.py", "compute_d5b_power.py",
                "validate_d5b_design.py", "freeze_d5b_design.py"]


def _sf(p):
    return FC.sha_file(p) if Path(p).is_file() else None


def run():
    res = FC.load_json(D.REPORTS / "D5B_DESIGN_RESULT.json")
    val = FC.load_json(D.REPORTS / "d5b_design_validation.json") if (D.REPORTS / "d5b_design_validation.json").is_file() else {}
    mf = FC.load_json(D.MODEL_FREEZE)
    feasible = res.get("status") == "READY_TO_IMPLEMENT_OPAL_FRONTIER_G3_D5B"

    manifest = {"schema": "OPAL_FRONTIER_G3_D5B_DESIGN_FREEZE_MANIFEST",
                "design_status": res.get("status"), "design_validation_status": val.get("status"),
                "model_freeze_status": mf.get("status"),
                "design_result_sha256": _sf(D.REPORTS / "D5B_DESIGN_RESULT.json"),
                "design_validation_sha256": _sf(D.REPORTS / "d5b_design_validation.json"),
                "model_freeze_sha256": _sf(D.MODEL_FREEZE), "unused_pool_sha256": _sf(D.UNUSED_POOL),
                "preregistration_sha256": _sf(FC.ROOT / "protocol" / "OPAL_FRONTIER_G3_D5B_PREREGISTRATION.md"),
                "template_config_sha256": _sf(FC.ROOT / "config" / "opal_frontier_g3_d5b.template.json"),
                "design_code_sha256": {f: _sf(HERE / f) for f in DESIGN_FILES if (HERE / f).is_file()},
                "report_sha256": {p.name: _sf(p) for p in sorted(D.REPORTS.glob("*.csv"))},
                "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    FC.write_json(FREEZE, manifest)

    readiness = {"schema": "OPAL_FRONTIER_G3_D5B_DESIGN_READINESS",
                 "status": res.get("status"),
                 "independent_validation_permitted": bool(feasible),
                 "design_validation_status": val.get("status"),
                 "model_freeze_status": mf.get("status"),
                 "freeze_manifest_sha256": _sf(FREEZE),
                 "next_allowed_action": ("implement the frozen D5B validation pipeline" if feasible
                                         else "STOP: no independent validation; re-design the diagnostic in a future study"),
                 "author_signed": False}
    FC.write_json(READINESS, readiness)

    fg = res.get("finite_grid_truth", {})
    adj = {"schema": "OPAL_FRONTIER_G3_D5B_FINAL_ADJUDICATION",
           "status": res.get("status"),
           "pipeline_validation_status": val.get("status"),
           "scientific_evidence_eligible": False,
           "individual_claim_status": "NOT_EVALUATED_DESIGN_NOT_FEASIBLE",
           "joint_primary_success": False,
           "superpopulation_transport_status": "DESCRIPTIVE_ONLY_NOT_EVALUATED",
           "rerun_permitted": False,
           "independent_validation_run": False, "independent_validation_permitted": bool(feasible),
           "binding_constraint": res.get("binding_constraint"),
           "finite_grid_truth": fg,
           "min_M_census_for_pc1_pos_point_power_0p90": res.get("min_M_census_for_pc1_pos_point_power_0p90"),
           "registered_M_cap": res.get("registered_M_cap"),
           "max_pc1_joint_power_over_coverage_valid_grid": res.get("max_pc1_joint_power_over_coverage_valid_grid"),
           "d5_results_unchanged": True,
           "honest_statement": ("the finite-grid corrective fixed the PC1 estimand/inference unit, but the "
                                "frozen D5 diagnostic achieves only ~0.902 POSITIVE per-campaign sensitivity "
                                "(at the 0.90 target); PC1 cannot be validated within the registered fixture/"
                                "campaign grid (max PC1 joint power ~0.10, needs ~260 campaigns/fixture vs cap "
                                "16). tau and the margin are frozen and may not be changed."),
           "next_step": ("a future study must re-design the diagnostic (tau / decision rule) and choose the "
                         "finite-grid vs superpopulation estimand explicitly; D5B is NOT re-run"),
           "author_signed": False,
           "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    FC.write_json(FINAL, adj)
    return {"design_status": res.get("status"), "readiness": readiness["status"],
            "independent_validation_permitted": readiness["independent_validation_permitted"],
            "final": adj["status"]}


def main():
    r = run()
    print(json.dumps(r, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
