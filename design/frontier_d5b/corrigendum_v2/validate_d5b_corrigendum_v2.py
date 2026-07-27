"""Validate the D5B design corrigendum V2 (fail-closed) and write the superseding final adjudication V2.
Checks: v1 source unchanged, exact-MC coverage UCB used, component alpha 0.005, degenerate M rejected,
total-vs-per-fixture units, exact power inversion, exposed-grid status, independent validation still
prohibited, and the DESIGN_NOT_FEASIBLE verdict unchanged."""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[2] / "src"))
import d5b_common as D                 # noqa: E402
from opal import frontier_d5_common as FC   # noqa: E402

REPORTS = FC.ROOT / "reports" / "opal_frontier_g3_d5b_design_corrigendum_v2"
SNAP = FC.ROOT / "governance" / "OPAL_FRONTIER_G3_D5B_PRECORRIGENDUM_V2_HASHES.json"
FINAL_V2 = FC.ROOT / "governance" / "OPAL_FRONTIER_G3_D5B_FINAL_ADJUDICATION_V2.json"


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def run():
    res = FC.load_json(REPORTS / "D5B_DESIGN_CORRIGENDUM_V2_RESULT.json")
    cov = FC.read_csv(REPORTS / "02_exact_mc_coverage_reassessment.csv")
    deg = FC.read_csv(REPORTS / "03_degenerate_variance_audit.csv")
    unit = FC.read_csv(REPORTS / "06_unit_reconciliation_260_vs_302k.csv")
    exposed = FC.read_csv(REPORTS / "07_exposed_fixture_registry.csv")[0]
    ch = {}

    # v1 immutable (corrigendum wrote only to v2 paths)
    snap = FC.load_json(SNAP)
    drift = [rel for rel, rec in snap["files"].items() if not Path(rel).is_file() or FC.sha_file(rel) != rec["sha256"]]
    ch["01_d5b_v1_source_unchanged"] = (len(drift) == 0)
    # exact-MC coverage UCB present and rule uses component alpha (not point+tolerance)
    ch["02_exact_mc_coverage_used"] = all(("error_rate_exact_UCB" in r and "error_count" in r and "R" in r) for r in cov)
    ch["03_component_alpha_0005"] = all(_f(r["component_alpha"]) == 0.005 for r in cov)
    ch["04_alpha_MC_registered"] = all(_f(r["alpha_MC_coverage"]) == 0.01 for r in cov)
    # a bound is valid ONLY if exact UCB <= 0.005 (never point <= alpha+tolerance)
    ch["05_validity_by_exact_ucb"] = all((r["coverage_valid"] in ("True", "true")) == (_f(r["error_rate_exact_UCB"]) <= 0.005 and r["degenerate"] not in ("True", "true")) for r in cov)
    # the erroneous v1 example (POS_boundary err ~0.0148) is NOT valid at 0.005
    posb = [r for r in cov if r["truth_zone"] == "POS_boundary"]
    ch["06_pos_boundary_not_spuriously_valid"] = all((r["coverage_valid"] in ("False", "false")) for r in posb if _f(r["error_rate_exact_UCB"]) > 0.005)
    # degenerate M in {1,2} rejected
    ch["07_degenerate_m12_rejected"] = all((r["coverage_valid"] in ("False", "false")) for r in deg if int(r["M"]) <= 2)
    ch["08_degeneracy_reason_recorded"] = any(r["degeneracy_reason"] == "WITHIN_FIXTURE_VARIANCE_COLLAPSE" for r in deg)
    # units: per-fixture vs total explicitly separated
    keys = {r["quantity"] for r in FC.read_csv(REPORTS / "05_required_campaign_units.csv")}
    ch["09_units_separated"] = ("number_of_positive_fixtures" in keys
                                and "n_total_campaign_observations_required" in keys
                                and any("campaigns_per_fixture" in k for k in keys))
    # 260 total power near zero; per-fixture census total is ~10^5
    ch["10_260_total_low_power"] = res["n_total_260_power"] < 0.05
    ch["11_total_is_hundreds_of_thousands"] = res["total_campaigns_required"] > 200000
    ch["12_per_fixture_reconciled"] = any("reconciliation" in r.get("interpretation", "") for r in unit)
    # exposed grid status
    ch["13_grid_exposed"] = exposed["status"] == "D5B_UNUSED_GRID_MECHANISM_TRUTH_EXPOSED_FOR_DESIGN"
    ch["14_grid_not_eligible_independent_validation"] = exposed["eligible_for_future_independent_mechanism_validation"] in ("False", "false")
    # verdict unchanged; independent validation still prohibited
    ch["15_verdict_unchanged"] = res["design_status"] == "OPAL_FRONTIER_G3_D5B_DESIGN_NOT_FEASIBLE"
    ch["16_independent_validation_prohibited"] = res["independent_validation_permitted"] is False
    ch["17_coverage_valid_count_corrected"] = (res["v2_coverage_valid_candidate_M_values"] != [24, 40])  # not the stale 28-style set
    ch["18_d5_and_d5corrective_unchanged"] = FC.load_json(FC.ROOT / "governance" / "OPAL_FRONTIER_G3_D5_DEVELOPMENT_CORRECTIVE_ADJUDICATION_V1.json").get("joint_primary_success") is False

    failed = [k for k, v in ch.items() if not v]
    status = "D5B_DESIGN_CORRIGENDUM_V2_VALIDATION_PASS" if not failed else "D5B_DESIGN_CORRIGENDUM_V2_VALIDATION_FAILED"
    out = {"schema": "OPAL_FRONTIER_G3_D5B_DESIGN_CORRIGENDUM_V2_VALIDATION", "status": status,
           "n_checks": len(ch), "n_failed": len(failed), "failed": failed, "v1_drift": drift[:5], "checks": ch}
    FC.write_json(REPORTS / "d5b_corrigendum_v2_validation.json", out)
    if not failed:
        _write_final_v2(res)
    return out


def _write_final_v2(res):
    v1 = FC.load_json(FC.ROOT / "governance" / "OPAL_FRONTIER_G3_D5B_FINAL_ADJUDICATION.json")
    adj = {
        "schema": "OPAL_FRONTIER_G3_D5B_FINAL_ADJUDICATION_V2",
        "status": "D5B_DESIGN_CORRIGENDUM_V2_PASS",
        "design_status": "D5B_DESIGN_NOT_FEASIBLE_FROZEN",
        "supersedes": "OPAL_FRONTIER_G3_D5B_FINAL_ADJUDICATION (design arithmetic/coverage only)",
        "d5b_v1_adjudication_superseded_for": "design arithmetic and coverage validity ONLY",
        "d5_and_d5_corrective_results_unchanged": True,
        "d5b_scientific_validation_ran": False,
        "d5b_rerun_prohibited": True,
        "independent_validation_permitted": False,
        "unused_grid_status": "D5B_UNUSED_GRID_MECHANISM_TRUTH_EXPOSED_FOR_DESIGN",
        "unused_grid_independent_validation_eligible": False,
        "corrected_coverage_valid_candidates": res["v2_coverage_valid_candidate_M_values"],
        "v1_coverage_valid_candidates_erroneous": 28,
        "pos_sensitivity_true": res["pos_sensitivity_true"], "pos_margin_above_target": res["pos_margin_above_target"],
        "campaigns_per_fixture_required_census": res["campaigns_per_fixture_required_census"],
        "total_campaigns_required": res["total_campaigns_required"],
        "n_total_260_power": res["n_total_260_power"],
        "next_study": "OPAL_FRONTIER_G3_D6",
        "author_signed": False,
        "prior_v1_status": v1.get("status"),
    }
    FC.write_json(FINAL_V2, adj)
    return adj


def main():
    r = run()
    print(json.dumps({"status": r["status"], "n_checks": r["n_checks"], "n_failed": r["n_failed"], "failed": r["failed"]}, indent=2))
    return 0 if r["status"].endswith("PASS") else 1


if __name__ == "__main__":
    raise SystemExit(main())
