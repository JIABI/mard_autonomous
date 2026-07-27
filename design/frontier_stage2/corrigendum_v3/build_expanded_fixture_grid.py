"""Sec. 4 — expanded facility-grounded mechanism grid.

Step 1 (pre-freeze): write and hash the axis registry and the full candidate-fixture id list BEFORE any
oracle/OPAL computation, so the grid cannot have been selected on any performance signal.
Step 2 (oracle classification): classify every fixture by ORACLE quantities only (G_M, G_XZ, optimal-K
support, utility-gap). Step 3 (feasibility): report NULL/WEAK/POSITIVE and the deployment-coherent
binding pools (regime AND oracle fixed_K == BASELINE_K); require binding NULL >= 160 and POSITIVE >= 160.

Emits:  expanded_fixture_axis_registry.json, EXPANDED_FIXTURE_GRID_FREEZE.json,
        reports 01_expanded_fixture_axis_registry.csv, 02_expanded_fixture_truth_registry.csv,
        03_fixture_pool_feasibility.csv.
"""
from __future__ import annotations

import json
import sys

import stage2_v3_common as C


def prefreeze_axes():
    """Write the axis registry and the pre-classification grid hash. Deterministic; no oracle values."""
    axes_rows = []
    for name, meta in C.AXES.items():
        axes_rows.append({"axis": name, "interpretation": meta["interpretation"], "unit": meta["unit"],
                          "frozen_values": json.dumps(meta["values"]),
                          "selected_by_performance": False,
                          "rationale": _rationale(name)})
    reg = {"schema": "OPAL_FRONTIER_G3_D5_STAGE2_V3_AXIS_REGISTRY_V1",
           "note": "facility-grounded mechanism axes; frozen BEFORE oracle classification; no axis encodes "
                   "selector/OPAL/probe/MoE success",
           "baseline_reservation_K": C.BASELINE_K,
           "baseline_rationale": "single global fixed-K fallback (Sec. 7.1); binding pool restricted to "
                                 "oracle optimal-K == BASELINE_K so the deployed baseline is each fixture's "
                                 "own oracle baseline (oracle optimal-K support only)",
           "axes": {name: {"interpretation": m["interpretation"], "unit": m["unit"], "values": m["values"]}
                    for name, m in C.AXES.items()},
           "need_spreads": {k: {str(i): v[i] for i in v} for k, v in C.NEED_SPREADS.items()},
           "retained_frozen": {"g0": C.G0, "g1": C.G1, "eta_min": C.ETA_MIN,
                               "core_lambda_grid": [{"lambda": l, "gated": g} for l, g in C.LAMBDAS],
                               "epsilon": C.EPSILON, "rho_min": C.RHO_MIN, "delta_F": C.DELTA_F,
                               "h_scenarios": C.H_SCENARIOS,
                               "c_incremental_endpoints": C.C_INCREMENTAL_ENDPOINTS}}
    C.AXIS_REGISTRY.write_text(json.dumps(reg, indent=2, sort_keys=True))
    # pre-classification grid identity: ONLY axis coordinates + ids, NO oracle output
    grid_ids = [C.fixture_id(c) for c in C.candidate_grid()]
    grid_coords = [{k: c[k] for k in C.AXES} for c in C.candidate_grid()]
    grid_hash = C.sha_obj(grid_coords)
    freeze = {"schema": "OPAL_FRONTIER_G3_D5_STAGE2_V3_GRID_FREEZE_V1",
              "n_candidate_fixtures": len(grid_ids),
              "grid_coordinate_hash": grid_hash,
              "grid_id_hash": C.id_set_hash(grid_ids),
              "axis_registry_hash": C.sha_file(C.AXIS_REGISTRY),
              "frozen_before_classification": True}
    C.GRID_FREEZE.write_text(json.dumps(freeze, indent=2, sort_keys=True))
    C.REPORTS.mkdir(parents=True, exist_ok=True)
    C.write_csv(C.REPORTS / "01_expanded_fixture_axis_registry.csv", axes_rows)
    return freeze


def _rationale(name):
    return {
        "need_spread": "facility capacity-demand mix; symmetric/concentrated/skewed survey caseloads",
        "p_match": "matched-capacity base success; spans easy->hard reservation regimes",
        "under_penalty": "documented cost of under-provisioning relative to demand",
        "over_penalty": "documented waste of over-provisioning relative to demand",
        "signal_p": "survey/observability accuracy for latent demand (AXIS-I)",
        "routing_cost_multiplier": "symmetric +/-20% around the frozen contract routing cost",
        "common_success_shift": "symmetric +/-0.05 batch difficulty shift, K-invariant",
    }[name]


def classify_and_feasibility():
    """Oracle-only classification + binding-pool feasibility (after pre-freeze)."""
    reg = C.regime_registry()
    truth_rows = [{"fixture_id": r["fixture_id"],
                   **{k: r[k] for k in C.AXES},
                   "G_M": round(r["G_M"], 6), "G_XZ": round(r["G_XZ"], 6),
                   "eta": round(r["eta"], 6), "oracle_fixed_K": r["fixed_K"],
                   "regime": r["regime"],
                   "in_binding_pool": bool(r["fixed_K"] == C.BASELINE_K and
                                           r["regime"] in ("NULL_OPPORTUNITY", "POSITIVE_ACTIONABLE_OPPORTUNITY"))}
                  for r in reg]
    C.write_csv(C.REPORTS / "02_expanded_fixture_truth_registry.csv", truth_rows)

    counts = {"NULL_OPPORTUNITY": 0, "WEAK_AMBIGUOUS_OPPORTUNITY": 0, "POSITIVE_ACTIONABLE_OPPORTUNITY": 0}
    for r in reg:
        counts[r["regime"]] += 1
    null_bind = len(C.binding_pool("NULL_OPPORTUNITY"))
    pos_bind = len(C.binding_pool("POSITIVE_ACTIONABLE_OPPORTUNITY"))
    ok = null_bind >= C.MIN_POOL and pos_bind >= C.MIN_POOL
    feas_rows = [
        {"stratum": "NULL_OPPORTUNITY", "regime_total": counts["NULL_OPPORTUNITY"],
         "binding_pool_fixed_K1": null_bind, "min_required": C.MIN_POOL, "feasible": null_bind >= C.MIN_POOL},
        {"stratum": "WEAK_AMBIGUOUS_OPPORTUNITY", "regime_total": counts["WEAK_AMBIGUOUS_OPPORTUNITY"],
         "binding_pool_fixed_K1": len([r for r in reg if r["regime"] == "WEAK_AMBIGUOUS_OPPORTUNITY" and r["fixed_K"] == C.BASELINE_K]),
         "min_required": 0, "feasible": True},
        {"stratum": "POSITIVE_ACTIONABLE_OPPORTUNITY", "regime_total": counts["POSITIVE_ACTIONABLE_OPPORTUNITY"],
         "binding_pool_fixed_K1": pos_bind, "min_required": C.MIN_POOL, "feasible": pos_bind >= C.MIN_POOL},
    ]
    C.write_csv(C.REPORTS / "03_fixture_pool_feasibility.csv", feas_rows)
    status = "STAGE2_V3_FIXTURE_POOL_FEASIBLE" if ok else "STAGE2_V3_INDEPENDENT_FIXTURE_POOL_NOT_FEASIBLE"
    return {"status": status, "counts": counts, "binding_null": null_bind, "binding_pos": pos_bind,
            "min_pool": C.MIN_POOL, "feasible": ok}


def run():
    freeze = prefreeze_axes()
    feas = classify_and_feasibility()
    out = {"grid_freeze": freeze, "feasibility": feas}
    (C.REPORTS / "expanded_fixture_grid.json").write_text(json.dumps(out, indent=2))
    return out


def main():
    out = run()
    print(json.dumps({"grid_hash": out["grid_freeze"]["grid_coordinate_hash"][:16],
                      "n_candidates": out["grid_freeze"]["n_candidate_fixtures"],
                      "counts": out["feasibility"]["counts"],
                      "binding_null": out["feasibility"]["binding_null"],
                      "binding_pos": out["feasibility"]["binding_pos"],
                      "status": out["feasibility"]["status"]}, indent=2))
    return 0 if out["feasibility"]["feasible"] else 1


if __name__ == "__main__":
    sys.exit(main())
