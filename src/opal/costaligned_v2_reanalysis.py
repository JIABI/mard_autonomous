"""Cost-aligned v2 READ-ONLY diagnostic re-analysis.

Reads an existing D2 run's raw ledgers WITHOUT modifying them and recomputes every policy's utility on
the two explicit resource scales (operational and full-lifecycle(H)). This demonstrates the estimand
correction on real data: the apparent "AIPW ~0.70 vs on-policy ~-3.25 incomparability" is a scale
artifact — shared model R&D was baked into some policies' totals but not others. On the operational
scale all policies are compared like-for-like; on the lifecycle scale the shared cost is amortized over
an EXTERNAL, author-frozen horizon H. If H is not frozen, every lifecycle number is fail-closed.

Output is NON-EVIDENTIARY DIAGNOSTIC ONLY. It does not overwrite, delete, rename or re-interpret the
source run, and it is never development/IV/confirmatory evidence.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from .cost_contract import (SCHEMA_V4, HORIZON_PENDING_CODE, resolve_deployment_horizon,
                            operational_resource_cost)


def _read(p):
    with open(p) as f:
        return list(csv.DictReader(f))


def reanalyze(source_run: Path, config: Path, primary_phi=1.0):
    cfg = json.loads(Path(config).read_text())
    success_value = float(cfg["friction"]["contract_components"]["success_value"])
    H, H_source, H_status = resolve_deployment_horizon(cfg.get("deployment_amortization_contract", {}))
    grid = list(cfg.get("deployment_amortization_contract", {}).get("descriptive_sensitivity_grid", []))

    # shared model pool totals (read-only) from the source run's model training ledger.
    shared_tr = shared_ch = 0.0
    for r in _read(source_run / "raw" / "model_training_cost_ledger.csv"):
        shared_tr += float(r["total_training_label_cost"]); shared_ch += float(r["total_characterization_cost"])
    shared_total = shared_tr + shared_ch

    led = _read(source_run / "raw" / "resource_cost_ledger.csv")
    # aggregate operational utility per arm at the primary phi (average over banks/modes/executors).
    # `bears_shared` is DERIVED from the source run's own dependency registry: an arm bears the shared
    # model cost iff its ledger rows actually carry a non-zero amortized training/characterization cost
    # (not a guessed name list). This is the honest learned/non-learned dependency matrix.
    op_u = defaultdict(list); bears_shared = defaultdict(bool)
    for row in led:
        if abs(float(row["phi"]) - primary_phi) > 1e-9:
            continue
        op_cost = operational_resource_cost(row)                 # excludes amortized shared model cost
        op_u[row["arm"]].append(success_value * float(row["success"]) - op_cost)
        if float(row.get("amortized_training_cost", 0.0)) != 0.0 or float(row.get("amortized_characterization_cost", 0.0)) != 0.0:
            bears_shared[row["arm"]] = True

    def lifecycle(mean_op, arm, Hh):
        if not bears_shared[arm]:
            return mean_op                                       # non-learned bears no shared cost
        if Hh is None:
            return HORIZON_PENDING_CODE
        return mean_op - shared_total / Hh

    arms = sorted(op_u)
    rows = []
    for a in arms:
        m = sum(op_u[a]) / len(op_u[a])
        rec = {"arm": a, "n": len(op_u[a]), "bears_shared_model_cost": bears_shared[a],
               "operational_utility": round(m, 6),
               "lifecycle_utility_frozen_H": lifecycle(m, a, H)}
        for Hh in grid:                                          # DESCRIPTIVE sensitivity only
            rec[f"lifecycle_utility_H={Hh}"] = round(lifecycle(m, a, Hh), 6) if bears_shared[a] else round(m, 6)
        rows.append(rec)
    return {
        "diagnostic_only": True, "cost_schema": SCHEMA_V4,
        "source_run": str(source_run), "must_not_be_cited_as_evidence": True,
        "deployment_horizon": H, "deployment_horizon_source": H_source, "deployment_horizon_status": H_status,
        "shared_training_cost_total": shared_tr, "shared_characterization_cost_total": shared_ch,
        "primary_phi": primary_phi, "rows": rows,
        "interpretation": ("On the OPERATIONAL scale all policies are compared like-for-like (the shared "
            "model R&D pool is excluded). LIFECYCLE utility depends entirely on the external frozen horizon "
            "H; with H author-pending every lifecycle figure is UNEVALUABLE. The sensitivity grid is "
            "DESCRIPTIVE only and must never be used to pick a favourable H."),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--primary-phi", type=float, default=1.0)
    a = ap.parse_args()
    src = Path(a.source); out = Path(a.output)
    if not src.is_dir():
        raise SystemExit(f"REFUSED: source run not found: {src}")
    if out.exists():
        raise SystemExit(f"REFUSED: output already exists (no overwrite): {out}")
    res = reanalyze(src, Path(a.config), a.primary_phi)
    out.mkdir(parents=True)
    (out / "REANALYSIS_NON_EVIDENTIARY.json").write_text(json.dumps(res, indent=2) + "\n")
    with open(out / "dual_scale_policy_utilities.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(res["rows"][0].keys()))
        w.writeheader(); w.writerows(res["rows"])
    print(json.dumps({"deployment_horizon_status": res["deployment_horizon_status"],
                      "n_arms": len(res["rows"]), "output": str(out)}, indent=2))


if __name__ == "__main__":
    main()
