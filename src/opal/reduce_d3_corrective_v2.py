"""OPAL-S / G3-D3 corrective v2 reducer.

On a PC1/AXIS-T feasibility conflict (iteration 1 not frozen), there is NO held-out evaluation, so no
F1 family is emitted; a feasibility summary is written instead. On a feasible run, F1 primary inference
is computed exactly as in the corrective-v1 reducer (real exact-binomial / bootstrap / Holm).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from . import reduce_d3_corrective as RED1


def _w(p, rows):
    rows = rows or [{"note": "empty"}]
    fields = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with open(p, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore"); wr.writeheader()
        for r in rows:
            wr.writerow({k: r.get(k, "") for k in fields})


def run(cfg, out: Path, smoke: bool):
    rep = out / "reports"; summ = out / "summaries"; summ.mkdir(parents=True, exist_ok=True)
    man = json.loads((rep / "generation_manifest.json").read_text())
    if not man.get("iteration1_frozen"):
        pc1 = json.loads((rep / "pc1_axis_t_feasibility.json").read_text())
        rows = [{"scope": "overall", "pc1_status": pc1["status"], "pc1_reason": pc1.get("reason"),
                 "max_sensitivity_at_spec95": pc1["overall"]["max_sensitivity_at_specificity_ge_0.95"]["sensitivity"],
                 "S_min": pc1["S_min"], "Sp_min": pc1["Sp_min"]}]
        for T, m in pc1["per_T"].items():
            rows.append({"scope": T, "pc1_status": pc1["status"], "max_positive_detect_rate": m["max_positive_detect_rate"],
                         "n_positive": m["n_positive"], "n_null": m["n_null"], "max_sens_at_spec95": m["max_sens_at_spec95"]})
        _w(summ / "00_pc1_axis_t_feasibility_summary.csv", rows)
        result = {"n_cells": 0, "smoke": smoke, "pc1_status": pc1["status"], "pc1_reason": pc1.get("reason"),
                  "evaluation_present": False}
        (rep / "d3_corrective_v2_reduction.json").write_text(json.dumps(result, indent=2))
        return result
    r = RED1.run(cfg, out, smoke)     # feasible -> identical F1 inference as corrective-v1
    r["evaluation_present"] = True; r["pc1_status"] = "FEASIBLE"
    (rep / "d3_corrective_v2_reduction.json").write_text(json.dumps(r, indent=2))
    return r


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path); ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    cfg = json.loads(args.config.read_text())
    smoke = args.smoke or cfg.get("run_role") == "NON_EVIDENTIARY_SMOKE"
    r = run(cfg, args.output.resolve(), smoke)
    print(json.dumps({"status": "REDUCED_D3_CORRECTIVE_V2", **r}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
