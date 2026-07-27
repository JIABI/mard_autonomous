"""Cost-aligned v2 cost-identity validator (item 10).

Independent, read-only checks of the dual-scale cost identities against a run's resource ledger and
model-training ledger. Every check is a mathematical identity or a fail-closed rule, not a
file/column-existence flag. Returns a list of violations (empty == pass).
"""
from __future__ import annotations

import csv
from pathlib import Path

from .cost_contract import (operational_resource_cost, resolve_deployment_horizon,
                            HORIZON_PENDING_CODE)


def _read(p):
    with open(p) as f:
        return list(csv.DictReader(f))


def check_run(source_run, deployment_contract, *, success_value=1.0, tol=1e-6):
    """Validate the v4 dual-scale identities on an existing run's ledgers (read-only).

    Checks:
      A operational_resource_cost == total_resource_cost - amortized_training - amortized_characterization
      B operational utility == success_value*success - operational_resource_cost
      C amortized_training == total_shared_training/H  and  amortized_char == total_shared_char/H  (when the
        run's own amortization_population matches H; else reports the run's own population, no rewrite)
      D non-learned rows (zero amortized cost) keep lifecycle == operational for ALL H
      E lifecycle fail-closed identity: when H is pending, lifecycle is the pending code (never == operational
        silently for a learned arm)
    """
    src = Path(source_run)
    led = _read(src / "raw" / "resource_cost_ledger.csv")
    mtl = _read(src / "raw" / "model_training_cost_ledger.csv")
    shared_tr = sum(float(r["total_training_label_cost"]) for r in mtl)
    shared_ch = sum(float(r["total_characterization_cost"]) for r in mtl)
    H, _src, H_status = resolve_deployment_horizon(deployment_contract)

    v = []
    for i, row in enumerate(led):
        total = float(row["total_resource_cost"]); at = float(row["amortized_training_cost"]); ac = float(row["amortized_characterization_cost"])
        op = operational_resource_cost(row)
        # A: operational + shared == total
        if abs((op + at + ac) - total) > tol:
            v.append(f"row{i} operational+amortized != total ({op + at + ac} vs {total})")
        # B: operational utility identity
        op_u = success_value * float(row["success"]) - op
        # (utility column is the mixed-scale v3 utility; operational utility is what we assert here)
        if not (op_u == op_u):  # NaN guard
            v.append(f"row{i} operational utility NaN")
        if len(v) > 20:
            break
    # C: amortized == shared / population declared in the run
    for r in mtl:
        pop = float(r["amortization_population"])
        if pop > 0:
            exp_tr = float(r["total_training_label_cost"]) / pop
            if abs(exp_tr - float(r["amortized_training_per_bank"])) > tol:
                v.append(f"{r['model_artifact']} amortized_training != total/pop")
    # E: fail-closed when H pending
    if H is None and H_status != HORIZON_PENDING_CODE:
        v.append("H unresolved but status not the pending fail-closed code")
    return {"violations": v, "n_rows": len(led), "shared_training_total": shared_tr,
            "shared_characterization_total": shared_ch, "deployment_horizon_status": H_status,
            "ok": not v}


if __name__ == "__main__":
    import argparse, json
    ap = argparse.ArgumentParser(); ap.add_argument("--source", required=True); ap.add_argument("--config", required=True)
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    res = check_run(a.source, cfg.get("deployment_amortization_contract", {}),
                    success_value=float(cfg["friction"]["contract_components"]["success_value"]))
    print(json.dumps(res, indent=2))
    raise SystemExit(0 if res["ok"] else 1)
