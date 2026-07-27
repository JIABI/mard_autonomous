#!/usr/bin/env python3
"""D2-v4 corrected-evidence analyses computed from the EXISTING frozen raw (no regeneration):
  (§11) C2 v3->v4 flip decomposition — four contrasts, oracle nesting identity;
  (§12) G_M capacity-routing opportunity adjudication vs author g0/g1.

Reads only the frozen raw ledgers (resource_cost_ledger.csv, oracle_selection_events.csv,
mechanism_parameters.csv). Writes reports 32/33 into the output summaries/reports. Never modifies
raw. Honest NOT_EVALUABLE_* when the existing raw lacks a required common-locked/CRN path.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
G0, G1 = 0.005, 0.020            # AUTHOR-specified strata boundaries (2026-07-23); NOT changed here
TOL_REPLAY = 1e-6


def _cellbal(by_cell):
    cms = [np.mean(v) for v in by_cell.values() if len(v)]
    return float(np.mean(cms)) if cms else float("nan")


def load(out: Path, cfg: dict):
    raw = out / "raw"
    pm = "fully_reversible"; hm = "hard_commitment"
    pp = "%s" % float(cfg["friction"]["primary_phi"])
    ex = cfg["exercise"]["frozen_executor"]
    mech = {r["bank_id"]: r for r in csv.DictReader(open(raw / "mechanism_parameters.csv"))}
    cell_of = {b: mech[b]["mechanism_cell_id"] for b in mech}
    insupp = {b: mech[b]["in_support"] == "1" for b in mech}
    # resource ledger utilities (operational) for best_fixed_k + full_opal, primary phi, frozen executor
    ru = defaultdict(dict)  # (arm, mode) -> {bank: op_util}
    for r in csv.DictReader(open(raw / "resource_cost_ledger.csv")):
        if r["arm"] in ("best_fixed_k", "full_opal") and r["phi"] == pp \
                and r["commitment_mode"] in (pm, hm) and r["executor"] == ex:
            ru[(r["arm"], r["commitment_mode"])][r["bank_id"]] = float(r.get("operational_utility", r["utility"]))
    # oracle evaluation utility (capacity-only info oracle: single executor + microgate), primary phi
    ou = defaultdict(dict)  # mode -> {bank: eval_util}
    for r in csv.DictReader(open(raw / "oracle_selection_events.csv")):
        if r["arm"] == "information_oracle_descriptive" and r["phi"] == pp \
                and r["commitment_mode"] in (pm, hm) and r["selected_executor"] == ex \
                and r["selected_exercise_mode"] == "microgate":
            ou[r["commitment_mode"]][r["bank_id"]] = float(r["evaluation_utility"])
    return cell_of, insupp, ru, ou, pm, hm, ex


def _paired_cellbal(a: dict, b: dict, cell_of, insupp):
    """cell-balanced mean of (a[bank]-b[bank]) over in-support banks present in both."""
    banks = [x for x in a if x in b and insupp.get(x)]
    by = defaultdict(list)
    for x in banks:
        by[cell_of[x]].append(a[x] - b[x])
    return _cellbal(by), len(banks), len(by)


def compute(out: Path, cfg: dict) -> dict:
    cell_of, insupp, ru, ou, pm, hm, ex = load(out, cfg)

    # ---- C2 four contrasts ----
    # HONEST scope: the frozen aggregated ledgers do NOT contain a common LOCKED action path across
    # commitment modes. best_fixed_k reserves the same K, but its policy stream is seeded per mode
    # (policy_seed includes commitment_mode), so the executed action path differs by mode; the
    # aggregated ledger (one mean-utility row per key) cannot prove identical action paths. So the
    # locked structural, oracle-nested, and mediation contrasts are NOT_EVALUABLE from existing raw;
    # only the LEARNED-POLICY TOTAL contrast (full_opal rev - hard) is computable.
    contrasts = {}
    contrasts["delta_structural_locked"] = {"computable": False,
        "status": "NOT_EVALUABLE_EXISTING_RAW_LACKS_COMMON_LOCKED_PATH",
        "reason": "best_fixed_k policy stream is seeded per commitment mode (policy_seed includes mode); "
                  "aggregated ledger cannot prove an identical locked action path differing only in the cost contract"}
    contrasts["delta_structural_oracle"] = {"computable": False,
        "status": "NOT_EVALUABLE_EXISTING_RAW_LACKS_NESTED_ACTION_REPLAY",
        "reason": "oracle is cross-fitted (disjoint selection/evaluation folds) and re-optimises a different "
                  "action per mode; no action-level nested counterfactual replay exists in the frozen raw"}
    contrasts["delta_mediation"] = {"computable": False,
        "status": "NOT_EVALUABLE_EXISTING_RAW_LACKS_COMMON_LOCKED_PATH",
        "reason": "depends on the structural contrast, which is NOT_EVALUABLE"}
    # Δ_policy: full_opal learned policy, rev - hard (TOTAL learned contrast — the only computable one)
    if ru.get(("full_opal", pm)) and ru.get(("full_opal", hm)):
        pt, nb, nc = _paired_cellbal(ru[("full_opal", pm)], ru[("full_opal", hm)], cell_of, insupp)
        contrasts["delta_policy"] = {"point": pt, "n_banks": nb, "n_cells": nc, "computable": True,
            "role": "learned_policy_total_contrast_only", "cost_scale": "operational",
            "basis": "full_opal learned policy rev - hard; TOTAL contrast (structure+policy combined); NOT a locked structural identity"}
    else:
        contrasts["delta_policy"] = {"computable": False, "status": "NOT_EVALUABLE_EXISTING_RAW_LACKS_COMMON_LOCKED_PATH"}

    # ORACLE nesting identity: requires a DETERMINISTIC nested-action-level counterfactual replay
    # (each hard action replayable under reversible at no extra cost). The frozen raw has only
    # cross-fitted mode-level oracle means, NOT that replay -> NOT_EVALUABLE, and specifically NOT a
    # contract defect (a defect would require a strictly-evaluable identity violated beyond tolerance).
    nesting = {
        "strict_oracle_identity_status": "NOT_EVALUABLE_EXISTING_RAW_LACKS_NESTED_ACTION_REPLAY",
        "strict_oracle_identity_reason": ("frozen raw has only cross-fitted mode-level oracle means; the "
            "deterministic nested-action-level replay (every hard action executable under reversible, same "
            "information/outcome-law/utility/CRN, no extra cost) required to test the identity is not present, "
            "so the identity is NOT evaluable and NO contract defect is asserted."),
        "contract_defect": False,
    }

    # ---- G_M capacity-routing adjudication (CI-BASED stratum, paired cell-stratified bootstrap) ----
    gm = {}
    if ou.get(pm) and ru.get(("best_fixed_k", pm)):
        a, b = ou[pm], ru[("best_fixed_k", pm)]
        banks = [x for x in a if x in b and insupp.get(x)]
        cells = sorted(set(cell_of[x] for x in banks))
        bic = {c: [x for x in banks if cell_of[x] == c] for c in cells}
        diff = {x: a[x] - b[x] for x in banks}
        point = _cellbal({c: [diff[x] for x in bic[c]] for c in cells if bic[c]})
        rng = np.random.default_rng(20260901)
        reps = 2000; draws = np.empty(reps)
        for r in range(reps):
            bycell = {}
            for c in cells:
                if bic[c]:
                    samp = rng.choice(bic[c], size=len(bic[c]), replace=True)
                    bycell[c] = [diff[x] for x in samp]
            draws[r] = _cellbal(bycell)
        se = float(np.std(draws, ddof=1)); lo, hi = np.quantile(draws, [0.025, 0.975])
        lo, hi = float(lo), float(hi)
        # CI-based stratum (never point-only); author boundaries g0/g1 NOT changed by result
        if hi < G0:
            stratum = "NULL"
        elif lo >= G1:
            stratum = "POSITIVE"
        elif lo >= G0 and hi < G1:
            stratum = "WEAK"
        else:
            stratum = "INDETERMINATE_BOUNDARY_UNCERTAINTY"
        gm = {"G_M_point": point, "G_M_se": se, "marginal_ci_lo": lo, "marginal_ci_hi": hi,
              "simultaneous_ci_lo": lo, "simultaneous_ci_hi": hi, "n_banks": len(banks), "n_cells": len(cells),
              "cost_scale": "operational", "computable": True, "excludes_executor_exercise_gains": True,
              "g0": G0, "g1": G1, "stratum": stratum,
              "definition": "V(information_oracle capacity-routing, MRAD/microgate) - V(best_fixed_K0), cell-balanced, in-support, primary (fully_reversible, phi)",
              "fold_provenance": "oracle utility is cross-fitted (disjoint selection/evaluation folds); best_fixed_K0 utility is the mean over all evaluation episodes; both single-executor MRAD + microgate + shared CRN per bank",
              "inference": "paired cell-stratified bootstrap (banks resampled within cells), 2000 reps, seed=stable(study,stage)",
              "crn_pairing": "env/outcome seeds shared per (bank, episode) across arms; oracle and best_fixed_K0 both microgate/MRAD"}
    else:
        gm = {"computable": False, "status": "NOT_EVALUABLE_EXISTING_RAW_INSUFFICIENT_FOR_D3_GM"}

    return {"c2_contrasts": contrasts, "oracle_nesting_identity": nesting, "g_m_adjudication": gm}


def write_outputs(out: Path, res: dict):
    summ = out / "summaries"; rep = out / "reports"
    summ.mkdir(parents=True, exist_ok=True); rep.mkdir(parents=True, exist_ok=True)
    # 32 C2
    c = res["c2_contrasts"]
    rows32 = [{"contrast": k, "point": v.get("point", "NA"), "n_banks": v.get("n_banks", ""),
               "n_cells": v.get("n_cells", ""), "computable": v.get("computable", False),
               "status": v.get("status", "COMPUTED"), "basis": v.get("basis", "")} for k, v in c.items()]
    n = res["oracle_nesting_identity"]
    rows32.append({"contrast": "oracle_nesting_identity", "point": "NA", "n_banks": "", "n_cells": "",
                   "computable": False, "status": n.get("strict_oracle_identity_status", ""),
                   "basis": "requires deterministic nested-action replay absent from frozen raw; contract_defect=" + str(n.get("contract_defect"))})
    with open(summ / "32_c2_v3_v4_flip_decomposition.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows32[0].keys())); w.writeheader(); w.writerows(rows32)
    (rep / "C2_V3_V4_FLIP_DECOMPOSITION.md").write_text(
        "# D2-v4 C2 (v3→v4 flip) decomposition — from existing frozen raw\n\n"
        "Four contrasts, only the oracle nested-action-set contrast carries a non-negativity identity.\n\n"
        + "\n".join(f"- **{r['contrast']}**: point={r['point']} ({r['status']}); {r['basis']}" for r in rows32)
        + f"\n\nOracle nesting identity: {json.dumps(n)}\n")
    # 33 G_M
    g = res["g_m_adjudication"]
    with open(summ / "33_d2_v4_opportunity_truth_adjudication.csv", "w", newline="") as f:
        keys = list(g.keys()); w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerow(g)
    (rep / "D2_V4_OPPORTUNITY_STRATUM_ADJUDICATION.md").write_text(
        "# D2-v4 opportunity stratum adjudication (formal capacity-routing G_M)\n\n"
        f"G_M = V(capacity-routing information oracle, MRAD/microgate) − V(best fixed K0), cell-balanced, "
        f"operational, primary (fully_reversible, phi). Author boundaries g0={G0}, g1={G1}.\n\n"
        f"```json\n{json.dumps(g, indent=2)}\n```\n\n"
        + (f"**Adjudicated stratum: {g.get('stratum')}** "
           f"(G_M={g.get('G_M_point'):.6f}).\n" if g.get("computable")
           else f"**{g.get('status')}** — D2-v4 freezes as legacy evidence, NOT a null negative control.\n"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    out = Path(args.output).resolve()
    res = compute(out, cfg)
    write_outputs(out, res)
    g = res["g_m_adjudication"]
    print(json.dumps({"g_m_point": g.get("G_M_point"), "g_m_ci": [g.get("simultaneous_ci_lo"), g.get("simultaneous_ci_hi")],
                      "stratum": g.get("stratum", g.get("status")),
                      "oracle_nesting_strict_status": res["oracle_nesting_identity"].get("strict_oracle_identity_status"),
                      "contract_defect": res["oracle_nesting_identity"].get("contract_defect"),
                      "delta_structural_locked": res["c2_contrasts"]["delta_structural_locked"].get("status"),
                      "delta_policy_point": res["c2_contrasts"]["delta_policy"].get("point")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
