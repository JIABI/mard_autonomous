"""Decision-problem diagnostic (three gates).

Before asking whether OPAL beats reserve-all, test whether the DECISION PROBLEM is
favorable at all, using development data ONLY and without tuning any parameter:

  Gate 1  ALLOCATABLE HETEROGENEITY  - do banks genuinely differ in the optimal
          reservation K, and does per-bank oracle routing beat the best single
          fixed K? (If everyone wants the same K, there is nothing to allocate.)
  Gate 2  OBSERVABILITY              - can the registered observable features
          predict that heterogeneity (marginal value / best K) out of sample?
  Gate 3  WORTH THE INFORMATION COST - does feasible observable routing gain more
          value than the information cost it pays?

If two of the three gates fail, the limitation is the research decision problem
itself, not the sample size. This module reports the gates; it never adjusts phi,
probe cost, thresholds or anything else to change the verdict.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .governance import load_config

# registered diagnostic thresholds (fixed, not tuned to any outcome)
HETERO_VALUE_EPS = 0.01        # success units of routing value over best-fixed-K
HETERO_MINORITY_FRAC = 0.10    # >=10% of banks must prefer a non-modal K
OBS_SPEARMAN_MIN = 0.20
OBS_ACC_MARGIN = 0.05          # best-K accuracy must beat majority-class by this


def _spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return float("nan")
    ra = pd.Series(a).rank().to_numpy(); rb = pd.Series(b).rank().to_numpy()
    return float(np.corrcoef(ra, rb)[0, 1])


def run(output: Path, config_path: Path, phase: str) -> dict:
    cfg = load_config(config_path)
    raw, summ = output / "raw", output / "summaries"
    ref_ex = cfg["exercise"]["frozen_executor"]
    contract = cfg["friction"]["contract_components"]
    v = float(contract["success_value"])

    oracle = pd.read_csv(raw / "oracle_counterfactuals.csv")
    oracle = oracle[oracle.executor == ref_ex]
    uw = pd.read_csv(raw / "underwriter_posterior_events.csv")
    val = pd.read_csv(raw / "policy_value_by_friction.csv")
    banks = pd.read_csv(raw / "bank_manifest.csv")
    fl = pd.read_csv(raw / "fleet_label_acquisition_events.csv") if (raw / "fleet_label_acquisition_events.csv").is_file() else None

    # per-bank realized success at each K (evaluation seeds)
    pk = oracle.groupby(["bank_id", "k"])["success"].mean().unstack("k")           # cols 0,1,2
    true_best_k = pk.idxmax(axis=1).astype(int)
    # ---- Gate 1: allocatable heterogeneity --------------------------------
    oracle_route_val = float(np.mean([pk.loc[b, true_best_k[b]] for b in pk.index]))
    best_fixed_k = int(pk.mean(axis=0).idxmax())
    best_fixed_val = float(pk[best_fixed_k].mean())
    hetero_value = oracle_route_val - best_fixed_val
    kmode = int(true_best_k.mode().iloc[0])
    minority_frac = float((true_best_k != kmode).mean())
    gate1 = (hetero_value > HETERO_VALUE_EPS) and (minority_frac >= HETERO_MINORITY_FRAC)

    # ---- Gate 2: observability (OOF predictions vs truth) -----------------
    m = uw.set_index("bank_id")
    common = m.index.intersection(pk.index)
    pred_marg = (m.loc[common, "phat_k2"] - m.loc[common, "phat_k0"]).to_numpy()
    true_marg = (pk.loc[common, 2] - pk.loc[common, 0]).to_numpy()
    sp = _spearman(pred_marg, true_marg)
    pred_best_k = np.array([int(np.argmax([m.loc[b, "phat_k0"], m.loc[b, "phat_k1"], m.loc[b, "phat_k2"]])) for b in common])
    true_bk = true_best_k.loc[common].to_numpy()
    acc = float(np.mean(pred_best_k == true_bk))
    majority = float(pd.Series(true_bk).value_counts(normalize=True).iloc[0])
    gate2 = (sp == sp and sp > OBS_SPEARMAN_MIN) and (acc > majority + OBS_ACC_MARGIN)

    # ---- Gate 3: worth the information cost -------------------------------
    # feasible observable routing value = success under PREDICTED best-K
    feas_route_val = float(np.mean([pk.loc[b, pred_best_k[i]] for i, b in enumerate(common)]))
    feas_gain = feas_route_val - best_fixed_val                       # value gained by observable routing
    # cost-ledger validity: acquired labels must have positive, component-consistent cost
    ledger_valid = False
    info_cost = float("nan")
    if fl is not None and (fl.get("label_acquired") == 1).any():
        acq = fl[fl["label_acquired"] == 1]
        if "total_label_cost" in acq.columns and (acq["total_label_cost"] > 0).all():
            comp = (acq.get("feature_acquisition_cost", 0) + acq.get("optional_probe_cost", 0)
                    + acq.get("label_outcome_cost", 0) + acq.get("setup_cost", 0))
            ledger_valid = bool(np.allclose(comp, acq["total_label_cost"], atol=1e-9))
            info_cost = float(acq["total_label_cost"].mean())
    if not ledger_valid:
        gate3 = None
        gate3_status = "UNEVALUABLE_COST_LEDGER_INVALID"
    else:
        gate3 = (v * feas_gain) > info_cost
        gate3_status = "PASS" if gate3 else "FAIL"

    # Gate 3 counts as passed ONLY if evaluable and true; UNEVALUABLE never counts.
    gates_passed = int(gate1) + int(gate2) + (1 if gate3 is True else 0)
    verdict = ("DECISION_PROBLEM_FAVORABLE" if gates_passed == 3 else
               "DECISION_PROBLEM_MARGINAL" if gates_passed == 2 else
               "DECISION_PROBLEM_NOT_FAVORABLE")
    conclusion = ("all three gates hold: heterogeneity exists, is observable, and is worth the information cost"
                  if gates_passed == 3 else
                  "two or more gates fail: the limitation is the research DECISION PROBLEM itself, not the sample size"
                  if gates_passed <= 1 else
                  "one gate fails: marginal; larger samples may or may not help depending on which gate fails")

    rows = [
        {"gate": "1_allocatable_heterogeneity", "passed": bool(gate1),
         "oracle_routing_value": oracle_route_val, "best_fixed_k": best_fixed_k,
         "best_fixed_value": best_fixed_val, "heterogeneity_value": hetero_value,
         "modal_best_k": kmode, "minority_fraction": minority_frac,
         "criterion": f"hetero_value>{HETERO_VALUE_EPS} AND minority_frac>={HETERO_MINORITY_FRAC}"},
        {"gate": "2_observability", "passed": bool(gate2),
         "spearman_pred_vs_true_marginal": sp, "best_k_accuracy": acc, "majority_class": majority,
         "criterion": f"spearman>{OBS_SPEARMAN_MIN} AND accuracy>majority+{OBS_ACC_MARGIN}"},
        {"gate": "3_worth_information_cost", "passed": (gate3 is True), "status": gate3_status,
         "feasible_routing_value": feas_route_val, "feasible_routing_gain": feas_gain,
         "mean_information_cost": info_cost, "value_gain_units": v * feas_gain,
         "criterion": "v*feasible_routing_gain > mean_information_cost (requires valid cost ledger)"},
    ]
    summ.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(summ / "decision_problem_gates.csv", index=False)
    result = {"phase": phase, "diagnostic_type": "POST_D1_DEVELOPMENT_DESIGN_DIAGNOSTIC",
              "diagnostic_provenance": "thresholds set as development design criteria AFTER D1 existed; NOT preregistered/confirmatory",
              "gates_passed": gates_passed, "verdict": verdict, "conclusion": conclusion,
              "gate1_allocatable_heterogeneity": bool(gate1), "gate2_observability": bool(gate2),
              "gate3_worth_information_cost": gate3_status,
              "note": "No parameter was adjusted to change this verdict. If two gates fail, sample size is not the remedy."}
    (output / "reports").mkdir(exist_ok=True)
    (output / "reports" / "decision_problem_diagnostic.json").write_text(json.dumps({**result, "gate_details": rows}, indent=2))
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--phase", default="development")
    args = ap.parse_args()
    print(json.dumps(run(args.output.resolve(), args.config.resolve(), args.phase), indent=2))


if __name__ == "__main__":
    main()
