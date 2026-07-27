"""Observable-only D1 reanalysis (post-correction development diagnostic).

Recomputes the D1 observability gate using OBSERVED-ONLY features (the corrected
feasible feature extractor, no latent trajectory). It READS D1 raw outcomes
read-only and reconstructs the same banks deterministically; it does NOT modify D1
and does not generate new outcomes. Writes to a separate reanalysis directory.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import simulator as S
from .governance import load_config, stable_seed
from .underwrite import crossfit_perk


def _spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return float("nan")
    return float(np.corrcoef(pd.Series(a).rank(), pd.Series(b).rank())[0, 1])


def run(d1_output: Path, config_path: Path, out_dir: Path) -> dict:
    cfg = load_config(config_path)
    hs = int(cfg["simulator"]["history_steps"])
    master = int(cfg["seeds"]["development"])
    n_banks = int(cfg["simulator"]["planning_cohort_sizes"]["development"])
    feat_names = cfg["underwrite"]["observable_features"]
    ref_ex = cfg["exercise"]["frozen_executor"]

    banks = S.make_banks(cfg, "development", n_banks, master)          # same banks as D1
    oracle = pd.read_csv(d1_output / "raw" / "oracle_counterfactuals.csv")  # read-only outcomes
    oracle = oracle[oracle.executor == ref_ex]
    pk = oracle.groupby(["bank_id", "k"])["success"].mean().unstack("k")

    rows = []
    for b in banks:
        if b.bank_id not in pk.index:
            continue
        rec = S.observed_record(S._episode_states(b, 32, stable_seed(master, b.bank_id, "probe"), hs))
        feats = S.observable_features(b, rec)                          # OBSERVED-ONLY features
        rows.append({"bank_id": b.bank_id, "family": b.family, **{k: feats[k] for k in feat_names},
                     "p0": float(pk.loc[b.bank_id, 0]),
                     "dS01": float(pk.loc[b.bank_id, 1] - pk.loc[b.bank_id, 0]),
                     "dS12": float(pk.loc[b.bank_id, 2] - pk.loc[b.bank_id, 1])})
    oof, _ = crossfit_perk(rows, [r["p0"] for r in rows], [r["dS01"] for r in rows], [r["dS12"] for r in rows],
                           feature_names=feat_names, penalty=float(cfg["underwrite"]["ridge_penalty"]),
                           expert_search=cfg["underwrite"]["expert_count_search"], seed=master,
                           n_folds=min(5, max(2, n_banks // 4)))
    pred_marg = oof["p_by_k"][2] - oof["p_by_k"][0]
    true_marg = np.array([r["dS01"] + r["dS12"] for r in rows])
    sp = _spearman(pred_marg, true_marg)
    pred_best = np.array([int(np.argmax([oof["p_by_k"][0][i], oof["p_by_k"][1][i], oof["p_by_k"][2][i]])) for i in range(len(rows))])
    true_best = np.array([int(np.argmax([r["p0"], r["p0"] + r["dS01"], r["p0"] + r["dS01"] + r["dS12"]])) for r in rows])
    acc = float(np.mean(pred_best == true_best))
    majority = float(pd.Series(true_best).value_counts(normalize=True).iloc[0])

    out_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "diagnostic_type": "POST_D1_DEVELOPMENT_DESIGN_DIAGNOSTIC (observable-only reanalysis)",
        "note": "Recomputed with the corrected feasible feature extractor (no latent trajectory). D1 outputs unchanged.",
        "observable_only_spearman_pred_vs_true_marginal": sp,
        "observable_only_best_k_accuracy": acc, "majority_class": majority,
        "gate2_observability_pass_observable_only": bool(sp == sp and sp > 0.20 and acc > majority + 0.05),
        "gate1_note": "unchanged from D1: best-K concentrated on K2 (no allocatable heterogeneity)",
        "gate3_note": "UNEVALUABLE under corrected cost ledger: D1 label ledger had zero cost",
        "comparison_to_leaky_features": "D1 (leaky) reported Spearman 0.66 on truth-based features; the observable-only figure is the feasible one",
    }
    (out_dir / "observable_only_diagnostic.json").write_text(json.dumps(result, indent=2))
    pd.DataFrame(rows).to_csv(out_dir / "observable_only_features.csv", index=False)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d1", type=Path, default=Path(__file__).resolve().parents[2] / "outputs" / "opal_g3_development")
    ap.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[2] / "config" / "opal_g3.json")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[2] / "outputs" / "d1_post_correction_reanalysis")
    args = ap.parse_args()
    print(json.dumps(run(args.d1.resolve(), args.config.resolve(), args.out.resolve()), indent=2))


if __name__ == "__main__":
    main()
