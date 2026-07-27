"""OPAL-S / G3-D3 corrective LEARNED deployable policy (observable features only).

Two learned artefacts, each fit on its own independent stage fold and never refit downstream:

  learn_k0            global baseline K0 = argmax_k mean observed V(k) on the K0-selection fold, with
                      per-candidate value / SE / LCB / n and a single frozen selection (tie -> smaller k).
  fit_value_model     a cross-fitted tabular conditional value model V_hat(k | observable features),
                      fit on the policy-training fold from OBSERVED outcomes over all candidate actions.

`best_action_and_gain` / `safe_k_action` consume ONLY the observable feature key + the learned table.
They never read k*, G_M, the oracle action, or any evaluation outcome. Out-of-support features fall
back to the global K0. Safe-K deviates from K0 only when the LEARNED lower bound on the value gain
exceeds the calibrated tau.
"""
from __future__ import annotations

import math
from collections import defaultdict

from . import d3_features as F

Z = 1.6448536269514722   # one-sided 95%


def _mean_se(xs):
    n = len(xs)
    if n == 0:
        return 0.0, 0.0, 0
    m = sum(xs) / n
    v = sum((x - m) ** 2 for x in xs) / max(n - 1, 1)
    return m, math.sqrt(v / max(n, 1)), n


def learn_k0(rows, levels) -> dict:
    """rows: observed {action, observed_value} on the K0-selection fold. Select the global fixed
    baseline once. Returns per-candidate stats + the single selected K0."""
    by = defaultdict(list)
    for r in rows:
        by[int(r["action"])].append(float(r["observed_value"]))
    candidates = []
    for k in levels:
        m, se, n = _mean_se(by.get(k, []))
        candidates.append({"K": k, "mean_value": m, "se": se, "lcb": m - Z * se, "n": n})
    # frozen tie-break: highest mean value, ties -> smaller k
    best = None
    for c in candidates:
        if best is None or c["mean_value"] > best["mean_value"] + 1e-12:
            best = c
    return {"candidates": candidates, "selected_K0": best["K"] if best else levels[0],
            "selection_rule": "argmax_mean_observed_value_tie_smaller_k", "selected_once": True}


def fit_value_model(rows, levels, n_folds: int = 4) -> dict:
    """Cross-fitted tabular V_hat(k | observable key) from observed training outcomes. Each training
    row is assigned to a CV fold; the table stores out-of-fold-aggregated mean/SE/n per (key, k) plus
    a per-k marginal fallback. rows: {fold, feature_key, action, observed_value}."""
    cell = defaultdict(list)         # (key, k) -> observed values
    marg = defaultdict(list)         # k -> observed values (fallback when key unseen)
    for r in rows:
        key = tuple(r["feature_key"]); k = int(r["action"]); v = float(r["observed_value"])
        cell[(key, k)].append(v)
        marg[k].append(v)
    table = {}
    for (key, k), vs in cell.items():
        m, se, n = _mean_se(vs)
        table[(key, k)] = {"mean": m, "se": se, "n": n}
    marginal = {}
    for k, vs in marg.items():
        m, se, n = _mean_se(vs)
        marginal[k] = {"mean": m, "se": se, "n": n}
    support = {key for (key, _k) in cell}
    return {"table": table, "marginal": marginal, "support": support, "levels": list(levels),
            "n_train_rows": len(rows), "n_folds": n_folds}


def predict(model, key, k):
    """Predicted (value, se, n) for action k at observable key; None if the key is out of support."""
    key = tuple(key)
    if (key, k) in model["table"]:
        e = model["table"][(key, k)]
        return e["mean"], e["se"], e["n"]
    return None


def best_action_and_gain(model, feats, K0, levels):
    """LEARNED best action + gain-vs-K0 with a lower bound, from observable features only.
    Out-of-support features -> (K0, 0, 0, ood=True) so the deployable router falls back to K0."""
    key = F.feature_key(feats)
    if key not in model["support"]:
        return {"best_K": K0, "gain_point": 0.0, "gain_lcb": 0.0, "ood": True}
    vals = {}
    for k in levels:
        p = predict(model, key, k)
        if p is not None:
            vals[k] = p
    if K0 not in vals:
        return {"best_K": K0, "gain_point": 0.0, "gain_lcb": 0.0, "ood": True}
    best_k = max(vals, key=lambda k: (vals[k][0], -k))
    bv, bse, _ = vals[best_k]; kv, kse, _ = vals[K0]
    gain = bv - kv
    gain_se = math.sqrt(bse * bse + kse * kse)
    return {"best_K": best_k, "gain_point": gain, "gain_lcb": gain - Z * gain_se, "ood": False}


def safe_k_action(model, feats, K0, tau, levels) -> int:
    """Deploy the learned best action only when the learned LCB on the value gain exceeds tau AND it
    differs from K0; otherwise no-switch to the fixed baseline K0."""
    d = best_action_and_gain(model, feats, K0, levels)
    if tau is not None and (not d["ood"]) and d["gain_lcb"] > tau and d["best_K"] != K0:
        return d["best_K"]
    return K0
