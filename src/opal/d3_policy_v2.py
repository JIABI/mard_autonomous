"""OPAL-S / G3-D3 corrective v2 LEARNED policy: TRUE cluster-level cross-fitting.

The independent unit for cross-fitting is the whole fleet cell (never a bank). Every bank of a cell is
in the same outer fold; each fold's model is trained ONLY on the other folds and produces out-of-fold
(OOF) predictions for its own cells. A separate FINAL model is refit once on all policy-training cells
for deployment. Downstream evaluation uses only the frozen final model; tau/diagnostic calibration
never refit it; evaluation outcomes never enter any fit. Keys are the v2 observable 3-tuple
(survey_vote, signal_context, freq_bucket) — no k*, G_M, stratum, R-label, oracle, or eval outcome.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict

from .governance import stable_seed
from . import d3_features as F

Z = 1.6448536269514722


def _mean_se(xs):
    n = len(xs)
    if n == 0:
        return 0.0, 0.0, 0
    m = sum(xs) / n
    v = sum((x - m) ** 2 for x in xs) / max(n - 1, 1)
    return m, math.sqrt(v / max(n, 1)), n


def assign_outer_fold(fleet_cell_id: str, master: int, n_folds: int) -> int:
    """Stable cell-level outer fold in [0, n_folds). All banks of a cell inherit this fold."""
    return stable_seed(master, "outer_fold", fleet_cell_id) % int(n_folds)


def _fit_table(rows):
    cell = defaultdict(list); marg = defaultdict(list)
    for r in rows:
        key = tuple(r["feature_key"]); k = int(r["action"]); v = float(r["observed_value"])
        cell[(key, k)].append(v); marg[k].append(v)
    table = {kk: {"mean": _mean_se(vs)[0], "se": _mean_se(vs)[1], "n": len(vs)} for kk, vs in cell.items()}
    support = {key for (key, _k) in cell}
    return {"table": table, "support": support}


def fit_crossfit(rows, levels, master: int, n_folds: int = 4):
    """rows: {fleet_cell_id, feature_key, action, observed_value}. Returns OOF predictions + a final
    model refit on all cells, plus fold assignment and per-fold train/test counts."""
    cells = sorted({r["fleet_cell_id"] for r in rows})
    fold = {cid: assign_outer_fold(cid, master, n_folds) for cid in cells}
    by_fold_rows = defaultdict(list)
    for r in rows:
        by_fold_rows[fold[r["fleet_cell_id"]]].append(r)
    per_fold = {}
    oof = []            # OOF prediction rows per (cell, key)
    for f_test in range(n_folds):
        train = [r for r in rows if fold[r["fleet_cell_id"]] != f_test]
        test_cells = [c for c in cells if fold[c] == f_test]
        model_f = _fit_table(train)
        per_fold[f_test] = {"n_train_rows": len(train), "n_test_cells": len(test_cells),
                            "train_cells": len([c for c in cells if fold[c] != f_test]),
                            "support_size": len(model_f["support"])}
        # OOF predicted value per (test cell, key, action) using the fold-external model
        seen = set()
        for r in by_fold_rows[f_test]:
            key = tuple(r["feature_key"]); cid = r["fleet_cell_id"]
            if (cid, key) in seen:
                continue
            seen.add((cid, key))
            preds = {k: model_f["table"].get((key, k), {}).get("mean") for k in levels}
            oof.append({"fleet_cell_id": cid, "outer_fold": f_test, "feature_key": list(key),
                        **{f"pred_V_k{k}": preds[k] for k in levels}})
    final = _fit_table(rows)
    final["levels"] = list(levels); final["n_train_rows"] = len(rows); final["n_folds"] = n_folds
    # OOF loss: squared error of OOF predicted value vs the cell's observed value for the chosen key/action
    obs = {(r["fleet_cell_id"], tuple(r["feature_key"]), int(r["action"])): float(r["observed_value"]) for r in rows}
    sse = n = 0.0
    for o in oof:
        cid = o["fleet_cell_id"]; key = tuple(o["feature_key"])
        for k in levels:
            pv = o.get(f"pred_V_k{k}")
            tv = obs.get((cid, key, k))
            if pv is not None and tv is not None:
                sse += (pv - tv) ** 2; n += 1
    oof_loss = (sse / n) if n else None
    return {"final_model": final, "oof": oof, "fold": fold, "per_fold": per_fold,
            "oof_loss": oof_loss, "cells": cells, "n_folds": n_folds}


def predict(model, key, k):
    key = tuple(key)
    e = model["table"].get((key, k))
    return (e["mean"], e["se"], e["n"]) if e else None


def best_action_and_gain(model, feats, K0, levels, registered_contexts):
    """LEARNED best action + gain-vs-K0 (lower bound) from the v2 observable key. Unregistered/unknown
    context or out-of-support key -> (K0, 0, 0, ood=True) so deployment falls back to K0."""
    key = F.feature_key_v2(feats, registered_contexts)
    if key is None or key not in model["support"]:
        return {"best_K": K0, "gain_point": 0.0, "gain_lcb": 0.0, "ood": True}
    vals = {k: predict(model, key, k) for k in levels}
    vals = {k: v for k, v in vals.items() if v is not None}
    if K0 not in vals:
        return {"best_K": K0, "gain_point": 0.0, "gain_lcb": 0.0, "ood": True}
    best_k = max(vals, key=lambda k: (vals[k][0], -k))
    bv, bse, _ = vals[best_k]; kv, kse, _ = vals[K0]
    gain = bv - kv; gse = math.sqrt(bse * bse + kse * kse)
    return {"best_K": best_k, "gain_point": gain, "gain_lcb": gain - Z * gse, "ood": False}


def safe_k_action(model, feats, K0, tau, levels, registered_contexts) -> int:
    d = best_action_and_gain(model, feats, K0, levels, registered_contexts)
    if tau is not None and (not d["ood"]) and d["gain_lcb"] > tau and d["best_K"] != K0:
        return d["best_K"]
    return K0


def serialize_final(model) -> dict:
    return {"table": [{"key": list(k[0]), "action": k[1], **v} for k, v in model["table"].items()],
            "support": [list(k) for k in model["support"]], "levels": model["levels"],
            "n_train_rows": model["n_train_rows"], "n_folds": model["n_folds"]}


def load_final(ser) -> dict:
    table = {(tuple(r["key"]), r["action"]): {"mean": r["mean"], "se": r["se"], "n": r["n"]} for r in ser["table"]}
    return {"table": table, "support": {tuple(k) for k in ser["support"]}, "levels": ser["levels"],
            "n_train_rows": ser["n_train_rows"], "n_folds": ser["n_folds"]}


def model_hash(model) -> str:
    return hashlib.sha256(json.dumps(serialize_final(model), sort_keys=True).encode()).hexdigest()
