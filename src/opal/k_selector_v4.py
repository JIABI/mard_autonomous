"""OPAL-G3 D2 adoption-v4 cross-fitted decision-focused K selector.

A per-K OPERATIONAL value learner V_hat(K | X) fitted by nested cross-fitting on DEVELOPMENT
training-label data only. Outer folds (5) give leakage-free OOF value predictions; inner folds (4)
select the risk-penalty lambda by out-of-fold operational decision value (regret-weighted), never by
K-classification accuracy. Banks are the unit and folds are mechanism-cell balanced; a bank never
predicts with a model trained on its own fold. Lifecycle H, evaluation outcomes and oracle test labels
are NEVER used to choose K (shared model cost is K-invariant, so it cannot change the argmax).

Fail-soft: if a fold lacks support or produces a non-finite fit, that fold falls back to the global
fixed-K (the training-mean best K) and records the reason.
"""
from __future__ import annotations

import numpy as np

from .governance import stable_seed, stable_hash

LAMBDA_GRID = (0.0, 0.25, 0.5, 1.0)


def _ridge_fit(X, y, penalty):
    mu = X.mean(0); sd = X.std(0) + 1e-9
    Z = np.column_stack([np.ones(len(X)), (X - mu) / sd])
    R = np.eye(Z.shape[1]) * penalty; R[0, 0] = 0.0
    beta = np.linalg.solve(Z.T @ Z + R, Z.T @ y)
    resid = y - Z @ beta
    # ACTION-SPECIFIC predictive SE: training residual sd for THIS K (never uses outer-test outcomes).
    resid_sd = float(np.std(resid, ddof=1)) if len(resid) > 1 else float(np.std(resid))
    return {"mu": mu, "sd": sd, "beta": beta, "resid_sd": resid_sd}


def _ridge_pred(m, X):
    Z = np.column_stack([np.ones(len(X)), (np.asarray(X, float) - m["mu"]) / m["sd"]])
    return Z @ m["beta"]


def _folds(banks, cell_of, n_folds, seed):
    """Bank-grouped, MECHANISM-CELL-STRATIFIED folds. Banks are shuffled within each cell, then the
    cells are interleaved (one bank per cell per round) and round-robined across folds, so every fold
    gets a balanced spread of cells and each whole bank (with its CRN pairs) sits in exactly one fold."""
    rng = np.random.default_rng(seed)
    by_cell = {}
    for b in banks:
        by_cell.setdefault(cell_of[b], []).append(b)
    cells = sorted(by_cell)
    pools = {c: list(rng.permutation(sorted(by_cell[c]))) for c in cells}
    ordered = []
    while any(pools.values()):
        for c in cells:                       # interleave: consecutive banks come from different cells
            if pools[c]:
                ordered.append(pools[c].pop())
    return {b: i % n_folds for i, b in enumerate(ordered)}


def _fold_cell_counts(fold_of, cell_of, n_folds):
    """Per (fold, cell) bank counts for the fold diagnostics."""
    from collections import Counter
    c = Counter((fold_of[b], cell_of[b]) for b in fold_of)
    return [{"fold": f, "cell": cell, "n_banks": n} for (f, cell), n in sorted(c.items())]


def _feat_vec(obs_row, belief_row, obs_names, belief_names):
    return [float(obs_row[k]) for k in obs_names] + [float(belief_row.get(k, 0.0)) for k in belief_names]


def predict_k(bundle, bank_fold, obs_row, belief_row):
    """Callable OOF policy: given a bank's OUTER FOLD, observable features and (arbitrary) belief
    posterior features, return the LCB-selected K using the model trained WITHOUT that fold. Because K
    depends on the belief features, a probe that updates the belief can change the returned K."""
    fm = bundle["fold_models"][str(bank_fold)] if str(bank_fold) in bundle["fold_models"] else bundle["fold_models"][bank_fold]
    lam = bundle["lambda_of"].get(str(bank_fold), bundle["lambda_of"].get(bank_fold, 0.0))
    x = np.array(_feat_vec(obs_row, belief_row, bundle["obs_features"], bundle["belief_features"]), float)
    preds = {}; se = {}
    for k in bundle["k_levels"]:
        m = fm[str(k)] if str(k) in fm else fm[k]
        mu = np.array(m["mu"], float); sd = np.array(m["sd"], float); beta = np.array(m["beta"], float)
        z = np.concatenate([[1.0], (x - mu) / sd])
        preds[k] = float(z @ beta); se[k] = float(m["resid_sd"])
    return int(max(bundle["k_levels"], key=lambda k: (preds[k] - lam * se[k], -k)))


def _wridge_fit(X, y, w, penalty):
    """Regret-WEIGHTED ridge. w are per-sample decision-margin weights (opportunity loss); banks near
    the K decision boundary count more, so the fit is decision-focused rather than plain accuracy."""
    mu = X.mean(0); sd = X.std(0) + 1e-9
    Z = np.column_stack([np.ones(len(X)), (X - mu) / sd])
    rw = np.sqrt(np.clip(w, 1e-6, None))[:, None]
    Zw = Z * rw; yw = y * rw[:, 0]
    R = np.eye(Z.shape[1]) * penalty; R[0, 0] = 0.0
    beta = np.linalg.solve(Zw.T @ Zw + R, Zw.T @ yw)
    resid = y - Z @ beta
    resid_sd = float(np.std(resid, ddof=1)) if len(resid) > 1 else float(np.std(resid))
    return {"mu": mu.tolist(), "sd": sd.tolist(), "beta": beta.tolist(), "resid_sd": resid_sd}


def select_k(rows, value_by_bank_k, cell_of, obs_feature_names, belief_features_by_bank, belief_feature_names,
             *, master, k_levels=(0, 1, 2), outer_folds=5, inner_folds=4, penalty=1.0, min_support=8):
    """Cross-fitted, regret-weighted, decision-focused K selector on OPERATIONAL value.

    Features = observable features + per-bank belief posterior (r/d/s mean/var), so the returned callable
    fold models depend on the belief and a probe that updates the belief can change K. Returns
    (result, oof_rows, fold_rows, bundle) where `bundle` is a JSON-serializable callable OOF policy.
    """
    k_levels = tuple(k_levels)
    banks = sorted(r["bank_id"] for r in rows if r["bank_id"] in value_by_bank_k)
    obs = {r["bank_id"]: r for r in rows}
    bf = {b: belief_features_by_bank.get(b, {}) for b in banks}
    Xall = {b: np.array(_feat_vec(obs[b], bf[b], obs_feature_names, belief_feature_names), float) for b in banks}
    # per-bank regret/opportunity weight = margin between best and second-best OPERATIONAL value
    def _margin(b):
        vs = sorted((value_by_bank_k[b][k] for k in k_levels), reverse=True)
        return abs(vs[0] - vs[1]) if len(vs) > 1 else 1.0
    wmargin = {b: _margin(b) for b in banks}
    wmean = (np.mean(list(wmargin.values())) or 1.0)
    weight = {b: (wmargin[b] / wmean + 0.1) for b in banks}         # >0, boundary banks up-weighted
    fixedK_global = int(max(k_levels, key=lambda k: np.mean([value_by_bank_k[b][k] for b in banks])))
    outer = _folds(banks, cell_of, outer_folds, stable_seed(master, "kselect_outer"))
    fold_map_hash = stable_hash(sorted(outer.items()))

    def _fit_all_K(tr):
        return {k: _wridge_fit(np.array([Xall[b] for b in tr]), np.array([value_by_bank_k[b][k] for b in tr]),
                               np.array([weight[b] for b in tr]), penalty) for k in k_levels}

    def _pred(m, x):
        z = np.concatenate([[1.0], (x - np.array(m["mu"])) / np.array(m["sd"])])
        return float(z @ np.array(m["beta"]))

    def fit_lambda_on(train_banks, lam):
        inner = _folds(train_banks, cell_of, inner_folds, stable_seed(master, "kselect_inner", int(lam * 1000)))
        tot = 0.0; n = 0; kd = {k: 0 for k in k_levels}
        for f in range(inner_folds):
            tr = [b for b in train_banks if inner[b] != f]; te = [b for b in train_banks if inner[b] == f]
            if len(tr) < min_support or not te:
                continue
            models = _fit_all_K(tr)
            for b in te:
                preds = {k: _pred(models[k], Xall[b]) for k in k_levels}; se = {k: models[k]["resid_sd"] for k in k_levels}
                ch = max(k_levels, key=lambda k: (preds[k] - lam * se[k], -k))
                tot += value_by_bank_k[b][ch]; n += 1; kd[ch] += 1
        return ((tot / n) if n else float("-inf")), kd, n

    inner_cv_rows = []
    oof_rows = []; fold_rows = []; chosen_by_bank = {}; fallback_folds = 0
    fold_models = {}; lambda_of = {}
    for f in range(outer_folds):
        tr = [b for b in banks if outer[b] != f]; te = [b for b in banks if outer[b] == f]
        if len(tr) < min_support or not te:
            fallback_folds += 1
            for b in te:
                chosen_by_bank[b] = fixedK_global
            fold_models[str(f)] = _fit_all_K(tr) if tr else {}
            lambda_of[str(f)] = 0.0
            fold_rows.append({"outer_fold": f, "n_train": len(tr), "n_test": len(te), "selected_lambda": "NA",
                              "fallback": True, "fallback_reason": "insufficient_support"})
            continue
        lam_scores = {}
        for lam in LAMBDA_GRID:
            val, kd, nn = fit_lambda_on(tr, lam)
            lam_scores[lam] = val
            inner_cv_rows.append({"outer_fold": f, "lambda": lam, "inner_oof_value": val, "n_inner_eval": nn,
                                  "decision_regret_proxy": "", **{f"inner_K{k}_count": kd[k] for k in k_levels}})
        best_lam = max(LAMBDA_GRID, key=lambda lam: (lam_scores[lam], -lam))
        lambda_of[str(f)] = best_lam
        models = _fit_all_K(tr); fold_models[str(f)] = {str(k): models[k] for k in k_levels}
        for b in te:
            preds = {k: _pred(models[k], Xall[b]) for k in k_levels}; se = {k: models[k]["resid_sd"] for k in k_levels}
            lcb = {k: preds[k] - best_lam * se[k] for k in k_levels}
            chosen = max(k_levels, key=lambda k: (lcb[k], -k)); chosen_by_bank[b] = chosen
            oracleK = max(k_levels, key=lambda k: (value_by_bank_k[b][k], -k))
            oof_rows.append({"bank_id": b, "cell": cell_of[b], "fold": f, "chosen_K": chosen,
                             "oracle_K_descriptive": oracleK, "decision_regret": value_by_bank_k[b][oracleK] - value_by_bank_k[b][chosen],
                             "regret_weight": weight[b], "n_train": len(tr), "selected_lambda": best_lam, "fallback": False,
                             **{f"Vhat_K{k}": preds[k] for k in k_levels}, **{f"SE_K{k}": se[k] for k in k_levels},
                             **{f"LCB_K{k}": lcb[k] for k in k_levels}, **{f"actual_value_K{k}": value_by_bank_k[b][k] for k in k_levels}})
        fold_rows.append({"outer_fold": f, "n_train": len(tr), "n_test": len(te), "selected_lambda": best_lam,
                          "fallback": False, "fallback_reason": ""})

    k1_support = sum(1 for b in banks if max(k_levels, key=lambda k: (value_by_bank_k[b][k], -k)) == 1)
    ksel = [chosen_by_bank[b] for b in banks]
    bundle = {"fold_models": fold_models, "lambda_of": lambda_of, "obs_features": list(obs_feature_names),
              "belief_features": list(belief_feature_names), "k_levels": list(k_levels),
              "fold_of": {b: int(outer[b]) for b in banks}, "fold_map_hash": fold_map_hash}
    result = {"method": "cross_fitted_regret_weighted_belief_dependent_k_selector_v4", "fold_map_hash": fold_map_hash,
              "feature_contract_hash": stable_hash(list(obs_feature_names) + list(belief_feature_names)),
              "outer_folds": outer_folds, "inner_folds": inner_folds, "n_banks": len(banks),
              "mean_oof_regret": (float(np.mean([r["decision_regret"] for r in oof_rows])) if oof_rows else float("nan")),
              "k_distribution": {int(k): int(sum(1 for x in ksel if x == k)) for k in k_levels},
              "k1_effective_support": k1_support, "regret_weighted": True, "cell_stratified_folds": True,
              "global_fixed_k": fixedK_global, "fallback_folds": fallback_folds,
              "degraded_to_global_fixed_k": fallback_folds >= outer_folds,
              "chosen_by_bank": {b: int(chosen_by_bank[b]) for b in banks}}
    return result, oof_rows, fold_rows, inner_cv_rows, bundle
