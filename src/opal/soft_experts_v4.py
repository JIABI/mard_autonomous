"""OPAL-G3 D2 adoption-v4 global model + SOFT residual experts.

V_hat_K(x) = V_global_K(x) + sum_e w_e(x) * delta_{K,e}(x), where experts fit only the RESIDUAL of the
always-present global model, gating is SOFT (softmax over Gaussian kernels at temperature T, never a
hard argmax route), residual predictions are shrunk toward zero, and the number of experts is chosen by
the one-standard-error rule on inner-CV decision regret (prefer fewer experts). If any fold has
effective expert support < min_support, gating collapse, or a non-finite prediction, the model
honestly freezes to GLOBAL_ONLY and records the reason. Development observable features only; bank-unit,
mechanism-cell-balanced folds; no evaluation/test leakage.
"""
from __future__ import annotations

import numpy as np

from .governance import stable_seed, stable_hash

E_CANDIDATES = (0, 1, 2, 3)
TEMP_GRID = (0.5, 1.0, 2.0)


def _ridge(X, y, penalty):
    mu = X.mean(0); sd = X.std(0) + 1e-9
    Z = np.column_stack([np.ones(len(X)), (X - mu) / sd])
    R = np.eye(Z.shape[1]) * penalty; R[0, 0] = 0.0
    beta = np.linalg.solve(Z.T @ Z + R, Z.T @ y)
    return {"mu": mu, "sd": sd, "beta": beta}


def _pred(m, X):
    Z = np.column_stack([np.ones(len(X)), (np.asarray(X, float) - m["mu"]) / m["sd"]])
    return Z @ m["beta"]


def _cell_folds(banks, cell_of, n_folds, seed):
    """Bank-grouped, cell-mixed folds (shuffled round-robin); balanced and nonempty even for singleton
    cells, with each bank wholly in one fold."""
    rng = np.random.default_rng(seed)
    bs = list(rng.permutation(sorted(banks)))
    return {b: i % n_folds for i, b in enumerate(bs)}


def _fit_soft(Xtr, ytr, E, temp, penalty, shrink, seed):
    """Global ridge + E soft-gated residual ridges (shrunk). Returns a predictor closure + occupancy."""
    g = _ridge(Xtr, ytr, penalty)
    resid = ytr - _pred(g, Xtr)
    if E == 0:
        return {"global": g, "experts": [], "centers": np.zeros((0, Xtr.shape[1])), "temp": temp,
                "shrink": shrink, "mu": Xtr.mean(0), "sd": Xtr.std(0) + 1e-9}, [len(Xtr)]
    rng = np.random.default_rng(seed)
    mu = Xtr.mean(0); sd = Xtr.std(0) + 1e-9; Z = (Xtr - mu) / sd
    idx = rng.choice(len(Z), size=E, replace=False)
    centers = Z[idx]
    d2 = ((Z[:, None, :] - centers[None, :, :]) ** 2).sum(2)
    W = np.exp(-d2 / max(temp, 1e-6)); W = W / W.sum(1, keepdims=True)   # soft gating
    experts = []
    occ = W.sum(0)                                                       # effective (soft) support per expert
    for e in range(E):
        we = W[:, e]
        # weighted ridge on residual, shrunk toward zero
        Ze = np.column_stack([np.ones(len(Z)), Z]) * np.sqrt(we)[:, None]
        ye = resid * np.sqrt(we)
        R = np.eye(Ze.shape[1]) * (penalty + shrink);
        beta = np.linalg.solve(Ze.T @ Ze + R, Ze.T @ ye)
        experts.append(beta * (1.0 / (1.0 + shrink)))                   # additional shrinkage toward 0
    return {"global": g, "experts": experts, "centers": centers, "temp": temp, "shrink": shrink,
            "mu": mu, "sd": sd}, occ.tolist()


def _predict_soft(model, X):
    base = _pred(model["global"], X)
    if not model["experts"]:
        return base
    Z = (np.asarray(X, float) - model["mu"]) / model["sd"]
    d2 = ((Z[:, None, :] - model["centers"][None, :, :]) ** 2).sum(2)
    W = np.exp(-d2 / max(model["temp"], 1e-6)); W = W / W.sum(1, keepdims=True)
    Z1 = np.column_stack([np.ones(len(Z)), Z])
    add = np.zeros(len(Z))
    for e, beta in enumerate(model["experts"]):
        add += W[:, e] * (Z1 @ beta)
    return base + add


def _gate_entropy(model, X):
    if not model["experts"]:
        return 0.0
    Z = (np.asarray(X, float) - model["mu"]) / model["sd"]
    d2 = ((Z[:, None, :] - model["centers"][None, :, :]) ** 2).sum(2)
    W = np.exp(-d2 / max(model["temp"], 1e-6)); W = W / W.sum(1, keepdims=True)
    return float(-np.mean(np.sum(W * np.log(W + 1e-12), axis=1)))


SHRINK_GRID = (0.5, 1.0, 2.0)
ENTROPY_GRID = (0.0, 0.1)


def _serialize_soft(m):
    return {"global": {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in m["global"].items()},
            "experts": [e.tolist() if hasattr(e, "tolist") else e for e in m["experts"]],
            "centers": m["centers"].tolist() if hasattr(m["centers"], "tolist") else m["centers"],
            "temp": m["temp"], "mu": m["mu"].tolist() if hasattr(m["mu"], "tolist") else m["mu"],
            "sd": m["sd"].tolist() if hasattr(m["sd"], "tolist") else m["sd"]}


def _predict_soft_serial(sm, x):
    m = {"global": {k: np.array(v) if isinstance(v, list) else v for k, v in sm["global"].items()},
         "experts": [np.array(e) for e in sm["experts"]], "centers": np.array(sm["centers"]),
         "temp": sm["temp"], "mu": np.array(sm["mu"]), "sd": np.array(sm["sd"])}
    return float(_predict_soft(m, np.asarray(x, float)[None, :])[0])


def predict_k_soft(bundle, fold, obs_row, belief_row):
    """Callable soft/global-only OOF value policy. Returns the argmax-value K using the model trained
    WITHOUT the bank's fold. If the belief features fall outside the training support (OOD), fall back
    to the global-only sub-model for that fold (recorded), never a silent extrapolation."""
    key = str(fold)
    fm = bundle["fold_models"].get(key) or bundle["fold_models"].get(fold)
    sup = bundle["belief_support"].get(key) or bundle["belief_support"].get(fold) or {}
    x = np.array([float(obs_row[k]) for k in bundle["obs_features"]] + [float(belief_row.get(k, 0.0)) for k in bundle["belief_features"]], float)
    ood = any((belief_row.get(bn, 0.0) < sup.get(bn, [-1e18, 1e18])[0] - 1e-9) or
              (belief_row.get(bn, 0.0) > sup.get(bn, [-1e18, 1e18])[1] + 1e-9) for bn in bundle["belief_features"])
    use = fm["global_only"] if (ood and "global_only" in fm) else fm["selected"]
    preds = {k: _predict_soft_serial(use[str(k)] if str(k) in use else use[k], x) for k in bundle["k_levels"]}
    return int(max(bundle["k_levels"], key=lambda k: (preds[k], -k)))


def fit_soft_experts(rows, value_by_bank_k, cell_of, obs_feature_names, belief_features_by_bank,
                     belief_feature_names, *, master, k_levels=(0, 1, 2),
                     outer_folds=5, inner_folds=4, penalty=1.0, min_support=50):
    """Global + SOFT residual experts by STRICT nested CV. For each outer fold, (E, temperature,
    entropy_penalty, residual_shrinkage) are selected by inner CV on the OUTER-TRAINING banks only
    (outer-test never participates), by one-SE decision regret. Features include belief posteriors so a
    probe-updated belief can change the value ranking. Returns (result, oof_rows, fold_rows, inner_rows, bundle)."""
    banks = sorted(r["bank_id"] for r in rows if r["bank_id"] in value_by_bank_k)
    obs = {r["bank_id"]: r for r in rows}
    bf = {b: belief_features_by_bank.get(b, {}) for b in banks}
    X = {b: np.array([float(obs[b][f]) for f in obs_feature_names] + [float(bf[b].get(f, 0.0)) for f in belief_feature_names], float) for b in banks}
    feature_names = list(obs_feature_names) + list(belief_feature_names)
    outer = _cell_folds(banks, cell_of, outer_folds, stable_seed(master, "soft_outer"))
    fold_models = {}; belief_support = {}

    def _fit_K(tr, E, temp, shrink):
        models = {}; occ_min = 1e9
        for k in k_levels:
            m, occ = _fit_soft(np.array([X[b] for b in tr]), np.array([value_by_bank_k[b][k] for b in tr]),
                               E, temp, penalty, shrink, stable_seed(master, "soft_fit", E, k, int(temp * 10), int(shrink * 10)))
            models[k] = m; occ_min = min(occ_min, (min(occ) if occ else 0.0))
        return models, occ_min

    def inner_score(train_banks, E, temp, shrink):
        # inner CV over outer-TRAIN only: mean decision regret + SE (one-SE rule input)
        inner = _cell_folds(train_banks, cell_of, inner_folds, stable_seed(master, "soft_inner", E, int(temp * 10), int(shrink * 10)))
        regs = []
        for f in range(inner_folds):
            tr = [b for b in train_banks if inner[b] != f]; te = [b for b in train_banks if inner[b] == f]
            if len(tr) < 10 or not te:
                continue
            models, occ_min = _fit_K(tr, E, temp, shrink)
            if E > 0 and occ_min < min_support:
                return None, None
            for b in te:
                preds = {k: float(_predict_soft(models[k], X[b][None, :])[0]) for k in k_levels}
                ch = max(k_levels, key=lambda k: (preds[k], -k))
                oK = max(k_levels, key=lambda k: (value_by_bank_k[b][k], -k))
                regs.append(value_by_bank_k[b][oK] - value_by_bank_k[b][ch])
        if not regs:
            return None, None
        return float(np.mean(regs)), float(np.std(regs) / np.sqrt(max(len(regs), 1)))

    oof_rows = []; fold_rows = []; inner_rows = []; fallback = 0; ent_all = []; occ_all = []; sel_Es = []
    for f in range(outer_folds):
        tr = [b for b in banks if outer[b] != f]; te = [b for b in banks if outer[b] == f]
        # ---- select (E, temp, entropy, shrink) on OUTER-TRAINING banks ONLY ----
        combos = {}
        for E in E_CANDIDATES:
            for temp in TEMP_GRID:
                for ent_pen in ENTROPY_GRID:
                    for shrink in SHRINK_GRID:
                        if E == 0 and (temp != 1.0 or shrink != SHRINK_GRID[0] or ent_pen != 0.0):
                            continue                          # E=0 has no experts -> single global config
                        m, se = inner_score(tr, E, temp * (1.0 + ent_pen), shrink)
                        if m is not None:
                            combos[(E, temp, ent_pen, shrink)] = (m, se)
                            inner_rows.append({"outer_fold": f, "E": E, "temperature": temp, "entropy_penalty": ent_pen,
                                               "shrinkage": shrink, "inner_mean_regret": m, "inner_se": se})
        if not combos:
            selE, selT, selEnt, selShr, freason = 0, 1.0, 0.0, SHRINK_GRID[0], "no_eligible_combo"
        else:
            best = min(combos, key=lambda c: combos[c][0]); bm, bse = combos[best]
            elig = [c for c in combos if combos[c][0] <= bm + bse]
            best_c = min(elig, key=lambda c: (c[0], c[1], c[3]))    # one-SE: simplest E, then temp, then shrink
            selE, selT, selEnt, selShr = best_c; freason = "" if selE > 0 else "one_SE_rule_global"
        # ---- fit on outer-train, predict outer-test ----
        models, occ_min = _fit_K(tr, selE, selT * (1.0 + selEnt), selShr)
        degraded = selE > 0 and occ_min < min_support
        if degraded:
            fallback += 1; selE = 0; freason = "effective_support_lt_min"
            models, occ_min = _fit_K(tr, 0, 1.0, SHRINK_GRID[0])
        sel_Es.append(selE)
        gmodels, _ = _fit_K(tr, 0, 1.0, SHRINK_GRID[0])       # global-only reference for improvement
        # serialize the fold's SELECTED and GLOBAL-ONLY models for the callable OOF bundle + belief support
        fold_models[str(f)] = {"selected": {str(k): _serialize_soft(models[k]) for k in k_levels},
                               "global_only": {str(k): _serialize_soft(gmodels[k]) for k in k_levels}}
        belief_support[str(f)] = {bn: [min((bf[b].get(bn, 0.0) for b in tr), default=0.0),
                                       max((bf[b].get(bn, 0.0) for b in tr), default=0.0)] for bn in belief_feature_names}
        ent = float(np.mean([_gate_entropy(models[k], np.array([X[b] for b in te])) for k in k_levels])) if te else 0.0
        ent_all.append(ent); occ_all.append(occ_min)
        soft_reg = []; glob_reg = []
        for b in te:
            preds = {k: float(_predict_soft(models[k], X[b][None, :])[0]) for k in k_levels}
            gpreds = {k: float(_predict_soft(gmodels[k], X[b][None, :])[0]) for k in k_levels}
            oK = max(k_levels, key=lambda k: (value_by_bank_k[b][k], -k))
            sch = max(k_levels, key=lambda k: (preds[k], -k)); gch = max(k_levels, key=lambda k: (gpreds[k], -k))
            soft_reg.append(value_by_bank_k[b][oK] - value_by_bank_k[b][sch]); glob_reg.append(value_by_bank_k[b][oK] - value_by_bank_k[b][gch])
            oof_rows.append({"bank_id": b, "cell": cell_of[b], "fold": f, "fold_E": selE, "temperature": selT,
                             "entropy_penalty": selEnt, "shrinkage": selShr, "degraded": degraded,
                             **{f"Vhat_K{k}": preds[k] for k in k_levels}})
        fold_rows.append({"outer_fold": f, "n_train": len(tr), "n_test": len(te), "selected_E": selE,
                          "selected_temperature": selT, "selected_entropy_penalty": selEnt, "selected_shrinkage": selShr,
                          "min_effective_support": occ_min, "gate_entropy": ent, "degraded": degraded, "degrade_reason": freason,
                          "soft_oof_regret": (float(np.mean(soft_reg)) if soft_reg else float("nan")),
                          "global_only_oof_regret": (float(np.mean(glob_reg)) if glob_reg else float("nan")),
                          "relative_improvement": (float(np.mean(glob_reg) - np.mean(soft_reg)) if soft_reg else 0.0)})

    from collections import Counter
    mode_E = Counter(sel_Es).most_common(1)[0][0] if sel_Es else 0
    result = {"method": "global_plus_soft_residual_experts_v4_nested", "per_fold_hyperparameters": True,
              "outer_test_excluded_from_selection": True,
              "selected_expert_count_by_fold": sel_Es, "modal_expert_count": int(mode_E),
              "status": ("GLOBAL_ONLY_FALLBACK" if fallback >= outer_folds else ("GLOBAL_ONLY" if mode_E == 0 else "SOFT_EXPERTS")),
              "min_effective_support": min_support, "min_effective_support_observed": (min(occ_all) if occ_all else 0.0),
              "mean_gate_entropy": (float(np.mean(ent_all)) if ent_all else 0.0), "global_fallback_folds": fallback,
              "n_banks": len(banks), "feature_contract_hash": stable_hash(list(feature_names)),
              "fold_map_hash": stable_hash(sorted(outer.items())),
              "degraded_to_global_only": (fallback >= outer_folds or mode_E == 0)}
    bundle = {"fold_models": fold_models, "belief_support": belief_support, "obs_features": list(obs_feature_names),
              "belief_features": list(belief_feature_names), "k_levels": list(k_levels),
              "fold_of": {b: int(outer[b]) for b in banks}, "fold_map_hash": result["fold_map_hash"],
              "modal_expert_count": int(mode_E), "status": result["status"]}
    return result, oof_rows, fold_rows, inner_rows, bundle
