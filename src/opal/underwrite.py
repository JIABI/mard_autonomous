"""UNDERWRITE: mechanism-aware mixture-of-experts underwriter.

Expert count is selected on the development split by BIC (not hard-coded to the
simulator's latent mechanism classes). Experts consume ONLY registered observable
features. Generator class, latent state, counterfactual outcomes and future
observations are forbidden. Reports gating weights, expert uncertainty, calibration,
disagreement and abstention. Out-of-support / unsupported families trigger ABSTAIN.
Static MoE (fixed gating) is included as an ablation.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np


FORBIDDEN = {"generator_class", "latent_state", "counterfactual_outcome",
             "future_observation", "binary_success", "oracle", "family"}


def _check_features(feature_names: Sequence[str]) -> None:
    bad = [f for f in feature_names if any(k in f.lower() for k in FORBIDDEN)]
    if bad:
        raise ValueError(f"forbidden (latent/outcome) underwriter features: {bad}")


def _design(rows, feature_names):
    _check_features(feature_names)
    return np.asarray([[float(r[f]) for f in feature_names] for r in rows], dtype=float)


@dataclass
class MoEUnderwriter:
    feature_names: tuple[str, ...]
    n_experts: int
    mean: np.ndarray
    scale: np.ndarray
    centers: np.ndarray                 # gating centers in standardized space
    expert_w: np.ndarray                # (n_experts, n_features+1) ridge weights (targets)
    expert_resid_sd: np.ndarray
    support_center: np.ndarray
    support_radius: float
    static: bool = False

    def _std(self, X):
        return (X - self.mean) / self.scale

    def _gate(self, Z):
        if self.static:
            # static MoE ablation: uniform gating
            return np.full((len(Z), self.n_experts), 1.0 / self.n_experts)
        d2 = ((Z[:, None, :] - self.centers[None, :, :]) ** 2).sum(axis=2)
        logits = -d2
        logits -= logits.max(axis=1, keepdims=True)
        w = np.exp(logits)
        return w / w.sum(axis=1, keepdims=True)

    def predict(self, rows) -> dict:
        X = _design(rows, self.feature_names)
        Z = self._std(X)
        G = self._gate(Z)                                  # gating weights
        Z1 = np.column_stack([np.ones(len(Z)), Z])
        preds = np.stack([Z1 @ w for w in self.expert_w], axis=1)   # (n, experts)
        mean = (G * preds).sum(axis=1)
        # disagreement = gated variance across experts
        disagreement = (G * (preds - mean[:, None]) ** 2).sum(axis=1)
        expert_unc = (G * self.expert_resid_sd[None, :] ** 2).sum(axis=1)
        total_unc = np.sqrt(expert_unc + disagreement)
        dist_to_support = np.linalg.norm(Z - self.support_center, axis=1)
        abstain = dist_to_support > self.support_radius
        return {
            "prediction": mean, "gating_weights": G, "disagreement": disagreement,
            "expert_uncertainty": np.sqrt(expert_unc), "total_uncertainty": total_unc,
            "distance_to_support": dist_to_support, "abstain": abstain,
        }


def _ridge(Z1, y, penalty):
    R = np.eye(Z1.shape[1]) * penalty
    R[0, 0] = 0.0
    beta = np.linalg.solve(Z1.T @ Z1 + R, Z1.T @ y)
    resid = y - Z1 @ beta
    return beta, float(np.std(resid, ddof=0))


def _fit_k_experts(Z, y, k, penalty, seed):
    """k-means gating + per-cluster ridge; returns (centers, weights, resid_sd, bic)."""
    rng = np.random.default_rng(seed)
    if k == 1:
        centers = Z.mean(axis=0, keepdims=True)
        labels = np.zeros(len(Z), dtype=int)
    else:
        centers = Z[rng.choice(len(Z), k, replace=False)].copy()
        for _ in range(25):
            d2 = ((Z[:, None, :] - centers[None]) ** 2).sum(axis=2)
            labels = d2.argmin(axis=1)
            for j in range(k):
                if (labels == j).any():
                    centers[j] = Z[labels == j].mean(axis=0)
    Z1 = np.column_stack([np.ones(len(Z)), Z])
    weights, resid_sd = [], []
    sse = 0.0
    for j in range(k):
        m = labels == j
        if m.sum() < Z.shape[1] + 2:
            beta, sd = _ridge(Z1, y, penalty * 10)
            m = np.ones(len(Z), dtype=bool)
        else:
            beta, sd = _ridge(Z1[m], y[m], penalty)
        weights.append(beta); resid_sd.append(max(sd, 1e-6))
        sse += float(np.sum((y[m] - Z1[m] @ beta) ** 2))
    n = len(y)
    params = k * (Z.shape[1] + 1) + k * Z.shape[1]
    sigma2 = max(sse / n, 1e-9)
    bic = n * np.log(sigma2) + params * np.log(n)
    return centers, np.array(weights), np.array(resid_sd), float(bic)


import hashlib
import json as _json


class PerKPredictor:
    """Predicts per-K success probabilities (p0, and marginal increments dS01,dS12)
    from observable features via a MoE per target. Supports grouped cross-fitting
    (out-of-fold, no same-bank leakage) and a frozen final model that IV/confirmatory
    LOAD without refitting."""

    def __init__(self, models: dict, feature_names, expert_count, training_row_hash):
        self.models = models   # {"p0":MoE, "dS01":MoE, "dS12":MoE}
        self.feature_names = tuple(feature_names)
        self.expert_count = int(expert_count)
        self.training_row_hash = training_row_hash

    def predict(self, rows):
        p0 = self.models["p0"].predict(rows)
        d01 = self.models["dS01"].predict(rows)
        d12 = self.models["dS12"].predict(rows)
        pk = {0: np.clip(p0["prediction"], 0, 1),
              1: np.clip(p0["prediction"] + d01["prediction"], 0, 1),
              2: np.clip(p0["prediction"] + d01["prediction"] + d12["prediction"], 0, 1)}
        unc = np.sqrt(p0["total_uncertainty"] ** 2 + d01["total_uncertainty"] ** 2)
        return {"p_by_k": pk, "uncertainty": unc, "disagreement": p0["disagreement"],
                "abstain": p0["abstain"], "distance_to_support": p0["distance_to_support"]}

    def save(self, path):
        payload = {"feature_names": list(self.feature_names), "expert_count": self.expert_count,
                   "training_row_hash": self.training_row_hash,
                   "models": {k: {"mean": list(m.mean), "scale": list(m.scale),
                                  "centers": [list(c) for c in m.centers],
                                  "expert_w": [list(w) for w in m.expert_w],
                                  "expert_resid_sd": list(m.expert_resid_sd),
                                  "support_center": list(m.support_center), "support_radius": m.support_radius,
                                  "n_experts": m.n_experts, "feature_names": list(m.feature_names)}
                              for k, m in self.models.items()}}
        Path(path).write_text(_json.dumps(payload, indent=2, sort_keys=True))
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()

    @classmethod
    def load(cls, path):
        v = _json.loads(Path(path).read_text())
        models = {}
        for k, m in v["models"].items():
            models[k] = MoEUnderwriter(
                feature_names=tuple(m["feature_names"]), n_experts=m["n_experts"],
                mean=np.array(m["mean"]), scale=np.array(m["scale"]), centers=np.array(m["centers"]),
                expert_w=np.array(m["expert_w"]), expert_resid_sd=np.array(m["expert_resid_sd"]),
                support_center=np.array(m["support_center"]), support_radius=m["support_radius"])
        return cls(models, v["feature_names"], v["expert_count"], v["training_row_hash"])


def fit_perk_predictor(rows, p0, dS01, dS12, *, feature_names, penalty, expert_search, seed,
                       ood_quantile=0.98) -> PerKPredictor:
    m0 = fit_underwriter(rows, p0, feature_names=feature_names, penalty=penalty,
                         expert_search=expert_search, seed=seed, ood_quantile=ood_quantile)
    m1 = fit_underwriter(rows, dS01, feature_names=feature_names, penalty=penalty,
                         expert_search=[m0.n_experts], seed=seed + 1, ood_quantile=ood_quantile)
    m2 = fit_underwriter(rows, dS12, feature_names=feature_names, penalty=penalty,
                         expert_search=[m0.n_experts], seed=seed + 2, ood_quantile=ood_quantile)
    row_hash = hashlib.sha256(_json.dumps([r.get("bank_id", i) for i, r in enumerate(rows)],
                                          sort_keys=True, default=str).encode()).hexdigest()
    return PerKPredictor({"p0": m0, "dS01": m1, "dS12": m2}, feature_names, m0.n_experts, row_hash)


def crossfit_perk(rows, p0, dS01, dS12, *, feature_names, penalty, expert_search, seed,
                  group_key="bank_id", n_folds=5, ood_quantile=0.98):
    """Grouped out-of-fold per-K predictions (no bank predicts with a model trained
    on its own label). Returns per-bank OOF dict + the final frozen predictor."""
    p0 = np.asarray(p0, float); dS01 = np.asarray(dS01, float); dS12 = np.asarray(dS12, float)
    n = len(rows)
    groups = [str(r[group_key]) for r in rows]
    uniq = sorted(set(groups))
    rng = np.random.default_rng(seed)
    fold_of = {g: int(i % n_folds) for i, g in enumerate(rng.permutation(uniq))}
    oof_pk = {0: np.full(n, np.nan), 1: np.full(n, np.nan), 2: np.full(n, np.nan)}
    oof_unc = np.full(n, np.nan)
    oof_abstain = np.zeros(n, dtype=bool)
    for f in range(n_folds):
        tr = [i for i in range(n) if fold_of[groups[i]] != f]
        te = [i for i in range(n) if fold_of[groups[i]] == f]
        if not te or len(tr) < 10:
            continue
        pk = fit_perk_predictor([rows[i] for i in tr], p0[tr], dS01[tr], dS12[tr],
                                feature_names=feature_names, penalty=penalty,
                                expert_search=expert_search, seed=seed + f, ood_quantile=ood_quantile)
        out = pk.predict([rows[i] for i in te])
        for j, i in enumerate(te):
            for k in (0, 1, 2):
                oof_pk[k][i] = out["p_by_k"][k][j]
            oof_unc[i] = out["uncertainty"][j]
            oof_abstain[i] = bool(out["abstain"][j])
    final = fit_perk_predictor(rows, p0, dS01, dS12, feature_names=feature_names, penalty=penalty,
                               expert_search=expert_search, seed=seed, ood_quantile=ood_quantile)
    return {"p_by_k": oof_pk, "uncertainty": oof_unc, "abstain": oof_abstain}, final


def _inner_cv_mse(rows, y, feature_names, penalty, k, seed, inner_folds=4, group_key="bank_id"):
    """Inner grouped out-of-fold MSE (proper scoring rule for the success probability) for a FIXED
    expert count k. Standardization, gating and expert weights are fit ONLY on inner-training folds."""
    y = np.asarray(y, float)
    groups = [str(r.get(group_key, i)) for i, r in enumerate(rows)]
    uniq = sorted(set(groups))
    rng = np.random.default_rng(seed)
    fassign = {g: int(i % inner_folds) for i, g in enumerate(rng.permutation(uniq))}
    n = len(rows); se = 0.0; cnt = 0
    for f in range(inner_folds):
        tr = [i for i in range(n) if fassign[groups[i]] != f]
        te = [i for i in range(n) if fassign[groups[i]] == f]
        if not te or len(tr) < 10:
            continue
        m = fit_underwriter([rows[i] for i in tr], y[tr], feature_names=feature_names, penalty=penalty,
                            expert_search=[k], seed=seed + f)
        pred = m.predict([rows[i] for i in te])["prediction"]
        se += float(np.sum((pred - y[te]) ** 2)); cnt += len(te)
    return se / max(cnt, 1)


def _expert_min_support(rows, y, feature_names, penalty, k, seed):
    """Fit k experts on all rows; return (min hard-assignment occupancy, occupancy list)."""
    if k <= 1:
        return len(rows), [len(rows)]
    m = fit_underwriter(rows, np.asarray(y, float), feature_names=feature_names, penalty=penalty,
                        expert_search=[k], seed=seed)
    occ = np.bincount(m.predict(rows)["gating_weights"].argmax(1), minlength=k)
    return int(occ.min()), occ.tolist()


def select_expert_count_nested(rows, y, *, feature_names, penalty, candidates, seed,
                               inner_folds=4, min_support=20):
    """Nested-CV expert-count selection on ONE outer-training set. Selection uses inner-fold OOF MSE
    (NOT BIC, NOT training fit). An expert count is admissible only if its minimum expert occupancy is
    >= min_support (k=1 always admissible). Returns the selection record."""
    scores = {}; support = {}; occ = {}
    for k in candidates:
        scores[k] = _inner_cv_mse(rows, y, feature_names, penalty, k, seed + 101 * k, inner_folds)
        s, o = _expert_min_support(rows, y, feature_names, penalty, k, seed + 7 * k)
        support[k] = s; occ[k] = o
    admissible = [k for k in candidates if k == 1 or support[k] >= min_support] or [1]
    best_k = min(admissible, key=lambda k: (scores[k], k))       # smallest inner MSE, tie -> smaller k
    return {"best_k": int(best_k), "scores": scores, "support": support, "occupancy": occ,
            "admissible": admissible, "status": ("DEGENERATE_SINGLE_EXPERT" if best_k == 1 else "MULTI_EXPERT"),
            "inner_folds": inner_folds, "min_support": min_support}


def crossfit_perk_nested(rows, p0, dS01, dS12, *, feature_names, penalty, candidates, seed,
                         group_key="bank_id", outer_folds=5, inner_folds=4, min_support=20, ood_quantile=0.98):
    """NESTED cross-fitting. Outer folds are used ONLY for out-of-fold evaluation; the expert count is
    chosen by inner CV on each outer-training set (leakage-free). Returns (oof, final_predictor, diag)."""
    p0 = np.asarray(p0, float); dS01 = np.asarray(dS01, float); dS12 = np.asarray(dS12, float)
    n = len(rows); groups = [str(r[group_key]) for r in rows]; uniq = sorted(set(groups))
    rng = np.random.default_rng(seed)
    fold_of = {g: int(i % outer_folds) for i, g in enumerate(rng.permutation(uniq))}
    oof_pk = {0: np.full(n, np.nan), 1: np.full(n, np.nan), 2: np.full(n, np.nan)}
    oof_unc = np.full(n, np.nan); oof_abstain = np.zeros(n, dtype=bool)
    fold_selected = {}; fold_diag = []
    for f in range(outer_folds):
        tr = [i for i in range(n) if fold_of[groups[i]] != f]
        te = [i for i in range(n) if fold_of[groups[i]] == f]
        if not te or len(tr) < 10:
            continue
        sel = select_expert_count_nested([rows[i] for i in tr], p0[tr], feature_names=feature_names,
                                         penalty=penalty, candidates=candidates, seed=seed + f,
                                         inner_folds=inner_folds, min_support=min_support)
        k = sel["best_k"]; fold_selected[f] = k
        pk = fit_perk_predictor([rows[i] for i in tr], p0[tr], dS01[tr], dS12[tr], feature_names=feature_names,
                                penalty=penalty, expert_search=[k], seed=seed + f, ood_quantile=ood_quantile)
        out = pk.predict([rows[i] for i in te])
        for j, i in enumerate(te):
            for kk in (0, 1, 2):
                oof_pk[kk][i] = out["p_by_k"][kk][j]
            oof_unc[i] = out["uncertainty"][j]; oof_abstain[i] = bool(out["abstain"][j])
        rec = {"outer_fold": f, "n_train": len(tr), "n_test": len(te), "selected_expert_count": k, "status": sel["status"]}
        for kk in candidates:
            rec[f"inner_mse_k{kk}"] = sel["scores"][kk]; rec[f"min_support_k{kk}"] = sel["support"][kk]
        fold_diag.append(rec)
    final_sel = select_expert_count_nested(rows, p0, feature_names=feature_names, penalty=penalty,
                                           candidates=candidates, seed=seed, inner_folds=inner_folds, min_support=min_support)
    final = fit_perk_predictor(rows, p0, dS01, dS12, feature_names=feature_names, penalty=penalty,
                               expert_search=[final_sel["best_k"]], seed=seed, ood_quantile=ood_quantile)
    sel_ks = list(fold_selected.values())
    diag = {"final_selection": final_sel, "fold_selected": fold_selected, "fold_diagnostics": fold_diag,
            "outer_folds": outer_folds, "fold_of": fold_of,
            "fold_stability_unique_counts": sorted(set(sel_ks)),
            "fold_stability_ok": len(set(sel_ks)) <= 2}
    return {"p_by_k": oof_pk, "uncertainty": oof_unc, "abstain": oof_abstain}, final, diag


def fit_underwriter(rows, targets, *, feature_names, penalty, expert_search, seed,
                    ood_quantile=0.98, static=False) -> MoEUnderwriter:
    """Development-only fit. Expert count chosen by BIC over expert_search."""
    X = _design(rows, feature_names)
    y = np.asarray(targets, dtype=float)
    mean = X.mean(axis=0); scale = X.std(axis=0, ddof=0); scale[scale < 1e-12] = 1.0
    Z = (X - mean) / scale
    if static:
        best_k = 1
    else:
        results = {k: _fit_k_experts(Z, y, k, penalty, seed + k) for k in expert_search}
        best_k = min(results, key=lambda k: results[k][3])
    centers, weights, resid_sd, _ = _fit_k_experts(Z, y, max(best_k, 1), penalty, seed + best_k)
    support_center = Z.mean(axis=0)
    radii = np.linalg.norm(Z - support_center, axis=1)
    support_radius = float(np.quantile(radii, ood_quantile))
    return MoEUnderwriter(
        feature_names=tuple(feature_names), n_experts=int(max(best_k, 1)),
        mean=mean, scale=scale, centers=centers, expert_w=weights, expert_resid_sd=resid_sd,
        support_center=support_center, support_radius=support_radius, static=static,
    )
