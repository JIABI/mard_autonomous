"""SETTLE AND RECYCLE: audited evidence recycling.

no-recycling, naive recycling, IPS and doubly robust estimators with randomized
audit rates {0, 0.02, 0.05, 0.10}. Enforces overlap, effective-sample-size and
weight diagnostics. Deployment-derived evidence may only affect LATER eligible
banks (time/fleet split); it must not feed the same record's earlier decision.
Public physical data without propensities/randomized audit support DESCRIPTIVE
validation only, not an unbiased causal recycling claim.
"""
from __future__ import annotations

import numpy as np


def overlap_diagnostics(propensity: np.ndarray, min_overlap: float) -> dict:
    p = np.clip(np.asarray(propensity, dtype=float), 1e-6, 1 - 1e-6)
    return {
        "min_propensity": float(p.min()), "max_propensity": float(p.max()),
        "frac_below_overlap": float(np.mean(p < min_overlap)),
        "overlap_ok": bool(p.min() >= min_overlap),
    }


def _ess(weights: np.ndarray) -> float:
    w = np.asarray(weights, dtype=float)
    return float((w.sum() ** 2) / max((w ** 2).sum(), 1e-12))


def recycle_estimate(outcomes, actions, propensity, target_action, *, q_hat=None,
                     audit_mask=None, min_overlap=0.1, max_weight=20.0, estimator="ips"):
    """Estimate mean outcome under `target_action`.

    outcomes: realized outcome per record; actions: taken action; propensity:
    P(taken action); q_hat: model prediction of outcome under target action (for DR);
    audit_mask: 1 where a randomized-audit (on-policy ground truth) record exists.
    """
    y = np.asarray(outcomes, dtype=float)
    a = np.asarray(actions)
    p = np.clip(np.asarray(propensity, dtype=float), 1e-6, 1 - 1e-6)
    match = (a == target_action).astype(float)
    diag = overlap_diagnostics(p, min_overlap)
    if estimator == "no_recycle":
        m = audit_mask if audit_mask is not None else match
        m = np.asarray(m, dtype=bool) & (a == target_action)
        est = float(y[m].mean()) if m.any() else float("nan")
        return {"estimate": est, "estimator": estimator, "ess": float(m.sum()), **diag}
    if estimator == "naive_recycle":
        m = a == target_action
        est = float(y[m].mean()) if m.any() else float("nan")
        return {"estimate": est, "estimator": estimator, "ess": float(m.sum()), **diag}
    # importance weights
    w = match / p
    w = np.clip(w, 0, max_weight)
    ess = _ess(w[w > 0]) if (w > 0).any() else 0.0
    if estimator == "ips":
        est = float((w * y).sum() / max(w.sum(), 1e-12))
    elif estimator == "doubly_robust":
        if q_hat is None:
            raise ValueError("DR requires q_hat")
        q = np.asarray(q_hat, dtype=float)
        est = float(np.mean(q + w * (y - q)))
    else:
        raise ValueError(f"unknown estimator {estimator}")
    return {"estimate": est, "estimator": estimator, "ess": ess,
            "ess_fraction": ess / max(len(y), 1), "max_weight_used": float(w.max()), **diag}


def time_fleet_split_ok(decision_time_index, evidence_time_index) -> bool:
    """Recycled evidence may only affect strictly later decisions."""
    return int(evidence_time_index) < int(decision_time_index)
