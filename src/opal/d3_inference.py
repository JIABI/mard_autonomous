"""OPAL-S / G3-D3 corrective F1 primary inference (real p-values + outer Holm).

Endpoints:
  H1 sensitivity           one-sided exact binomial: P(decide POSITIVE | POSITIVE cell) > S_min
  H2 safe_specificity      one-sided exact binomial: P(safe | NULL cell) > Sp_min
  H3 safe_fallback_NI      cell-level percentile bootstrap NI: mean(V_opal - V_K0 | NULL) > -epsilon_max
  H4 recovery_rho          joint-inversion bootstrap: mean(V_opal-V_K0)/mean(V_oracle-V_K0 | POSITIVE) > rho_min

Family F1 is controlled by outer Holm at familywise alpha. Bootstrap uses a canonical cell-level
resample plan (fixed reps, seeded indices, hashed) so a validator can replay it exactly. Degenerate
branches are explicit: zero-variance favorable -> finite favorable p; zero-variance adverse -> p=1;
an endpoint with no evaluable cells -> NOT_EVALUABLE_LOW_ORACLE_MARGIN and a CONSERVATIVE p=1. In a
development run NO endpoint may be NOT_EVALUATED_SMOKE and no primary p-value may be blank.
"""
from __future__ import annotations

import hashlib

import numpy as np
from scipy import stats

MEMBERS = ("H1_sensitivity", "H2_safe_specificity", "H3_safe_fallback_NI", "H4_recovery_rho")
DEN_FLOOR = 1e-6   # oracle-margin denominator below which a recovery cell is not evaluable


def exact_binomial_greater(k: int, n: int, p0: float) -> float:
    """One-sided exact binomial p-value for H1: p > p0 (alternative='greater')."""
    if n <= 0:
        return 1.0
    return float(stats.binomtest(int(k), int(n), float(p0), alternative="greater").pvalue)


def canonical_bootstrap_indices(n: int, reps: int, seed: int):
    """Fixed cell-level resample plan: reps x n index matrix + a hash for independent replay."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, max(n, 1), size=(reps, max(n, 1)), dtype=np.int64)
    h = hashlib.sha256(idx.tobytes()).hexdigest()
    return idx, h


def _percentile_bootstrap_le(values, threshold, idx):
    """One-sided percentile-bootstrap p = fraction of resampled means <= threshold (H1: mean > thr)."""
    v = np.asarray(values, dtype=float)
    if v.size == 0:
        return 1.0
    means = v[idx].mean(axis=1)
    return float(np.mean(means <= threshold))


def ni_bootstrap_pvalue(deltas, margin, reps, seed):
    """H3 NI: H1 mean(delta) > margin. Percentile bootstrap; explicit zero-variance branches."""
    v = np.asarray(deltas, dtype=float); n = v.size
    if n == 0:
        return {"p_value": 1.0, "n": 0, "mean": None, "status": "NOT_EVALUABLE_NO_CELLS",
                "bootstrap_hash": None, "reps": reps}
    mean = float(v.mean())
    if float(v.std()) == 0.0:                        # zero variance: sign decision, finite + interpretable
        p = 0.0 if mean > margin else (1.0 if mean < margin else 0.5)
        return {"p_value": p, "n": n, "mean": mean, "status": "ZERO_VARIANCE",
                "bootstrap_hash": None, "reps": reps}
    idx, h = canonical_bootstrap_indices(n, reps, seed)
    return {"p_value": _percentile_bootstrap_le(v, margin, idx), "n": n, "mean": mean,
            "status": "BOOTSTRAP", "bootstrap_hash": h, "reps": reps}


def recovery_bootstrap_pvalue(num, den, rho_min, reps, seed):
    """H4 recovery: rho = mean(num)/mean(den) over POSITIVE cells with den > DEN_FLOOR. Joint-inversion
    (ratio of resampled means). H1: rho > rho_min. Undefined (no evaluable cell) -> conservative p=1."""
    num = np.asarray(num, dtype=float); den = np.asarray(den, dtype=float)
    keep = den > DEN_FLOOR
    num, den = num[keep], den[keep]; n = num.size
    if n == 0:
        return {"p_value": 1.0, "n": 0, "rho_point": None, "status": "NOT_EVALUABLE_LOW_ORACLE_MARGIN",
                "bootstrap_hash": None, "reps": reps}
    rho_point = float(num.sum() / den.sum()) if den.sum() != 0 else 0.0
    if float(num.std()) == 0.0 and float(den.std()) == 0.0:
        p = 0.0 if rho_point > rho_min else (1.0 if rho_point < rho_min else 0.5)
        return {"p_value": p, "n": n, "rho_point": rho_point, "status": "ZERO_VARIANCE",
                "bootstrap_hash": None, "reps": reps}
    idx, h = canonical_bootstrap_indices(n, reps, seed)
    rboot = num[idx].sum(axis=1) / np.where(den[idx].sum(axis=1) == 0, np.nan, den[idx].sum(axis=1))
    rboot = rboot[~np.isnan(rboot)]
    p = float(np.mean(rboot <= rho_min)) if rboot.size else 1.0
    return {"p_value": p, "n": n, "rho_point": rho_point, "status": "BOOTSTRAP",
            "bootstrap_hash": h, "reps": reps}


def holm(pvals, alpha: float):
    """Outer Holm step-down. Returns per-index adjusted p (monotone) and reject flags at alpha."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m; running = 0.0
    for rank, idx in enumerate(order):
        a = min(1.0, pvals[idx] * (m - rank))
        running = max(running, a)
        adj[idx] = running
    reject = [adj[i] <= alpha for i in range(m)]
    return adj, reject


def primary_family(h1, h2, h3, h4, alpha: float) -> list:
    """Assemble the four raw p-values, run outer Holm, and label SUPPORT / FAIL per member. Adverse
    significance (adjusted p<=alpha but the endpoint direction failed) is never labelled SUPPORT."""
    raw = [h1["p_value"], h2["p_value"], h3["p_value"], h4["p_value"]]
    adj, rej = holm(raw, alpha)
    detail = [h1, h2, h3, h4]
    rows = []
    for i, name in enumerate(MEMBERS):
        rows.append({"member": name, "p_value": raw[i], "holm_adjusted": adj[i],
                     "reject_null": rej[i], "endpoint_status": detail[i].get("status"),
                     "status": ("SUPPORT" if rej[i] else "FAIL")})
    return rows
