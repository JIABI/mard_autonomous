"""OPAL-S / G3-D3B primary inference: five-endpoint family F1_D3B under outer Holm.

  H1 actionable_sensitivity     one-sided exact binomial (ACTIONABLE cells decided ACTIONABLE)
  H2 latent_null_specificity    one-sided exact binomial (NULL cells not decided ACTIONABLE)
  H3 nonactionable_abstention   one-sided exact binomial (NONACTIONABLE cells not decided ACTIONABLE)
  H4 safe_fallback_NI           paired cluster-bootstrap NI on the K0-routed cohort (margin -epsilon_max)
  H5 actionable_recovery        joint-inversion recovery ratio on ACTIONABLE cells (rho_A LCB > rho_min)

Reuses the verified D3 inference primitives (exact binomial, canonical hashed bootstrap, NI/recovery
bootstrap with explicit zero-variance / undefined branches, outer Holm). Never emits
NOT_EVALUATED_SMOKE for a development p-value; undefined H5 -> conservative p=1.
"""
from __future__ import annotations

from .d3_inference import (exact_binomial_greater, canonical_bootstrap_indices, ni_bootstrap_pvalue,  # noqa: F401
                           recovery_bootstrap_pvalue, holm, DEN_FLOOR)

MEMBERS = ("H1_actionable_sensitivity", "H2_latent_null_specificity", "H3_nonactionable_abstention",
           "H4_safe_fallback_NI", "H5_actionable_recovery")


REQUIRED_H4_N = 10208   # frozen; a corrigendum may re-allocate cells but never lower this


def exact_binomial(k, n, p0, status_label):
    return {"p_value": exact_binomial_greater(k, n, p0), "n": n, "count": k,
            "status": (status_label if n else "NOT_EVALUABLE_NO_CELLS")}


def exact_lower_bound(k, n, conf=0.95):
    """One-sided Clopper-Pearson lower bound (reported alongside the exact binomial p-value)."""
    if n == 0 or k == 0:
        return 0.0
    from scipy import stats
    return float(stats.beta.ppf(1 - conf, k, n - k + 1))


def h4_with_power_gate(deltas, margin, reps, seed, required_n=REQUIRED_H4_N):
    """H4 on the ACTUALLY-K0-ROUTED cohort. The frozen sample-size contract is enforced BEFORE any
    inference is admitted: if the achieved cohort is smaller than `required_n` the endpoint is
    H4_UNDERPOWERED_ACHIEVED_COHORT with a conservative p=1 — a zero-variance (degenerate) result can
    NEVER bypass the sample-size requirement."""
    n = len(deltas)
    base = ni_bootstrap_pvalue(deltas, margin, reps, seed)
    mean = base.get("mean")
    import math
    if n >= 2:
        m = sum(deltas) / n
        var = sum((x - m) ** 2 for x in deltas) / (n - 1)
        se = math.sqrt(var / n)
    else:
        se = 0.0
    lcb = (mean - 1.6448536269514722 * se) if mean is not None else None
    if n < required_n:
        return {"p_value": 1.0, "n": n, "actual_K0_routed_n": n, "required_n": required_n,
                "meets_power": False, "mean_delta": mean, "SE": se, "LCB": lcb, "margin": margin,
                "bootstrap_p_value": base["p_value"], "bootstrap_hash": base.get("bootstrap_hash"),
                "reps": reps, "status": "H4_UNDERPOWERED_ACHIEVED_COHORT"}
    return {"p_value": base["p_value"], "n": n, "actual_K0_routed_n": n, "required_n": required_n,
            "meets_power": True, "mean_delta": mean, "SE": se, "LCB": lcb, "margin": margin,
            "bootstrap_p_value": base["p_value"], "bootstrap_hash": base.get("bootstrap_hash"),
            "reps": reps, "status": base["status"]}


def primary_family(h1, h2, h3, h4, h5, alpha):
    detail = [h1, h2, h3, h4, h5]
    raw = [d["p_value"] for d in detail]
    adj, rej = holm(raw, alpha)
    rows = []
    for i, name in enumerate(MEMBERS):
        rows.append({"member": name, "p_value": raw[i], "holm_adjusted": adj[i], "reject_null": rej[i],
                     "endpoint_status": detail[i].get("status"),
                     "status": ("SUPPORT" if rej[i] else "FAIL")})
    return rows
