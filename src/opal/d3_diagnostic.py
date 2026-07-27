"""OPAL-S / G3-D3 opportunity diagnostic (deployable; observable-only).

Estimates the OBSERVABLE routing opportunity Ghat_X and an option-value estimate from pilot-cohort
data, forms an uncertainty band, and emits NO_OPPORTUNITY / INDETERMINATE / POSITIVE_OPPORTUNITY.
It NEVER reads the unobservable oracle margin G_M (G_M is truth/OC evaluation only). INDETERMINATE
routes to fixed K0 (conservative).
"""
from __future__ import annotations

import math


def estimate_gx(diffs) -> dict:
    """Ghat_X point + SE + 90% two-sided band from per-bank observable (route_X - K0) utilities."""
    d = [float(x) for x in diffs]
    n = len(d)
    if n == 0:
        return {"ghat_x": 0.0, "se": 0.0, "lcb": 0.0, "ucb": 0.0, "n": 0}
    mean = sum(d) / n
    var = sum((x - mean) ** 2 for x in d) / max(n - 1, 1)
    se = math.sqrt(var / n)
    z = 1.6448536269514722   # one-sided 95% / two-sided 90%
    return {"ghat_x": mean, "se": se, "lcb": mean - z * se, "ucb": mean + z * se, "n": n}


def decide(est: dict, tau_low: float, tau_high: float) -> str:
    """POSITIVE if LCB(Ghat_X) > tau_high; NO_OPPORTUNITY if UCB < tau_low; else INDETERMINATE."""
    if est["lcb"] > tau_high:
        return "POSITIVE_OPPORTUNITY"
    if est["ucb"] < tau_low:
        return "NO_OPPORTUNITY"
    return "INDETERMINATE"


def route(decision: str, K0: int, opal_action: int) -> int:
    """INDETERMINATE and NO_OPPORTUNITY route to fixed K0; POSITIVE deploys the OPAL-S action."""
    return opal_action if decision == "POSITIVE_OPPORTUNITY" else K0


def calibrate_thresholds(null_gx, positive_gx) -> dict:
    """Freeze (tau_low, tau_high) on INDEPENDENT calibration cells so that NULL cells sit below
    tau_low and POSITIVE cells above tau_high, with the decision band between the strata."""
    hi_null = max(null_gx) if null_gx else 0.0
    lo_pos = min(positive_gx) if positive_gx else (hi_null + 0.01)
    tau_low = hi_null + 0.25 * max(lo_pos - hi_null, 1e-6)
    tau_high = hi_null + 0.75 * max(lo_pos - hi_null, 1e-6)
    return {"tau_low": float(tau_low), "tau_high": float(tau_high),
            "calibration_null_max_gx": float(hi_null), "calibration_positive_min_gx": float(lo_pos)}
