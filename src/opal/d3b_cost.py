"""OPAL-S / G3-D3B cost & value foundation. Reuses the frozen D3 value/cost model (unchanged
success_prob/op_cost/value/oracle_k/best_fixed_k/episode_utility/lifecycle_utility/h_star) plus
explicit H* censoring codes required by the D3B preregistration."""
from __future__ import annotations
from .d3_cost import (BASE, STEP, success_prob, op_cost, value, oracle_k, best_fixed_k,  # noqa: F401
                      episode_utility, lifecycle_utility, h_star)


def h_star_d3b(shared_cost, pilot_cost, delta_operational, lo=None, hi=None):
    """H* with the D3B censoring vocabulary: finite only when operational benefit>0; otherwise one of
    NO_FINITE_HSTAR_NONPOSITIVE_BENEFIT / LEFT_CENSORED / RIGHT_CENSORED / UNBOUNDED_UNCERTAINTY."""
    C = shared_cost + pilot_cost
    if delta_operational <= 0:
        return {"h_star": None, "status": "NO_FINITE_HSTAR_NONPOSITIVE_BENEFIT"}
    hs = C / delta_operational
    if lo is not None and hi is not None:
        if hi <= 0:
            return {"h_star": None, "status": "NO_FINITE_HSTAR_NONPOSITIVE_BENEFIT"}
        if lo <= 0 < hi:
            return {"h_star": float(hs), "h_star_hi": (C / hi) if hi > 0 else None,
                    "status": "RIGHT_CENSORED"}
        return {"h_star": float(hs), "h_star_lo": C / hi, "h_star_hi": C / lo, "status": "FINITE"}
    return {"h_star": float(hs), "status": "FINITE"}
