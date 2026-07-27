"""OPAL-S / G3-D3 cost, value, and H* accounting (independent of D2).

Single source of the value function and the cost decomposition consumed by every D3 module. A
bank has a true optimal capacity k* in {0,1,2}; providing capacity up to k* raises success, beyond
k* it only adds cost. All quantities are on the operational utility scale (success_value units).
"""
from __future__ import annotations

BASE = 0.5      # success probability with zero effective capacity
STEP = 0.2      # marginal success from each matched capacity unit up to k*


def success_prob(k: int, kstar: int) -> float:
    """P(success | reserve k, true optimum k*) = BASE + STEP*min(k,k*), capped at 1."""
    return min(1.0, BASE + STEP * min(int(k), int(kstar)))


def op_cost(k: int, vc: dict) -> float:
    """Operational per-episode action cost for reserving k units."""
    k = int(k)
    return (vc["c_setup"] if k > 0 else 0.0) + vc["c_reserve"] * k + vc["c_decision"]


def value(k: int, kstar: int, vc: dict) -> float:
    """Operational utility V(k | k*) = success_value*P(success) - op_cost(k)."""
    return vc["success_value"] * success_prob(k, kstar) - op_cost(k, vc)


def oracle_k(kstar: int, vc: dict, levels) -> int:
    """Capacity-only oracle: argmax_k V(k|k*) (ties -> smaller k)."""
    best, bv = levels[0], value(levels[0], kstar, vc)
    for k in levels[1:]:
        v = value(k, kstar, vc)
        if v > bv + 1e-12:
            bv, best = v, k
    return best


def best_fixed_k(kstars, vc: dict, levels) -> int:
    """Global best fixed capacity K0 = argmax_k mean_bank V(k|k*) (ties -> smaller k)."""
    best, bv = None, -1e18
    for k in levels:
        m = sum(value(k, ks, vc) for ks in kstars) / max(len(kstars), 1)
        if m > bv + 1e-12:
            bv, best = m, k
    return best


def episode_utility(success: int, k: int, vc: dict) -> float:
    """Realised per-episode operational utility from a binary success outcome."""
    return vc["success_value"] * int(success) - op_cost(k, vc)


# --------------------------------------------------------------------- lifecycle / H* accounting
def lifecycle_utility(op_util: float, shared_cost: float, pilot_cost: float, H: int) -> float:
    """op_util minus amortised shared+pilot fixed cost over deployment horizon H."""
    return op_util - (shared_cost + pilot_cost) / max(int(H), 1)


def h_star(shared_cost: float, pilot_cost: float, delta_operational: float,
           lo: float | None = None, hi: float | None = None) -> dict:
    """Incremental staged-vs-direct adoption boundary H* = (C_shared+C_pilot)/Delta_operational.
    Finite only when the operational benefit is strictly positive; otherwise an explicit censoring
    code (never a divide-by-zero, tiny-positive substitution, or abs())."""
    C = shared_cost + pilot_cost
    if delta_operational <= 0:
        return {"h_star": None, "status": "NO_FINITE_HSTAR_NONPOSITIVE_BENEFIT"}
    hs = C / delta_operational
    band = None
    if lo is not None and hi is not None:
        if hi <= 0:
            return {"h_star": None, "status": "NO_FINITE_HSTAR_NONPOSITIVE_BENEFIT"}
        h_lo = (C / hi) if hi > 0 else None
        h_hi = (C / lo) if lo > 0 else None
        if lo <= 0 < hi:
            return {"h_star": float(hs), "h_star_lo": (float(h_lo) if h_lo is not None else None),
                    "h_star_hi": None, "status": "RIGHT_CENSORED"}
        band = {"h_star_lo": float(h_lo), "h_star_hi": float(h_hi)}
    out = {"h_star": float(hs), "status": "FINITE"}
    if band:
        out.update(band)
    return out
