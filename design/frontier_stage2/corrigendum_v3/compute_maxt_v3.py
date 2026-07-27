"""Sec. 8 primary inference on ONE outer study's validation clusters.

value_family  : builds and evaluates the unified fixture-cluster max-t across the value family
                {PC2_POS safety, PC2_NULL safety, PC3 joint recovery ratio, PC4 frontier interaction};
                all members share the SAME fixture-resample indices; crit at (1 - ALPHA_VALUE).
pc5_boundary  : independent fixture-cluster boundary interval on the POSITIVE greedy operational Delta,
                with band-inversion H* states (NO_FINITE_BREAK_EVEN / RIGHT_CENSORED_INF) at ALPHA_BOUNDARY.

No stochastic simulation happens here — inputs are per-fixture (cluster) statistics from one study.
"""
from __future__ import annotations

import numpy as np

import stage2_v3_common as C


def value_family(pos_stats, null_stats, rng, reps=400):
    """pos_stats/null_stats: lists of per-fixture dicts with delta_safe/headroom/F. Returns (band, crit,
    pass_bool, members-point-dict). PC3 recomputes numerator and denominator jointly per resample."""
    dp = [x["delta_safe"] for x in pos_stats]; hn = [x["headroom"] for x in pos_stats]
    Fp = [x["F"] for x in pos_stats]
    dn = [x["delta_safe"] for x in null_stats]; Fn = [x["F"] for x in null_stats]
    members = {
        "PC2_POS": {"kind": "mean", "block": "POS", "clusters": dp},
        "PC2_NULL": {"kind": "mean", "block": "NULL", "clusters": dn},
        "PC3_recovery": {"kind": "ratio", "block": "POS", "num": dp, "den": hn},
        "PC4_interaction": {"kind": "diff", "block_a": "POS", "block_b": "NULL", "a": Fp, "b": Fn},
    }
    band, crit = C.cluster_maxt(members, {"POS": len(dp), "NULL": len(dn)}, rng, reps=reps, alpha=C.ALPHA_VALUE)
    passed = (band["PC2_POS"]["lcb"] >= -C.EPSILON and band["PC2_NULL"]["lcb"] >= -C.EPSILON
              and band["PC3_recovery"]["lcb"] >= C.RHO_MIN and band["PC4_interaction"]["lcb"] >= C.DELTA_F)
    return band, crit, bool(passed)


def pc5_boundary(pos_greedy, rng, reps=400):
    """Fixture-cluster boundary interval on the POSITIVE greedy operational Delta (drives H*).
    Precision claim: relative CI half-width <= PC5_REL_HALFWIDTH_TARGET at ALPHA_BOUNDARY. Reports the
    partial-identification H* interval and the frozen censoring states. Returns dict with pass_bool."""
    g = np.asarray(pos_greedy, dtype=float)
    n = g.size
    m = float(g.mean())
    # fixture-cluster bootstrap SE of the mean operational Delta
    boot = np.empty(reps)
    for j in range(reps):
        boot[j] = g[rng.integers(0, n, size=n)].mean()
    se = float(boot.std(ddof=0))
    half = C.Z_BOUNDARY * se
    lcb = m - half
    rel_half = (half / abs(m)) if abs(m) > 1e-12 else float("inf")
    # H* partial identification over the frozen incremental-cost interval
    if m <= 0:
        hstar_state = "NO_FINITE_BREAK_EVEN"
        hstar_point = None
    else:
        hstar_state = "FINITE"
        hstar_point = [c / m for c in C.C_INCREMENTAL_ENDPOINTS]
    if lcb <= 0:
        hstar_upper_ci = "RIGHT_CENSORED_INF"
    else:
        hstar_upper_ci = [c / lcb for c in C.C_INCREMENTAL_ENDPOINTS]
    precision_ok = (rel_half <= C.PC5_REL_HALFWIDTH_TARGET) and (m > 0) and (lcb > 0)
    return {"operational_delta": m, "se": se, "lcb": lcb, "rel_halfwidth": rel_half,
            "hstar_state": hstar_state, "hstar_point_interval": hstar_point,
            "hstar_upper_ci": hstar_upper_ci, "pass": bool(precision_ok),
            "lifecycle_positive_at_H1000_possible": (min(C.C_INCREMENTAL_ENDPOINTS) / C.F1.H_REFERENCE) <= C.SV}


def diagnostic_flag(greedy_stat, tau):
    """PC1 diagnostic call on one fixture: flag opportunity iff greedy stat exceeds the NULL-calibrated tau."""
    return int(greedy_stat > tau)
