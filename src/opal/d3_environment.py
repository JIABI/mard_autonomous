"""OPAL-S / G3-D3 environment: oracle-only truth construction and truth strata.

Two frozen opportunity axes:
  AXIS-R (routing opportunity)  -> the true optimal-capacity heterogeneity across banks, which sets
                                   the oracle routing margin G_M.
  AXIS-T (information timing)    -> how well pre-commitment information X reveals the optimum, which
                                   sets G_X / G_M and the probe option value Omega*.

Truth is built ONLY from generator truth / oracle replay (never from any OPAL learned-policy
outcome), frozen, and hashed before any policy evaluation. Each cell reports G_M, G_X, Omega*, and
a stratum label from the FROZEN author boundaries g0, g1. WEAK is descriptive only.
"""
from __future__ import annotations

import hashlib
import json

from .governance import stable_seed
from . import d3_cost as C

# per R-level construction of the per-bank true optimum k* (facility interpretation: capacity-need
# heterogeneity). NULL = homogeneous (no routing headroom); POSITIVE = split need (large headroom).
R_KSTAR_MIX = {
    "R_NULL": [(2, 1.00)],
    "R_WEAK": [(1, 0.60), (2, 0.40)],
    "R_POSITIVE": [(0, 0.50), (2, 0.50)],
}


def _assign_kstar(mix, n):
    """Deterministic k* assignment reproducing the registered mixture exactly (no randomness)."""
    out = []
    for k, frac in mix:
        out += [k] * round(frac * n)
    while len(out) < n:
        out.append(mix[-1][0])
    return out[:n]


def _route_on_signal(kstar, signal_p, K0, vc, levels, seed):
    """TRUTH-CONSTRUCTION ONLY (never a deployable policy): the oracle-informed route used to define
    the observable routing margin G_X. With prob signal_p the info X reveals k* (route the oracle
    action), else X is uninformative and the reference router falls back to the oracle fixed action."""
    h = stable_seed(seed, "signal", kstar) % 10_000 / 10_000.0
    if h < signal_p:
        return C.oracle_k(kstar, vc, levels)
    return K0   # uninformative -> fall back to the oracle best fixed capacity


def build_environment(cfg: dict, master: int) -> dict:
    """Construct the frozen truth registry: per-cell banks with k*, K0, G_M, G_X, Omega*, stratum."""
    vc = cfg["value"]; levels = vc["K_levels"]
    g0 = float(cfg["environment"]["g0"]); g1 = float(cfg["environment"]["g1"])
    Rvals = cfg["environment"]["axis_R_levels"]; Tvals = cfg["environment"]["axis_T_levels"]
    bpc = int(cfg["banks_per_cell"])
    cells = []
    for Rl in cfg["grid"]["R_levels"]:
        for Tl in cfg["grid"]["T_levels"]:
            cell_id = f"{Rl}__{Tl}"
            kstars = _assign_kstar(R_KSTAR_MIX[Rl], bpc)
            K0 = C.best_fixed_k(kstars, vc, levels)
            # oracle-only truth (analytic expected value; deterministic replay)
            gm = sum(C.value(C.oracle_k(ks, vc, levels), ks, vc) - C.value(K0, ks, vc) for ks in kstars) / bpc
            signal_p = float(Tvals[Tl])
            gx = sum(C.value(_route_on_signal(ks, signal_p, K0, vc, levels, stable_seed(master, cell_id, i)), ks, vc)
                     - C.value(K0, ks, vc) for i, ks in enumerate(kstars)) / bpc
            # Omega*: with a probe the signal becomes perfect -> route the oracle action; net of probe cost
            omega = 0.0
            for i, ks in enumerate(kstars):
                base_route = _route_on_signal(ks, signal_p, K0, vc, levels, stable_seed(master, cell_id, i))
                probe_route = C.oracle_k(ks, vc, levels)
                gain = (C.value(probe_route, ks, vc) - C.value(base_route, ks, vc)) - vc["c_probe"] - vc["c_latency"]
                omega += max(0.0, gain)
            omega /= bpc
            stratum = "POSITIVE" if gm >= g1 else ("WEAK" if gm >= g0 else "NULL")
            t_ratio = (gx / gm) if gm > 1e-12 else None
            t_label = ("T_EARLY_INFORMATIVE" if (t_ratio is not None and t_ratio >= 0.60)
                       else "T_PARTIAL" if (t_ratio is not None and t_ratio > 0.20)
                       else "T_LATE_OR_UNINFORMATIVE" if t_ratio is not None else "UNDEFINED_NO_HEADROOM")
            cells.append({"cell_id": cell_id, "R_level": Rl, "T_level": Tl, "banks_per_cell": bpc,
                          "kstars": kstars, "K0": K0, "oracle_best_fixed_k_cell": K0,
                          "G_M": gm, "G_X": gx, "Omega_star": omega,
                          "G_X_over_G_M": t_ratio, "stratum": stratum, "T_label": t_label,
                          "R_target_headroom": float(Rvals[Rl]), "signal_p": signal_p})
    reg = {"g0": g0, "g1": g1, "n_cells": len(cells), "cells": cells,
           "construction": "oracle_only_truth_no_opal_outcomes"}
    reg["truth_hash"] = hashlib.sha256(
        json.dumps([[c["cell_id"], c["kstars"], c["K0"], round(c["G_M"], 9), round(c["G_X"], 9)]
                    for c in cells], sort_keys=True).encode()).hexdigest()
    return reg
