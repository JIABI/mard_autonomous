"""OPAL-S / G3-D3 Safe-Probe: forced exploration (development iteration 2) + deployment gate.

Development calibration force-explores each eligible bank at a KNOWN, strictly-positive propensity
(>= floor) to fit an action-change model and a net-gain model. The deployment gate buys probe q
only if BOTH P(probe changes action | X) >= p_min AND LCB[net gain] > 0, with an explicit no_probe
option, a probe-count cap, and a futility stop. Propensity is recorded (never back-derived from
whether a probe happened). gross/net EVOI obey net = gross - resource - latency.
"""
from __future__ import annotations

import math

from .governance import stable_seed

Z = 1.6448536269514722


def exploration_assignment(bank_id, propensity, master, stage):
    """Deterministic randomised force-exploration draw at a KNOWN propensity; returns (explore, propensity)."""
    p = float(propensity)
    h = stable_seed(master, stage, "explore", bank_id) % 10_000 / 10_000.0
    return (h < p), p


def probe_candidate(belief_before, action_before, kstar, vc, levels, c_probe, c_latency):
    """One probe candidate evaluated against no_probe. The probe (perfect signal) would move the
    action to the oracle action; gross gain is the value delta, net subtracts probe+latency cost."""
    from . import d3_cost as C
    action_after = C.oracle_k(kstar, vc, levels)
    gross = C.value(action_after, kstar, vc) - C.value(action_before, kstar, vc)
    net = gross - c_probe - c_latency
    changed = int(action_after != action_before)
    return {"action_before": action_before, "action_after": action_after,
            "gross": gross, "resource_cost": c_probe, "latency_cost": c_latency,
            "net": net, "action_changed": changed}


def fit_gate(exploration_rows):
    """action-change probability + net-gain mean/SE/LCB from the force-explored banks."""
    n = len(exploration_rows)
    if n == 0:
        return {"p_action_change": 0.0, "net_mean": 0.0, "net_se": 0.0, "net_lcb": 0.0, "n": 0}
    pchg = sum(r["action_changed"] for r in exploration_rows) / n
    nets = [r["net"] for r in exploration_rows]
    m = sum(nets) / n
    v = sum((x - m) ** 2 for x in nets) / max(n - 1, 1)
    se = math.sqrt(v / n)
    return {"p_action_change": pchg, "net_mean": m, "net_se": se, "net_lcb": m - Z * se, "n": n}


def gate_decision(gate, p_min):
    """Buy a probe at deployment only if action-change prob >= p_min AND net LCB > 0; else no_probe."""
    buy = (gate["p_action_change"] >= p_min) and (gate["net_lcb"] > 0.0)
    reason = ("buy" if buy else
              "action_change_below_p_min" if gate["p_action_change"] < p_min else
              "net_lcb_not_positive")
    return {"buy_probe": bool(buy), "stop_reason": reason}
