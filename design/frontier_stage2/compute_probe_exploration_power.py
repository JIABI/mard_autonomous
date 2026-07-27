"""Probe forced-exploration power. Derives the minimum forced-probe exploration propensity so the
action-change model P(probe changes action | X) reaches a registered calibration precision target,
under a spending cap. If the required exploration exceeds the cap -> probe layer NOT_FEASIBLE (which
does NOT fail the primary, since probe/MoE are secondary and may be inactive)."""
from __future__ import annotations

import json
import math
import random

import frontier_stage2_common as C

PROBE_PRECISION_TARGET = 0.05          # target SE on the estimated action-change probability
PROBE_EXPLORATION_CAP = 0.25           # max forced-exploration propensity allowed by the cost cap
RUNTIME_PROBE_COST = 0.12              # per-probe resource cost (D2 probe contract)
PROBE_LATENCY_COST = 0.02
ACTION_CHANGE_P_PLANNING = 0.30        # planning prior on P(action change | probe), from D2 probe regime


def required_exploration(N_calib):
    """Minimum propensity rho so SE(phat_action_change) <= target: SE = sqrt(p(1-p)/(rho*N)) <= target."""
    p = ACTION_CHANGE_P_PLANNING
    # rho * N * target^2 >= p(1-p)  ->  rho >= p(1-p)/(N*target^2)
    rho = p * (1 - p) / (N_calib * PROBE_PRECISION_TARGET ** 2)
    return min(1.0, rho)


def compute(N):
    rho = required_exploration(N)
    feasible = rho <= PROBE_EXPLORATION_CAP
    exploration_cost_per_bank = rho * (RUNTIME_PROBE_COST + PROBE_LATENCY_COST)
    # net EVOI requirement: probe value counts only if it changes the action (not just prediction)
    net_evoi_planning = ACTION_CHANGE_P_PLANNING * C.G1 - (RUNTIME_PROBE_COST + PROBE_LATENCY_COST)
    return {"N_calibration": N, "required_exploration_propensity": rho,
            "exploration_cap": PROBE_EXPLORATION_CAP, "probe_layer_feasible": feasible,
            "status": "PROBE_EXPLORATION_FEASIBLE" if feasible else "PROBE_LAYER_NOT_FEASIBLE",
            "exploration_cost_per_bank": exploration_cost_per_bank,
            "precision_target_SE": PROBE_PRECISION_TARGET,
            "runtime_probe_cost": RUNTIME_PROBE_COST, "latency_cost": PROBE_LATENCY_COST,
            "net_evoi_planning": net_evoi_planning,
            "net_evoi_rule": "value counts only on action change; gross decision value - resource - latency",
            "moe_may_be_global_only": True, "probe_may_be_inactive": True,
            "primary_isolated_from_probe_moe": True}


def main():
    from compute_frontier_power import frozen_size
    N = frozen_size()
    r = compute(N)
    C.write_csv(C.REPORTS / "07_probe_exploration_power.csv", [r])
    (C.REPORTS / "probe_exploration.json").write_text(json.dumps(r, indent=2))
    print(json.dumps(r, indent=2))
    return 0     # probe not-feasible does NOT fail the design (secondary)


if __name__ == "__main__":
    raise SystemExit(main())
