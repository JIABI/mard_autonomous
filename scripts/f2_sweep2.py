"""F2 sweep #2: push V1b from +0.20 to +0.30 at H=20.

Two levers, both from the go-decision:
  * budget scarcity (B in {1500, 2000})
  * dilute the contrast grid so the shell-matching contrast (1.0) is rarer
    (4-contrast vs 8-contrast grid). Random hits the discriminating action
    less often; oracle still picks it deliberately.
15 seeds x 2 noise, n_per_class=1000, H=20, dwell=4.
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from idcoh import (actions as A, controller as Ctrl, dynamics as Dy,
                   episode as Ep, forward, metrics)
from idcoh.data import _random_action_controller

NOISE = [1000, 2000]
SEEDS = list(range(15))
H = 20
DWELL = 4
DECAY = 0.7
NPC = 1000

CONTRAST_SETS = {
    "4c": [1.0, 3.0, 4.5, 6.3],
    "8c": [1.0, 2.0, 2.75, 3.5, 4.25, 5.0, 5.75, 6.3],
}
WINDOWS = [(3e-3, 3e-2), (1e-2, 1.2e-1), (5e-2, 4e-1)]
COUNTS = [30.0, 300.0]


def run(kind, seed, ns, grid, B):
    describe = Ep.oracle_descriptor(grid, tau_n_sigma=3.0, min_consistent=40)
    traj = Dy.generate_trajectory(seed=seed, horizon=H, min_dwell=DWELL,
                                  device=torch.device("cpu"), dtype=torch.float64)
    gen = torch.Generator("cpu").manual_seed(ns + seed)
    if kind == "oracle":
        ctrl = Ctrl.KappaGreedyController(grid, B, rho_stop=0.0,
                                          device=torch.device("cpu"), dtype=torch.float64)
    else:
        ctrl = _random_action_controller(grid, B, random.Random(ns + seed))
    ep = Ep.run_episode(traj, ctrl, describe, grid, n_per_class=NPC, generator=gen,
                        device=torch.device("cpu"), dtype=torch.float64, belief_decay=DECAY)
    return int(metrics.identification_correct(ep))


def main():
    forward.set_backend("analytic")
    print(f"H={H} dwell={DWELL} decay={DECAY} npc={NPC}")
    print(f"{'grid':>5} {'B':>6} {'|A|':>4} | {'oracle':>6} {'random':>6} {'sep':>6}")
    best = None
    for cset_name, contrasts in CONTRAST_SETS.items():
        grid = A.default_action_grid(n_q=64, contrasts=contrasts,
                                     windows=WINDOWS, counts=COUNTS)
        for B in (1500, 2000):
            o = r = n = 0
            for seed in SEEDS:
                for ns in NOISE:
                    o += run("oracle", seed, ns, grid, B)
                    r += run("random", seed, ns, grid, B)
                    n += 1
            orate = o/n; rrate = r/n; sep = orate-rrate
            ok = orate >= 0.8 and sep >= 0.3
            flag = "  <== V1a&b" if ok else ""
            print(f"{cset_name:>5} {B:>6} {len(grid):>4} | {orate:>6.2f} {rrate:>6.2f} "
                  f"{sep:>+6.2f}{flag}")
            if ok and (best is None or sep > best[-1]):
                best = (cset_name, B, orate, sep)
    if best:
        print(f"\nBEST V1a&b cell: contrasts={best[0]} B={best[1]} "
              f"oracle={best[2]:.2f} sep={best[3]:+.2f}")
    else:
        print("\nNO cell passes V1a&b even with dilution+scarcity.")


if __name__ == "__main__":
    main()
