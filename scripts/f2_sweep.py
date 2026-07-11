"""F2 task-difficulty sweep: find (horizon, budget) where lever-F physics gives
oracle >= 0.8 AND oracle - random >= 0.3.

The V1 probe showed A+B (H=36, B=8000) made the task brute-forceable (random
matches oracle). Scarcity of steps/budget is what creates separation: with few
steps and a tight budget, only DELIBERATE choice of the discriminating action
(post-transition) identifies -> oracle wins, random doesn't.

Fast: 12 seeds x 2 noise per (H,B) cell, n_per_class=1000.
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from idcoh import (actions as A, config as C, controller as Ctrl, dynamics as Dy,
                   episode as Ep, forward, metrics)
from idcoh.data import _random_action_controller

NOISE = [1000, 2000]
SEEDS = list(range(12))
N_PER_CLASS = 1000


def run(kind, seed, ns, grid, H, B, dwell, decay):
    describe = Ep.oracle_descriptor(grid, tau_n_sigma=3.0, min_consistent=40)
    traj = Dy.generate_trajectory(seed=seed, horizon=H, min_dwell=dwell,
                                  device=torch.device("cpu"), dtype=torch.float64)
    gen = torch.Generator("cpu").manual_seed(ns + seed)
    if kind == "oracle":
        ctrl = Ctrl.KappaGreedyController(grid, B, rho_stop=0.0,
                                          device=torch.device("cpu"), dtype=torch.float64)
    else:
        ctrl = _random_action_controller(grid, B, random.Random(ns + seed))
    ep = Ep.run_episode(traj, ctrl, describe, grid, n_per_class=N_PER_CLASS,
                        generator=gen, device=torch.device("cpu"), dtype=torch.float64,
                        belief_decay=decay)
    return int(metrics.identification_correct(ep))


def main():
    cfg = C.load("configs/stage1.yaml")
    forward.set_backend("analytic")
    grid = A.grid_from_config(cfg, 64)
    dwell = 4
    decay = float(cfg.get_path("belief.decay", 0.7))

    cells = [(16, 1500), (16, 2500), (20, 2000), (20, 3000),
             (24, 2500), (24, 4000), (28, 3000)]
    print(f"grid_size={len(grid)} decay={decay} dwell={dwell}")
    print(f"{'H':>3} {'B':>6} | {'oracle':>6} {'random':>6} {'sep':>6}")
    results = []
    for H, B in cells:
        o = r = 0; n = 0
        for seed in SEEDS:
            # keep t* inside [dwell, H-dwell]
            for ns in NOISE:
                o += run("oracle", seed, ns, grid, H, B, dwell, decay)
                r += run("random", seed, ns, grid, H, B, dwell, decay)
                n += 1
        orate = o / n; rrate = r / n; sep = orate - rrate
        flag = "  <== V1a&b" if (orate >= 0.8 and sep >= 0.3) else ""
        print(f"{H:>3} {B:>6} | {orate:>6.2f} {rrate:>6.2f} {sep:>+6.2f}{flag}")
        results.append((H, B, orate, rrate, sep))
    # best cell by (sep, then orate)
    ok = [c for c in results if c[2] >= 0.8 and c[4] >= 0.3]
    if ok:
        best = max(ok, key=lambda c: (c[4], c[2]))
        print(f"\nBEST: H={best[0]} B={best[1]} oracle={best[2]:.2f} sep={best[4]:+.2f}")
    else:
        best = max(results, key=lambda c: c[4])
        print(f"\nNO CELL PASSES V1a&b. Closest by sep: H={best[0]} B={best[1]} "
              f"oracle={best[2]:.2f} sep={best[4]:+.2f}")
    return results


if __name__ == "__main__":
    main()
