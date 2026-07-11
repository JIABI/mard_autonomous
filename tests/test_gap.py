"""Sanity checks for the coherence gap primitive (spec Phase B).

Central invariant: oracle-vs-oracle paired rollout must give G = 0.
Independent generators seeded identically -> identical episodes -> zero divergence.
"""
from __future__ import annotations

import torch

from idcoh import actions as A
from idcoh import controller as Ctrl
from idcoh import device as D
from idcoh import dynamics as Dy
from idcoh import episode as Ep
from idcoh import forward
from idcoh import gap as G


def test_oracle_vs_oracle_gives_zero_gap():
    forward.set_backend("analytic")
    dev = torch.device("cpu")
    dt = torch.float64

    action_grid = A.default_action_grid(n_q=32)
    traj = Dy.generate_trajectory(seed=11, horizon=12, min_dwell=3,
                                  device=dev, dtype=dt)
    describe = Ep.oracle_descriptor(action_grid, tau_n_sigma=3.0)

    def ctrl_factory():
        return Ctrl.KappaGreedyController(action_grid, budget=1e6, device=dev, dtype=dt)

    ep_m, ep_o = G.paired_rollout(
        traj, ctrl_factory, describe, describe, action_grid,
        n_per_class=200, seed_split=42, device=dev, dtype=dt,
        belief_decay=0.9,
    )
    gap = G.coherence_gap(ep_m, ep_o, ctrl_factory())

    assert gap.steps_compared >= 8
    assert gap.n_decisions_diff == 0, \
        f"oracle-vs-oracle diverged: {gap.n_decisions_diff} steps differ"
    assert gap.G == 0.0, f"oracle-vs-oracle G != 0: {gap.G}"
    assert all(e < 1e-9 for e in gap.per_step_e), \
        f"per-step e_t not identically zero: max={max(gap.per_step_e)}"
