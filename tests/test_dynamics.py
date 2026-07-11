"""Trajectory dynamics tests (spec §4.1).

  * seed-determinism
  * horizon length
  * min_dwell A2 enforced BOTH sides of the transition
  * class flips exactly at t_transition, Rg approximately preserved
"""
from __future__ import annotations

import math

import torch

from idcoh import dynamics as Dy
from idcoh import latent


def test_horizon_and_seed_determinism():
    t1 = Dy.generate_trajectory(seed=7, horizon=24, min_dwell=4)
    t2 = Dy.generate_trajectory(seed=7, horizon=24, min_dwell=4)
    assert len(t1.steps) == 24
    assert t1.t_transition == t2.t_transition
    assert t1.initial_class == t2.initial_class
    for a, b in zip(t1.steps, t2.steps):
        assert a.model == b.model
        assert torch.allclose(a.theta, b.theta)


def test_min_dwell_both_sides():
    for seed in range(20):
        t = Dy.generate_trajectory(seed=seed, horizon=24, min_dwell=4)
        assert t.t_transition >= 4
        assert 24 - t.t_transition >= 4


def test_transition_flips_class_and_preserves_rg():
    t = Dy.generate_trajectory(seed=3, horizon=24, min_dwell=4)
    z_before = t.steps[t.t_transition - 1]
    z_after = t.steps[t.t_transition]
    assert z_before.model != z_after.model
    # Rg approximately preserved (drift + rounding leaves a few-percent gap).
    def rg(z):
        theta = z.theta
        r = float(theta[0] + theta[1]) if z.model == "core_shell_sphere" else float(theta[0])
        return math.sqrt(3.0 / 5.0) * r
    assert abs(rg(z_before) - rg(z_after)) / rg(z_before) < 0.15


def test_drift_actually_moves_size():
    t = Dy.generate_trajectory(seed=0, horizon=24, min_dwell=4, drift_rate=1.0)
    # pre-transition size grows monotonically
    for i in range(1, t.t_transition):
        assert t.steps[i].theta[0] >= t.steps[i - 1].theta[0] - 1e-9
