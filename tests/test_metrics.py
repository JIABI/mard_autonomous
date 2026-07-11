"""Metrics + controller-STOP rule sanity checks."""
from __future__ import annotations

import torch

from idcoh import actions as A
from idcoh import controller as Ctrl


def _s(rho: float, kappa):
    return torch.cat([torch.tensor([rho], dtype=torch.float64),
                      torch.tensor(kappa, dtype=torch.float64)])


def test_controller_stops_when_rho_below_threshold():
    actions = A.default_action_grid()
    ctrl = Ctrl.KappaGreedyController(actions, budget=1e6, rho_stop=1.0)
    dec = ctrl.decide(_s(0.5, [1.0] * len(actions)))
    assert dec is not None and dec.is_stop
    assert dec.action_index == -1


def test_controller_acts_when_rho_above_threshold():
    actions = A.default_action_grid()
    ctrl = Ctrl.KappaGreedyController(actions, budget=1e6, rho_stop=1.0)
    dec = ctrl.decide(_s(2.0, [0.1] * (len(actions) - 1) + [5.0]))
    assert dec is not None and not dec.is_stop
    assert dec.action_index == len(actions) - 1


def test_pushforward_at_stop_boundary_is_zero_when_both_stopped():
    actions = A.default_action_grid()
    ctrl = Ctrl.KappaGreedyController(actions, budget=1e6, rho_stop=1.0)
    s = _s(0.5, [1.0] * len(actions))
    ds = torch.zeros_like(s)
    assert ctrl.pushforward_seminorm(s, ds) == 0.0
