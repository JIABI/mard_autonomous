"""Controller unit tests (spec §8).

(ii) Decision-invariance with the FACTOR OF 1/2: in the worst case a descriptor
error of magnitude e moves the winner's score down by e AND a rival's score up
by e (net gap change = 2e), so the selected decision is preserved iff e < gamma/2.
Test both sides of the boundary.
"""
from __future__ import annotations

import torch

from idcoh.actions import default_action_grid
from idcoh.controller import KappaGreedyController


def _make_ctrl(n_actions):
    actions = default_action_grid()[:n_actions]
    ctrl = KappaGreedyController(actions, budget=1e9)  # infinite budget in these tests
    return ctrl, actions


def _descriptor_from_kappa(kappa: torch.Tensor, rho: float = 10.0) -> torch.Tensor:
    """Prepend a positive rho so the controller doesn't hit the STOP rule
    (rho <= rho_stop=0 by default -> STOP). rho > 0 = "still identifying"."""
    return torch.cat([torch.tensor([rho], dtype=kappa.dtype), kappa])


def test_decision_matches_argmax_kappa():
    ctrl, actions = _make_ctrl(6)
    kappa = torch.tensor([1.0, 3.0, 2.5, 5.0, 1.2, 0.9], dtype=torch.float64)
    s = _descriptor_from_kappa(kappa)
    dec = ctrl.decide(s)
    assert dec is not None
    assert dec.action_index == 3


def test_margin_equals_top_minus_second():
    ctrl, _ = _make_ctrl(6)
    kappa = torch.tensor([1.0, 3.0, 2.5, 5.0, 1.2, 0.9], dtype=torch.float64)
    dec = ctrl.decide(_descriptor_from_kappa(kappa))
    assert abs(dec.margin - (5.0 - 3.0)) < 1e-12


def test_decision_invariance_below_half_margin_preserves_winner():
    """Worst-case adversarial perturbation of magnitude e < gamma/2 must NOT
    flip the argmax: winner -= e, rival += e -> new gap = gamma - 2e > 0."""
    ctrl, _ = _make_ctrl(4)
    kappa = torch.tensor([10.0, 8.0, 5.0, 3.0], dtype=torch.float64)  # gamma = 2
    s = _descriptor_from_kappa(kappa)
    top = ctrl.decide(s).action_index
    gamma = ctrl.decide(s).margin  # 2.0
    e = 0.49 * gamma / 2.0  # strictly less than gamma/2
    # worst-case adversarial delta_s: -e on the winner's kappa slot, +e on the rival
    delta = torch.zeros_like(s)
    delta[1 + top] = -e
    delta[1 + 1] = +e   # slot 1 is the rival (kappa=8)
    assert ctrl.decide(s + delta).action_index == top


def test_decision_can_flip_above_half_margin():
    """Complementary sanity: with e > gamma/2 the worst-case adversary CAN flip."""
    ctrl, _ = _make_ctrl(4)
    kappa = torch.tensor([10.0, 8.0, 5.0, 3.0], dtype=torch.float64)
    s = _descriptor_from_kappa(kappa)
    top = ctrl.decide(s).action_index
    gamma = ctrl.decide(s).margin
    # e > gamma/2 -> 2e > gamma -> worst-case adversary CAN flip winner.
    e = 0.75 * gamma
    delta = torch.zeros_like(s)
    delta[1 + top] = -e   # winner down by e
    delta[1 + 1] = +e     # rival up by e (rival was the second-best, slot 1)
    assert ctrl.decide(s + delta).action_index != top


def test_pushforward_seminorm_matches_definition():
    ctrl, _ = _make_ctrl(4)
    s = _descriptor_from_kappa(torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float64))
    delta = torch.tensor([0.0, 0.5, -0.3, 1.2, -0.7], dtype=torch.float64)
    got = ctrl.pushforward_seminorm(s, delta)
    # kappa slots of delta are [0.5, -0.3, 1.2, -0.7]; max abs = 1.2
    assert abs(got - 1.2) < 1e-12


def test_budget_makes_expensive_actions_infeasible():
    ctrl, actions = _make_ctrl(6)
    kappa = torch.arange(6, dtype=torch.float64) + 1  # last is biggest
    # tight budget so only the cheapest few remain feasible
    dec = ctrl.decide(_descriptor_from_kappa(kappa), remaining=40.0)
    assert dec is not None
    assert dec.action.cost() <= 40.0
