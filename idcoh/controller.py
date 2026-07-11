"""Fixed, interpretable controller (spec §4.5).

Deliberately NOT learned — closed-loop differences between models therefore
attribute to the *descriptor*, not policy capacity.

  * descriptor s = [rho, kappa_1..kappa_A]
      (rho = residual radius from I[b_t]; kappa_a = witness-breaking sensitivity
       per unit cost, from I[b_t].)
  * score sigma(d; s):
      - if rho <= rho_stop: only the STOP decision is available (identification
        declared); every action's score is -inf. This is the "declare
        identification when rho <= rho_stop" rule (spec B2).
      - else: sigma(a; s) = kappa_a for feasible a, -inf otherwise.
  * decision d*(s) = argmax_d sigma(d; s)
  * decision margin gamma(s) = sigma(d*) - max_{d != d*} sigma(d) >= 0
  * decision-pushforward seminorm (spec §4.5 primary object, exact form):
      ||Delta s||_pi(s) = max_d | sigma(d; s+Delta s) - sigma(d; s) |
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import torch

from .actions import Action, cost_vector


@dataclass
class Decision:
    action_index: int             # -1 if is_stop
    action: Optional[Action]      # None if is_stop
    margin: float                 # gamma
    scores: torch.Tensor          # sigma(d; s) for every ACTION (STOP not in vector)
    is_stop: bool = False


class KappaGreedyController:
    """sigma = kappa (cost-normalized witness-breaking), argmax over feasible;
    STOP absorbs when rho <= rho_stop (identification declared)."""

    NAME = "kappa_greedy"

    def __init__(self, actions: List[Action], budget: float,
                 rho_stop: float = 0.0,
                 device=torch.device("cpu"), dtype=torch.float64):
        self.actions = actions
        self.budget = float(budget)
        self.rho_stop = float(rho_stop)
        self.spent = 0.0
        self._costs = cost_vector(actions, device=device, dtype=dtype)

    # ---- score / decision --------------------------------------------------
    def scores(self, s: torch.Tensor, remaining: Optional[float] = None) -> torch.Tensor:
        """sigma(a; s) over the finite ACTION set (STOP handled in decide())."""
        if remaining is None:
            remaining = self.budget - self.spent
        rho = s[0]
        kappa = s[1:]
        neg_inf = torch.tensor(float("-inf"), device=s.device, dtype=s.dtype)
        if float(rho.item()) <= self.rho_stop:
            # identification declared -> every action is inadmissible
            return torch.full_like(kappa, float(neg_inf.item()))
        feas = self._costs.to(device=s.device, dtype=s.dtype) <= remaining
        return torch.where(feas, kappa, neg_inf)

    def decide(self, s: torch.Tensor,
               remaining: Optional[float] = None) -> Optional[Decision]:
        # STOP branch: descriptor says we're done
        if float(s[0].item()) <= self.rho_stop:
            return Decision(action_index=-1, action=None, margin=0.0,
                            scores=self.scores(s, remaining), is_stop=True)
        sc = self.scores(s, remaining)
        if not torch.isfinite(sc).any():
            return None  # budget exhausted, no feasible action
        top = int(torch.argmax(sc).item())
        top_val = float(sc[top].item())
        sc2 = sc.clone()
        sc2[top] = float("-inf")
        finite2 = torch.isfinite(sc2)
        second = float(sc2[finite2].max().item()) if finite2.any() else float("-inf")
        gamma = top_val - second if second != float("-inf") else float("inf")
        return Decision(action_index=top, action=self.actions[top],
                        margin=float(gamma), scores=sc, is_stop=False)

    def commit(self, decision: Decision) -> None:
        if not decision.is_stop:
            self.spent += float(decision.action.cost())

    def reset(self) -> None:
        self.spent = 0.0

    # ---- decision-pushforward seminorm (spec §4.5 primary object) ----------
    def pushforward_seminorm(self, s: torch.Tensor, delta_s: torch.Tensor,
                             remaining: Optional[float] = None) -> float:
        """||Delta s||_pi(s) = max_d | sigma(d; s+Delta s) - sigma(d; s) |,
        computed over the finite (feasible) decision set."""
        sc_base = self.scores(s, remaining)
        sc_pert = self.scores(s + delta_s, remaining)
        finite = torch.isfinite(sc_base) & torch.isfinite(sc_pert)
        if not finite.any():
            return 0.0
        return float((sc_pert[finite] - sc_base[finite]).abs().max().item())


class UniformController:
    """Standard schedule: cycle through the action grid; a reference curve."""

    NAME = "uniform"

    def __init__(self, actions: List[Action], budget: float, rho_stop: float = 0.0, **_):
        self.actions = actions
        self.budget = float(budget)
        self.rho_stop = float(rho_stop)
        self.spent = 0.0
        self._i = 0

    def scores(self, s, remaining=None):
        n = len(self.actions)
        v = torch.full((n,), float("-inf"))
        v[self._i % n] = 1.0
        return v

    def decide(self, s, remaining=None):
        if float(s[0].item()) <= self.rho_stop:
            return Decision(action_index=-1, action=None, margin=0.0,
                            scores=torch.zeros(len(self.actions)), is_stop=True)
        if remaining is None:
            remaining = self.budget - self.spent
        for _ in range(len(self.actions)):
            a = self.actions[self._i % len(self.actions)]
            self._i += 1
            if a.cost() <= remaining:
                return Decision(action_index=self._i - 1, action=a, margin=0.0,
                                scores=torch.zeros(len(self.actions)))
        return None

    def commit(self, decision):
        if not decision.is_stop:
            self.spent += float(decision.action.cost())

    def reset(self):
        self.spent = 0.0
        self._i = 0

    def pushforward_seminorm(self, s, delta_s, remaining=None):
        # Uniform controller ignores s; seminorm is 0 by construction.
        return 0.0
