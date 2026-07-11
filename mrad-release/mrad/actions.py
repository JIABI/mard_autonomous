"""Actions a = (contrast_SLD, q_window, counting_time) and their cost c(a).

Physics of the action space (why these break degeneracy):
  * contrast_SLD sets the SOLVENT SLD (contrast variation). At a contrast that
    matches the shell, a core-shell particle's shell is "matched out" and only
    the core scatters — a polydisperse uniform sphere responds completely
    differently. This is the classic contrast-variation lever.
  * q_window selects the measured q-range. A window that captures the form-factor
    oscillation separates a monodisperse-with-structure particle from a
    polydisperse one whose oscillations are washed out.
  * counting_time sets the noise level (longer count -> lower Poisson noise) and
    dominates the cost c(a).

The action set is a small finite grid so the controller's argmax and the
decision-pushforward seminorm are exact (spec §4.5).
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import List, Tuple

import torch


@dataclass(frozen=True)
class Action:
    contrast_sld: float          # solvent SLD, 1e-6 A^-2
    q_lo: float                  # 1/A
    q_hi: float                  # 1/A
    n_q: int                     # number of q points in the window
    counting_time: float         # seconds (relative); drives noise and cost

    def q_grid(self, device=None, dtype=torch.float64) -> torch.Tensor:
        # log-spaced q window (standard for SANS). Built on CPU (MPS lacks
        # logspace) then moved to the target device.
        import math as _m
        q = torch.logspace(_m.log10(self.q_lo), _m.log10(self.q_hi), self.n_q,
                           dtype=torch.float64)
        return q.to(device=device, dtype=dtype)

    def cost(self) -> float:
        # counting time dominates; small fixed overhead per configuration change.
        return float(self.counting_time) + 5.0


def default_action_grid(n_q: int = 64, contrasts=None, windows=None,
                        counts=None) -> List[Action]:
    """A modest finite action grid. Kept small for exact argmax / pushforward.

    C0.1 lever F: the contrast grid is deliberately arranged so that exactly one
    contrast matches the (tightened) shell-SLD band ~1.0 — that is the
    discriminating action. Others are spread away so typical actions cannot
    resolve the shell. Config-overridable via action.{contrasts,windows,counts}.
    """
    if contrasts is None:
        contrasts = [1.0, 3.0, 4.5, 6.3]
    if windows is None:
        windows = [(3e-3, 3e-2), (1e-2, 1.2e-1), (5e-2, 4e-1)]
    if counts is None:
        counts = [30.0, 300.0]
    windows = [tuple(w) for w in windows]
    grid = []
    for c, (qlo, qhi), t in itertools.product(contrasts, windows, counts):
        grid.append(Action(contrast_sld=float(c), q_lo=float(qlo), q_hi=float(qhi),
                           n_q=n_q, counting_time=float(t)))
    return grid


def grid_from_config(cfg, n_q: int) -> List[Action]:
    """Build the action grid from a loaded config (action.* knobs)."""
    return default_action_grid(
        n_q=n_q,
        contrasts=cfg.get_path("action.contrasts", None),
        windows=cfg.get_path("action.windows", None),
        counts=cfg.get_path("action.counts", None),
    )


def cost_vector(actions: List[Action], device=None, dtype=torch.float64) -> torch.Tensor:
    return torch.tensor([a.cost() for a in actions], device=device, dtype=dtype)
