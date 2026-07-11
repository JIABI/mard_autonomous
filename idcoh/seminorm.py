"""The one primitive (spec §4.5): decision-pushforward seminorm and margin.

Anything in the harness that measures how a descriptor perturbation acts on
the fixed controller routes through here. Implementation lives on the
controller (it owns sigma); this module is the named public entry point so
callers depend on the primitive, not on the controller internals.
"""
from __future__ import annotations

from typing import Optional

import torch


def decision_margin(controller, s: torch.Tensor,
                    remaining: Optional[float] = None) -> float:
    """gamma(s) = sigma(d*; s) - max_{d != d*} sigma(d; s)."""
    dec = controller.decide(s, remaining)
    if dec is None or dec.is_stop:
        return 0.0
    return float(dec.margin)


def pushforward_seminorm(controller, s: torch.Tensor, delta_s: torch.Tensor,
                         remaining: Optional[float] = None) -> float:
    """||Delta s||_pi(s) = max_d | sigma(d; s+Delta s) - sigma(d; s) |."""
    return controller.pushforward_seminorm(s, delta_s, remaining)


def decision_affecting(controller, s_true: torch.Tensor, s_hat: torch.Tensor,
                       remaining: Optional[float] = None) -> bool:
    """Did the model's descriptor produce a different decision than the oracle's?
    (STOP vs act counts as different.)"""
    d_true = controller.decide(s_true, remaining)
    d_hat = controller.decide(s_hat, remaining)
    if d_true is None and d_hat is None:
        return False
    if d_true is None or d_hat is None:
        return True
    if d_true.is_stop != d_hat.is_stop:
        return True
    return d_true.action_index != d_hat.action_index
