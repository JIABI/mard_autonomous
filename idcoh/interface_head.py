"""Decision-aware distilled interface head (Rethink 2).

Phi_head(D_t) -> (kappa_hat(a) field, rho_hat, witness-class-pair logits).

Unlike the D-pilot's belief-mediated interface, this head outputs kappa_hat
DIRECTLY, so the decision-pushforward seminorm loss
    ||shat - s*||_pi(s*) = max_a | kappa_hat(a) - kappa*(a) |
is cleanly differentiable in the head parameters — no belief, no soft-witness,
no argmax-over-pairs. That is the whole architectural point.

The controller consumes s_hat = [rho_hat, kappa_hat] at eval time with NO belief
and NO oracle interface — head inference is ~constant time (Step-3 panel 2).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import torch
import torch.nn as nn

from . import latent
from .actions import Action
from .models.base import ACTION_DIM, encode_action, encode_y


class InterfaceHead(nn.Module):
    def __init__(self, y_dim: int, n_actions: int, hidden: int = 96,
                 y_code_dim: int = 24, n_layers: int = 1):
        super().__init__()
        self.y_dim = y_dim
        self.n_actions = n_actions
        self.y_encoder = nn.Sequential(
            nn.Linear(y_dim, 48), nn.ReLU(), nn.Linear(48, y_code_dim), nn.ReLU())
        self.gru = nn.GRU(ACTION_DIM + y_code_dim, hidden, num_layers=n_layers,
                          batch_first=True)
        # heads. kappa >= 0 (softplus); rho >= 0 (softplus); witness class-pair logits.
        self.kappa_head = nn.Linear(hidden, n_actions)
        self.rho_head = nn.Linear(hidden, 1)
        # 3 witness class-pair categories: (cs,cs),(cs,poly),(poly,poly)
        self.witness_head = nn.Linear(hidden, 3)
        self._hidden = hidden

    def encode(self, action_feats, y_feats, lengths):
        yc = self.y_encoder(y_feats)
        inp = torch.cat([action_feats, yc], dim=-1)
        h, _ = self.gru(inp)                       # [B,T,H]
        return h

    def forward_at(self, action_feats, y_feats, lengths, t_index):
        """Return (kappa_hat [B,A], rho_hat [B], witness_logits [B,3]) at step t."""
        h = self.encode(action_feats, y_feats, lengths)
        t = max(0, int(t_index))
        ht = h[:, t, :]
        kappa = torch.nn.functional.softplus(self.kappa_head(ht))     # [B,A] >= 0
        rho = torch.nn.functional.softplus(self.rho_head(ht)).squeeze(-1)  # [B]
        wlog = self.witness_head(ht)                                  # [B,3]
        return kappa, rho, wlog

    def descriptor(self, action_feats, y_feats, lengths, t_index) -> torch.Tensor:
        """s_hat = [rho_hat, kappa_hat(a_1..A)] for the controller (single item)."""
        kappa, rho, _ = self.forward_at(action_feats, y_feats, lengths, t_index)
        return torch.cat([rho[:1], kappa[0]], dim=0)


# ---- history encoding helper (shared train/eval) ---------------------------

def encode_history(actions: List[Action], ys: List[torch.Tensor], y_dim: int,
                   device, dtype):
    """Build (action_feats [1,T,A], y_feats [1,T,Q], lengths [1]) from a history."""
    T = max(1, len(actions))
    af = torch.zeros(1, T, ACTION_DIM, device=device, dtype=dtype)
    yf = torch.zeros(1, T, y_dim, device=device, dtype=dtype)
    for i, a in enumerate(actions):
        af[0, i] = encode_action(a, device, dtype)
        y = ys[i].to(device=device, dtype=dtype)
        n = min(y.numel(), y_dim)
        yf[0, i, :n] = encode_y(y[:n])
    lengths = torch.tensor([len(actions)], device=device, dtype=torch.long)
    return af, yf, lengths
