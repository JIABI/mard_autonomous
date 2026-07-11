"""R3 — continuous q*-field interface head (dose-limited transient assay).

Phi_head(D_t) -> ( kappa_hat(qc) spline-parameterized continuous field over the
q-window-center axis, whose landmark = inferred q*(t); p_live probability ). Both
consumed by the SAME fixed scoring rule sigma (scan at argmax field when p_live
fires and dose remains, else wait). No learned policy — authority-split preserved.

Per-step input = a matched-filter peak-evidence spectrum computed from the raw
observation (a fixed physical front-end: LLR of a peak at each coarse q vs no
peak) + action features. The GRU learns the sequential inference (integrate
evidence, detect the transient window, track drifting q*). The field is 16 knots
+ linear interp to the decision grid, with a curvature penalty (spline-equivalent).
"""
from __future__ import annotations
from typing import List
import numpy as np
import torch
import torch.nn as nn

K_KNOTS = 16
K_FEAT = 16                       # matched-filter LLR spectrum dimension
ACT_DIM = 4


class InterfaceHeadV3(nn.Module):
    def __init__(self, hidden: int = 64, dtype=torch.float32):
        super().__init__()
        self.gru = nn.GRU(K_FEAT + ACT_DIM, hidden, batch_first=True)
        self.field_head = nn.Linear(hidden, K_KNOTS)
        self.live_head = nn.Linear(hidden, 1)
        self.hidden = hidden
        self.to(dtype=dtype); self._dtype = dtype

    def forward(self, seq):                       # seq [B,T,K_FEAT+ACT_DIM]
        h, _ = self.gru(seq)                      # [B,T,H]
        field = torch.nn.functional.softplus(self.field_head(h))   # [B,T,K_KNOTS] >=0
        live = self.live_head(h).squeeze(-1)      # [B,T] logit
        return field, live

    def step(self, seq_so_far):                   # seq [1,t,.] -> (field_knots[K], p_live)
        with torch.no_grad():
            field, live = self.forward(seq_so_far)
            return field[0, -1].cpu().numpy(), float(torch.sigmoid(live[0, -1]).item())


def field_to_grid(knots: np.ndarray, knot_qc: np.ndarray, grid_qc: np.ndarray) -> np.ndarray:
    return np.interp(grid_qc, knot_qc, knots)


def curvature_penalty(field_knots: torch.Tensor) -> torch.Tensor:
    """Second-difference smoothness penalty over the knots (spline-equivalent)."""
    d2 = field_knots[..., 2:] - 2 * field_knots[..., 1:-1] + field_knots[..., :-2]
    return (d2 ** 2).mean()
