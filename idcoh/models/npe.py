"""NPE-style backbone: per-class diagonal-Gaussian posterior over theta with a
softmax class prior. Kept simple — a full MAF would inflate C0 wall-clock with
no change to the live-or-die question the pilot is asking.

The API implements PosteriorModel so ModelBelief can wrap it and hand the
result straight to `oracle.compute_interface` unchanged (canonical extraction).
"""
from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn

from .. import latent
from .base import (ClassHead, DiagGaussianHead, HistoryEncoder, PosteriorModel)


class NPEGaussian(PosteriorModel):
    NAME = "npe"

    def __init__(self, y_dim: int, hidden: int = 64, n_layers: int = 1,
                 device: torch.device = torch.device("cpu"),
                 dtype: torch.dtype = torch.float32):
        super().__init__()
        self.encoder = HistoryEncoder(y_dim=y_dim, hidden=hidden, n_layers=n_layers)
        self.class_head = ClassHead(hidden, len(latent.MODEL_CLASSES))
        self.theta_heads = nn.ModuleDict()
        for m in latent.MODEL_CLASSES:
            lo, hi = latent.bounds(m, device=device, dtype=dtype)
            self.theta_heads[m] = DiagGaussianHead(hidden, lo.numel(), lo, hi)
        self.temperature = nn.Parameter(torch.tensor(1.0), requires_grad=False)
        self._dtype = dtype
        self._device = device

    def to_device(self, device, dtype):
        self._device = device
        self._dtype = dtype
        return self.to(device=device, dtype=dtype)

    def _hidden_at(self, action_feats, y_feats, lengths, t_index):
        h = self.encoder(action_feats, y_feats, lengths)         # [B,T,H]
        # gather step-t; clamp so t=0 uses initial hidden (no history yet)
        t = max(0, int(t_index))
        return h[:, t, :]

    def class_log_probs(self, action_feats, y_feats, lengths, t_index):
        h = self._hidden_at(action_feats, y_feats, lengths, t_index)
        logits = self.class_head.fc(h) / self.temperature
        return torch.log_softmax(logits, dim=-1)                 # [B, K]

    def theta_head_forward(self, m: str, h: torch.Tensor):
        mu, log_sig = self.theta_heads[m](h)
        log_sig = log_sig + torch.log(self.temperature)          # variance temp
        return mu, log_sig

    def theta_log_prob(self, m: str, z: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        mu, log_sig = self.theta_head_forward(m, h)
        var = torch.exp(2 * log_sig)
        lp = -0.5 * ((z - mu) ** 2 / var) - log_sig - 0.5 * torch.log(
            torch.tensor(2 * torch.pi, device=z.device, dtype=z.dtype))
        return lp.sum(dim=-1)

    def log_posterior_on_pool(self, pool: Dict[str, torch.Tensor],
                              action_feats: torch.Tensor, y_feats: torch.Tensor,
                              lengths: torch.Tensor, t_index: int
                              ) -> Dict[str, torch.Tensor]:
        h = self._hidden_at(action_feats, y_feats, lengths, t_index)   # [1,H]
        log_p_class = self.class_log_probs(action_feats, y_feats, lengths, t_index)
        out: Dict[str, torch.Tensor] = {}
        for m_idx, m in enumerate(latent.MODEL_CLASSES):
            z = pool[m].to(device=h.device, dtype=h.dtype)
            # broadcast h to N candidates
            h_rep = h.expand(z.shape[0], -1)
            lp_theta = self.theta_log_prob(m, z, h_rep)
            out[m] = log_p_class[0, m_idx] + lp_theta
        return out

    def predictive_z_samples(self, action_feats, y_feats, lengths, t_index,
                             n_samples: int, generator=None) -> Dict[str, torch.Tensor]:
        h = self._hidden_at(action_feats, y_feats, lengths, t_index)   # [1,H]
        out: Dict[str, torch.Tensor] = {}
        for m in latent.MODEL_CLASSES:
            mu, log_sig = self.theta_head_forward(m, h)                # [1,P]
            sig = torch.exp(log_sig).expand(n_samples, -1)
            mu_b = mu.expand(n_samples, -1)
            noise = torch.randn(n_samples, mu.shape[-1], generator=generator,
                                device=torch.device("cpu"), dtype=mu.dtype).to(mu.device)
            z = mu_b + sig * noise
            lo, hi = latent.bounds(m, device=z.device, dtype=z.dtype)
            z = torch.minimum(torch.maximum(z, lo), hi)
            out[m] = z
        return out
