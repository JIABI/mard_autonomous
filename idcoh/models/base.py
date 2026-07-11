"""Shared building blocks for Phase-C0 posterior models.

Every model consumes a variable-length history D_t = [(a_i, y_i)]_{i<=t} and
outputs log p(z, M | D_t) on candidate points z. The interface is intentionally
narrow (see PosteriorModel) so `ModelBelief` can plug any backbone into the
oracle interface unchanged.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import latent
from ..actions import Action

# ---- feature encoders (deterministic, no learnable params) -----------------

def encode_action(action: Action, device, dtype) -> torch.Tensor:
    """Fixed 4-dim action feature: [contrast_sld, log q_lo, log q_hi, log t_c]."""
    return torch.tensor([
        float(action.contrast_sld),
        float(torch.log(torch.tensor(action.q_lo)).item()),
        float(torch.log(torch.tensor(action.q_hi)).item()),
        float(torch.log(torch.tensor(action.counting_time)).item()),
    ], device=device, dtype=dtype)


def encode_y(y: torch.Tensor) -> torch.Tensor:
    """asinh-like transform: robust to negative noise draws, log for large y."""
    return torch.sign(y) * torch.log1p(torch.abs(y))


ACTION_DIM = 4


# ---- history encoder --------------------------------------------------------

class HistoryEncoder(nn.Module):
    """GRU over (action_feat, y_encoded) at each step. Outputs h_t per step.

    Batching: (B, T, ...) — histories are padded to a common H_max; a
    length-mask is passed at forward time. We return the hidden state at each
    step so the same encoder can be shared across time-t training targets.
    """

    def __init__(self, y_dim: int, hidden: int, y_code_dim: int = 16, n_layers: int = 1):
        super().__init__()
        self.y_encoder = nn.Sequential(
            nn.Linear(y_dim, 32), nn.ReLU(),
            nn.Linear(32, y_code_dim), nn.ReLU(),
        )
        self.gru = nn.GRU(ACTION_DIM + y_code_dim, hidden, num_layers=n_layers,
                          batch_first=True)
        self.hidden = hidden

    def forward(self, action_feats: torch.Tensor, y_feats: torch.Tensor,
                lengths: torch.Tensor) -> torch.Tensor:
        """action_feats [B,T,A], y_feats [B,T,Q]; lengths [B]. Returns h [B,T,H]."""
        y_code = self.y_encoder(y_feats)                        # [B,T,C]
        inp = torch.cat([action_feats, y_code], dim=-1)         # [B,T,A+C]
        h, _ = self.gru(inp)                                    # [B,T,H]
        return h


# ---- output heads -----------------------------------------------------------

class ClassHead(nn.Module):
    """Softmax over MODEL_CLASSES."""

    def __init__(self, hidden: int, n_classes: int):
        super().__init__()
        self.fc = nn.Linear(hidden, n_classes)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return F.log_softmax(self.fc(h), dim=-1)


class DiagGaussianHead(nn.Module):
    """Per-class diagonal-Gaussian head with reparameterized (mean in [0,1] via
    sigmoid, then affine to param bounds) so predictions can't leave the class'
    physical bounds."""

    def __init__(self, hidden: int, n_params: int, lo: torch.Tensor, hi: torch.Tensor):
        super().__init__()
        self.n_params = n_params
        self.register_buffer("lo", lo.clone())
        self.register_buffer("hi", hi.clone())
        self.fc = nn.Linear(hidden, 2 * n_params)

    def forward(self, h: torch.Tensor):
        raw = self.fc(h)                                        # [..., 2P]
        mu_u, log_sig = raw[..., :self.n_params], raw[..., self.n_params:]
        mu = self.lo + (self.hi - self.lo) * torch.sigmoid(mu_u)
        log_sig = log_sig.clamp(-3.0, 3.0)                      # numeric safety
        return mu, log_sig

    def log_prob(self, z: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        """log p(z | h) with a diagonal Gaussian; z shape [..., P]."""
        mu, log_sig = self(h)                                   # [..., P]
        var = torch.exp(2 * log_sig)
        lp = -0.5 * ((z - mu) ** 2 / var) - log_sig - 0.5 * torch.log(
            torch.tensor(2 * torch.pi, device=z.device, dtype=z.dtype))
        return lp.sum(dim=-1)


# ---- abstract API used by ModelBelief --------------------------------------

class PosteriorModel(nn.Module):
    """Contract: `log_posterior_on_pool(pool, histories, t_index) -> {m: [N_m]}`
    returns log p(pool[m][i], M=m | D_t) for every candidate. Implementations
    also expose `predictive_mean_intensity(actions_to_query, histories, t_index)`
    for one-step obs error and E_cf."""

    NAME: str = "abstract"

    def log_posterior_on_pool(self, pool: Dict[str, torch.Tensor],
                              action_feats: torch.Tensor, y_feats: torch.Tensor,
                              lengths: torch.Tensor, t_index: int
                              ) -> Dict[str, torch.Tensor]:
        raise NotImplementedError

    def predictive_z_samples(self, action_feats: torch.Tensor, y_feats: torch.Tensor,
                             lengths: torch.Tensor, t_index: int, n_samples: int,
                             generator: Optional[torch.Generator] = None
                             ) -> Dict[str, torch.Tensor]:
        """Sample z from the model's posterior at step t_index for each class."""
        raise NotImplementedError

    def class_log_probs(self, action_feats, y_feats, lengths, t_index) -> torch.Tensor:
        """log p(M | D_t) at t_index. Returns [B, K]."""
        raise NotImplementedError
