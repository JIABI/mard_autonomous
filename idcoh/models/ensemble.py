"""Deep ensemble of NPEGaussians (5 members). Log-posterior is the mixture
(log-mean-exp of the members); predictive samples pool from all members."""
from __future__ import annotations

from typing import Dict, List, Optional

import torch
import torch.nn as nn

from .. import latent
from .base import PosteriorModel
from .npe import NPEGaussian


class DeepEnsembleGaussian(PosteriorModel):
    NAME = "ensemble"

    def __init__(self, members: List[NPEGaussian]):
        super().__init__()
        assert len(members) >= 2
        self.members = nn.ModuleList(members)
        self.temperature = nn.Parameter(torch.tensor(1.0), requires_grad=False)

    @classmethod
    def build(cls, y_dim: int, hidden: int, n_members: int, base_seed: int,
              device: torch.device, dtype: torch.dtype, n_layers: int = 1
              ) -> "DeepEnsembleGaussian":
        members = []
        for k in range(n_members):
            torch.manual_seed(base_seed + 100 * k + 1)
            members.append(NPEGaussian(y_dim=y_dim, hidden=hidden,
                                       n_layers=n_layers, device=device, dtype=dtype))
        return cls(members)

    def to_device(self, device, dtype):
        for m in self.members:
            m.to_device(device, dtype)
        return self.to(device=device, dtype=dtype)

    def _member_log_posteriors(self, pool, action_feats, y_feats, lengths, t_index
                               ) -> Dict[str, torch.Tensor]:
        """Return {m: [N_m, K_members]} log posteriors from each member."""
        out: Dict[str, List[torch.Tensor]] = {m: [] for m in latent.MODEL_CLASSES}
        for member in self.members:
            lps = member.log_posterior_on_pool(pool, action_feats, y_feats, lengths, t_index)
            for m, v in lps.items():
                out[m].append(v)
        return {m: torch.stack(vs, dim=-1) for m, vs in out.items()}

    def log_posterior_on_pool(self, pool, action_feats, y_feats, lengths, t_index):
        stacks = self._member_log_posteriors(pool, action_feats, y_feats, lengths, t_index)
        # mixture: log ( 1/K sum_k p_k ) = logsumexp(lp_k) - log K
        lnK = torch.log(torch.tensor(float(len(self.members)),
                                     device=next(iter(stacks.values())).device,
                                     dtype=next(iter(stacks.values())).dtype))
        # apply temperature to the aggregated log-posterior
        return {m: (torch.logsumexp(v, dim=-1) - lnK) / self.temperature
                for m, v in stacks.items()}

    def class_log_probs(self, action_feats, y_feats, lengths, t_index):
        clps = torch.stack([m.class_log_probs(action_feats, y_feats, lengths, t_index)
                            for m in self.members], dim=-1)     # [B, K, M]
        lnK = torch.log(torch.tensor(float(len(self.members)),
                                     device=clps.device, dtype=clps.dtype))
        return (torch.logsumexp(clps, dim=-1) - lnK) / self.temperature

    def predictive_z_samples(self, action_feats, y_feats, lengths, t_index,
                             n_samples: int, generator=None):
        # split samples across members roughly equally
        per_member = max(1, n_samples // len(self.members))
        agg: Dict[str, List[torch.Tensor]] = {m: [] for m in latent.MODEL_CLASSES}
        for member in self.members:
            zs = member.predictive_z_samples(action_feats, y_feats, lengths,
                                             t_index, per_member, generator)
            for m, v in zs.items():
                agg[m].append(v)
        return {m: torch.cat(vs, dim=0) for m, vs in agg.items()}

    def ensemble_variance(self, action_feats, y_feats, lengths, t_index) -> float:
        """Trace of the covariance of per-member predictive class-1 probabilities.
        Simple, cheap scalar summary of "how much do members disagree" — used as
        the ensemble-variance metric in A2."""
        # gather each member's class-log-probs at t
        clps = torch.stack([m.class_log_probs(action_feats, y_feats, lengths, t_index)
                            for m in self.members], dim=0)      # [K, B, C]
        probs = torch.exp(clps)                                  # [K, B, C]
        return float(probs.var(dim=0).sum(dim=-1).mean().item())
