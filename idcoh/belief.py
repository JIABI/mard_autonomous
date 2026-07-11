"""Belief  b_t = p(z | D_t)  as a fixed candidate population with running chi^2.

A cheap, cacheable belief that feeds the oracle interface at every step (this is
the bottleneck the whole harness is engineered around, spec §6). We draw a fixed
pool of candidate z from the prior over Z_valid (both model classes) ONCE, then
accumulate chi^2 against the observed history. Consistent-set membership is a
threshold on the accumulated chi^2 — so caching is keyed by history.

Candidate-pool size (`n_per_class`) is the coarsen knob from §6.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import torch

from . import forward, latent
from .actions import Action


@dataclass
class Belief:
    n_per_class: int
    device: torch.device
    dtype: torch.dtype
    resolution: float = 0.05
    rel_floor: float = 0.02
    noise_model: str = "poisson_gaussian"
    # per model class: candidate params and running chi^2
    candidates: Dict[str, torch.Tensor] = field(default_factory=dict)
    chi2: Dict[str, torch.Tensor] = field(default_factory=dict)
    n_data: int = 0  # total q-points seen (dof for tau)

    @classmethod
    def from_prior(cls, n_per_class: int, generator: torch.Generator,
                   device, dtype, **kw) -> "Belief":
        b = cls(n_per_class=n_per_class, device=device, dtype=dtype, **kw)
        for m in latent.MODEL_CLASSES:
            b.candidates[m] = latent.sample(m, n_per_class, generator, device, dtype)
            b.chi2[m] = torch.zeros(n_per_class, device=device, dtype=dtype)
        return b

    def clone(self) -> "Belief":
        b = Belief(self.n_per_class, self.device, self.dtype, self.resolution,
                   self.rel_floor, self.noise_model, n_data=self.n_data)
        b.candidates = {m: v.clone() for m, v in self.candidates.items()}
        b.chi2 = {m: v.clone() for m, v in self.chi2.items()}
        return b

    def _predict(self, model: str, action: Action) -> torch.Tensor:
        return forward.intensity(model, self.candidates[model], action,
                                 device=self.device, dtype=self.dtype,
                                 resolution=self.resolution)

    def update(self, action: Action, y_obs: torch.Tensor) -> None:
        """Accumulate chi^2 of every candidate against one observation y_obs [Q]."""
        y = y_obs.to(device=self.device, dtype=self.dtype)
        for m in latent.MODEL_CLASSES:
            I = self._predict(m, action)                       # [N,Q]
            var = forward.noise_cov(I, action, self.rel_floor, self.noise_model)
            self.chi2[m] = self.chi2[m] + (((y[None, :] - I) ** 2) / var).sum(dim=1)
        self.n_data += action.n_q

    # --- read-outs used by the oracle interface -----------------------------
    def total_chi2(self) -> Dict[str, torch.Tensor]:
        return self.chi2

    def log_weights(self) -> Dict[str, torch.Tensor]:
        """Unnormalized log-posterior weights per candidate (flat prior)."""
        return {m: -0.5 * self.chi2[m] for m in latent.MODEL_CLASSES}

    def predictive(self, action: Action) -> torch.Tensor:
        """P[b] = E[F_a(z) | b] over the whole pool (posterior-weighted). -> [Q]."""
        logw_all, preds = [], []
        for m in latent.MODEL_CLASSES:
            logw_all.append(-0.5 * self.chi2[m])
            preds.append(self._predict(m, action))
        logw = torch.cat(logw_all)                             # [Ntot]
        pred = torch.cat(preds, dim=0)                         # [Ntot, Q]
        w = torch.softmax(logw, dim=0)
        return (w[:, None] * pred).sum(dim=0)

    def consistent_masks(self, tau: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Boolean mask per class: candidates with accumulated chi^2 <= tau."""
        return {m: (self.chi2[m] <= tau) for m in latent.MODEL_CLASSES}

    def global_min_chi2(self) -> float:
        return float(min(self.chi2[m].min().item() for m in latent.MODEL_CLASSES))

    def apply_decay(self, decay: float) -> None:
        """Exponential-forgetting on accumulated chi^2. Overridable — a belief
        whose chi^2 is *derived* from a model (not accumulated) should no-op."""
        if decay == 1.0:
            return
        for m in latent.MODEL_CLASSES:
            self.chi2[m] = decay * self.chi2[m]
