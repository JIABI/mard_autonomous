"""ModelBelief: adapt a trained PosteriorModel into the same interface that
oracle.compute_interface consumes.

The point is CANONICAL EXTRACTION (spec Phase C0): we do NOT introduce a
learned "interface head" — the model produces a belief b_hat_t (posterior
over z), and I[b_hat_t] is computed by the exact same code path as I[b*_t]
(oracle.py). The only thing that differs from the oracle path is chi^2 on
the shared candidate pool: instead of accumulated data-likelihood, chi^2 is
set to -2 * log q_model(z, M | D_t) evaluated on the pool.

Notes:
  * The candidate pool is drawn from the prior once (same as oracle) so the
    two paths compare like-for-like.
  * We accumulate a history buffer so the encoder can consume it — the model
    is amortized over histories, not sequential-updated.
  * `n_data` is set to the running q-count for compatibility with tau's
    n_sigma-scaling; the LR-based tau in oracle.py uses global_min_chi2, so
    absolute chi^2 units don't matter here — what matters is the *shape* of
    the model's log-posterior on the pool.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import torch

from . import latent
from .actions import Action
from .belief import Belief
from .models import base as mb


class ModelBelief(Belief):
    """A Belief whose chi^2 is driven by a learned posterior model rather than
    accumulated observation likelihood. Subclasses Belief so oracle.compute_interface
    consumes it unchanged."""

    def __init__(self, n_per_class: int, device, dtype,
                 model: mb.PosteriorModel, y_dim: int,
                 resolution: float = 0.05, rel_floor: float = 0.02,
                 noise_model: str = "poisson_gaussian"):
        super().__init__(n_per_class=n_per_class, device=device, dtype=dtype,
                         resolution=resolution, rel_floor=rel_floor,
                         noise_model=noise_model)
        self._model = model
        self._y_dim = y_dim
        self._hist_actions: List[Action] = []
        self._hist_ys: List[torch.Tensor] = []

    @classmethod
    def from_prior_with_model(cls, n_per_class, generator, device, dtype,
                              model: mb.PosteriorModel, y_dim: int, **kw):
        b = cls(n_per_class=n_per_class, device=device, dtype=dtype,
                model=model, y_dim=y_dim, **kw)
        for m in latent.MODEL_CLASSES:
            b.candidates[m] = latent.sample(m, n_per_class, generator, device, dtype)
            b.chi2[m] = torch.zeros(n_per_class, device=device, dtype=dtype)
        b._refresh_chi2()
        return b

    # ---- history bookkeeping + chi^2 refresh -------------------------------

    def update(self, action: Action, y_obs: torch.Tensor) -> None:
        """Override Belief.update: append to history and re-evaluate model."""
        self._hist_actions.append(action)
        self._hist_ys.append(y_obs.detach().to(device=self.device, dtype=self.dtype))
        self.n_data += action.n_q
        self._refresh_chi2()

    def _refresh_chi2(self) -> None:
        """Set chi^2 <- -2 * log q_model on the fixed candidate pool at t = len(history)."""
        with torch.no_grad():
            action_feats, y_feats, lengths, t_index = self._encode_history()
            lp = self._model.log_posterior_on_pool(
                self.candidates, action_feats, y_feats, lengths, t_index)
            for m in latent.MODEL_CLASSES:
                self.chi2[m] = (-2.0 * lp[m]).to(dtype=self.dtype)

    def _encode_history(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """Build (action_feats [1,T,A], y_feats [1,T,Q], lengths [1], t_index)."""
        T = max(1, len(self._hist_actions))
        # placeholder zero-step for the "before any observation" case
        action_feats = torch.zeros((1, T, mb.ACTION_DIM),
                                   device=self.device, dtype=self.dtype)
        y_feats = torch.zeros((1, T, self._y_dim),
                              device=self.device, dtype=self.dtype)
        for i, a in enumerate(self._hist_actions):
            action_feats[0, i, :] = mb.encode_action(a, self.device, self.dtype)
            y = self._hist_ys[i]
            if y.numel() != self._y_dim:
                # pad or truncate to y_dim (different action.n_q values)
                y_pad = torch.zeros(self._y_dim, device=self.device, dtype=self.dtype)
                n = min(y.numel(), self._y_dim)
                y_pad[:n] = y[:n]
                y = y_pad
            y_feats[0, i, :] = mb.encode_y(y)
        lengths = torch.tensor([len(self._hist_actions)],
                               device=self.device, dtype=torch.long)
        t_index = max(0, len(self._hist_actions) - 1)
        return action_feats, y_feats, lengths, t_index

    # ---- prevent belief-decay (chi2 is derived, not accumulated) ------------
    def apply_decay(self, decay: float) -> None:
        # No-op: the model already integrates history; decaying an
        # already-derived chi2 would double-decay.
        return
