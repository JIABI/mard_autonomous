"""C0.1 Step-1 diagnostics D4-D6 (require trained models).

  D4. e_t / gamma_t distribution on eval rollouts (is G saturated?).
      Plus bounded companions: decision-changed fraction and first-divergence
      time (resolution when G saturates). All routed through ||.||_pi / gamma.
  D5. Posterior sanity: SBC-style rank coverage of true z_t, and the fraction
      of posterior samples that land inside a loose consistency threshold
      (on-manifold check).
  D6. Train-vs-eval loss autopsy: confirm train NLL and eval one-step obs error
      are different quantities (or find the discrepancy).
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import torch

from . import forward, latent, metrics, oracle as ORC, seminorm
from .actions import Action
from .data import EpisodeRecord
from .episode import Episode
from .models import base as mb


@torch.no_grad()
def e_over_gamma_on_episode(model_ep: Episode, oracle_ep: Episode,
                            controller) -> Dict[str, list]:
    """Per aligned step: e_t (pushforward of model vs oracle descriptor),
    gamma_t (oracle decision margin), and their ratio. Also decision-changed
    flags and first-divergence time. This is the D4 payload."""
    n = min(len(model_ep.steps), len(oracle_ep.steps))
    e_list, gamma_list, ratio_list, changed = [], [], [], []
    first_div = None
    for i in range(n):
        m = model_ep.steps[i]; o = oracle_ep.steps[i]
        e = seminorm.pushforward_seminorm(controller, o.descriptor,
                                          m.descriptor - o.descriptor,
                                          remaining=o.remaining_budget)
        g = seminorm.decision_margin(controller, o.descriptor,
                                     remaining=o.remaining_budget)
        e_list.append(float(e)); gamma_list.append(float(g))
        ratio_list.append(float(e / g) if g > 1e-12 else float("inf"))
        ch = (m.decision.action_index != o.decision.action_index
              or m.decision.is_stop != o.decision.is_stop)
        changed.append(bool(ch))
        if ch and first_div is None:
            first_div = i
    return dict(e=e_list, gamma=gamma_list, ratio=ratio_list, changed=changed,
                decision_changed_frac=float(np.mean(changed)) if changed else 0.0,
                first_divergence=first_div, n=n)


@torch.no_grad()
def posterior_coverage(model, records: List[EpisodeRecord], *, y_dim, device,
                       dtype, h_max, n_samples: int = 64) -> dict:
    """D5. SBC-style rank of the true theta among posterior samples (per dim,
    averaged), and the fraction of posterior samples inside a loose consistency
    threshold at each step (on-manifold proxy).

    A well-calibrated posterior gives ranks ~ Uniform(0,1) -> mean ~ 0.5 and a
    roughly flat histogram. We report the mean absolute deviation of the rank
    mean from 0.5 (0 = perfectly centered) and the KS-like flatness."""
    from .training import make_examples
    per_ep, examples = make_examples(records, y_dim, device, dtype)
    ranks = []
    onman = []
    for ei, t in examples:
        rec = per_ep[ei]
        L = min(t + 1, h_max)
        act = rec["act"][:L].unsqueeze(0)
        ys = rec["ys"][:L].unsqueeze(0)
        lengths = torch.tensor([L], device=device, dtype=torch.long)
        m_idx = rec["classes"][t]
        m = latent.MODEL_CLASSES[m_idx]
        z_true = rec["zs"][t]
        samples = model.predictive_z_samples(act, ys, lengths, L - 1,
                                             n_samples=n_samples)[m]   # [K,P]
        # per-dim rank of truth among samples, averaged over dims
        r = (samples < z_true[None, :]).float().mean(dim=0)           # [P]
        ranks.append(float(r.mean().item()))
        # on-manifold: fraction of samples within bounds (clamped == identity)
        lo, hi = latent.bounds(m, device=samples.device, dtype=samples.dtype)
        inside = ((samples >= lo) & (samples <= hi)).all(dim=1).float().mean()
        onman.append(float(inside.item()))
    ranks = np.array(ranks) if ranks else np.array([0.5])
    # calibration summaries
    rank_mean = float(ranks.mean())
    rank_center_dev = abs(rank_mean - 0.5)
    hist, _ = np.histogram(ranks, bins=10, range=(0, 1), density=True)
    flatness = float(np.std(hist))       # 0 = perfectly flat = well-calibrated
    return dict(rank_mean=rank_mean, rank_center_dev=rank_center_dev,
                rank_flatness_std=flatness,
                on_manifold_frac=float(np.mean(onman)) if onman else 0.0,
                n_points=len(ranks))
