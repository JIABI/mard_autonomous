"""Calibration diagnostics + temperature scaling (spec Phase C0, A3).

  * ECE on the class prediction (M).
  * SBC-style rank of the true theta under the model's per-class Gaussian
    marginal (proxy for full-distribution SBC, which for a diagonal Gaussian is
    the per-dim Z-score rank).
  * Temperature scaling: post-hoc fit T on a held-out set to minimize NLL.

For an ensemble, we recalibrate the *aggregate*, not individual members.
"""
from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn.functional as F

from . import latent
from .data import EpisodeRecord
from .models import base as mb
from .training import make_examples, sample_batch


@torch.no_grad()
def expected_calibration_error(model: mb.PosteriorModel, records: List[EpisodeRecord],
                               *, y_dim: int, device, dtype, h_max: int,
                               n_bins: int = 10) -> float:
    """Standard ECE on the class prediction (argmax M) using the top-class
    probability as confidence. Averaged over (episode, step) pairs."""
    per_ep, examples = make_examples(records, y_dim, device, dtype)
    confs = []
    correct = []
    for ei, t in examples:
        rec = per_ep[ei]
        L = min(t + 1, h_max)
        act = rec["act"][:L].unsqueeze(0)
        ys = rec["ys"][:L].unsqueeze(0)
        lengths = torch.tensor([L], device=device, dtype=torch.long)
        clp = model.class_log_probs(act, ys, lengths, L - 1)
        probs = clp.exp()[0]
        pred = int(probs.argmax().item())
        conf = float(probs.max().item())
        confs.append(conf)
        correct.append(1 if pred == rec["classes"][t] else 0)
    if not confs:
        return 0.0
    confs = torch.tensor(confs); correct = torch.tensor(correct, dtype=torch.float32)
    bins = torch.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    N = confs.numel()
    for i in range(n_bins):
        m = (confs >= bins[i]) & (confs < bins[i + 1] + (1e-6 if i == n_bins - 1 else 0.0))
        if m.sum() == 0:
            continue
        acc = correct[m].mean().item()
        conf = confs[m].mean().item()
        ece += m.sum().item() / N * abs(acc - conf)
    return float(ece)


@torch.no_grad()
def average_theta_zscore(model: mb.PosteriorModel, records: List[EpisodeRecord],
                        *, y_dim: int, device, dtype, h_max: int) -> float:
    """Average |z-score| of the true theta under the model's per-class Gaussian
    (only for the TRUE class). A rough calibration proxy — 1.0 is well-calibrated,
    << 1.0 = under-confident, >> 1.0 = over-confident."""
    per_ep, examples = make_examples(records, y_dim, device, dtype)
    zs = []
    for ei, t in examples:
        rec = per_ep[ei]
        m_idx = rec["classes"][t]
        m = latent.MODEL_CLASSES[m_idx]
        L = min(t + 1, h_max)
        act = rec["act"][:L].unsqueeze(0)
        ys = rec["ys"][:L].unsqueeze(0)
        lengths = torch.tensor([L], device=device, dtype=torch.long)
        z_true = rec["zs"][t]
        # Get Gaussian mean/std under the correct class
        if hasattr(model, "members"):
            # ensemble: average member mean/var (crude but consistent with mixture)
            mus, sigs = [], []
            for member in model.members:
                h = member._hidden_at(act, ys, lengths, L - 1)
                mu, log_sig = member.theta_head_forward(m, h)
                mus.append(mu); sigs.append(torch.exp(log_sig))
            mu = torch.stack(mus).mean(0)[0]
            sig = torch.stack(sigs).mean(0)[0]
        else:
            h = model._hidden_at(act, ys, lengths, L - 1)
            mu, log_sig = model.theta_head_forward(m, h)
            mu = mu[0]; sig = torch.exp(log_sig)[0]
        z = float(((z_true - mu).abs() / sig).mean().item())
        zs.append(z)
    return float(torch.tensor(zs).mean().item()) if zs else 0.0


def fit_temperature(model: mb.PosteriorModel, records: List[EpisodeRecord],
                    *, y_dim: int, device, dtype, h_max: int,
                    grid: Optional[List[float]] = None) -> float:
    """Grid-search T to minimize NLL on `records`. Returns the best T; the
    caller must set `model.temperature.data.fill_(T)`."""
    if grid is None:
        grid = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0]
    best_T, best_nll = 1.0, float("inf")
    per_ep, examples = make_examples(records, y_dim, device, dtype)
    for T in grid:
        model.temperature.data.fill_(T)
        with torch.no_grad():
            nll = 0.0; n = 0
            for ei, t in examples:
                rec = per_ep[ei]
                L = min(t + 1, h_max)
                act = rec["act"][:L].unsqueeze(0)
                ys = rec["ys"][:L].unsqueeze(0)
                lengths = torch.tensor([L], device=device, dtype=torch.long)
                clp = model.class_log_probs(act, ys, lengths, L - 1)
                nll += -float(clp[0, rec["classes"][t]].item())
                n += 1
            nll /= max(1, n)
        if nll < best_nll:
            best_nll, best_T = nll, T
    model.temperature.data.fill_(1.0)  # reset so caller sets deliberately
    return best_T
