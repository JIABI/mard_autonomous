"""Differentiable coherence loss for Phase-D coherence-regularized training.

The challenge: I[b] involves a hard consistent-set threshold and a hard witness
argmax, so no gradient flows from the descriptor to the model's log-posterior.
Fix: a SOFT interface that is the low-temperature relaxation of the SAME
functional (the relaxed-argmax the spec anticipated) — nothing outside the
||.||_pi / gamma channel:

  * soft membership weights   w_i = softmax_i( log q_model(z_i | D_t) )   (differentiable)
  * soft witness distribution p_ij ∝ w_i w_j exp( D_phys(i,j) / T )       (concentrates on
    the high-weight, physically-distant pair = the witness as T -> 0)
  * soft sensitivity field    kappa_hat(a) = Σ_ij p_ij * ||F_a(z_i)-F_a(z_j)||^2_{Σ_a} / c(a)
  * per-step Ghat_t = ||shat - s*||_pi  =  max_a | kappa_hat(a) - kappa*(a) |

The forward-model terms ||F_a(z_i)-F_a(z_j)||^2_Σ / c(a) are computed ONCE on the
fixed candidate pool (they do not depend on the model), so training only does a
weighted sum over a precomputed [N,N,A] tensor. Oracle kappa*(a) per step is
precomputed from the true accumulated likelihood on the same pool (teacher-forced
along the oracle trajectory).

R_contract = Σ_t max(0, Ghat_{t+1} - beta * Ghat_t)  (also inside the same channel).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import torch

from . import dphys, forward, latent
from .actions import Action
from .models import base as mb


@dataclass
class CoherencePrecompute:
    """Everything fixed for one training episode (does not depend on model params)."""
    models: List[str]                 # per-candidate class label, length N
    thetas: List[torch.Tensor]        # per-class theta tensors (for model logpost)
    class_slices: dict                # class -> (start, end) index in the combined pool
    dphys_over_T: torch.Tensor        # [N,N]  D_phys(i,j) / T_witness
    fdiffsq: torch.Tensor             # [N,N,A]  ||F_a(z_i)-F_a(z_j)||^2_Σ / c(a)
    kappa_star: torch.Tensor          # [T,A]  oracle soft-kappa per step
    hist_actions: torch.Tensor        # [T,ACTION_DIM]  encoded oracle history
    hist_ys: torch.Tensor             # [T,Q]  encoded oracle observations
    n_steps: int
    device: torch.device
    dtype: torch.dtype


def _softmax_weights(logp: torch.Tensor) -> torch.Tensor:
    return torch.softmax(logp - logp.max(), dim=0)


def _soft_kappa(w: torch.Tensor, dphys_over_T: torch.Tensor,
                fdiffsq: torch.Tensor) -> torch.Tensor:
    """kappa_hat(a) = Σ_ij p_ij fdiffsq[i,j,a], p_ij ∝ w_i w_j exp(Dphys_ij/T)."""
    logw = torch.log(w + 1e-12)
    logp = logw[:, None] + logw[None, :] + dphys_over_T           # [N,N]
    logp = logp - logp.reshape(-1).logsumexp(0)
    p = torch.exp(logp)                                            # [N,N], sums to 1
    return torch.einsum("ij,ija->a", p, fdiffsq)                  # [A]


def build_precompute(oracle_episode, pool_thetas: dict, actions: List[Action], *,
                     y_dim: int, device, dtype, resolution: float, rel_floor: float,
                     noise_model: str, tau_witness: float = 2.0,
                     belief_decay: float = 0.7) -> CoherencePrecompute:
    """Precompute the fixed tensors for one oracle training episode.

    `pool_thetas`: {class -> [K, P]} fixed subsample. `oracle_episode`: an
    Episode with executed (action, y) and per-step descriptors (used only for
    the history; kappa* is recomputed here on the subsample for consistency).
    """
    models = []
    thetas = {}
    class_slices = {}
    feats = []
    start = 0
    for m in latent.MODEL_CLASSES:
        th = pool_thetas[m].to(device=device, dtype=dtype)
        thetas[m] = th
        k = th.shape[0]
        class_slices[m] = (start, start + k)
        models += [m] * k
        feats.append(dphys.features(m, th))
        start += k
    N = start
    feat_all = torch.cat(feats, dim=0)                            # [N,6]

    # D_phys matrix over the combined pool (cross-class included)
    scale = dphys._FEAT_SCALE.to(device=device, dtype=dtype)
    fa = feat_all / scale
    d2 = torch.cdist(fa, fa, p=2) ** 2
    # class-mismatch penalty
    cls_idx = torch.tensor([latent.MODEL_CLASSES.index(m) for m in models],
                           device=device)
    mismatch = (cls_idx[:, None] != cls_idx[None, :]).to(dtype)
    d2 = d2 + mismatch * (dphys._CLASS_PENALTY ** 2)
    dphys_mat = torch.sqrt(torch.clamp(d2, min=0.0))              # [N,N]

    # fdiffsq[i,j,a] = Σ_q (F_a(z_i)-F_a(z_j))^2 / var_a,q / c(a)
    A = len(actions)
    fdiffsq = torch.zeros(N, N, A, device=device, dtype=dtype)
    # intensities are per-class (different forward); assemble per candidate
    for ai, a in enumerate(actions):
        I_rows = []
        for m in latent.MODEL_CLASSES:
            s, e = class_slices[m]
            I_rows.append(forward.intensity(m, thetas[m], a, device=device,
                                            dtype=dtype, resolution=resolution))
        I = torch.cat(I_rows, dim=0)                              # [N,Q]
        var = forward.noise_cov(I.mean(dim=0, keepdim=True), a, rel_floor,
                                noise_model).squeeze(0)           # [Q]
        wq = 1.0 / var                                            # [Q]
        Fw = I * wq                                               # [N,Q]
        A_i = (Fw * I).sum(dim=1)                                 # [N]
        G = Fw @ I.t()                                            # [N,N]
        sq = A_i[:, None] + A_i[None, :] - 2 * G
        fdiffsq[:, :, ai] = torch.clamp(sq, min=0.0) / a.cost()

    # oracle kappa* per step: replay oracle chi2* on the subsample, teacher-forced
    steps = oracle_episode.steps
    T = len(steps)
    hist_actions = torch.zeros(T, mb.ACTION_DIM, device=device, dtype=dtype)
    hist_ys = torch.zeros(T, y_dim, device=device, dtype=dtype)
    chi2 = {m: torch.zeros(thetas[m].shape[0], device=device, dtype=dtype)
            for m in latent.MODEL_CLASSES}
    kappa_star = torch.zeros(T, A, device=device, dtype=dtype)
    dphys_over_T = dphys_mat / tau_witness
    for t, st in enumerate(steps):
        a = st.decision.action
        y = st.y.to(device=device, dtype=dtype)
        hist_actions[t] = mb.encode_action(a, device, dtype)
        n = min(y.numel(), y_dim)
        hist_ys[t, :n] = mb.encode_y(y[:n])
        # accumulate true chi2 then decay-forget like the belief
        for m in latent.MODEL_CLASSES:
            I = forward.intensity(m, thetas[m], a, device=device, dtype=dtype,
                                  resolution=resolution)
            var = forward.noise_cov(I, a, rel_floor, noise_model)
            chi2[m] = belief_decay * chi2[m] + (((y[None, :] - I) ** 2) / var).sum(dim=1)
        lp = torch.cat([-0.5 * chi2[m] for m in latent.MODEL_CLASSES], dim=0)
        w = _softmax_weights(lp)
        kappa_star[t] = _soft_kappa(w, dphys_over_T, fdiffsq).detach()

    return CoherencePrecompute(
        models=models, thetas=thetas, class_slices=class_slices,
        dphys_over_T=dphys_over_T, fdiffsq=fdiffsq, kappa_star=kappa_star,
        hist_actions=hist_actions, hist_ys=hist_ys, n_steps=T,
        device=device, dtype=dtype)


def coherence_terms(model: mb.PosteriorModel, pc: CoherencePrecompute, *,
                    beta: float = 0.9, max_steps: Optional[int] = None,
                    normalize: bool = True):
    """Return (Ghat_sum, R_contract) for one episode, differentiable in model params.

    Teacher-forced along the oracle trajectory: at step t the model consumes the
    oracle history D_t and produces weights on the fixed pool.

    `normalize`: divide each per-step seminorm by the oracle's kappa scale
    (max_a kappa*(a)) so Ghat is a RELATIVE decision-error ~O(1) per step. This
    is only for gradient conditioning — kappa spans several orders of magnitude,
    so the raw seminorm's absolute scale would swamp L_obs. Reported/evaluated
    coherence always uses the raw hard interface (diagnostics.e_over_gamma), so
    this normalization does not touch any headline number.
    """
    T = pc.n_steps if max_steps is None else min(pc.n_steps, max_steps)
    pool = {m: pc.thetas[m] for m in latent.MODEL_CLASSES}
    g_list = []
    for t in range(T):
        af = pc.hist_actions[:t + 1].unsqueeze(0)
        yf = pc.hist_ys[:t + 1].unsqueeze(0)
        lengths = torch.tensor([t + 1], device=pc.device, dtype=torch.long)
        lp = model.log_posterior_on_pool(pool, af, yf, lengths, t)
        lp_all = torch.cat([lp[m] for m in latent.MODEL_CLASSES], dim=0)
        w = _softmax_weights(lp_all)
        kappa_hat = _soft_kappa(w, pc.dphys_over_T, pc.fdiffsq)     # [A]
        g_t = (kappa_hat - pc.kappa_star[t]).abs().max()           # ||.||_pi
        if normalize:
            g_t = g_t / (pc.kappa_star[t].abs().max() + 1e-8)
        g_list.append(g_t)
    g = torch.stack(g_list)                                         # [T]
    ghat_sum = g.sum()
    if g.numel() >= 2:
        contract = torch.clamp(g[1:] - beta * g[:-1], min=0.0).sum()
    else:
        contract = torch.zeros((), device=pc.device, dtype=pc.dtype)
    return ghat_sum, contract
