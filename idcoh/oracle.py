"""The oracle identifiability interface  I[b] = (C_t, (z+,z-), rho, kappa(.))  (§4.4).

This is THE object under study. Given a belief it computes:
  * consistent set   C_t = { z : chi2(z) <= tau(Sigma) }
  * witness pair     (z+, z-) = argmax_{z,z' in C_t} D_phys(z, z')   (physical dist)
  * residual radius  rho = D_phys(z+, z-)
  * sensitivity field kappa(a) = ||F_a(z+) - F_a(z-)||^2_{Sigma_a^-1} / c(a)
       (renamed from the draft's b_t(a), which collided with the belief symbol)
  * predictive       P[b] = E[F_a(z) | b]        (for the E_cf control, §5)

The consistent-set + witness search is the compute bottleneck (§6); it runs as
batched GPU tensor ops here, and is deterministic in the history so it caches.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch

from . import dphys, forward, latent
from .actions import Action
from .belief import Belief


@dataclass
class Witness:
    model_plus: str
    theta_plus: torch.Tensor   # [P+]
    model_minus: str
    theta_minus: torch.Tensor  # [P-]


@dataclass
class Identifiability:
    """I[b_t] — the full oracle read-out at one step, plus the controller descriptor."""
    tau: float
    consistent_counts: dict          # per-class number of consistent candidates
    n_consistent: int
    witness: Witness
    rho: float                       # residual radius (physical)
    kappa: torch.Tensor             # [A] sensitivity per action, cost-normalized
    actions: List[Action]

    def descriptor(self) -> torch.Tensor:
        """s_t consumed by the controller: [rho, kappa(a_1..a_A)]. On kappa's device."""
        rho_t = torch.tensor([self.rho], device=self.kappa.device, dtype=self.kappa.dtype)
        return torch.cat([rho_t, self.kappa], dim=0)


def tau_value(min_chi2: float, n_sigma: float = 3.0, delta_chi2: float = 25.0) -> float:
    """Relative (likelihood-ratio) consistent-set threshold:
       C_t = { z : chi^2(z) - min chi^2 <= Delta }.
    Delta = n_sigma^2 * P (approx chi^2 quantile for a P-param family) is the
    natural scale; we set delta_chi2 as an override that also handles the case
    where n_sigma is small. This is more robust than an absolute chi^2 threshold
    when the belief pool is not centered on truth (as here — uniform prior)."""
    delta = max(delta_chi2, n_sigma ** 2 * 6.0)  # P<=6 params across our classes
    return float(min_chi2 + delta)


def _gather_consistent(belief: Belief, tau: float):
    """Return combined normalized features, class ids, and (class, local_idx) map."""
    feats, class_ids, index_map, thetas = [], [], [], []
    masks = belief.consistent_masks(torch.tensor(tau, device=belief.device, dtype=belief.dtype))
    for cid, m in enumerate(latent.MODEL_CLASSES):
        idx = torch.nonzero(masks[m], as_tuple=False).flatten()
        if idx.numel() == 0:
            continue
        th = belief.candidates[m][idx]
        feats.append(dphys.features(m, th))
        class_ids.append(torch.full((idx.numel(),), cid, device=belief.device, dtype=torch.long))
        thetas.append((m, th, idx))
        index_map.extend([(cid, int(i)) for i in idx.tolist()])
    return feats, class_ids, thetas, index_map


def _ensure_min_size(belief: Belief, tau: float, min_size: int = 40,
                     min_per_class: int = 8) -> float:
    """Guarantee the consistent set has:
       (a) at least `min_size` candidates OVERALL, AND
       (b) at least `min_per_class` candidates from EACH model class.

    (b) is the important one for the controller's cross-class witness: if the
    belief tightly locks onto one class, an overall top-K fallback picks all
    winners from that class, the witness pair sits within-class, and kappa
    optimizes within-class discrimination — a self-reinforcing lock-in that
    can miss a hidden class transition. Guaranteeing per-class representation
    keeps the between-class witness alive so the sensitivity field always has
    a component that flags "test the other class"."""
    tau_t = torch.tensor(tau, device=belief.device, dtype=belief.dtype)
    masks = belief.consistent_masks(tau_t)
    total = sum(int(mk.sum()) for mk in masks.values())
    per_class_ok = all(int(mk.sum()) >= min_per_class for mk in masks.values())
    if total >= min_size and per_class_ok:
        return tau
    # relax tau to at least: the (min_size)-th smallest overall AND the
    # (min_per_class)-th smallest within every class.
    thresholds = []
    all_chi2 = torch.cat([belief.chi2[m] for m in latent.MODEL_CLASSES])
    k_all = min(min_size, all_chi2.numel())
    thresholds.append(torch.topk(all_chi2, k_all, largest=False).values.max().item())
    for m in latent.MODEL_CLASSES:
        chi2_m = belief.chi2[m]
        k_m = min(min_per_class, chi2_m.numel())
        thresholds.append(torch.topk(chi2_m, k_m, largest=False).values.max().item())
    return float(max(thresholds)) + 1e-6


def compute_interface(belief: Belief, actions: List[Action],
                      tau_n_sigma: float = 3.0,
                      min_consistent: int = 40) -> Identifiability:
    tau = tau_value(belief.global_min_chi2(), tau_n_sigma)
    tau = _ensure_min_size(belief, tau, min_size=min_consistent)
    feats, class_ids, thetas, index_map = _gather_consistent(belief, tau)

    counts = {m: 0 for m in latent.MODEL_CLASSES}
    for (m, th, idx) in thetas:
        counts[m] = int(th.shape[0])
    n_consistent = sum(counts.values())

    F = torch.cat(feats, dim=0)                              # [Nc, 6]
    cids = torch.cat(class_ids, dim=0)                       # [Nc]
    scale = dphys._FEAT_SCALE.to(device=F.device, dtype=F.dtype)
    Fn = F / scale
    d2 = torch.cdist(Fn, Fn, p=2) ** 2                       # [Nc, Nc]
    diff_class = (cids[:, None] != cids[None, :]).to(F.dtype)
    d2 = d2 + (dphys._CLASS_PENALTY ** 2) * diff_class
    d = torch.sqrt(torch.clamp(d2, min=0.0))
    d.fill_diagonal_(-1.0)
    flat = torch.argmax(d)
    i = int(flat // d.shape[1]); j = int(flat % d.shape[1])
    rho = float(d[i, j].item())

    def resolve(k: int) -> Tuple[str, torch.Tensor]:
        cid, local = index_map[k]
        m = latent.MODEL_CLASSES[cid]
        return m, belief.candidates[m][local]

    m_p, th_p = resolve(i)
    m_m, th_m = resolve(j)
    witness = Witness(m_p, th_p, m_m, th_m)

    kappa = _sensitivity_field(witness, actions, belief)
    return Identifiability(tau=tau, consistent_counts=counts, n_consistent=n_consistent,
                           witness=witness, rho=rho, kappa=kappa, actions=actions)


def _sensitivity_field(w: Witness, actions: List[Action], belief: Belief) -> torch.Tensor:
    """kappa(a) = ||F_a(z+) - F_a(z-)||^2_{Sigma_a^-1} / c(a) for each action."""
    dev, dt = belief.device, belief.dtype
    th_p = w.theta_plus[None, :]
    th_m = w.theta_minus[None, :]
    vals = []
    for a in actions:
        Ip = forward.intensity(w.model_plus, th_p, a, device=dev, dtype=dt,
                               resolution=belief.resolution)[0]
        Im = forward.intensity(w.model_minus, th_m, a, device=dev, dtype=dt,
                               resolution=belief.resolution)[0]
        var = forward.noise_cov(0.5 * (Ip + Im), a, belief.rel_floor, belief.noise_model)
        chi2 = (((Ip - Im) ** 2) / var).sum()
        vals.append(chi2 / a.cost())
    return torch.stack(vals)
