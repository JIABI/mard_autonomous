"""Best-chi^2 fit of a candidate class to one or more (action, y) observations.

Used by the degeneracy assertion, and later by the E_cf / off-policy control.
Pool-prescan + batched Adam local refinement in a sigmoid re-parameterization
so bounds are enforced automatically.
"""
from __future__ import annotations

from typing import List, Tuple

import torch

from . import forward, latent
from .actions import Action

_EPS = 1e-4


def _param_to_u(theta: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor) -> torch.Tensor:
    x = torch.clamp((theta - lo) / (hi - lo), _EPS, 1.0 - _EPS)
    return torch.log(x / (1.0 - x))


def _u_to_param(u: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor) -> torch.Tensor:
    return lo + (hi - lo) * torch.sigmoid(u)


def _chi2_batch(model: str, theta: torch.Tensor, obs: List[Tuple[Action, torch.Tensor]],
                device, dtype, resolution: float, rel_floor: float,
                noise_model: str) -> torch.Tensor:
    """chi^2 [N] of each candidate against every observation, summed over obs."""
    total = torch.zeros(theta.shape[0], device=device, dtype=dtype)
    for a, y in obs:
        I = forward.intensity(model, theta, a, device=device, dtype=dtype,
                              resolution=resolution)
        var = forward.noise_cov(I, a, rel_floor=rel_floor, noise_model=noise_model)
        total = total + (((y[None, :] - I) ** 2) / var).sum(dim=1)
    return total


def best_chi2_fit(model: str, obs: List[Tuple[Action, torch.Tensor]], *,
                  device=torch.device("cpu"), dtype=torch.float64,
                  resolution: float = 0.05, rel_floor: float = 0.02,
                  noise_model: str = "poisson_gaussian",
                  n_pool: int = 4000, n_starts: int = 16, n_iters: int = 300,
                  lr: float = 0.05, seed: int = 0) -> Tuple[float, torch.Tensor]:
    """Return (best chi^2, best theta [P]) after pool prescan + Adam refinement."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    pool = latent.sample(model, n_pool, gen, device, dtype)
    chi2_pool = _chi2_batch(model, pool, obs, device, dtype, resolution,
                            rel_floor, noise_model)
    top = torch.argsort(chi2_pool)[:n_starts]
    starts = pool[top].clone()                     # [K, P]

    lo, hi = latent.bounds(model, device=device, dtype=dtype)
    u = _param_to_u(starts, lo, hi).detach().clone().requires_grad_(True)
    opt = torch.optim.Adam([u], lr=lr)
    for _ in range(n_iters):
        theta = _u_to_param(u, lo, hi)
        chi2 = _chi2_batch(model, theta, obs, device, dtype, resolution,
                           rel_floor, noise_model)
        loss = chi2.sum()
        opt.zero_grad()
        loss.backward()
        opt.step()

    with torch.no_grad():
        theta = _u_to_param(u, lo, hi)
        chi2 = _chi2_batch(model, theta, obs, device, dtype, resolution,
                           rel_floor, noise_model)
        j = int(torch.argmin(chi2).item())
        return float(chi2[j].item()), theta[j].detach()
