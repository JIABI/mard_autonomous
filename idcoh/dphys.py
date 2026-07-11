"""Explicitly PHYSICAL distance D_phys between latent states (spec §4.4).

NOT a latent-L2. Each state is mapped to a small vector of real-space /
structural descriptors, and D_phys is a scale-normalized distance in that space
plus a model-class-mismatch term. This is what the witness search maximizes, so
it must reward *physically meaningful* separation (size, internal contrast,
polydispersity), not raw parameter differences.

Descriptor vector (common to both classes):
  0 R_eff          overall radius (A)
  1 Rg             radius of gyration (A), sphere approx sqrt(3/5) R
  2 internal_ctr   |sld_core - sld_shell| (0 for a uniform sphere) -> shape marker
  3 pd             polydispersity sigma/R (0 for monodisperse core-shell)
  4 log_volfrac    log volume fraction
  5 invariant      Porod invariant proxy  volfrac * <Δρ^2> * V   (contrast-ref=0)
"""
from __future__ import annotations

import math
from typing import Tuple

import torch

from .forward import _volume

# Typical scales used to normalize each descriptor to ~O(1) before distancing.
_FEAT_SCALE = torch.tensor([100.0, 80.0, 3.0, 0.25, 2.0, 5.0e5])
_CLASS_PENALTY = 1.5  # added (in normalized units) when model classes differ

_SLD_REF = 0.0  # reference solvent SLD for the contrast-based invariant


def features(model: str, theta: torch.Tensor) -> torch.Tensor:
    """Map theta [N,P] -> descriptor vector [N,6] for the given model class."""
    dev, dt = theta.device, theta.dtype
    n = theta.shape[0]
    if model == "core_shell_sphere":
        r_core, t_shell = theta[:, 0], theta[:, 1]
        sld_core, sld_shell, volfrac = theta[:, 2], theta[:, 3], theta[:, 4]
        r_eff = r_core + t_shell
        rg = math.sqrt(3.0 / 5.0) * r_eff
        internal = (sld_core - sld_shell).abs()
        pd = torch.zeros(n, device=dev, dtype=dt)
        v = _volume(r_eff)
        # volume-averaged squared contrast of the two-region particle vs ref
        vc = _volume(r_core)
        d2 = (vc * (sld_core - _SLD_REF) ** 2 + (v - vc) * (sld_shell - _SLD_REF) ** 2) / v
        invariant = volfrac * d2 * v
    elif model == "polydisperse_sphere":
        r_mean, pd = theta[:, 0], theta[:, 1]
        sld_sphere, volfrac = theta[:, 2], theta[:, 3]
        r_eff = r_mean
        rg = math.sqrt(3.0 / 5.0) * r_eff
        internal = torch.zeros(n, device=dev, dtype=dt)
        v = _volume(r_eff)
        invariant = volfrac * (sld_sphere - _SLD_REF) ** 2 * v
    else:
        raise ValueError(f"unknown model {model}")
    log_vf = torch.log(torch.clamp(volfrac, min=1e-6))
    return torch.stack([r_eff, rg, internal, pd, log_vf, invariant], dim=1)


def d_phys_pairwise(model_a: str, feat_a: torch.Tensor,
                    model_b: str, feat_b: torch.Tensor) -> torch.Tensor:
    """Pairwise D_phys between two feature sets [Na,6] x [Nb,6] -> [Na,Nb]."""
    scale = _FEAT_SCALE.to(device=feat_a.device, dtype=feat_a.dtype)
    a = feat_a / scale
    b = feat_b / scale
    d2 = torch.cdist(a, b, p=2) ** 2
    if model_a != model_b:
        d2 = d2 + _CLASS_PENALTY ** 2
    return torch.sqrt(torch.clamp(d2, min=0.0))


def d_phys(model_a: str, theta_a: torch.Tensor,
           model_b: str, theta_b: torch.Tensor) -> torch.Tensor:
    """Convenience scalar/vector D_phys for aligned batches [N,P] -> [N]."""
    fa = features(model_a, theta_a)
    fb = features(model_b, theta_b)
    scale = _FEAT_SCALE.to(device=fa.device, dtype=fa.dtype)
    d2 = (((fa - fb) / scale) ** 2).sum(dim=1)
    if model_a != model_b:
        d2 = d2 + _CLASS_PENALTY ** 2
    return torch.sqrt(torch.clamp(d2, min=0.0))
