"""Torch-GPU analytic scattering forward model  y = F_a(z) + eps.

This is the sasmodels *fallback* sanctioned by the spec (§3), reimplemented in
torch so the whole candidate population runs batched on the GPU. Every latent
state is a physically valid structure: a core-shell sphere or a polydisperse
uniform sphere, evaluated with standard analytic form factors.

Public API (kept stable so a real-sasmodels backend can be swapped behind it):
  * intensity(model, theta, action, *, device, dtype)      -> I [N, Q]
  * noise_cov(I, action, cfg)                               -> var [.., Q]
  * add_noise(I, action, cfg, generator)                    -> y [.., Q]

Physics validated in tests/test_forward.py against Guinier, Porod and the
sphere form-factor zeros.
"""
from __future__ import annotations

import math
from functools import lru_cache
from typing import Optional

import torch

from . import forward_sasmodels
from .actions import Action

# Selected forward backend. Set once at CLI startup via set_backend(); all
# callsites (belief, oracle, tests, benchmarks) route through this facade so a
# real sasmodels backend can be dropped in without touching them.
_BACKEND = "analytic"
_ALLOWED = ("analytic", "sasmodels")


def set_backend(name: str) -> None:
    global _BACKEND
    if name not in _ALLOWED:
        raise ValueError(f"unknown forward backend {name!r}; want one of {_ALLOWED}")
    _BACKEND = name


def get_backend() -> str:
    return _BACKEND

# Overall intensity is calibrated per model class so a nominal particle gives a
# low-q intensity ~ TARGET_I0; this fixes an otherwise-arbitrary unit prefactor
# and makes the flat `background` param (~1e-2..1) a realistic few-decade floor.
TARGET_I0 = 100.0
# Number of quadrature nodes for the polydispersity size integral.
_PD_NODES = 41


def _sphere_ff_amp(x: torch.Tensor) -> torch.Tensor:
    """f(x) = 3 (sin x - x cos x) / x^3, with the correct x->0 limit of 1."""
    x = torch.clamp(x, min=0.0)
    small = x < 1e-4
    x_safe = torch.where(small, torch.ones_like(x), x)
    f = 3.0 * (torch.sin(x_safe) - x_safe * torch.cos(x_safe)) / (x_safe ** 3)
    # series limit 1 - x^2/10 keeps the derivative sane near 0
    return torch.where(small, 1.0 - x * x / 10.0, f)


def _volume(r: torch.Tensor) -> torch.Tensor:
    return (4.0 / 3.0) * math.pi * r ** 3


@lru_cache(maxsize=8)
def _pd_nodes(device_str: str, dtype_str: str):
    """Fixed standard-normal quadrature nodes/weights for the size integral."""
    device = torch.device(device_str)
    dtype = getattr(torch, dtype_str)
    z = torch.linspace(-3.0, 3.0, _PD_NODES, device=device, dtype=dtype)
    w = torch.exp(-0.5 * z * z)
    w = w / w.sum()
    return z, w


def _raw_core_shell(theta: torch.Tensor, q: torch.Tensor, sld_solvent: float) -> torch.Tensor:
    """Unscaled core-shell intensity, batched. theta cols: see latent.PARAM_SPECS."""
    r_core = theta[:, 0:1]
    t_shell = theta[:, 1:2]
    sld_core = theta[:, 2:3]
    sld_shell = theta[:, 3:4]
    volfrac = theta[:, 4:5]
    r_tot = r_core + t_shell
    v_c = _volume(r_core)
    v_t = _volume(r_tot)
    qc = q[None, :] * r_core
    qt = q[None, :] * r_tot
    amp = (sld_core - sld_shell) * v_c * _sphere_ff_amp(qc) \
        + (sld_shell - sld_solvent) * v_t * _sphere_ff_amp(qt)
    n_p = volfrac / v_t
    # (1e-6)^2 folds the SLD unit (1e-6 A^-2) into physical intensity.
    return n_p * amp ** 2 * 1e-12


def _raw_polydisperse(theta: torch.Tensor, q: torch.Tensor, sld_solvent: float) -> torch.Tensor:
    """Unscaled polydisperse-sphere intensity, batched over N and integrated over size."""
    r_mean = theta[:, 0:1]
    pd = theta[:, 1:2]
    sld_sphere = theta[:, 2:3]
    volfrac = theta[:, 3:4]
    z, w = _pd_nodes(str(q.device), str(q.dtype).split(".")[-1])  # z,w [K]
    # R nodes [N, K], clamp positive
    r_nodes = torch.clamp(r_mean + pd * r_mean * z[None, :], min=1.0)   # [N,K]
    v_nodes = _volume(r_nodes)                                          # [N,K]
    qr = q[None, None, :] * r_nodes[:, :, None]                         # [N,K,Q]
    f = _sphere_ff_amp(qr)                                              # [N,K,Q]
    ww = w[None, :, None]                                               # [1,K,1]
    num = (ww * (v_nodes[:, :, None] ** 2) * f ** 2).sum(dim=1)         # [N,Q]
    vol_norm = (w[None, :] * v_nodes).sum(dim=1, keepdim=True)          # [N,1]
    d_rho = (sld_sphere - sld_solvent)
    return volfrac * (d_rho ** 2) * num / torch.clamp(vol_norm, min=1e-12) * 1e-12


_RAW = {
    "core_shell_sphere": _raw_core_shell,
    "polydisperse_sphere": _raw_polydisperse,
}

_SCALE_CACHE: dict = {}


def _nominal_theta(model: str, device, dtype) -> torch.Tensor:
    from .latent import PARAM_SPECS
    mids = []
    for s in PARAM_SPECS[model]:
        if s.log:
            mids.append(math.exp(0.5 * (math.log(s.lo) + math.log(s.hi))))
        else:
            mids.append(0.5 * (s.lo + s.hi))
    return torch.tensor(mids, device=device, dtype=dtype)[None, :]


def _scale(model: str, device, dtype) -> float:
    key = (model, device.type, str(dtype))
    if key not in _SCALE_CACHE:
        theta = _nominal_theta(model, device, dtype)
        q = torch.tensor([3e-3], device=device, dtype=dtype)  # low-q reference
        raw = _RAW[model](theta, q, sld_solvent=0.0).item()
        _SCALE_CACHE[key] = TARGET_I0 / max(raw, 1e-30)
    return _SCALE_CACHE[key]


def _resolution_matrix(q: torch.Tensor, frac: float) -> torch.Tensor:
    """Gaussian q-resolution smearing matrix W [Q,Q]; row-normalized."""
    sigma = frac * q                                    # [Q]
    dq = q[None, :] - q[:, None]                        # [Q,Q]
    w = torch.exp(-0.5 * (dq / sigma[:, None]) ** 2)
    return w / w.sum(dim=1, keepdim=True)


def intensity(model: str, theta: torch.Tensor, action: Action, *,
              device=None, dtype=torch.float64, resolution: float = 0.05,
              background: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Scaled, resolution-smeared intensity I [N, Q] for a batch of candidates.

    `background` (flat incoherent floor) is taken from theta's last column unless
    overridden. theta is expected on `device`/`dtype`.
    """
    if _BACKEND == "sasmodels":
        return forward_sasmodels.intensity(model, theta, action, device=device,
                                           dtype=dtype, resolution=resolution,
                                           background=background)
    theta = theta.to(device=device, dtype=dtype)
    q = action.q_grid(device=device, dtype=dtype)
    raw = _RAW[model](theta, q, sld_solvent=action.contrast_sld)        # [N,Q]
    scaled = _scale(model, device, dtype) * raw
    if resolution and resolution > 0:
        w = _resolution_matrix(q, resolution)
        scaled = scaled @ w.T
    if background is None:
        background = theta[:, -1:]                                      # last col
    return scaled + background


def noise_cov(I: torch.Tensor, action: Action, rel_floor: float = 0.02,
              noise_model: str = "poisson_gaussian") -> torch.Tensor:
    if _BACKEND == "sasmodels":
        return forward_sasmodels.noise_cov(I, action, rel_floor, noise_model)
    """Per-point measurement variance. Longer counting_time -> lower noise.

    poisson_gaussian: var = I / t_count + (rel_floor * I)^2   (counting statistics
    plus a relative systematic floor). `bounded`/set-membership regime returns the
    same variance to be interpreted as a half-width^2 by the caller's certificate.
    """
    t = float(action.counting_time)
    var = I / t + (rel_floor * I) ** 2
    if noise_model == "gaussian":
        # constant (counting-time-scaled) variance from the median level
        med = I.median()
        var = torch.full_like(I, (med / t + (rel_floor * med) ** 2).item())
    return torch.clamp(var, min=1e-12)


def add_noise(I: torch.Tensor, action: Action, generator: torch.Generator,
              rel_floor: float = 0.02, noise_model: str = "poisson_gaussian") -> torch.Tensor:
    if _BACKEND == "sasmodels":
        return forward_sasmodels.add_noise(I, action, generator, rel_floor, noise_model)
    var = noise_cov(I, action, rel_floor=rel_floor, noise_model=noise_model)
    # generate on the generator's device (CPU) for determinism + MPS-compat, then move
    eps = torch.randn(I.shape, generator=generator, dtype=torch.float64).to(
        device=I.device, dtype=I.dtype)
    return I + eps * torch.sqrt(var)
