"""Latent state z = (M, theta).

M in {core_shell_sphere, polydisperse_sphere} — the ONE degeneracy pair for
Stage-1, kept extensible. theta = the physical parameters for that class.

Units: lengths in Angstrom, q in 1/Angstrom, SLD in 1e-6 Angstrom^-2 (standard
SANS convention). The solvent SLD is NOT part of theta — it is set by the
*action* (contrast variation), see mrad/actions.py.

All parameter tensors are laid out as [N, P] so a whole candidate population can
be pushed through the forward model in one batched GPU call.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch

# Model-class registry. Order of `params` fixes the column order in theta [N, P].
MODEL_CLASSES: List[str] = ["core_shell_sphere", "polydisperse_sphere"]
MODEL_INDEX: Dict[str, int] = {m: i for i, m in enumerate(MODEL_CLASSES)}


@dataclass(frozen=True)
class ParamSpec:
    name: str
    lo: float
    hi: float
    log: bool = False  # sample/search in log-space when True


# Physically reasonable ranges for a nano-scale SANS problem.
PARAM_SPECS: Dict[str, List[ParamSpec]] = {
    "core_shell_sphere": [
        ParamSpec("r_core", 20.0, 120.0),      # A
        ParamSpec("t_shell", 10.0, 60.0),      # A
        ParamSpec("sld_core", -0.5, 6.0),      # 1e-6 A^-2  (broad: particle still scatters)
        # C0.1 lever F: tighten the shell-SLD band around ~1.0 so the
        # shell-matching contrast (solvent SLD = 1.0, present in the action grid)
        # is the localized discriminating action. This does NOT make the classes
        # globally more separable — at non-matched contrast the whole particle
        # scatters and the Guinier degeneracy is intact — it only concentrates
        # the degeneracy's action-contrast onto one action. (was [-0.5, 6.0])
        ParamSpec("sld_shell", 0.5, 1.5),      # 1e-6 A^-2  (matched by contrast=1.0)
        ParamSpec("volfrac", 0.001, 0.05, log=True),
        ParamSpec("background", 0.02, 2.0, log=True),  # flat floor, ~TARGET_I0 units
    ],
    "polydisperse_sphere": [
        ParamSpec("r_mean", 20.0, 160.0),      # A
        # pd_min > 0 keeps the class genuinely non-nested with core_shell_sphere;
        # otherwise pd->0 makes polydisperse a superset of monodisperse spheres
        # and shell-matched core-shell data can be mimicked -> degeneracy destroyed.
        ParamSpec("pd", 0.15, 0.45),           # sigma/R_mean
        ParamSpec("sld_sphere", -0.5, 6.0),    # 1e-6 A^-2
        ParamSpec("volfrac", 0.001, 0.05, log=True),
        ParamSpec("background", 0.02, 2.0, log=True),  # flat floor, ~TARGET_I0 units
    ],
}


def param_names(model: str) -> List[str]:
    return [p.name for p in PARAM_SPECS[model]]


import contextlib as _contextlib


@_contextlib.contextmanager
def shell_sld_override(lo: float, hi: float):
    """Temporarily widen the core-shell shell-SLD prior (revision: the hidden
    matching point m must span a WIDE range). Restores on exit so v1 stays
    intact. All machinery (belief pool, oracle, forward) reads PARAM_SPECS, so
    this one override widens the hidden m everywhere consistently."""
    spec = PARAM_SPECS["core_shell_sphere"]
    idx = [i for i, s in enumerate(spec) if s.name == "sld_shell"][0]
    old = spec[idx]
    spec[idx] = ParamSpec("sld_shell", lo, hi, log=old.log)
    try:
        yield
    finally:
        spec[idx] = old


def n_params(model: str) -> int:
    return len(PARAM_SPECS[model])


def bounds(model: str, device=None, dtype=torch.float64) -> Tuple[torch.Tensor, torch.Tensor]:
    specs = PARAM_SPECS[model]
    lo = torch.tensor([s.lo for s in specs], device=device, dtype=dtype)
    hi = torch.tensor([s.hi for s in specs], device=device, dtype=dtype)
    return lo, hi


def sample(model: str, n: int, generator: torch.Generator, device=None,
           dtype=torch.float64) -> torch.Tensor:
    """Uniform sample of theta [n, P] respecting per-param log/linear scaling."""
    specs = PARAM_SPECS[model]
    # Draw on the generator's device (CPU for determinism/MPS-compat), move later.
    u = torch.rand(n, len(specs), generator=generator, dtype=torch.float64)
    cols = []
    for j, s in enumerate(specs):
        if s.log:
            lo, hi = torch.log(torch.tensor(s.lo)), torch.log(torch.tensor(s.hi))
            cols.append(torch.exp(lo + (hi - lo) * u[:, j]))
        else:
            cols.append(s.lo + (s.hi - s.lo) * u[:, j])
    return torch.stack(cols, dim=1).to(device=device, dtype=dtype)


def clamp_to_bounds(model: str, theta: torch.Tensor) -> torch.Tensor:
    lo, hi = bounds(model, device=theta.device, dtype=theta.dtype)
    return torch.maximum(torch.minimum(theta, hi), lo)


@dataclass
class Latent:
    """A single ground-truth latent state used by the simulator."""
    model: str
    theta: torch.Tensor  # [P]

    @property
    def m_index(self) -> int:
        return MODEL_INDEX[self.model]

    def as_dict(self) -> dict:
        names = param_names(self.model)
        vals = self.theta.detach().cpu().tolist()
        return {"model": self.model, **dict(zip(names, vals))}
