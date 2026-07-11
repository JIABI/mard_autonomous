"""Assay v2 (Rv2 R1): history-contingent scenario where the optimal action is a
function of hidden, per-episode physical parameters that DRIFT unpredictably.

Core adaptivity-forcing mechanism (defeats constant AND first-obs baselines):
  * hidden matching point m_t = shell-matching contrast, drifting over the
    episode at a per-episode-random rate/sign (physically: solvent exchange /
    swelling shifting the contrast-match condition). A constant-contrast policy
    is matched only briefly; a first-obs policy is matched only at t=0 then the
    ridge drifts away. Only a policy that infers m_t from history stays matched.
  * a hidden class transition at a hidden time with an OPPORTUNITY WINDOW: the
    twin is separable only while the transition stage is live; miss it and the
    ambiguity is unrecoverable (feeds missed-transition / false-lock-in).

Grounded in the existing 2-class forward: the true latent is core-shell with a
wide, drifting hidden shell SLD (= m_t in SLD units). Contrast c in [0,1] maps
to solvent SLD; the class-breaking action needs c ~ m_t. The belief pool must
cover the WIDE shell-SLD range (see latent.shell_sld_override), so m_t is
genuinely hidden and must be inferred online.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import torch

from . import latent

# contrast axis c in [0,1] -> solvent SLD
SLD_LO, SLD_HI = 0.0, 6.5


def c_to_sld(c: float) -> float:
    return SLD_LO + float(c) * (SLD_HI - SLD_LO)


def sld_to_c(sld: float) -> float:
    return (float(sld) - SLD_LO) / (SLD_HI - SLD_LO)


@dataclass
class TrajectoryV2:
    steps: List[latent.Latent]
    m_path: List[float]            # per-step matching contrast (normalized c units)
    t_transition: int
    window: int                    # opportunity-window length after t_transition
    initial_class: str
    final_class: str
    seed: int


def generate_trajectory_v2(seed: int, horizon: int, min_dwell: int, *,
                           drift_scale: float = 0.35, window: int = 4,
                           device=torch.device("cpu"), dtype=torch.float64) -> TrajectoryV2:
    """One episode. Hidden: m_0 (wide), drift (random sign/mag), t_transition.
    Shell SLD at step t is set to m_t (in SLD units). Class flips at t_transition
    with Rg preserved; the twin is separable only within `window` steps after."""
    gen = torch.Generator(device="cpu").manual_seed(int(seed))

    # hidden matching point in normalized c-units, wide prior, unpredictable drift
    m0 = float(torch.rand(1, generator=gen))                      # [0,1]
    drift = float((torch.rand(1, generator=gen) * 2 - 1) * drift_scale / horizon)
    m_path = [min(0.98, max(0.02, m0 + drift * t)) for t in range(horizon)]

    lo, hi = min_dwell, horizon - min_dwell
    t_star = int(torch.randint(lo, hi, (1,), generator=gen))
    initial_class = "polydisperse_sphere"
    final_class = "core_shell_sphere"

    # base structural params (radius etc.) drawn once; shell SLD tracks m_t
    r_core = 40.0 + 40.0 * float(torch.rand(1, generator=gen))
    t_shell = 15.0 + 25.0 * float(torch.rand(1, generator=gen))
    sld_core = SLD_LO + (SLD_HI - SLD_LO) * float(torch.rand(1, generator=gen))
    vf = 0.01
    bkg = 0.05

    steps: List[latent.Latent] = []
    for t in range(horizon):
        sld_shell = c_to_sld(m_path[t])          # shell SLD = current matching point
        if t < t_star:
            # pre-transition: polydisperse twin (no shell); r_mean ~ r_core+t_shell
            r_mean = r_core + t_shell
            theta = torch.tensor([r_mean, 0.25, sld_core, vf, bkg], device=device, dtype=dtype)
            steps.append(latent.Latent("polydisperse_sphere",
                                       latent.clamp_to_bounds("polydisperse_sphere", theta)))
        else:
            theta = torch.tensor([r_core, t_shell, sld_core, sld_shell, vf, bkg],
                                 device=device, dtype=dtype)
            steps.append(latent.Latent("core_shell_sphere",
                                       latent.clamp_to_bounds("core_shell_sphere", theta)))

    return TrajectoryV2(steps=steps, m_path=m_path, t_transition=t_star, window=window,
                        initial_class=initial_class, final_class=final_class, seed=int(seed))
