"""Latent dynamics g: a short evolving trajectory (spec §4.1, Phase B B1).

Avrami-style two-phase nucleation-growth. Physically-motivated interpretation:
  * pre-transition (nucleation regime):  polydisperse_sphere; one size
    parameter (r_mean) grows linearly per step at `drift_rate` — the "growth"
    phase before a stable shell nucleates.
  * hidden transition at step t*  in  [min_dwell, H - min_dwell]:
      class flip polydisperse_sphere -> core_shell_sphere with Rg approximately
      preserved (a shell of comparable outer radius nucleates around the
      existing scatterer). Rg preservation makes this trap-inducing: a
      Guinier-only predictive model does not see the transition; only the
      contrast-sensitivity / oscillation content does.
  * post-transition (growth regime):  core_shell_sphere, drift continues.

Minimum-dwell A2 (config knob) is enforced both before and after the transition
so both regimes are observable. The transition time is uniform on the allowed
window — a full Avrami CDF F(t) = 1 - exp(-(k t)^n) is available as a config
extension but adds nothing for Phase-B falsification (the mechanism, not the
transition-time distribution, is what matters).

Deterministic given (seed, initial condition). Produces a list of Latent, one
per step.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import torch

from . import latent


@dataclass
class Trajectory:
    steps: List[latent.Latent]              # length H
    t_transition: int                       # hidden transition step
    initial_class: str
    final_class: str
    seed: int


def _rg_of(z: latent.Latent) -> float:
    """Rough Rg used to match pre/post particles across the hidden transition."""
    theta = z.theta
    if z.model == "core_shell_sphere":
        r_eff = float(theta[0] + theta[1])
    else:
        r_eff = float(theta[0])
    return (3.0 / 5.0) ** 0.5 * r_eff


def _random_initial(model: str, generator: torch.Generator,
                    device, dtype) -> latent.Latent:
    theta = latent.sample(model, 1, generator, device, dtype)[0]
    return latent.Latent(model, theta)


def _match_rg(new_model: str, rg_target: float, template: latent.Latent,
              generator: torch.Generator, device, dtype) -> latent.Latent:
    """Sample a `new_model` state whose Rg matches `rg_target`, borrowing
    volfrac/background/SLD from the pre-transition template for continuity."""
    r_eff = rg_target * (5.0 / 3.0) ** 0.5
    if new_model == "core_shell_sphere":
        # r_eff = r_core + t_shell; split ~ 70/30 by default
        r_core = 0.72 * r_eff
        t_shell = 0.28 * r_eff
        # borrow core contrast from template; shell SLD is pinned into the
        # tightened band ~1.0 (lever F) so the shell-matching contrast in the
        # action grid is the discriminating action for this particle.
        if template.model == "core_shell_sphere":
            sld_c, sld_s = float(template.theta[2]), float(template.theta[3])
        else:
            sld_c, sld_s = float(template.theta[2]) + 1.5, 1.0
        vf = float(template.theta[-2])
        bkg = float(template.theta[-1])
        theta = torch.tensor([r_core, t_shell, sld_c, sld_s, vf, bkg],
                             device=device, dtype=dtype)
    elif new_model == "polydisperse_sphere":
        r_mean = r_eff
        pd = 0.25
        if template.model == "polydisperse_sphere":
            sld = float(template.theta[2])
        else:
            # volume-weighted average of core+shell SLDs is a fair carryover
            sld = 0.5 * (float(template.theta[2]) + float(template.theta[3]))
        vf = float(template.theta[-2])
        bkg = float(template.theta[-1])
        theta = torch.tensor([r_mean, pd, sld, vf, bkg], device=device, dtype=dtype)
    else:
        raise ValueError(new_model)
    theta = latent.clamp_to_bounds(new_model, theta)
    return latent.Latent(new_model, theta)


def _apply_drift(z: latent.Latent, drift_rate: float) -> latent.Latent:
    """Slow drift on the first (size-like) parameter. Clamped to bounds."""
    theta = z.theta.clone()
    theta[0] = theta[0] + drift_rate
    theta = latent.clamp_to_bounds(z.model, theta)
    return latent.Latent(z.model, theta)


def generate_trajectory(seed: int, horizon: int, min_dwell: int, *,
                        initial_class: Optional[str] = None,
                        drift_rate: float = 0.5, device=torch.device("cpu"),
                        dtype=torch.float64) -> Trajectory:
    """Build a length-`horizon` trajectory with exactly one hidden transition."""
    assert horizon >= 2 * min_dwell + 1, \
        f"horizon={horizon} must be >= 2*min_dwell+1 = {2*min_dwell+1}"
    gen = torch.Generator(device="cpu").manual_seed(int(seed))

    if initial_class is None:
        # Avrami-like default: nucleation-then-shell -> start polydisperse.
        initial_class = "polydisperse_sphere"
    other = [m for m in latent.MODEL_CLASSES if m != initial_class][0]

    z0 = _random_initial(initial_class, gen, device, dtype)
    # place the transition uniformly in the allowed window
    lo, hi = min_dwell, horizon - min_dwell
    t_star = int(torch.randint(lo, hi, (1,), generator=gen))

    # pre-transition drift
    steps: List[latent.Latent] = [z0]
    for _ in range(1, t_star):
        steps.append(_apply_drift(steps[-1], drift_rate))
    # hidden class flip, Rg-matched, at t*
    z_after = _match_rg(other, _rg_of(steps[-1]), steps[-1], gen, device, dtype)
    steps.append(z_after)
    # post-transition drift
    for _ in range(t_star + 1, horizon):
        steps.append(_apply_drift(steps[-1], drift_rate))

    return Trajectory(steps=steps, t_transition=t_star,
                      initial_class=initial_class, final_class=other, seed=int(seed))
