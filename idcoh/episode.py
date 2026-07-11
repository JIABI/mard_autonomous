"""Closed-loop episode primitive (spec Phase B).

Owns exactly one thing: given a Trajectory, a controller, a descriptor callable
(oracle or learned), and a candidate action set, run the episode and return an
`Episode` with everything downstream needs — per-step descriptor, decision,
noise draw, and a lightweight snapshot of the belief's posterior mode class per
step (needed for metrics.budget_to_identifiability).

Kept small and framework-agnostic: the descriptor is a callable belief -> s so
the same primitive is used by the oracle path (`I[b]`) and by Phase C's learned
`Phi_theta(D_t)`. Deterministic given (trajectory.seed, generator).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional

import torch

from . import belief as B
from . import dynamics as Dy
from . import forward, latent, oracle
from .actions import Action
from .controller import Decision


DescriptorFn = Callable[[B.Belief], torch.Tensor]


@dataclass
class EpisodeStep:
    t: int
    true_class: str
    true_theta: torch.Tensor
    descriptor: torch.Tensor
    decision: Decision
    y: torch.Tensor
    remaining_budget: float
    posterior_mode_class: str      # cached at step time so metrics don't re-scan


@dataclass
class Episode:
    seed: int
    trajectory: Dy.Trajectory
    steps: List[EpisodeStep] = field(default_factory=list)
    truncated_by_budget: bool = False
    stopped_by_controller: bool = False
    final_belief_mode_class: Optional[str] = None
    total_cost: float = 0.0

    def executed_actions(self) -> List[Action]:
        return [s.decision.action for s in self.steps]


def _mode_class(bel: B.Belief) -> str:
    logws = {m: (-0.5 * bel.chi2[m]).max().item() for m in latent.MODEL_CLASSES}
    return max(logws, key=logws.get)


def oracle_descriptor(actions: List[Action], tau_n_sigma: float = 3.0,
                      min_consistent: int = 40) -> DescriptorFn:
    """s_t* = I[b_t] descriptor readout (spec §4.4)."""
    def _fn(bel: B.Belief) -> torch.Tensor:
        iface = oracle.compute_interface(bel, actions, tau_n_sigma=tau_n_sigma,
                                         min_consistent=min_consistent)
        return iface.descriptor()
    return _fn


def run_episode(trajectory: Dy.Trajectory, controller, describe: DescriptorFn,
                actions: List[Action], *, n_per_class: int,
                generator: torch.Generator, device, dtype,
                resolution: float = 0.05, rel_floor: float = 0.02,
                noise_model: str = "poisson_gaussian",
                belief_decay: float = 1.0) -> Episode:
    """Run one closed-loop episode. `belief_decay < 1` softly forgets old chi^2
    accumulation to handle non-stationary z after the hidden transition."""
    controller.reset()
    bel = B.Belief.from_prior(n_per_class, generator, device, dtype,
                              resolution=resolution, rel_floor=rel_floor,
                              noise_model=noise_model)
    out = Episode(seed=trajectory.seed, trajectory=trajectory)

    for t, z in enumerate(trajectory.steps):
        s = describe(bel)
        remaining = controller.budget - controller.spent
        dec = controller.decide(s, remaining)
        if dec is None:
            out.truncated_by_budget = True
            break
        if dec.is_stop:
            out.stopped_by_controller = True
            break

        I_true = forward.intensity(z.model, z.theta[None, :], dec.action,
                                   device=device, dtype=dtype, resolution=resolution)[0]
        y = forward.add_noise(I_true, dec.action, generator,
                              rel_floor=rel_floor, noise_model=noise_model)
        bel.apply_decay(belief_decay)
        bel.update(dec.action, y)
        out.steps.append(EpisodeStep(
            t=t, true_class=z.model, true_theta=z.theta.detach(),
            descriptor=s.detach(), decision=dec, y=y.detach(),
            remaining_budget=remaining, posterior_mode_class=_mode_class(bel),
        ))
        controller.commit(dec)
        out.total_cost += float(dec.action.cost())

    out.final_belief_mode_class = _mode_class(bel)
    return out
