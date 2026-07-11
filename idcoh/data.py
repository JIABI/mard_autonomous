"""Training data for Phase C0: simulator episodes under a behavior mixture.

Fixed and logged:
  * 50% episodes with random-action behavior policy;
  * 50% episodes with oracle-controller (I[b]) traces.
Each episode -> (padded (a,y) history, per-step true (z, M)) records.

The behavior mixture is a config knob; the CHOICE — 50/50 random+oracle — is
fixed here so it is logged with every C0 run.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import List

import torch

from . import actions as A
from . import belief as B
from . import controller as Ctrl
from . import dynamics as Dy
from . import episode as Ep
from . import forward, latent
from .actions import Action


@dataclass
class EpisodeRecord:
    seed: int
    initial_class: str
    final_class: str
    t_transition: int
    actions_taken: List[Action]
    ys: List[torch.Tensor]
    zs_true: List[torch.Tensor]      # per step
    classes_true: List[str]          # per step
    behavior: str                    # "random" | "oracle"


def _random_action_controller(action_grid, budget, rng: random.Random):
    """A KappaGreedyController with random scoring — same feasibility/STOP
    semantics but chooses uniformly among feasible actions. Uses the same
    Controller API so run_episode is unchanged."""

    class _Random:
        NAME = "random"

        def __init__(self):
            self.actions = action_grid
            self.budget = float(budget)
            self.rho_stop = 0.0
            self.spent = 0.0

        def scores(self, s, remaining=None):
            return torch.zeros(len(self.actions))

        def decide(self, s, remaining=None):
            if remaining is None:
                remaining = self.budget - self.spent
            feas = [i for i, a in enumerate(self.actions) if a.cost() <= remaining]
            if not feas:
                return None
            i = rng.choice(feas)
            return Ctrl.Decision(action_index=i, action=self.actions[i],
                                 margin=0.0, scores=torch.zeros(len(self.actions)),
                                 is_stop=False)

        def commit(self, dec):
            if not dec.is_stop:
                self.spent += float(dec.action.cost())

        def reset(self):
            self.spent = 0.0

        def pushforward_seminorm(self, s, ds, remaining=None):
            return 0.0

    return _Random()


def generate_episode(seed: int, behavior: str, action_grid: List[Action], *,
                     horizon: int, min_dwell: int, budget: float,
                     n_per_class: int, device, dtype,
                     tau_n_sigma: float, min_consistent: int,
                     resolution: float, rel_floor: float, noise_model: str,
                     belief_decay: float) -> EpisodeRecord:
    """Simulate one training episode and record everything."""
    traj = Dy.generate_trajectory(seed=seed, horizon=horizon, min_dwell=min_dwell,
                                  device=device, dtype=dtype)
    gen = torch.Generator(device="cpu").manual_seed(10 * seed + 1)
    if behavior == "random":
        ctrl = _random_action_controller(action_grid, budget,
                                         random.Random(20 * seed + 5))
    elif behavior == "oracle":
        ctrl = Ctrl.KappaGreedyController(action_grid, budget, rho_stop=0.0,
                                          device=device, dtype=dtype)
    else:
        raise ValueError(behavior)
    describe = Ep.oracle_descriptor(action_grid, tau_n_sigma=tau_n_sigma,
                                    min_consistent=min_consistent)
    ep = Ep.run_episode(traj, ctrl, describe, action_grid,
                        n_per_class=n_per_class, generator=gen,
                        device=device, dtype=dtype, resolution=resolution,
                        rel_floor=rel_floor, noise_model=noise_model,
                        belief_decay=belief_decay)
    return EpisodeRecord(
        seed=seed, initial_class=traj.initial_class, final_class=traj.final_class,
        t_transition=traj.t_transition,
        actions_taken=[s.decision.action for s in ep.steps],
        ys=[s.y for s in ep.steps],
        zs_true=[s.true_theta for s in ep.steps],
        classes_true=[s.true_class for s in ep.steps],
        behavior=behavior,
    )


def generate_dataset(n_episodes: int, action_grid, *, mixture: dict,
                     n_jobs: int = 1, seed_offset: int = 0, **kw
                     ) -> List[EpisodeRecord]:
    """`mixture` = {"random": p_r, "oracle": p_o}; p_r + p_o = 1.

    Data generation is embarrassingly parallel (each episode is independent);
    `n_jobs > 1` fans out over processes with joblib (F1 requirement — serial
    gen at ~5 s/episode would blow the budget at 2000 episodes)."""
    p_r = float(mixture.get("random", 0.5))
    p_o = float(mixture.get("oracle", 0.5))
    assert abs(p_r + p_o - 1.0) < 1e-6
    behaviors = ["random" if i < int(p_r * n_episodes) else "oracle"
                 for i in range(n_episodes)]
    seeds = [seed_offset + i for i in range(n_episodes)]

    if n_jobs == 1:
        return [generate_episode(seed=s, behavior=b, action_grid=action_grid, **kw)
                for s, b in zip(seeds, behaviors)]

    from joblib import Parallel, delayed
    return list(Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(generate_episode)(seed=s, behavior=b, action_grid=action_grid, **kw)
        for s, b in zip(seeds, behaviors)))
