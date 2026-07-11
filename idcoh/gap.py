"""Coherence gap G (spec Phase B).

Paired rollouts: two episodes SHARING (trajectory seed, IC, noise realizations)
but differing in the descriptor consumed by the fixed controller. The oracle
side consumes s^{id,*}_t = I[b_t]; the model side consumes hat_s^{id}_t
(learned in Phase C; Phase B uses oracle-vs-oracle as a G=0 sanity check).

Per-step:
    e_t          = ||hat_s^{id}_t - s^{id,*}_t||_pi(s^{id,*}_t)
    dec_affect_t = 1[ decision from hat_s differs from decision from s* ]

G = sum_t  e_t * dec_affect_t.       (spec §5)

Trajectory divergence d_dec: number of steps where the two rollouts picked
different actions, false-lock-in flag on the model side, missed-transition
timing, excess budget used vs oracle.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Tuple

import torch

from . import episode as E
from . import metrics
from . import seminorm
from .actions import Action


@dataclass
class Gap:
    G: float
    per_step_e: List[float] = field(default_factory=list)
    decision_affecting: List[bool] = field(default_factory=list)
    n_decisions_diff: int = 0
    excess_budget: float = 0.0
    false_lock_in_model: bool = False
    missed_transition_model: bool = False
    steps_compared: int = 0


DescribeFactory = Callable[[], E.DescriptorFn]
ControllerFactory = Callable[[], object]


def paired_rollout(trajectory, controller_factory: ControllerFactory,
                   model_describe: E.DescriptorFn, oracle_describe: E.DescriptorFn,
                   actions: List[Action], *, n_per_class: int,
                   seed_split: int, device, dtype,
                   resolution: float = 0.05, rel_floor: float = 0.02,
                   noise_model: str = "poisson_gaussian",
                   belief_decay: float = 1.0) -> Tuple[E.Episode, E.Episode]:
    """Run two closed-loop episodes on the SAME trajectory with independent
    generators seeded identically — the noise draws and belief-pool draws
    match at each step, so any divergence between the episodes is
    attributable to the descriptor, not to sampling."""
    gen_m = torch.Generator(device="cpu").manual_seed(seed_split)
    gen_o = torch.Generator(device="cpu").manual_seed(seed_split)
    ctrl_m = controller_factory()
    ctrl_o = controller_factory()
    ep_m = E.run_episode(trajectory, ctrl_m, model_describe, actions,
                         n_per_class=n_per_class, generator=gen_m,
                         device=device, dtype=dtype, resolution=resolution,
                         rel_floor=rel_floor, noise_model=noise_model,
                         belief_decay=belief_decay)
    ep_o = E.run_episode(trajectory, ctrl_o, oracle_describe, actions,
                         n_per_class=n_per_class, generator=gen_o,
                         device=device, dtype=dtype, resolution=resolution,
                         rel_floor=rel_floor, noise_model=noise_model,
                         belief_decay=belief_decay)
    return ep_m, ep_o


def coherence_gap(model_ep: E.Episode, oracle_ep: E.Episode,
                  controller_prototype) -> Gap:
    """Compute G on aligned steps of the two episodes. Steps that only exist
    on one side (asymmetric truncation/stop) are counted as fully
    decision-affecting with e_t = pushforward of the oracle descriptor against
    its own zero-perturbation is 0 -> we conservatively skip them for e but
    still record them in n_decisions_diff."""
    gap = Gap(G=0.0)
    n = min(len(model_ep.steps), len(oracle_ep.steps))
    gap.steps_compared = n
    for i in range(n):
        m = model_ep.steps[i]
        o = oracle_ep.steps[i]
        e = seminorm.pushforward_seminorm(controller_prototype,
                                          o.descriptor,
                                          m.descriptor - o.descriptor,
                                          remaining=o.remaining_budget)
        da = m.decision.action_index != o.decision.action_index \
            or m.decision.is_stop != o.decision.is_stop
        gap.per_step_e.append(float(e))
        gap.decision_affecting.append(bool(da))
        if da:
            gap.G += e
            gap.n_decisions_diff += 1
    gap.n_decisions_diff += abs(len(model_ep.steps) - len(oracle_ep.steps))
    gap.excess_budget = float(model_ep.total_cost - oracle_ep.total_cost)
    gap.false_lock_in_model = metrics.false_lock_in(model_ep)
    gap.missed_transition_model = metrics.missed_transition(model_ep)
    return gap
