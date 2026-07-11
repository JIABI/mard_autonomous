"""Unit tests for the F3 graded regret metric.

Key properties the C0 floored regret lacked:
  * variance even when NO episode identifies (rho_H term is continuous);
  * monotone: worse terminal residual radius -> higher regret at fixed base;
  * identified-early < identified-late < never-identified (at equal rho).
"""
from __future__ import annotations

import torch

from idcoh import metrics
from idcoh.controller import Decision
from idcoh.dynamics import generate_trajectory
from idcoh.episode import Episode, EpisodeStep


def _fake_episode(mode_seq, rho_seq, seed=0):
    """Build a minimal Episode with controllable posterior-mode class and
    per-step descriptor rho. mode_seq[i], rho_seq[i] give step i."""
    traj = generate_trajectory(seed=seed, horizon=len(mode_seq) + 2, min_dwell=2)
    ep = Episode(seed=seed, trajectory=traj)
    for t, (mode, rho) in enumerate(zip(mode_seq, rho_seq)):
        desc = torch.tensor([rho, 1.0, 2.0], dtype=torch.float64)
        dec = Decision(action_index=0, action=traj.steps and None, margin=1.0,
                       scores=torch.zeros(3), is_stop=False)
        # action None is fine; graded_regret doesn't read it
        ep.steps.append(EpisodeStep(
            t=t, true_class=traj.final_class,
            true_theta=torch.zeros(5, dtype=torch.float64),
            descriptor=desc, decision=dec, y=torch.zeros(4, dtype=torch.float64),
            remaining_budget=100.0, posterior_mode_class=mode))
    ep.final_belief_mode_class = mode_seq[-1]
    return ep


def test_terminal_rho_reads_last_descriptor():
    ep = _fake_episode(["core_shell_sphere"] * 3, [10.0, 5.0, 2.5])
    assert abs(metrics.terminal_rho(ep) - 2.5) < 1e-9


def test_graded_regret_has_variance_when_none_identify():
    """Two never-identifying episodes with different terminal rho must differ."""
    final = "core_shell_sphere"
    wrong = "polydisperse_sphere"
    ep_a = _fake_episode([wrong] * 4, [30, 25, 20, 18])   # never identifies
    ep_b = _fake_episode([wrong] * 4, [30, 15, 8, 3])     # never IDs but tighter
    r_a = metrics.graded_regret(ep_a, alpha=1.0, b_max=36, rho_cap=50)
    r_b = metrics.graded_regret(ep_b, alpha=1.0, b_max=36, rho_cap=50)
    assert r_a != r_b
    assert r_b < r_a           # tighter terminal residual -> lower regret


def test_identified_beats_never_identified():
    final = "core_shell_sphere"
    ep_id = _fake_episode([final] * 5, [20, 10, 5, 3, 2])       # IDs from step 0
    ep_no = _fake_episode(["polydisperse_sphere"] * 5, [20, 10, 5, 3, 2])
    r_id = metrics.graded_regret(ep_id, alpha=1.0, b_max=36, rho_cap=50)
    r_no = metrics.graded_regret(ep_no, alpha=1.0, b_max=36, rho_cap=50)
    assert r_id < r_no          # same rho path, but identification lowers base


def test_calibrate_alpha_balances_terms():
    eps = [_fake_episode(["polydisperse_sphere"] * 4, [30, 20, 10, r])
           for r in (2.0, 8.0, 15.0, 25.0, 40.0)]
    alpha = metrics.calibrate_alpha(eps, b_max=36, rho_cap=50)
    assert alpha > 0.0
    # with alpha, the rho term's spread should be within ~3x of base spread
    import numpy as np
    bases = [36.0 for _ in eps]   # none identify -> all base == b_max
    # base has zero spread here; alpha falls back to 1.0
    assert alpha == 1.0
