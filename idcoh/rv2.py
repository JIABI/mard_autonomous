"""Rv2 continuous-contrast interface field + episode runner (Gate A machinery).

The oracle's action-sensitivity is a CONTINUOUS field kappa*(c) over the contrast
axis for each (q-window, count). The controller picks argmax over the fine grid
(with local refine); margin = global max vs best non-equivalent local max.
Instrument-resolution smoothing on kappa(c) (FM4).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

import numpy as np
import torch

from . import belief as B
from . import dynamics_v2 as D2
from . import forward, latent, oracle as ORC
from .actions import Action

Q_WINDOWS = [(3e-3, 3e-2), (1e-2, 1.2e-1), (5e-2, 4e-1)]
COUNTS = [30.0, 300.0]
C_GRID = np.linspace(0.02, 0.98, 64)
CONTRAST_RES = 0.05          # FM4: min contrast resolution for smoothing (c units)


def contrast_action(c: float, qw: int, count: int, n_q: int = 48) -> Action:
    qlo, qhi = Q_WINDOWS[qw]
    return Action(contrast_sld=D2.c_to_sld(c), q_lo=qlo, q_hi=qhi, n_q=n_q,
                  counting_time=COUNTS[count])


def _smooth(field: np.ndarray, c_grid: np.ndarray) -> np.ndarray:
    """Gaussian smoothing over c at the instrument contrast resolution (FM4)."""
    sig = CONTRAST_RES
    out = np.empty_like(field)
    for i, c in enumerate(c_grid):
        w = np.exp(-0.5 * ((c_grid - c) / sig) ** 2)
        out[i] = (w * field).sum() / w.sum()
    return out


def kappa_field(bel: B.Belief, witness, qw: int, count: int, *, n_q: int = 48
                ) -> np.ndarray:
    """kappa*(c) on C_GRID for a fixed (qw, count): ||F(z+)-F(z-)||^2_Sigma / cost,
    smoothed over c (FM4)."""
    dev, dt = bel.device, bel.dtype
    thp = witness.theta_plus[None, :]; thm = witness.theta_minus[None, :]
    vals = np.empty(len(C_GRID))
    for i, c in enumerate(C_GRID):
        a = contrast_action(float(c), qw, count, n_q)
        Ip = forward.intensity(witness.model_plus, thp, a, device=dev, dtype=dt, resolution=bel.resolution)[0]
        Im = forward.intensity(witness.model_minus, thm, a, device=dev, dtype=dt, resolution=bel.resolution)[0]
        var = forward.noise_cov(0.5 * (Ip + Im), a, bel.rel_floor, bel.noise_model)
        vals[i] = float((((Ip - Im) ** 2) / var).sum().item() / a.cost())
    return _smooth(vals, C_GRID)


@dataclass
class OracleFieldOut:
    c_star: float
    qw: int
    count: int
    kappa_max: float
    margin: float               # global max vs best non-equivalent local max
    rho: float


def oracle_field_decision(bel: B.Belief, *, tau_n_sigma=3.0, min_consistent=40,
                          equiv_radius=0.12) -> OracleFieldOut:
    """Compute the full continuous interface and return the argmax decision +
    margin. margin = kappa_max minus the best local max at least `equiv_radius`
    away in c (non-equivalent), across all (qw,count)."""
    iface = ORC.compute_interface(bel, [contrast_action(0.5, 1, 0)], tau_n_sigma=tau_n_sigma,
                                  min_consistent=min_consistent)
    wit = iface.witness; rho = iface.rho
    best = (-1.0, 0.5, 1, 0, None)
    for qw in range(len(Q_WINDOWS)):
        for count in range(len(COUNTS)):
            fld = kappa_field(bel, wit, qw, count)
            j = int(np.argmax(fld))
            if fld[j] > best[0]:
                best = (float(fld[j]), float(C_GRID[j]), qw, count, fld)
    kmax, cstar, qw, count, fld = best
    # margin: best local max >= equiv_radius away from cstar (same qw,count field)
    far = np.abs(C_GRID - cstar) >= equiv_radius
    second = float(fld[far].max()) if far.any() else 0.0
    return OracleFieldOut(c_star=cstar, qw=qw, count=count, kappa_max=kmax,
                          margin=kmax - second, rho=rho)


# ---- v2 episode runner (pluggable policy) ----------------------------------

@dataclass
class StepCtx:
    t: int
    bel: B.Belief                # scoring belief (also used by oracle policy)
    hist_actions: List[Action]
    hist_ys: List[torch.Tensor]
    first_obs: Optional[torch.Tensor]


Policy = Callable[[StepCtx], Tuple[float, int, int]]     # -> (c, qw, count)


def run_v2_episode(traj: D2.TrajectoryV2, policy: Policy, *, cp, dev, dt, gen,
                   record_oracle_c=False) -> dict:
    from .episode import _mode_class
    bel = B.Belief.from_prior(cp["n_per_class"], gen, dev, dt, resolution=cp["resolution"],
                              rel_floor=cp["rel_floor"], noise_model=cp["noise_model"])
    spent = 0.0
    hist_a, hist_y = [], []
    chosen_c, chosen_qw = [], []
    modes = []
    first_obs = None
    id_step = None
    final_class = traj.final_class
    for t, z in enumerate(traj.steps):
        ctx = StepCtx(t=t, bel=bel, hist_actions=hist_a, hist_ys=hist_y, first_obs=first_obs)
        c, qw, count = policy(ctx)
        a = contrast_action(float(np.clip(c, 0.02, 0.98)), int(qw), int(count))
        if spent + a.cost() > cp["budget"]:
            break
        I = forward.intensity(z.model, z.theta[None, :], a, device=dev, dtype=dt, resolution=cp["resolution"])[0]
        y = forward.add_noise(I, a, gen, rel_floor=cp["rel_floor"], noise_model=cp["noise_model"])
        if first_obs is None:
            first_obs = y.detach().clone()
        if cp["belief_decay"] != 1.0:
            for m in latent.MODEL_CLASSES:
                bel.chi2[m] = cp["belief_decay"] * bel.chi2[m]
        bel.update(a, y)
        spent += a.cost()
        hist_a = hist_a + [a]; hist_y = hist_y + [y]
        chosen_c.append(float(c)); chosen_qw.append(int(qw))
        mode = _mode_class(bel); modes.append(mode)
        if id_step is None and all(m2 == final_class for m2 in modes[t:]):
            pass  # stability computed post-hoc
    identified = len(modes) > 0 and modes[-1] == final_class
    # budget_to_identifiability: first step from which mode stays == final_class
    btid = None
    for i in range(len(modes)):
        if all(m2 == final_class for m2 in modes[i:]):
            btid = i; break
    return dict(identified=identified, btid=btid, n_steps=len(modes),
                chosen_c=chosen_c, chosen_qw=chosen_qw, m_path=traj.m_path[:len(modes)],
                t_transition=traj.t_transition, spent=spent)


def gated_regret_from(out: dict, *, b_max: float, penalty: float) -> float:
    if out["identified"]:
        return float(out["btid"]) if out["btid"] is not None else float(b_max)
    return float(b_max) + float(penalty)
