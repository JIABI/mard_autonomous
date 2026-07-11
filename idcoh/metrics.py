"""Closed-loop outcome metrics — defined ONCE and reused everywhere
(spec Phase B: metrics.py is the single source of truth).

Every metric is a pure function of an Episode. Belief history is cached inside
each EpisodeStep as `posterior_mode_class` so nothing needs to re-run inference.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Optional

from .episode import Episode


# ---- per-episode primitives ------------------------------------------------

def budget_used(ep: Episode) -> float:
    return float(ep.total_cost)


def identification_correct(ep: Episode) -> bool:
    """Post-episode posterior mode is in the true (final) model class."""
    return ep.final_belief_mode_class == ep.trajectory.final_class


def missed_transition(ep: Episode) -> bool:
    """After t*, the belief never leaves the pre-transition (wrong) class."""
    if not ep.steps:
        return True
    t_star = ep.trajectory.t_transition
    post = [s for s in ep.steps if s.t >= t_star]
    if not post:
        return True
    return all(s.posterior_mode_class == ep.trajectory.initial_class for s in post)


def false_lock_in(ep: Episode, k_after: int = 3) -> bool:
    """Belief locked into the initial (post-transition-wrong) class from t*+k
    onward and never left. Distinct from `missed_transition`: false lock-in
    demands the belief was *stuck* (all subsequent steps stayed wrong)."""
    if not ep.steps:
        return False
    t_star = ep.trajectory.t_transition
    stuck_from = t_star + k_after
    tail = [s for s in ep.steps if s.t >= stuck_from]
    if not tail:
        return False
    return all(s.posterior_mode_class == ep.trajectory.initial_class for s in tail)


def budget_to_identifiability(ep: Episode) -> Optional[int]:
    """First step t at which the posterior mode class equals the *final* true
    class AND stays there through the end. None if never."""
    target = ep.trajectory.final_class
    n = len(ep.steps)
    for i in range(n):
        if all(s.posterior_mode_class == target for s in ep.steps[i:]):
            return ep.steps[i].t
    return None


def tail_state_recovery(ep: Episode, tail_frac: float = 0.25) -> bool:
    """Did the belief settle on the correct class over the final `tail_frac`
    of the episode? Robust to transient flips."""
    if not ep.steps:
        return False
    n = len(ep.steps)
    k = max(1, int(round(tail_frac * n)))
    return all(s.posterior_mode_class == ep.trajectory.final_class
               for s in ep.steps[-k:])


def closed_loop_regret(ep: Episode, ref_ep: Episode) -> float:
    """DEPRECATED (C0 floored regret). Budget-to-identifiability gap vs a
    reference episode plus a flat false-lock-in penalty. The flat penalty made
    this constant whenever the model failed and the ref succeeded -> zero
    variance (C0 pathology). Kept only for the old shim; use `graded_regret`."""
    ep_id = budget_to_identifiability(ep)
    ref_id = budget_to_identifiability(ref_ep)
    lock_penalty = float(ref_ep.trajectory.steps[0].theta.numel() * 100.0) \
        if false_lock_in(ep) and not false_lock_in(ref_ep) else 0.0
    if ref_id is None or ep_id is None:
        if ref_id is not None and ep_id is None:
            return float(ep.trajectory.steps[0].theta.numel() * 100.0) + lock_penalty
        return lock_penalty
    return float(max(0.0, ep_id - ref_id)) + lock_penalty


# ---- graded regret (F3) -----------------------------------------------------
# regret = (bt_to_id if identified else B_max) + alpha * rho_H
# The rho_H term is CONTINUOUS (residual radius at the last executed step), so
# regret has resolution even when identification never happens. alpha is
# calibrated so the two terms have comparable spread on the probe bank.

def terminal_rho(ep: Episode) -> Optional[float]:
    """Residual radius rho at the last executed step (descriptor[0]). None if
    the episode has no steps."""
    if not ep.steps:
        return None
    return float(ep.steps[-1].descriptor[0].item())


def graded_regret(ep: Episode, *, alpha: float, b_max: float,
                  rho_cap: float) -> float:
    """Graded, non-floored regret (F3).

    base  = budget_to_identifiability (step index) if identified, else b_max.
    rho_H = residual radius at the terminal step (continuous). Missing rho ->
            rho_cap so an empty/degenerate episode is penalized, not skipped.
    """
    bt = budget_to_identifiability(ep)
    base = float(bt) if bt is not None else float(b_max)
    rho_H = terminal_rho(ep)
    rho_term = alpha * (rho_H if rho_H is not None else rho_cap)
    return base + rho_term


def identification_gated_regret(ep: Episode, *, b_max: float,
                                penalty: float) -> float:
    """Identification-GATED regret (Rethink-2 metric hygiene).

    The D-pilot showed graded regret is gameable: a confidently-WRONG model gets
    a small terminal rho_H and is rewarded. Gated regret removes that channel:
      * identified correctly -> regret = budget_to_identifiability (bt), or b_max
        if identified only at the very end (bt is None);
      * NOT identified / misidentified -> regret = b_max + penalty, FLAT,
        never reduced by rho. A confident-wrong episode therefore can never score
        better than an honest-uncertain one.
    """
    if identification_correct(ep):
        bt = budget_to_identifiability(ep)
        return float(bt) if bt is not None else float(b_max)
    return float(b_max) + float(penalty)


def calibrate_alpha(episodes: List[Episode], *, b_max: float,
                    rho_cap: float) -> float:
    """Choose alpha so alpha*rho_H has comparable std to the base term across a
    probe bank. alpha = std(base) / std(rho_H); falls back to 1.0 if rho has
    no spread."""
    import numpy as _np
    bases, rhos = [], []
    for ep in episodes:
        bt = budget_to_identifiability(ep)
        bases.append(float(bt) if bt is not None else float(b_max))
        rH = terminal_rho(ep)
        rhos.append(rH if rH is not None else rho_cap)
    sb = float(_np.std(bases)); sr = float(_np.std(rhos))
    if sr < 1e-9 or sb < 1e-9:
        # one term has no spread on this bank -> let the other carry signal
        return 1.0
    return sb / sr


# ---- population-level aggregates ------------------------------------------

@dataclass
class EpisodeSummary:
    seed: int
    identified: bool
    missed_transition: bool
    false_lock_in: bool
    tail_recovered: bool
    budget_used: float
    budget_to_id: Optional[int]
    steps: int
    truncated: bool
    stopped: bool


def summarize(ep: Episode) -> EpisodeSummary:
    return EpisodeSummary(
        seed=ep.seed,
        identified=identification_correct(ep),
        missed_transition=missed_transition(ep),
        false_lock_in=false_lock_in(ep),
        tail_recovered=tail_state_recovery(ep),
        budget_used=budget_used(ep),
        budget_to_id=budget_to_identifiability(ep),
        steps=len(ep.steps),
        truncated=ep.truncated_by_budget,
        stopped=ep.stopped_by_controller,
    )


def identification_rate(episodes: List[Episode]) -> float:
    return sum(1 for e in episodes if identification_correct(e)) / max(1, len(episodes))


def as_json_row(ep: Episode) -> Dict:
    return asdict(summarize(ep))
