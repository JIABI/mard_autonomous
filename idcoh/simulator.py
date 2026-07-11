"""Deprecated shim. The closed-loop primitive moved to `idcoh.episode`
(spec Phase B module split). Kept as a re-export so external callers keep
working through the rename. New code should import from `idcoh.episode`.
"""
from .episode import (
    DescriptorFn,
    Episode as Rollout,
    EpisodeStep as Step,
    oracle_descriptor,
    run_episode as closed_loop_rollout,
)


def identification_correct(rollout, bel_final):
    from . import metrics
    return metrics.identification_correct_at_end(rollout, bel_final)


def missed_transition(rollout, bel_final):
    from . import metrics
    return metrics.missed_transition_at_end(rollout, bel_final)


__all__ = ["Rollout", "Step", "DescriptorFn", "oracle_descriptor",
           "closed_loop_rollout", "identification_correct", "missed_transition"]
