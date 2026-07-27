"""OPAL-S / G3-D3 corrective Common Random Numbers (CRN): real paired uniforms.

A single common uniform u_{b,e} is drawn per (bank, episode) from a base seed that DOES NOT contain
the action. Every candidate action / policy on that bank/episode uses the SAME u_{b,e}, so
success(action) = 1[u_{b,e} < P(success | action, k*)] is a genuinely paired comparison. The base
seed (a canonical, replayable digest) is recorded so a validator can independently reproduce every
policy's realised success from the identical uniforms.
"""
from __future__ import annotations

from .governance import stable_seed


def episode_seed(master: int, bank_id: str) -> int:
    """Canonical per-bank base seed. Contains NO action -> shared across all policies/actions."""
    return stable_seed(master, "crn", bank_id)


def uniform(base_seed: int, episode: int) -> float:
    """Common uniform u_{b,e} in [0,1). Depends only on (bank base seed, episode)."""
    return stable_seed(base_seed, "u", episode) % 1_000_000 / 1_000_000.0


def success(u: float, p: float) -> int:
    """Paired Bernoulli realisation from the shared uniform: 1[u < p]."""
    return 1 if u < p else 0


def bank_uniforms(base_seed: int, n_episodes: int):
    """The full common-uniform vector for a bank (identical across every compared action)."""
    return [uniform(base_seed, e) for e in range(n_episodes)]
