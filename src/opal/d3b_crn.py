"""OPAL-S / G3-D3B paired Common Random Numbers. Reuses the verified D3 paired-CRN primitive: one
common uniform per (bank, episode), action-independent base seed, shared across all counterfactual
paths."""
from __future__ import annotations
from .d3_crn import episode_seed, uniform, success, bank_uniforms  # noqa: F401
