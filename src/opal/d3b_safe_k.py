"""OPAL-S / G3-D3B cohort-level Safe-K. Reuses the verified D3 cohort Safe-K (single global tau,
simultaneous band, switch-rate UCB, epsilon identity r_switch*delta_harm, no-switch fallback,
tie -> more conservative tau)."""
from __future__ import annotations
from .d3_safe_k import evaluate_candidates, Z  # noqa: F401
