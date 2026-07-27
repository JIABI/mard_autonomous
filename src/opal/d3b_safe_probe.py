"""OPAL-S / G3-D3B Safe-Probe. Reuses the verified D3 forced-exploration + deployment gate
(propensity, explicit no_probe, net-EVOI LCB gate, action-before/after, probe cap/futility)."""
from __future__ import annotations
from .d3_safe_probe import (exploration_assignment, probe_candidate, fit_gate, gate_decision, Z)  # noqa: F401
