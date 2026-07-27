"""OPAL-S / G3-D3B learned policy. Reuses the corrective-v2 TRUE cell-level cross-fitting (OOF +
separate final model, whole-cell outer folds, observable-only keys, OOD->K0)."""
from __future__ import annotations
from .d3_policy_v2 import (assign_outer_fold, fit_crossfit, predict, best_action_and_gain,  # noqa: F401
                           safe_k_action, serialize_final, load_final, model_hash, Z)
