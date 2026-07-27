"""OPAL-S / G3-D3 corrective fold assignment: CELL-LEVEL stage isolation.

The independent statistical unit is the mechanism cell / fleet replicate. Each fleet cell is assigned
to EXACTLY ONE cross-stage fold by a stable hash of its id (never the banned index_mod_3 bank-level
split within a cell, which leaks clusters across stages). Within an evaluation cell, banks are further
split into a pilot cohort (pre-deployment diagnostic only, still fully costed) and a deployment
cohort, but the cell as a whole belongs only to EVALUATION.
"""
from __future__ import annotations

from .governance import stable_seed

STAGES = ("K0_selection", "policy_training", "tau_calibration", "probe_exploration", "evaluation")


def assign_stage(cell_id: str, master: int, weights=None) -> str:
    """Deterministically map a fleet cell to one cross-stage fold by a stable hash of (master, id).
    `weights` (len 5, summing to any positive total) sets the target proportion per stage."""
    weights = weights or (1, 2, 1, 1, 8)   # evaluation-heavy: most cells are held-out evaluation
    total = sum(weights)
    h = stable_seed(master, "stage_fold", cell_id) % total
    acc = 0
    for stage, w in zip(STAGES, weights):
        acc += w
        if h < acc:
            return stage
    return STAGES[-1]


def pilot_deployment_split(bank_idx: int, banks_per_cell: int, pilot_fraction: float = 0.25):
    """Within an EVALUATION cell, label a bank as pilot (pre-deployment diagnostic, fully costed) or
    deployment. The cell remains an evaluation unit; this split never crosses stages."""
    n_pilot = max(1, int(round(pilot_fraction * banks_per_cell)))
    return "pilot" if bank_idx < n_pilot else "deployment"
