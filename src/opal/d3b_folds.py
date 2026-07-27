"""OPAL-S / G3-D3B deterministic stratified cell + stage allocation.

The independent unit is the mechanism cell / fleet replicate. Cells are allocated to (stage, stratum)
DETERMINISTICALLY from the sample-size contract counts (never by random hash weights that only meet
the target in expectation). Every whole cell belongs to exactly one stage. Within an evaluation cell,
banks split into a pilot cohort (pre-deployment diagnostic, fully costed) and a deployment cohort; the
cell as a whole remains a held-out evaluation unit.
"""
from __future__ import annotations

from . import d3b_sample_size as SS


def build_cell_plan(cfg, fixtures):
    """Return an ordered, deterministic list of cell descriptors:
    {cell_id, stage, stratum, R_level, signal_p}. Cell ids are stable and unique."""
    alloc = SS.allocation_from_config(cfg)["allocation"]
    plan = []
    for stage in ("K0_selection", "policy_training", "tau_and_diagnostic_calibration",
                  "probe_exploration", "evaluation"):
        by_stratum = alloc[stage]
        for stratum in SS.STRATA:
            R, sp = fixtures[stratum]
            for i in range(int(by_stratum.get(stratum, 0))):
                plan.append({"cell_id": f"{stage}__{stratum}__{i:05d}", "stage": stage,
                             "stratum": stratum, "R_level": R, "signal_p": sp})
    return plan


def pilot_deployment_split(bank_idx, banks_per_cell, pilot_fraction=0.25):
    n_pilot = max(1, int(round(pilot_fraction * banks_per_cell)))
    return "pilot" if bank_idx < n_pilot else "deployment"


def stage_of(plan):
    return {c["cell_id"]: c["stage"] for c in plan}
