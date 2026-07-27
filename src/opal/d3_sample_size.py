"""OPAL-S / G3-D3 corrective sample-size contract (single source of truth).

Reconstructs an endpoint-specific cell/bank/episode/counterfactual-row allocation from the FROZEN
power-V3 solution + author-selected design inputs, and proves it meets every power-V3 lower bound
within the frozen compute caps. Imported by the generator (to size the real run), the runner
preflight gate (to refuse an undersized run), and the validator (to check achieved n >= minima).

Honest refinement over the power tool's headline budget: the tool sizes to binding_cells = MAX over
endpoints (a shared-cell envelope). A real held-out design cannot measure sensitivity (POSITIVE
cohort) and specificity (NULL cohort) on the SAME cells, so the concrete allocation provisions
DISJOINT stratum cohorts: NULL_eval = max(H2,H3), POSITIVE_eval = max(H1,H4). This exceeds the
tool envelope but meets every per-endpoint power-V3 floor and stays within both compute caps.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
AUTHOR_INPUTS = ROOT / "design" / "opal_s_g3_d3_author_selected_design_inputs.json"
POWER_V3 = ROOT / "design" / "opal_s_g3_d3_power_scenarios_v3.json"


def _sha(p):
    p = Path(p)
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None


def _cells_for_banks(banks, banks_per_cell):
    return int(math.ceil(banks / banks_per_cell))


def build_contract() -> dict:
    a = json.loads(AUTHOR_INPUTS.read_text())
    v3 = json.loads(POWER_V3.read_text())
    bpc = int(a["banks_per_cell"]); episodes = int(a["episodes"]); paths = int(a["eval_paths"])
    grid = int(a["grid_cells"])
    n = {k: int(v) for k, v in v3["solution"]["per_endpoint_n"].items()}   # H1..H4 minima
    cap = a["compute_cap"]
    gib_per_row = v3["compute"]["approx_storage_gib"] / v3["compute"]["counterfactual_rows"]

    # ---- power-tool envelope (provenance / lower bound reference) ----
    binding = max(n.values())
    reps = int(math.ceil(binding / grid))
    envelope = {"grid_cells": grid, "fleet_replicates_needed": reps, "cells": grid * reps,
                "banks": grid * reps * bpc, "total_eval_episodes": grid * reps * bpc * episodes,
                "counterfactual_rows": grid * reps * bpc * episodes * paths,
                "binding_cells": binding,
                "matches_power_v3": (grid * reps * bpc == v3["compute"]["banks"]
                                     and grid * reps * bpc * episodes == v3["compute"]["total_eval_episodes"]
                                     and grid * reps * bpc * episodes * paths == v3["compute"]["counterfactual_rows"])}

    # ---- concrete DISJOINT-stratum held-out evaluation allocation ----
    null_eval_cells = max(n["H2"], n["H3"])    # specificity + safe-fallback NI share the NULL cohort
    pos_eval_cells = max(n["H1"], n["H4"])     # sensitivity + recovery-rho share the POSITIVE cohort
    weak_eval_cells = grid                     # descriptive AXIS-R middle (not F1-binding), one grid worth
    eval_cells = null_eval_cells + pos_eval_cells + weak_eval_cells

    # ---- development-iteration cohorts (disjoint from evaluation and each other) ----
    # probe exploration anchored to the power tool: >= implied_min_pilot_banks (311 explored / floor 0.20).
    expl_pilot_banks = 1555
    probe_exploration_cells = _cells_for_banks(expl_pilot_banks, bpc)
    # K0-selection / policy-training / diagnostic+tau-calibration cohorts: bounded corrective design
    # choice (NOT F1-binding). Sized well above the base per-endpoint calibration need.
    k0_selection_cells = 128
    policy_training_cells = 256
    tau_calibration_cells = 128
    dev_cells = k0_selection_cells + policy_training_cells + tau_calibration_cells + probe_exploration_cells

    total_cells = eval_cells + dev_cells
    eval_banks = eval_cells * bpc
    total_banks = total_cells * bpc
    eval_episodes = eval_banks * episodes
    total_episodes = total_banks * episodes
    eval_cf = eval_episodes * paths
    total_cf = total_episodes * paths
    total_storage_gib = total_cf * gib_per_row

    # ---- provisioned n per endpoint (held-out cells actually available to each F1 endpoint) ----
    provisioned = {"H1": pos_eval_cells, "H2": null_eval_cells, "H3": null_eval_cells, "H4": pos_eval_cells}
    endpoint_meets = {k: provisioned[k] >= n[k] for k in n}

    within_episode_cap = total_episodes <= cap["max_eval_episodes"]
    within_storage_cap = total_storage_gib <= cap["max_storage_gib"]
    meets_all_floors = (all(endpoint_meets.values())
                        and total_banks >= v3["compute"]["banks"]
                        and total_episodes >= v3["compute"]["total_eval_episodes"]
                        and total_cf >= v3["compute"]["counterfactual_rows"])
    consistent = bool(meets_all_floors and within_episode_cap and within_storage_cap)

    return {
        "schema": "OPAL_S_G3_D3_CORRECTIVE_SAMPLE_SIZE_CONTRACT_V1",
        "status": "CONSISTENT" if consistent else "D3_CORRECTIVE_SAMPLE_SIZE_CONTRACT_INCONSISTENT",
        "consistent": consistent,
        "corrective_development_permitted_by_sizing": consistent,
        "frozen_inputs": {
            "author_selected_design_inputs_sha256": _sha(AUTHOR_INPUTS),
            "power_v3_sha256": _sha(POWER_V3),
            "banks_per_cell": bpc, "episodes_per_bank": episodes, "counterfactual_paths": paths,
            "grid_cells": grid, "compute_cap": cap,
        },
        "power_v3_minima": {
            "per_endpoint_n": n, "binding_cells": v3["compute"]["binding_cells"],
            "banks": v3["compute"]["banks"], "total_eval_episodes": v3["compute"]["total_eval_episodes"],
            "counterfactual_rows": v3["compute"]["counterfactual_rows"],
            "fleet_replicates_needed": v3["compute"]["fleet_replicates_needed"],
        },
        "power_tool_shared_cell_envelope": envelope,
        "concrete_disjoint_allocation": {
            "note": "sensitivity(POSITIVE) and specificity(NULL) cannot share held-out cells; provision disjoint cohorts",
            "evaluation": {
                "NULL_eval_cells": null_eval_cells, "POSITIVE_eval_cells": pos_eval_cells,
                "WEAK_eval_cells_descriptive": weak_eval_cells, "eval_cells": eval_cells,
                "eval_banks": eval_banks, "eval_episodes": eval_episodes, "eval_counterfactual_rows": eval_cf,
            },
            "development_iterations": {
                "K0_selection_cells": k0_selection_cells, "policy_training_cells": policy_training_cells,
                "tau_and_diagnostic_calibration_cells": tau_calibration_cells,
                "probe_exploration_cells": probe_exploration_cells,
                "probe_exploration_pilot_banks_floor": expl_pilot_banks,
                "dev_cells": dev_cells,
            },
            "totals": {
                "total_cells": total_cells, "total_banks": total_banks,
                "total_eval_episodes": total_episodes, "total_counterfactual_rows": total_cf,
                "approx_storage_gib": round(total_storage_gib, 4),
            },
        },
        "endpoint_allocation": {
            "provisioned_cells_per_endpoint": provisioned,
            "required_cells_per_endpoint": n,
            "endpoint_meets_floor": endpoint_meets,
            "binding_endpoint": max(n, key=n.get),
        },
        "arithmetic_relations": {
            "banks = cells * banks_per_cell": f"{total_cells} * {bpc} = {total_banks}",
            "eval_episodes = banks * episodes_per_bank": f"{total_banks} * {episodes} = {total_episodes}",
            "counterfactual_rows = eval_episodes * paths": f"{total_episodes} * {paths} = {total_cf}",
        },
        "cap_checks": {
            "within_episode_cap": within_episode_cap, "max_eval_episodes": cap["max_eval_episodes"],
            "within_storage_cap": within_storage_cap, "max_storage_gib": cap["max_storage_gib"],
        },
        "floor_checks": {
            "all_endpoints_meet_power_v3": all(endpoint_meets.values()),
            "total_banks_ge_power_v3": total_banks >= v3["compute"]["banks"],
            "total_episodes_ge_power_v3": total_episodes >= v3["compute"]["total_eval_episodes"],
            "total_cf_ge_power_v3": total_cf >= v3["compute"]["counterfactual_rows"],
        },
    }


_R_TO_STRATUM = {"R_NULL": "NULL", "R_WEAK": "WEAK", "R_POSITIVE": "POSITIVE"}


def stage_stratum_counts(cfg: dict) -> dict:
    """Exact per-(stage, stratum) evaluation-cell counts a corrective config WOULD produce, by
    replaying the deterministic cell->stage hash assignment (no environment build, no episodes)."""
    import hashlib
    from .governance import stable_seed
    from . import d3_folds as FOLD
    tag = "corrective_smoke" if cfg.get("run_role") == "NON_EVIDENTIARY_SMOKE" else "corrective_development_v1"
    master = stable_seed(hashlib.sha256(cfg["study_id"].encode()).hexdigest(), tag)
    counts = {}
    for r in range(int(cfg["fleet_replicates"])):
        for Rl in cfg["grid"]["R_levels"]:
            for Tl in cfg["grid"]["T_levels"]:
                cid = f"{Rl}__{Tl}__rep{r}"
                stage = FOLD.assign_stage(cid, master, cfg.get("fold_weights"))
                key = (stage, _R_TO_STRATUM[Rl])
                counts[key] = counts.get(key, 0) + 1
    return counts


def preflight_config(cfg: dict) -> dict:
    """Check that a corrective run config provisions enough held-out EVALUATION cells per binding
    endpoint to meet the frozen power-V3 minima, and stays within the compute caps. Used by the
    runner gate to REFUSE an undersized run BEFORE any generation."""
    v3 = json.loads(POWER_V3.read_text()); n = v3["solution"]["per_endpoint_n"]
    counts = stage_stratum_counts(cfg)
    eval_null = counts.get(("evaluation", "NULL"), 0)
    eval_pos = counts.get(("evaluation", "POSITIVE"), 0)
    provisioned = {"H1": eval_pos, "H2": eval_null, "H3": eval_null, "H4": eval_pos}
    meets = {k: provisioned[k] >= n[k] for k in n}
    bpc = int(cfg["banks_per_cell"]); episodes = int(cfg["episodes"]); paths = int(cfg.get("eval_paths", 6))
    total_cells = sum(counts.values())
    total_eval_cells = eval_null + eval_pos + counts.get(("evaluation", "WEAK"), 0)
    total_episodes = total_cells * bpc * episodes
    cap = json.loads(AUTHOR_INPUTS.read_text())["compute_cap"]
    within_episode_cap = total_episodes <= cap["max_eval_episodes"]
    return {"provisioned_cells_per_endpoint": provisioned, "required_cells_per_endpoint": n,
            "endpoint_meets_floor": meets, "all_meet": all(meets.values()),
            "eval_cells": total_eval_cells, "total_cells": total_cells,
            "total_episodes": total_episodes, "within_episode_cap": within_episode_cap,
            "meets_all_and_within_cap": bool(all(meets.values()) and within_episode_cap)}


def write_contract() -> dict:
    c = build_contract()
    (ROOT / "governance" / "D3_CORRECTIVE_SAMPLE_SIZE_CONTRACT.json").write_text(json.dumps(c, indent=2))
    (ROOT / "reports").mkdir(exist_ok=True)
    plan = {"schema": "OPAL_S_G3_D3_PREFLIGHT_SAMPLE_SIZE_PLAN_V1", "status": c["status"],
            "consistent": c["consistent"], "power_v3_minima": c["power_v3_minima"],
            "concrete_allocation": c["concrete_disjoint_allocation"],
            "endpoint_allocation": c["endpoint_allocation"], "cap_checks": c["cap_checks"],
            "floor_checks": c["floor_checks"], "arithmetic_relations": c["arithmetic_relations"]}
    (ROOT / "reports" / "preflight_sample_size_plan.json").write_text(json.dumps(plan, indent=2))
    return c


if __name__ == "__main__":
    c = write_contract()
    print(json.dumps({"status": c["status"], "consistent": c["consistent"],
                      "total_banks": c["concrete_disjoint_allocation"]["totals"]["total_banks"],
                      "total_eval_episodes": c["concrete_disjoint_allocation"]["totals"]["total_eval_episodes"],
                      "endpoint_meets_floor": c["endpoint_allocation"]["endpoint_meets_floor"],
                      "cap_checks": c["cap_checks"]}, indent=2))
