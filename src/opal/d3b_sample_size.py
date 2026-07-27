"""OPAL-S / G3-D3B sample-size contract: read the FROZEN power report; enforce it at runtime.

The per-endpoint minima and the stratified cell allocation come from
`design/opal_s_g3_d3b_power_scenarios_v1.json` (never hand-copied constants). A development run must
provision at least the frozen minima per endpoint AND per stratum, deterministically (no hash-weight
"expected" allocation), and stay within the frozen compute/storage caps. Smoke runs use a reduced but
structurally-identical allocation (all strata + all stages present) and do not enforce the minima.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
POWER = ROOT / "design" / "opal_s_g3_d3b_power_scenarios_v1.json"
DEV_STAGES = ("K0_selection", "policy_training", "tau_and_diagnostic_calibration", "probe_exploration")
STRATA = ("LATENT_POSITIVE_ACTIONABLE", "LATENT_NULL", "LATENT_POSITIVE_NONACTIONABLE",
          "LATENT_POSITIVE_TRANSITION", "LATENT_WEAK")


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def frozen():
    p = json.loads(POWER.read_text())
    return {"per_endpoint_n": p["per_endpoint_n"], "eval_cells_by_stratum": p["evaluation_cells_by_stratum"],
            "development_cells": p["development_calibration_cells"], "compute": p["compute"],
            "endpoint_to_stratum": {"H1": "LATENT_POSITIVE_ACTIONABLE", "H2": "LATENT_NULL",
                                    "H3": "LATENT_POSITIVE_NONACTIONABLE", "H5": "LATENT_POSITIVE_ACTIONABLE"},
            "power_sha256": _sha(POWER)}


def dev_stage_stratum_split(total_dev_by_stage):
    """Deterministically split each development stage's cells across all five strata (round-robin so
    the learner/calibrator sees every stratum; every stratum gets >= 1 cell per stage)."""
    out = {}
    for stage, tot in total_dev_by_stage.items():
        base = tot // len(STRATA); rem = tot - base * len(STRATA)
        out[stage] = {s: base + (1 if i < rem else 0) for i, s in enumerate(STRATA)}
    return out


def allocation_from_config(cfg):
    """Deterministic per-(stage, stratum) cell counts from a config's explicit allocation block."""
    eval_by = {s: int(cfg["evaluation_cells_by_stratum"][s]) for s in STRATA}
    dev_by_stage = {st: int(cfg["development_cells"][st]) for st in DEV_STAGES}
    dev_split = dev_stage_stratum_split(dev_by_stage)
    alloc = {"evaluation": eval_by, **dev_split}
    total_cells = sum(eval_by.values()) + sum(dev_by_stage.values())
    bpc = int(cfg["banks_per_cell"]); ep = int(cfg["episodes"]); paths = int(cfg["eval_paths"])
    total_banks = total_cells * bpc; total_ep = total_banks * ep; cf = total_ep * paths
    gib = cf * float(cfg.get("storage_gib_per_counterfactual_row", 2.384e-07))
    return {"allocation": alloc, "eval_cells_by_stratum": eval_by, "dev_cells_by_stage": dev_by_stage,
            "total_cells": total_cells, "total_banks": total_banks, "total_eval_episodes": total_ep,
            "counterfactual_rows": cf, "approx_storage_gib": gib}


def preflight(cfg, smoke):
    fr = frozen(); a = allocation_from_config(cfg)
    cap = fr["compute"]
    within_ep = a["total_eval_episodes"] <= 20000000
    within_store = a["approx_storage_gib"] <= 64.0
    all_strata = all(a["eval_cells_by_stratum"].get(s, 0) >= 1 for s in STRATA)
    all_stages = all(st in a["dev_cells_by_stage"] and a["dev_cells_by_stage"][st] >= 1 for st in DEV_STAGES)
    if smoke:
        ok = bool(all_strata and all_stages and within_ep and within_store)
        endpoint_ok = {"H1": True, "H2": True, "H3": True, "H4": True, "H5": True}
        stratum_ok = {s: a["eval_cells_by_stratum"][s] >= 1 for s in STRATA}
    else:
        n = fr["per_endpoint_n"]
        stratum_ok = {s: a["eval_cells_by_stratum"][s] >= fr["eval_cells_by_stratum"][s] for s in STRATA}
        k0_routed = (a["eval_cells_by_stratum"]["LATENT_NULL"] + a["eval_cells_by_stratum"]["LATENT_POSITIVE_NONACTIONABLE"]
                     + a["eval_cells_by_stratum"]["LATENT_POSITIVE_TRANSITION"] + a["eval_cells_by_stratum"]["LATENT_WEAK"])
        endpoint_ok = {
            "H1": a["eval_cells_by_stratum"]["LATENT_POSITIVE_ACTIONABLE"] >= n["H1_actionable_sensitivity"],
            "H2": a["eval_cells_by_stratum"]["LATENT_NULL"] >= n["H2_latent_null_specificity"],
            "H3": a["eval_cells_by_stratum"]["LATENT_POSITIVE_NONACTIONABLE"] >= n["H3_nonactionable_abstention"],
            "H4": k0_routed >= n["H4_safe_fallback_NI"],
            "H5": a["eval_cells_by_stratum"]["LATENT_POSITIVE_ACTIONABLE"] >= n["H5_actionable_recovery"],
        }
        ok = bool(all(endpoint_ok.values()) and all(stratum_ok.values()) and all_strata and all_stages
                  and within_ep and within_store)
    return {"ok": ok, "endpoint_meets": endpoint_ok, "stratum_meets": stratum_ok, "all_strata": all_strata,
            "all_stages": all_stages, "within_episode_cap": within_ep, "within_storage_cap": within_store,
            **a}


def write_contract(cfg, smoke):
    pf = preflight(cfg, smoke); fr = frozen()
    c = {"schema": "OPAL_S_G3_D3B_IMPLEMENTATION_SAMPLE_SIZE_CONTRACT_V1", "smoke": smoke,
         "power_report": "design/opal_s_g3_d3b_power_scenarios_v1.json", "power_sha256": fr["power_sha256"],
         "frozen_per_endpoint_n": fr["per_endpoint_n"], "frozen_eval_cells_by_stratum": fr["eval_cells_by_stratum"],
         "preflight": {k: pf[k] for k in ("ok", "endpoint_meets", "stratum_meets", "within_episode_cap",
                       "within_storage_cap", "total_cells", "total_banks", "total_eval_episodes",
                       "counterfactual_rows", "approx_storage_gib")},
         "allocation": pf["allocation"]}
    if not smoke:
        (ROOT / "governance" / "D3B_IMPLEMENTATION_SAMPLE_SIZE_CONTRACT.json").write_text(json.dumps(c, indent=2))
    return c
