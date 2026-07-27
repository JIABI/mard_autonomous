"""OPAL-S / G3-D3B H4 power top-up registry (corrigendum v1).

The corrected allocation adds +269 LATENT_NULL and +269 LATENT_POSITIVE_NONACTIONABLE evaluation
cells so that the MINIMUM guaranteed actually-K0-routed cohort (at the registered safe-routing rates
H2>=0.95, H3>=0.95) reaches the unchanged H4 requirement of 10208:

    required eligible cells = ceil(10208 / 0.95) = 10746 = 5373 + 5373

Top-up cell ids are a deterministic suffix of the stratum's cell sequence (indices >= the baseline
count), so they are FROZEN before the run and can never be chosen on an outcome. Their per-bank
feature/CRN seeds are drawn from the separate registered namespace D3B_H4_POWER_TOPUP_V1, leaving the
original cells' canonical seeds byte-identical for replay.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .governance import stable_seed

NAMESPACE = "D3B_H4_POWER_TOPUP_V1"
REQUIRED_K0_ROUTED = 10208
MIN_ROUTING_RATE = 0.95
TOPUP_STRATA = ("LATENT_NULL", "LATENT_POSITIVE_NONACTIONABLE")


def required_eligible_cells(required=REQUIRED_K0_ROUTED, rate=MIN_ROUTING_RATE) -> int:
    import math
    return int(math.ceil(required / rate))


def build_registry(cfg) -> dict:
    """Deterministic top-up registry from the config's baseline vs corrected allocation."""
    corrected = cfg["evaluation_cells_by_stratum"]
    baseline = cfg.get("baseline_evaluation_cells_by_stratum", corrected)
    ids = {}
    for s in TOPUP_STRATA:
        b, c = int(baseline.get(s, corrected[s])), int(corrected[s])
        ids[s] = [f"evaluation__{s}__{i:05d}" for i in range(b, c)]
    flat = sorted(i for v in ids.values() for i in v)
    guaranteed = sum(int(corrected[s]) for s in TOPUP_STRATA) * MIN_ROUTING_RATE
    reg = {"schema": "D3B_H4_POWER_TOPUP_REGISTRY_V1", "namespace": NAMESPACE,
           "required_K0_routed_n": REQUIRED_K0_ROUTED, "min_routing_rate": MIN_ROUTING_RATE,
           "required_eligible_cells": required_eligible_cells(),
           "baseline_allocation": {s: int(baseline.get(s, corrected[s])) for s in TOPUP_STRATA},
           "corrected_allocation": {s: int(corrected[s]) for s in TOPUP_STRATA},
           "topup_counts": {s: len(ids[s]) for s in TOPUP_STRATA},
           "topup_total": len(flat), "topup_cell_ids": ids,
           "minimum_guaranteed_K0_routed": guaranteed,
           "meets_required_n": guaranteed >= REQUIRED_K0_ROUTED,
           "frozen_before_run": True, "outcome_based_selection": False}
    reg["registry_sha256"] = hashlib.sha256(
        json.dumps({"ids": ids, "ns": NAMESPACE}, sort_keys=True).encode()).hexdigest()
    return reg


def topup_id_set(cfg) -> set:
    r = build_registry(cfg)
    return {i for v in r["topup_cell_ids"].values() for i in v}


def seed_master(cell_id: str, master: int, topup_ids: set, stage: str) -> int:
    """Original cells keep the canonical master (byte-identical replay); top-up cells draw from the
    separate registered namespace so they cannot perturb the original cells' streams."""
    base = stable_seed(master, NAMESPACE) if cell_id in topup_ids else master
    return stable_seed(base, stage)


def write_registry(cfg, out: Path) -> dict:
    reg = build_registry(cfg)
    (Path(out) / "reports").mkdir(parents=True, exist_ok=True)
    (Path(out) / "reports" / "h4_topup_registry.json").write_text(json.dumps(reg, indent=2))
    return reg
