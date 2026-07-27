"""Deterministic non-evidentiary measured-HTE microfixture for behavior tests."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from opal.hte_exact import common as C


def generate(canonical_dir: str | Path, seed: int = 1729) -> dict:
    """Write a complete 3-action fixture with family-level disjoint partitions.

    Values are synthetic and the manifest makes them ineligible as evidence.
    The fixture contains both no-opportunity and positive-opportunity families
    so the active and fallback branches are exercised mechanically.
    """
    canonical_dir = Path(canonical_dir)
    canonical_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    actions = ["K0", "K1", "K2"]
    partitions = {
        "DEVELOPMENT": range(0, 6),
        "CALIBRATION": range(6, 12),
        "LOCKED_EVALUATION": range(12, 18),
    }
    outcome_rows = []
    observable_rows = []
    for partition, family_numbers in partitions.items():
        for local_index, family_number in enumerate(family_numbers):
            # Four NULL then two POSITIVE families per partition.
            positive = local_index >= 4
            family_id = f"F{family_number:03d}"
            for unit_index in range(10):
                unit_id = f"{family_id}_U{unit_index:02d}"
                x = -1.0 + 2.0 * unit_index / 9.0
                regime_signal = 1.0 if positive else 0.0
                observable_rows.extend([
                    {
                        "dataset_id": "SYNTHETIC_HTE", "family_id": family_id,
                        "partition": partition, "unit_id": unit_id,
                        "feature_name": "substrate_axis", "feature_value": x,
                        "available_before_decision": True,
                        "source_stage": "PRE_EXPERIMENT_DESCRIPTOR",
                    },
                    {
                        "dataset_id": "SYNTHETIC_HTE", "family_id": family_id,
                        "partition": partition, "unit_id": unit_id,
                        "feature_name": "registered_regime_descriptor",
                        "feature_value": regime_signal,
                        "available_before_decision": True,
                        "source_stage": "PRE_EXPERIMENT_DESCRIPTOR",
                    },
                ])
                if positive:
                    best = "K0" if x < 0 else "K2"
                    values = {"K0": 0.56, "K1": 0.55, "K2": 0.56}
                    values[best] = 0.82
                else:
                    values = {"K0": 0.55, "K1": 0.65, "K2": 0.54}
                costs = {"K0": 0.01, "K1": 0.02, "K2": 0.03}
                for action in actions:
                    # Tiny deterministic measurement variation prevents a
                    # zero-variance model while preserving the truth stratum.
                    measured = float(np.clip(values[action] + rng.normal(0, 0.002), 0, 1))
                    identity = {
                        "dataset_id": "SYNTHETIC_HTE", "family_id": family_id,
                        "unit_id": unit_id, "action_id": action,
                        "outcome": format(measured, ".17g"),
                    }
                    outcome_rows.append({
                        **identity, "partition": partition,
                        "stratum": "MECHANISM_POSITIVE" if positive else "MECHANISM_NULL",
                        "action_cost": costs[action], "measured": True,
                        "source_row_sha256": C.sha256_obj(identity),
                    })
    C.write_csv(canonical_dir / C.OUTCOME_FILE, outcome_rows)
    C.write_csv(canonical_dir / C.OBSERVABLE_FILE, observable_rows)
    manifest = {
        "schema": "OPAL_HTE_CANONICAL_SOURCE_MANIFEST_V1",
        "source_id": "SYNTHETIC_HTE_SMOKE_ONLY",
        "source_url": "LOCAL_NON_EVIDENTIARY_FIXTURE",
        "source_version": "1",
        "license_status": "PASS",
        "physical_measurements": False,
        "synthetic_physical_measurement_surrogate": True,
        "model_generated_outcomes": False,
        "bundle_selection_algorithm_frozen_before_any_outcome_access": True,
        "mapping_frozen_before_locked_outcome_access": True,
        "bundle_selected_from_development_families_only": True,
        "static_potential_outcomes_supported": True,
        "carryover_or_order_effect_status": "ABSENT_BY_PARALLEL_DESIGN",
        "interference_status": "ABSENT_BY_PHYSICAL_ISOLATION",
        "replicate_aggregation": "NO_REPLICATES_ONE_MEASUREMENT_PER_UNIT_ACTION",
        "registered_actions_nested": True,
        "bundle_outcomes_all_measured": True,
        "utility_aggregation": "MAX_MEASURED_YIELD_WITHIN_FROZEN_BUNDLE_MINUS_REGISTERED_COST",
        "action_bundle_registry_sha256": C.sha256_obj({
            "K0": ["condition_0"],
            "K1": ["condition_0", "condition_1"],
            "K2": ["condition_0", "condition_1", "condition_2"],
        }),
        "raw_source_sha256": C.sha256_obj({"fixture": "HTE_SMOKE_V1", "seed": seed}),
        "canonicalization_code_sha256": C.sha256_file(Path(__file__)),
        "canonical_files": {
            C.OUTCOME_FILE: C.sha256_file(canonical_dir / C.OUTCOME_FILE),
            C.OBSERVABLE_FILE: C.sha256_file(canonical_dir / C.OBSERVABLE_FILE),
        },
    }
    C.write_json(canonical_dir / C.SOURCE_MANIFEST, manifest)
    return {
        "status": "SYNTHETIC_HTE_FIXTURE_GENERATED",
        "n_families": 18, "n_units": 180,
        "n_outcome_rows": len(outcome_rows),
        "n_observable_rows": len(observable_rows),
    }
