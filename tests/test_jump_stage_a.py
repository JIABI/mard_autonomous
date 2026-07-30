"""Fail-closed tests for the outcome-blind JUMP-native Stage-A packet."""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from opal.target_calibrated_v3.common import sha256_file  # noqa: E402
from opal.target_calibrated_v3.jump_stage_a import (  # noqa: E402
    run_jump_stage_a_readiness,
)


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fake_inchikey(index: int) -> str:
    alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    value = index
    encoded = []
    for _ in range(4):
        encoded.append(alphabet[value % 26])
        value //= 26
    first_block = "Z" * 10 + "".join(reversed(encoded))
    return f"{first_block}-BBBBBBBBBB-N"


class JumpStageATests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="opal_jump_stage_a_"))
        self.config = self.tmp / "config.json"
        cfg = json.loads(
            (
                ROOT / "config/opal_v3_jump_stage_a_only_candidate.json"
            ).read_text()
        )
        cfg["schema_lock"]["minimum_feature_complete_units_provisional"] = 10
        for item in cfg["target_split"]["partitions"]:
            item["minimum_feature_complete_units"] = 0
        self.config.write_text(json.dumps(cfg))
        self.units_path = self.tmp / "units.csv"
        self.actions_path = self.tmp / "actions.csv"
        self.planned_path = self.tmp / "planned_assays.csv"
        self.binding_paths = {
            "source_design_manifest": self.tmp / "source_design.json",
            "adapter_freeze": self.tmp / "adapter_freeze.json",
            "author_nonaccess_attestation": self.tmp / "author_attestation.md",
            "broker_independence_attestation": self.tmp / "broker_attestation.md",
            "access_log_snapshot": self.tmp / "access_log.csv",
            "native_cost_evidence": self.tmp / "native_cost.csv",
            "preprocessing_bundle_manifest": self.tmp / "preprocessing.json",
            "external_gallery_manifest": self.tmp / "gallery.json",
            "failure_taxonomy": self.tmp / "failure_taxonomy.json",
        }
        for label, path in self.binding_paths.items():
            path.write_text(f"frozen non-target record: {label}\n")
        units = []
        for index in range(30):
            units.append(
                {
                    "unit_id": f"J{index:04d}",
                    "cluster_id": f"J{index:04d}",
                    "split_group_id": f"S{index // 2:03d}",
                    "canonical_inchikey": fake_inchikey(index),
                    "source_library_id": "SYNTHETIC_PREIMAGING_LIBRARY",
                    "decision_time_features_available": "true",
                    "seen_in_opened_development": "false",
                    "structure_record_available_pre_imaging": "true",
                    "planned_plate_map_present": "true",
                    "planned_channel_manifest_complete": "true",
                    "planned_cross_site_replicate_pattern_present": "true",
                }
            )
        actions = [
            {
                "action_id": "K2",
                "dataset_specific_action_id": "JUMP_DNA_RNA",
                "candidate_priority": 1,
                "planned_for_dataset": "true",
                "candidate_eligible": "true",
                "channel_bundle": "DNA|RNA",
                "is_fallback_action": "true",
                "is_authorized_increment": "false",
            },
            {
                "action_id": "K4",
                "dataset_specific_action_id": "JUMP_DNA_RNA_ER_AGP",
                "candidate_priority": 2,
                "planned_for_dataset": "true",
                "candidate_eligible": "true",
                "channel_bundle": "DNA|RNA|ER|AGP",
                "is_fallback_action": "false",
                "is_authorized_increment": "true",
            },
        ]
        planned = [
            {
                "unit_id": unit["unit_id"],
                "action_id": action["action_id"],
                "assay_planned": "true",
                "planned_channel_bundle": action["channel_bundle"],
                "planned_replicate_count": 4,
                "planned_site_count": 2,
                "pre_imaging_design_row_id": (
                    f"ROW_{unit['unit_id']}_{action['action_id']}"
                ),
            }
            for unit in units
            for action in actions
        ]
        write_csv(self.units_path, units)
        write_csv(self.actions_path, actions)
        write_csv(self.planned_path, planned)
        self._write_freeze()
        self.manifest = self.tmp / "broker_manifest.json"
        self._write_manifest()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _write_freeze(self, **updates: object) -> None:
        freeze = {
            "schema": "OPAL_V3_JUMP_NATIVE_ADAPTER_FREEZE_V1",
            "adapter_id": "SYNTHETIC_DEVELOPMENT_FROZEN_ADAPTER",
            "k2_channels": "DNA|RNA",
            "k4_channels": "DNA|RNA|ER|AGP",
            "preprocessing_bundle_sha256": sha256_file(
                self.binding_paths["preprocessing_bundle_manifest"]
            ),
            "external_gallery_sha256": sha256_file(
                self.binding_paths["external_gallery_manifest"]
            ),
            "query_reference_split_salt": "SYNTHETIC_FROZEN_SPLIT",
            "distance_metric": "COSINE_DISTANCE",
            "tie_breaking_rule": "LEXICOGRAPHIC_UNIT_ID",
            "target_fitted_normalization_forbidden": True,
            "native_incremental_cost_frozen": True,
            "native_incremental_cost": 0.02,
            "native_cost_evidence_sha256": sha256_file(
                self.binding_paths["native_cost_evidence"]
            ),
            "cost_utility_scale_mapping": "FROZEN_LINEAR_DEVELOPMENT_MAPPING",
            "strict_positive_gain_margin": 0.005,
            "executed_gain_bounds": [-1.02, 0.98],
            "image_failure_taxonomy_frozen": True,
            "failure_taxonomy_sha256": sha256_file(
                self.binding_paths["failure_taxonomy"]
            ),
        }
        freeze.update(updates)
        self.binding_paths["adapter_freeze"].write_text(json.dumps(freeze))

    def _write_manifest(self, **updates: object) -> None:
        manifest = {
            "schema": "OPAL_V3_OUTCOME_INDEPENDENT_ASSAY_MANIFEST_V1",
            "adapter_schema": "OPAL_V3_JUMP_STAGE_A_BROKER_MANIFEST_V1",
            "manifest_kind": "PLANNED_ASSAY_DESIGN",
            "target_id": "JUMP_CPG0016_ADAPTIVE_MICROSCOPY",
            "release_id": "SYNTHETIC_BROKER_RELEASE_V1",
            "broker_name": "SYNTHETIC_INDEPENDENT_BROKER",
            "access_control_owner": "SYNTHETIC_ACCESS_OWNER",
            "broker_independence_basis": "SEPARATE_TEST_PROCESS_AND_STORAGE",
            "created_by_independent_broker": True,
            "independent_broker_attestation": (
                "Only pre-imaging design records were released."
            ),
            "author_nonaccess_attestation": (
                "The synthetic authors did not access target outcomes."
            ),
            "access_log_id": "SYNTHETIC_IMMUTABLE_LOG_V1",
            "outcome_columns_physically_absent": True,
            "outcome_storage_inaccessible_to_stage_a": True,
            "source_design_manifest_predates_imaging_or_response_measurement": True,
            "metadata_release_uses_post_assay_survival_or_qc": False,
            "development_overlap_audit_uses_design_fields_only": True,
            "scaffold_split_frozen": True,
            "source_design_manifest_sha256": sha256_file(
                self.binding_paths["source_design_manifest"]
            ),
            "files": {
                "units": {
                    "path": self.units_path.name,
                    "sha256": sha256_file(self.units_path),
                },
                "actions": {
                    "path": self.actions_path.name,
                    "sha256": sha256_file(self.actions_path),
                },
                "planned_assays": {
                    "path": self.planned_path.name,
                    "sha256": sha256_file(self.planned_path),
                },
            },
            "binding_records": {
                label: {"path": path.name, "sha256": sha256_file(path)}
                for label, path in self.binding_paths.items()
            },
        }
        manifest.update(updates)
        self.manifest.write_text(json.dumps(manifest))

    def test_complete_outcome_blind_packet_passes_and_binds_scaffold_split(self):
        result = run_jump_stage_a_readiness(
            self.manifest,
            self.config,
            self.tmp / "output",
        )
        self.assertEqual(result["status"], "STAGE_A_GO")
        self.assertTrue(result["jump_native_adapter_validated"])
        self.assertTrue(result["stage_a_eligible"])
        self.assertFalse(result["target_selected"])
        self.assertFalse(result["image_or_profile_data_used"])
        with (self.tmp / "output/unit_partitions.csv").open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        partitions_by_scaffold: dict[str, set[str]] = {}
        for row in rows:
            partitions_by_scaffold.setdefault(
                row["split_group_id"], set()
            ).add(row["partition"])
        self.assertTrue(
            all(len(partitions) == 1 for partitions in partitions_by_scaffold.values())
        )

    def test_placeholder_broker_is_no_go_without_stage_a_seal(self):
        self._write_manifest(broker_name="REPLACE_WITH_BROKER")
        result = run_jump_stage_a_readiness(
            self.manifest,
            self.config,
            self.tmp / "placeholder_output",
        )
        self.assertEqual(result["status"], "STAGE_A_NO_GO")
        self.assertFalse((self.tmp / "placeholder_output/stage_a_seal.json").exists())

    def test_image_derived_column_is_rejected(self):
        with self.units_path.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        for row in rows:
            row["image_qc"] = "true"
        write_csv(self.units_path, rows)
        self._write_manifest()
        result = run_jump_stage_a_readiness(
            self.manifest,
            self.config,
            self.tmp / "outcome_column_output",
        )
        self.assertEqual(result["status"], "STAGE_A_NO_GO")
        self.assertIn("forbidden", result["blockers"][0])

    def test_unfrozen_native_cost_is_no_go(self):
        self._write_freeze(native_incremental_cost_frozen=False)
        self._write_manifest()
        result = run_jump_stage_a_readiness(
            self.manifest,
            self.config,
            self.tmp / "cost_output",
        )
        self.assertEqual(result["status"], "STAGE_A_NO_GO")
        self.assertIn("cost", result["blockers"][0])

    def test_binding_hash_mismatch_is_no_go(self):
        manifest = json.loads(self.manifest.read_text())
        manifest["binding_records"]["access_log_snapshot"]["sha256"] = (
            hashlib.sha256(b"wrong").hexdigest()
        )
        self.manifest.write_text(json.dumps(manifest))
        result = run_jump_stage_a_readiness(
            self.manifest,
            self.config,
            self.tmp / "hash_output",
        )
        self.assertEqual(result["status"], "STAGE_A_NO_GO")
        self.assertIn("hash mismatch", result["blockers"][0])


if __name__ == "__main__":
    unittest.main()
