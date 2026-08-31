"""Primary-only contract tests for the authenticated frame/state adapter."""

from __future__ import annotations

import hashlib
import unittest
from types import MappingProxyType

from EXECUTION import frame_state_authority as adapter
from EXECUTION import state_machine as state_module
from gate1lib import frame_builder as frame_module
from gate1lib import gctx_reader
from gate1lib.frame_builder import issue_model_binding_pair, issue_partition_value_grant
from gate1model import authority as model_authority


def _official_frame() -> frame_module.PrivateRetainedFrame:
    direct_ids = {f"BRD-TEST-{index:04d}" for index in range(105)}
    component_by_id = {
        direct_id: frame_module._model_component_bytes((direct_id,), direct_ids)
        for direct_id in sorted(direct_ids)
    }
    partition_by_component = frame_module._assign_partitions(
        tuple(component_by_id.values()), frame_module._OFFICIAL_EXPECTATIONS
    )
    partition_components = MappingProxyType(
        {
            partition: tuple(
                sorted(
                    component
                    for component, assigned in partition_by_component.items()
                    if assigned == partition
                )
            )
            for partition in frame_module.PARTITIONS
        }
    )
    component_members = MappingProxyType(
        {component_by_id[direct_id]: (direct_id,) for direct_id in sorted(direct_ids)}
    )
    ordered_ids = tuple(sorted(direct_ids))
    records: dict[bytes, frame_module._EpisodeRecord] = {}
    for index in range(frame_module.OFFICIAL_PRIMARY_COUNT):
        direct_id = ordered_ids[index % len(ordered_ids)]
        key = frame_module._EpisodeKey(
            "LJP005" if index % 2 == 0 else "LJP006",
            ("BT20", "HS578T", "MCF10A", "MCF7", "MDAMB231", "SKBR3")[
                index % 6
            ],
            direct_id,
            str(index + 1),
        )
        episode = frame_module._model_episode_bytes(key, (direct_id,))
        component = component_by_id[direct_id]
        records[episode] = frame_module._EpisodeRecord(
            key,
            episode,
            component,
            partition_by_component[component],
            frame_module._SignatureRecord(f"X-{index:05d}", (f"DX-{index:05d}",)),
            frame_module._SignatureRecord(f"Z-{index:05d}", (f"DZ-{index:05d}",)),
            tuple(
                frame_module._GrRowLocator(index * 6 + offset, 1, f"R{offset}")
                for offset in range(3)
            ),
            (key.batch, key.cell),
        )

    primary = tuple(sorted(records))
    required = frame_module._required_signature_plan(records)
    component_digest = frame_module._hash_records(
        b"LINCS_LJP_RETAINED_COMPONENT_SET_V1\x00", component_members
    )
    primary_digest = frame_module._hash_records(
        b"LINCS_LJP_PRIMARY_EPISODE_SET_V1\x00", primary
    )
    frame_rows = []
    for episode in primary:
        partition = records[episode].partition.encode("ascii")
        frame_rows.append(
            frame_module._u32(len(episode), "TEST")
            + episode
            + frame_module._u32(len(partition), "TEST")
            + partition
            + bytes.fromhex(required.plan_sha256)
        )
    retained_digest = frame_module._hash_records(
        b"LINCS_LJP_PRIMARY_RETAINED_FRAME_V2\x00", frame_rows
    )
    source_digest = hashlib.sha256(b"official-test-source-manifest").hexdigest()
    plan_payload = {
        "data_contract_sha256": model_authority.DATA_CONTRACT_SHA256,
        "partition_component_counts": dict(frame_module.OFFICIAL_PARTITION_COUNTS),
        "primary_episode_count": frame_module.OFFICIAL_PRIMARY_COUNT,
        "primary_episode_set_sha256": primary_digest,
        "required_x_signature_ids": list(required.required_x_signature_ids),
        "required_z_signature_ids": list(required.required_z_signature_ids),
        "retained_frame_sha256": retained_digest,
        "singleton_component_count": frame_module.OFFICIAL_COMPONENT_COUNT,
        "singleton_component_set_sha256": component_digest,
        "source_manifest_sha256": source_digest,
    }
    binding = gctx_reader.RetainedFramePlanBinding(
        data_contract_sha256=model_authority.DATA_CONTRACT_SHA256,
        source_manifest_sha256=source_digest,
        singleton_component_count=frame_module.OFFICIAL_COMPONENT_COUNT,
        singleton_component_set_sha256=component_digest,
        primary_episode_count=frame_module.OFFICIAL_PRIMARY_COUNT,
        primary_episode_set_sha256=primary_digest,
        retained_frame_sha256=retained_digest,
        partition_component_counts=frame_module.OFFICIAL_PARTITION_COUNTS,
        required_x_signature_ids=required.required_x_signature_ids,
        required_z_signature_ids=required.required_z_signature_ids,
        plan_sha256=gctx_reader._retained_frame_plan_digest(plan_payload),
        provenance="OFFICIAL",
        _seal=gctx_reader._RETAINED_FRAME_PLAN_SEAL,
    )
    excluded = MappingProxyType(
        {
            "action_authorized": False,
            "components": 2,
            "cross_source_candidate_inventory_direct_ids": 1,
            "direct_ids": 2,
            "episodes": 70,
            "identifiers_returned": False,
            "overlap_with_primary_direct_ids": 0,
            "overlap_with_primary_components": 0,
            "partitioned": False,
            "registry_authorized": False,
            "role": "DESCRIPTIVE_OUT_OF_ESTIMAND_LIMITATION",
            "sensitivity_authorized": False,
            "signature_only_direct_ids": 1,
        }
    )
    return frame_module.PrivateRetainedFrame(
        plan_binding=binding,
        required_signatures=required,
        records=MappingProxyType(records),
        component_members=component_members,
        partition_components=partition_components,
        primary_episode_bytes=primary,
        singleton_component_set_sha256=component_digest,
        primary_episode_set_sha256=primary_digest,
        retained_frame_sha256=retained_digest,
        source_manifest_sha256=source_digest,
        excluded_xz_without_m=excluded,
        structural_custody=MappingProxyType({}),
        _gr_reader=frame_module._MemoryGrReader(b""),
        _seal=frame_module._FRAME_SEAL,
    )


def _production_capability(
    stage: str, frame: frame_module.PrivateRetainedFrame
) -> state_module.StageAccessCapability:
    return state_module.StageAccessCapability(
        stage,
        7,
        hashlib.sha256(b"package").hexdigest(),
        hashlib.sha256(b"head").hexdigest(),
        expected_source_sha256=frame.source_manifest_sha256,
        _enrollment=state_module._PRODUCTION_ENROLLMENT,
        _seal=state_module._STAGE_CAPABILITY_SEAL,
    )


def _consume_labels(
    frame: frame_module.PrivateRetainedFrame,
    capability: state_module.StageAccessCapability,
    labels: frozenset[tuple[str, str]],
) -> None:
    for partition, timepoint in sorted(labels):
        grant = issue_partition_value_grant(
            frame, capability, partition=partition, timepoint=timepoint
        )
        state_module._consume_gate1_value_grant(
            grant,
            partition=partition,
            timepoint=timepoint,
            frame_sha256=frame.retained_frame_sha256,
            source_sha256=frame.source_manifest_sha256,
            provenance="OFFICIAL",
        )


class FrameStateAuthorityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.frame = _official_frame()

    def setUp(self) -> None:
        authority = adapter.PRODUCTION_BINDING_AUTHORITY
        authority._registrations.clear()
        authority._pair_success.clear()
        authority._registry_commitments.clear()

    def _episodes(self, partition: str) -> tuple[bytes, ...]:
        return tuple(
            sorted(
                episode
                for episode, row in self.frame.records.items()
                if row.partition == partition
            )
        )

    def _verify_pair(
        self, pair: object, *, partition: str, scope: str
    ) -> model_authority.PartitionStamp:
        stamp = model_authority.verify_official_partition_binding(
            pair.partition_binding,
            self.frame.partition_components[partition],
            expected_partition=partition,
            use_scope=scope,
        )
        model_authority.verify_official_frame_binding(
            pair.frame_binding,
            self._episodes(partition),
            frame_kind="PRIMARY",
            partition_stamp=stamp,
            use_scope=scope,
        )
        return stamp

    def _commit_support_registry(self, partition: str, registry: str) -> None:
        scope = f"{partition}_PRIMARY_PREOUTCOME_SUPPORT"
        policy = adapter._SCOPE_POLICIES[scope]
        capability = _production_capability("SUPPORT", self.frame)
        _consume_labels(self.frame, capability, policy.required_labels)
        pair = issue_model_binding_pair(
            self.frame,
            capability,
            partition=partition,
            frame_kind="PRIMARY",
            use_scope=scope,
            preoutcome_registry_sha256=registry,
        )
        self._verify_pair(pair, partition=partition, scope=scope)

    def test_primary_only_authority_wiring_and_frame(self) -> None:
        self.assertIs(
            model_authority._PRODUCTION_AUTHORITY,
            adapter.PRODUCTION_BINDING_AUTHORITY,
        )
        self.assertEqual(model_authority.FRAME_IDS, {"PRIMARY": b"PRIMARY_LOCKED_4049"})
        self.assertEqual(len(self.frame.records), 4_049)
        self.assertEqual(set(self.frame.records), set(self.frame.primary_episode_bytes))
        self.assertEqual(self.frame.excluded_xz_without_m["episodes"], 70)
        self.assertFalse(self.frame.excluded_xz_without_m["identifiers_returned"])
        self.assertFalse(self.frame.excluded_xz_without_m["action_authorized"])

    def test_exact_pair_is_one_use_and_rejects_nonprimary_kind(self) -> None:
        scope = "LEARN_PRIMARY_FIT"
        policy = adapter._SCOPE_POLICIES[scope]
        capability = _production_capability("DEVELOPMENT", self.frame)
        _consume_labels(self.frame, capability, policy.required_labels)
        pair = issue_model_binding_pair(
            self.frame,
            capability,
            partition="LEARN",
            frame_kind="PRIMARY",
            use_scope=scope,
        )
        self._verify_pair(pair, partition="LEARN", scope=scope)
        with self.assertRaises(Exception):
            model_authority.verify_official_partition_binding(
                pair.partition_binding,
                self.frame.partition_components["LEARN"],
                expected_partition="LEARN",
                use_scope=scope,
            )
        other = _production_capability("DEVELOPMENT", self.frame)
        _consume_labels(self.frame, other, policy.required_labels)
        with self.assertRaises(Exception):
            issue_model_binding_pair(
                self.frame,
                other,
                partition="LEARN",
                frame_kind="EXCLUDED",
                use_scope=scope,
            )

    def test_scope_table_is_primary_only_and_all_scopes_authenticate(self) -> None:
        self.assertEqual(set(adapter._SCOPE_POLICIES), set(model_authority.USE_SCOPES))
        self.assertTrue(
            all(policy.frame_kind == "PRIMARY" for policy in adapter._SCOPE_POLICIES.values())
        )
        registries = {
            "CERTIFICATION": hashlib.sha256(b"cert-registry").hexdigest(),
            "FINAL_LOCK": hashlib.sha256(b"final-registry").hexdigest(),
        }
        for partition, registry in registries.items():
            self._commit_support_registry(partition, registry)
        for scope, policy in adapter._SCOPE_POLICIES.items():
            with self.subTest(scope=scope):
                capability = _production_capability(policy.stage, self.frame)
                _consume_labels(self.frame, capability, policy.required_labels)
                pair = issue_model_binding_pair(
                    self.frame,
                    capability,
                    partition=policy.partition,
                    frame_kind="PRIMARY",
                    use_scope=scope,
                    preoutcome_registry_sha256=(
                        registries[policy.partition] if policy.registry_required else None
                    ),
                )
                self._verify_pair(pair, partition=policy.partition, scope=scope)

    def test_generation_has_no_registry_cycle_and_evaluation_requires_commit(self) -> None:
        generation = "CERTIFICATION_PRIMARY_X_PREDICTION"
        policy = adapter._SCOPE_POLICIES[generation]
        capability = _production_capability("SUPPORT", self.frame)
        _consume_labels(self.frame, capability, policy.required_labels)
        with self.assertRaises(Exception):
            issue_model_binding_pair(
                self.frame,
                capability,
                partition="CERTIFICATION",
                frame_kind="PRIMARY",
                use_scope=generation,
                preoutcome_registry_sha256=hashlib.sha256(b"early").hexdigest(),
            )

        registry = hashlib.sha256(b"registry").hexdigest()
        evaluation = "CERTIFICATION_PRIMARY_EVALUATION"
        eval_policy = adapter._SCOPE_POLICIES[evaluation]
        uncommitted = _production_capability("CERTIFICATION", self.frame)
        _consume_labels(self.frame, uncommitted, eval_policy.required_labels)
        with self.assertRaises(Exception):
            issue_model_binding_pair(
                self.frame,
                uncommitted,
                partition="CERTIFICATION",
                frame_kind="PRIMARY",
                use_scope=evaluation,
                preoutcome_registry_sha256=registry,
            )
        self._commit_support_registry("CERTIFICATION", registry)
        committed = _production_capability("CERTIFICATION", self.frame)
        _consume_labels(self.frame, committed, eval_policy.required_labels)
        pair = issue_model_binding_pair(
            self.frame,
            committed,
            partition="CERTIFICATION",
            frame_kind="PRIMARY",
            use_scope=evaluation,
            preoutcome_registry_sha256=registry,
        )
        self._verify_pair(pair, partition="CERTIFICATION", scope=evaluation)

    def test_missing_label_wrong_stage_and_frame_mutation_fail_closed(self) -> None:
        scope = "FINAL_LOCK_PRIMARY_X_PREDICTION"
        policy = adapter._SCOPE_POLICIES[scope]
        incomplete = _production_capability("SUPPORT", self.frame)
        _consume_labels(
            self.frame,
            incomplete,
            frozenset(tuple(policy.required_labels)[:-1]),
        )
        with self.assertRaises(Exception):
            issue_model_binding_pair(
                self.frame,
                incomplete,
                partition="FINAL_LOCK",
                frame_kind="PRIMARY",
                use_scope=scope,
            )
        wrong_stage = _production_capability("FINAL", self.frame)
        with self.assertRaises(Exception):
            issue_model_binding_pair(
                self.frame,
                wrong_stage,
                partition="FINAL_LOCK",
                frame_kind="PRIMARY",
                use_scope=scope,
            )

        valid = _production_capability("SUPPORT", self.frame)
        _consume_labels(self.frame, valid, policy.required_labels)
        pair = issue_model_binding_pair(
            self.frame,
            valid,
            partition="FINAL_LOCK",
            frame_kind="PRIMARY",
            use_scope=scope,
        )
        original = self.frame.source_manifest_sha256
        object.__setattr__(self.frame, "source_manifest_sha256", "f" * 64)
        try:
            with self.assertRaises(Exception):
                model_authority.verify_official_partition_binding(
                    pair.partition_binding,
                    self.frame.partition_components["FINAL_LOCK"],
                    expected_partition="FINAL_LOCK",
                    use_scope=scope,
                )
        finally:
            object.__setattr__(self.frame, "source_manifest_sha256", original)


if __name__ == "__main__":
    unittest.main()
