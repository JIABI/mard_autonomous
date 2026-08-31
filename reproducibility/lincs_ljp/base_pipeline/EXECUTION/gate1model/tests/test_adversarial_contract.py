from __future__ import annotations

import dataclasses
import unittest
from types import MappingProxyType

from gate1model.authority import (
    FrameStamp,
    _make_synthetic_binding_universe,
    _parse_partition_claim,
    _verify_synthetic_frame_binding,
    _verify_synthetic_partition_binding,
)
from gate1model.comparators import build_preoutcome_action_registry
from gate1model.errors import ModelContractError, ModelFailureCode
from gate1model.features import (
    decode_episode_fields,
    encode_component,
    parse_canonical_dose_um,
    validate_episode_row_identity,
)
from gate1model.modeling import _partition_stamp_synthetic, _predict_x_only_synthetic, fit_outcome_models
from gate1model.policy import generate_x_only_action_map
from gate1model.private_types import FeatureManifest, PrivateActionResult, PrivateEpisode

from .helpers import frame_binding, manifest, partition_binding, partition_rows, runtime
from .test_comparators import action_registry, comparator_bundle
from .test_model_calibration import calibrated, learned_models


class AdversarialContractTests(unittest.TestCase):
    def test_01_pairwise_overlapping_partition_universe_is_rejected(self) -> None:
        rows = partition_rows()
        components = {
            key: tuple(sorted({row.component_bytes for row in value}))
            for key, value in rows.items()
        }
        components["FINAL_LOCK"] = components["CERTIFICATION"]
        with self.assertRaises(ModelContractError) as context:
            _make_synthetic_binding_universe(components)
        self.assertEqual(context.exception.code, ModelFailureCode.STOP_SPLIT_OR_CROSSFIT_LEAKAGE)

    def test_02_plain_object_cannot_impersonate_partition_binding(self) -> None:
        components = tuple(sorted({row.component_bytes for row in partition_rows()["LEARN"]}))
        with self.assertRaises(ModelContractError) as context:
            _verify_synthetic_partition_binding(
                object(), components, expected_partition="LEARN", expected_count=6
            )
        self.assertEqual(context.exception.code, ModelFailureCode.STOP_CONTRACT_BINDING)

    def test_03_wrong_partition_binding_rejects_exact_rows(self) -> None:
        components = tuple(sorted({row.component_bytes for row in partition_rows()["LEARN"]}))
        with self.assertRaises(ModelContractError) as context:
            _verify_synthetic_partition_binding(
                partition_binding("CALIBRATION"),
                components,
                expected_partition="LEARN",
                expected_count=6,
            )
        self.assertEqual(context.exception.code, ModelFailureCode.STOP_SPLIT_OR_CROSSFIT_LEAKAGE)

    def test_04_production_fit_rejects_synthetic_binding_and_sanitizes_error(self) -> None:
        with self.assertRaises(ModelContractError) as context:
            fit_outcome_models(
                runtime(),
                partition_rows()["LEARN"],
                manifest(),
                partition_binding("LEARN"),
                frame_binding("LEARN", "PRIMARY", partition_rows()["LEARN"]),
            )
        self.assertEqual(str(context.exception), "STOP_CONTRACT_BINDING")
        self.assertNotIn("LEARN-", str(context.exception))

    def test_05_stale_frame_episode_set_is_rejected(self) -> None:
        rows = partition_rows()["CERTIFICATION"]
        stamp = _partition_stamp_synthetic(
            partition_binding("CERTIFICATION"), rows, partition="CERTIFICATION"
        )
        binding = frame_binding("CERTIFICATION", "PRIMARY", rows)
        with self.assertRaises(ModelContractError) as context:
            _verify_synthetic_frame_binding(
                binding,
                [row.episode_bytes for row in rows[:-1]],
                frame_kind="PRIMARY",
                partition_stamp=stamp,
            )
        self.assertEqual(context.exception.code, ModelFailureCode.STOP_CONTRACT_BINDING)

    def test_07_tampered_frame_digest_is_recomputed_and_rejected(self) -> None:
        rows = partition_rows()["CERTIFICATION"]
        original = frame_binding("CERTIFICATION", "PRIMARY", rows)
        claim = dict(original.claim)
        claim["frame_sha256"] = "0" * 64
        tampered = dataclasses.replace(original, claim=MappingProxyType(claim))
        stamp = _partition_stamp_synthetic(
            partition_binding("CERTIFICATION"), rows, partition="CERTIFICATION"
        )
        with self.assertRaises(ModelContractError):
            _verify_synthetic_frame_binding(
                tampered,
                [row.episode_bytes for row in rows],
                frame_kind="PRIMARY",
                partition_stamp=stamp,
            )

    def test_08_tampered_plan_binding_is_rejected(self) -> None:
        rows = partition_rows()["CERTIFICATION"]
        original = frame_binding("CERTIFICATION", "PRIMARY", rows)
        claim = dict(original.claim)
        claim["plan_sha256"] = "1" * 64
        tampered = dataclasses.replace(original, claim=MappingProxyType(claim))
        stamp = _partition_stamp_synthetic(
            partition_binding("CERTIFICATION"), rows, partition="CERTIFICATION"
        )
        with self.assertRaises(ModelContractError):
            _verify_synthetic_frame_binding(
                tampered,
                [row.episode_bytes for row in rows],
                frame_kind="PRIMARY",
                partition_stamp=stamp,
            )

    def test_09_production_action_entry_rejects_synthetic_factory(self) -> None:
        rows = partition_rows()["CERTIFICATION"]
        predictions = _predict_x_only_synthetic(
            runtime(),
            learned_models(),
            rows,
            manifest(),
            partition_binding("CERTIFICATION"),
            frame_binding("CERTIFICATION", "PRIMARY", rows),
            partition="CERTIFICATION",
            frame_kind="PRIMARY",
        )
        with self.assertRaises(ModelContractError) as context:
            generate_x_only_action_map(
                runtime(),
                calibrated(),
                predictions,
                manifest(),
            )
        self.assertEqual(context.exception.code, ModelFailureCode.STOP_CONTRACT_BINDING)

    def test_10_noncanonical_and_zero_doses_are_rejected(self) -> None:
        for value in (b"1.0", b"01", b"1e0", b"0", b"-1", b"nan"):
            with self.subTest(value=value):
                with self.assertRaises(ModelContractError):
                    parse_canonical_dose_um(value)

    def test_11_identity_dose_and_in_memory_float_must_round_trip(self) -> None:
        source = partition_rows()["CERTIFICATION"][0]
        damaged = PrivateEpisode(
            source.episode_bytes,
            source.component_bytes,
            source.batch,
            source.cell,
            source.dose_um + 0.5,
            source.x,
            source.z,
            source.m_raw,
        )
        with self.assertRaises(ModelContractError):
            validate_episode_row_identity(damaged)

    def test_12_episode_direct_id_must_belong_to_component(self) -> None:
        source = partition_rows()["CERTIFICATION"][0]
        wrong_component = encode_component((b"OTHER",), frozenset({b"OTHER"}))
        damaged = dataclasses.replace(source, component_bytes=wrong_component)
        with self.assertRaises(ModelContractError):
            validate_episode_row_identity(damaged)

    def test_13_feature_manifest_is_deeply_immutable_and_sealed(self) -> None:
        frozen = manifest()
        with self.assertRaises(TypeError):
            frozen.category_blocks_x["cell"] = ()  # type: ignore[index]
        values = [getattr(frozen, field.name) for field in dataclasses.fields(FeatureManifest)]
        values[-1] = None
        with self.assertRaises(ModelContractError):
            FeatureManifest(*values)

    def test_17_private_result_and_frame_stamp_cannot_be_caller_constructed(self) -> None:
        stamp = action_registry().frame_stamp
        forged_frame = FrameStamp(
            stamp.frame_kind,
            stamp.frame_id,
            stamp.partition,
            stamp.record_count,
            stamp.frame_sha256,
            stamp.partition_stamp,
        )
        action = action_registry().records["PRIMARY"].action
        with self.assertRaises(ModelContractError):
            PrivateActionResult(
                action.scores,
                action.actions,
                action.artifact,
                forged_frame,
                action.provenance,
                action.score_map_sha256,
                action.action_result_sha256,
                action._capability,
            )

    def test_18_production_registry_rechecks_external_authority(self) -> None:
        primary = action_registry().records["PRIMARY"].action
        x_only_prediction = _predict_x_only_synthetic(
            runtime(),
            learned_models(),
            partition_rows()["CERTIFICATION"],
            manifest(),
            partition_binding("CERTIFICATION"),
            frame_binding("CERTIFICATION", "PRIMARY", partition_rows()["CERTIFICATION"]),
            partition="CERTIFICATION",
            frame_kind="PRIMARY",
        )
        with self.assertRaises(ModelContractError) as context:
            build_preoutcome_action_registry(
                runtime(),
                comparator_bundle(),
                calibrated(),
                x_only_prediction,
                manifest(),
                primary,
            )
        self.assertEqual(context.exception.code, ModelFailureCode.STOP_CONTRACT_BINDING)

    def test_19_malformed_public_input_never_leaks_raw_value(self) -> None:
        marker = "VERY_SECRET_EPISODE_VALUE_123"
        with self.assertRaises(ModelContractError) as context:
            decode_episode_fields(marker)  # type: ignore[arg-type]
        self.assertEqual(str(context.exception), "STOP_STRUCTURAL_CONTRACT")
        self.assertNotIn(marker, str(context.exception))

    def test_20_wrong_use_scope_claim_is_rejected(self) -> None:
        binding = partition_binding("LEARN")
        with self.assertRaises(ModelContractError):
            _parse_partition_claim(
                binding.claim,
                components=binding.components,
                expected_partition="LEARN",
                expected_count=len(binding.components),
                expected_provenance="SYNTHETIC_TEST_ONLY",
                expected_use_scope="LEARN_PRIMARY_FIT",
            )


if __name__ == "__main__":
    unittest.main()
