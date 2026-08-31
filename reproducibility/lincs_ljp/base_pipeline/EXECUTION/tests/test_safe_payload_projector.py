from __future__ import annotations

import dataclasses
import hashlib
import json
import unittest
from types import MappingProxyType
from unittest import mock

from EXECUTION.private_artifact_manifest import (
    _MANIFEST_DOMAIN,
    PrivateArtifactManifestError,
    build_private_artifact_manifest,
    validate_private_artifact_manifest,
)
from EXECUTION.safe_payload_projector import (
    MODEL_MODULE_MANIFEST_SHA256,
    RETURN_CONTRACT_SHA256,
    PROJECTOR_PROTOCOL_ID,
    SafeCertificationPayload,
    SafeFinalPayload,
    SafePayloadProjectorError,
    SafeSupportPayload,
    project_certification_payload,
    project_final_payload,
    project_support_payload,
    sanitize_closed_failure,
    validate_safe_certification_payload,
    validate_safe_final_payload,
    validate_safe_support_payload,
)
from RETURN_CONTRACT import safe_return_contract as return_contract
from gate1model.errors import ModelContractError, ModelFailureCode
from gate1model.projections import _make_outcome_projection, _make_support_projection


def _h(index: int) -> str:
    return format(index, "064x")


RULE_SHA256 = _h(1)
MODEL_PAIR_SHA256 = _h(2)
DEVELOPMENT_SHA256 = _h(30)
BASELINE_SHA256 = _h(31)

PARTITION_COMMITMENTS = {
    "CERTIFICATION": {
        "registry": _h(3),
        "evaluation": _h(7),
        "frame": _h(11),
        "action": _h(15),
        "prediction": _h(19),
    },
    "FINAL_LOCK": {
        "registry": _h(5),
        "evaluation": _h(9),
        "frame": _h(13),
        "action": _h(17),
        "prediction": _h(21),
    },
}


def _plain(value: object) -> object:
    if isinstance(value, dict | MappingProxyType):
        return {key: _plain(value[key]) for key in value}
    if type(value) is tuple:
        return [_plain(item) for item in value]
    return value


def _support_projection(partition: str, *, extra_field: bool = False):
    values = PARTITION_COMMITMENTS[partition]
    row = {
        "primary_components": 21,
        "primary_episodes": 810 if partition == "CERTIFICATION" else 809,
        "activated_components": 15,
        "activated_primary_episodes": 500,
        "component_equal_activation_fraction": 0.62,
        "represented_groups": 10,
        "represented_batches": 2,
        "represented_cells": 6,
        "max_component_equal_action_weight_share": 0.30,
        "primary_action_registry_sha256": values["registry"],
    }
    if extra_field:
        row["private_path"] = "/secret/source.gctx"
    provenance = {
        "calibration_rule_sha256": RULE_SHA256,
        "method_id": "PRIMARY",
        "model_pair_sha256": MODEL_PAIR_SHA256,
        "partition": partition,
        "primary_action_result_sha256": values["action"],
        "primary_frame_kind": "PRIMARY",
        "primary_frame_sha256": values["frame"],
        "primary_registry_sha256": values["registry"],
    }
    return _make_support_projection(row, provenance)


def _outcome_projection(
    partition: str,
    *,
    extra_field: bool = False,
    zero_diagnostics: bool = False,
    selected_unevaluable: int = 2,
):
    values = PARTITION_COMMITMENTS[partition]
    row = {
        "partition": partition,
        "frame_kind": "PRIMARY",
        "committed_primary_registry_sha256": values["registry"],
        "evaluation_artifact_sha256": values["evaluation"],
        "evaluated_components": 21,
        "activated_components": 15,
        "selected_primary_episodes": 500,
        "selected_unevaluable_primary_episodes": selected_unevaluable,
        "fdp_ucb": 0.30,
        "value_lcb": 0.10,
        "twelve_group_diagnostics": {
            "groups_evaluated": 12,
            "absolute_contribution_share_min": None if zero_diagnostics else 0.01,
            "absolute_contribution_share_max": None if zero_diagnostics else 0.30,
            "leave_one_group_out_value_min": None if zero_diagnostics else 0.03,
            "leave_one_group_out_value_max": None if zero_diagnostics else 0.15,
            "zero_absolute_contribution_denominator": zero_diagnostics,
            "zero_remaining_episode_component": zero_diagnostics,
        },
    }
    if extra_field:
        row["direct_id"] = "SECRET-COMPOUND"
    provenance = {
        "calibration_rule_sha256": RULE_SHA256,
        "method_id": "PRIMARY",
        "model_pair_sha256": MODEL_PAIR_SHA256,
        "partition": partition,
        "primary_action_result_sha256": values["action"],
        "primary_evaluation_artifact_sha256": values["evaluation"],
        "primary_frame_kind": "PRIMARY",
        "primary_frame_sha256": values["frame"],
        "primary_prediction_artifact_sha256": values["prediction"],
        "primary_registry_sha256": values["registry"],
    }
    return _make_outcome_projection(row, provenance)


class SafePayloadProjectorV2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cert_support_projection = _support_projection("CERTIFICATION")
        cls.final_support_projection = _support_projection("FINAL_LOCK")
        cls.cert_outcome_projection = _outcome_projection("CERTIFICATION")
        cls.final_outcome_projection = _outcome_projection("FINAL_LOCK")
        cls.support_payload = project_support_payload(
            cls.cert_support_projection,
            cls.final_support_projection,
        )
        cls.certification_payload = project_certification_payload(
            cls.support_payload,
            cls.cert_outcome_projection,
        )
        cls.final_payload = project_final_payload(
            cls.support_payload,
            cls.certification_payload,
            cls.final_outcome_projection,
        )

    def test_v2_protocol_and_exact_sealed_chain(self) -> None:
        self.assertEqual(
            PROJECTOR_PROTOCOL_ID,
            "LINCS_LJP_GATE1_SAFE_PAYLOAD_PROJECTOR_V2_20260820",
        )
        self.assertIs(type(self.support_payload), SafeSupportPayload)
        self.assertIs(type(self.certification_payload), SafeCertificationPayload)
        self.assertIs(type(self.final_payload), SafeFinalPayload)
        self.assertEqual(
            validate_safe_support_payload(self.support_payload),
            self.support_payload.payload_sha256,
        )
        self.assertEqual(
            validate_safe_certification_payload(self.certification_payload),
            self.certification_payload.payload_sha256,
        )
        self.assertEqual(
            validate_safe_final_payload(self.final_payload),
            self.final_payload.payload_sha256,
        )

    def test_support_is_primary_only_and_root_is_recomputed(self) -> None:
        outward = _plain(self.support_payload.support)
        self.assertNotIn("known70", json.dumps(outward))
        self.assertEqual(
            set(outward["artifact_hashes"]),
            {
                "calibration_rule_sha256",
                "model_pair_sha256",
                "primary_action_registry_manifest_sha256",
                "all_methods_action_registry_manifest_sha256",
            },
        )
        expected = return_contract.build_primary_registry_commitment_hashes(
            {
                "CERTIFICATION/PRIMARY": _h(3),
                "FINAL_LOCK/PRIMARY": _h(5),
            },
            calibration_rule_sha256=RULE_SHA256,
            model_pair_sha256=MODEL_PAIR_SHA256,
        )
        for key, value in expected.items():
            self.assertEqual(outward["artifact_hashes"][key], value)

    def test_outcomes_are_primary_only_and_retain_e0_count(self) -> None:
        certification = _plain(self.certification_payload.certification)
        final = _plain(self.final_payload.final)
        for row in (certification, final):
            text = json.dumps(row)
            self.assertNotIn("known70", text)
            self.assertNotIn("sensitivity", text)
            self.assertEqual(row["frame_kind"], "PRIMARY")
            self.assertEqual(row["selected_unevaluable_primary_episodes"], 2)

    def test_private_manifest_is_primary_only_and_canonical(self) -> None:
        artifact = build_private_artifact_manifest(
            development_artifact_manifest_sha256=DEVELOPMENT_SHA256,
            baseline_registry_manifest_sha256=BASELINE_SHA256,
            support_payload=self.support_payload,
            certification_payload=self.certification_payload,
            final_payload=self.final_payload,
        )
        self.assertEqual(
            validate_private_artifact_manifest(artifact),
            artifact.manifest_sha256,
        )
        decoded = json.loads(artifact.canonical_bytes.decode("ascii"))
        self.assertEqual(decoded, _plain(artifact.manifest))
        self.assertEqual(
            set(decoded["registry_commitments"]["leaves"]),
            {"CERTIFICATION/PRIMARY", "FINAL_LOCK/PRIMARY"},
        )
        self.assertEqual(
            set(decoded["registry_commitments"]["roots"]),
            {
                "primary_action_registry_manifest_sha256",
                "all_methods_action_registry_manifest_sha256",
            },
        )
        self.assertNotIn("known70", json.dumps(decoded))
        self.assertEqual(
            artifact.manifest_sha256,
            hashlib.sha256(_MANIFEST_DOMAIN + artifact.canonical_bytes).hexdigest(),
        )
        self.assertEqual(
            decoded["frozen_dependencies"]["model_module_manifest_sha256"],
            MODEL_MODULE_MANIFEST_SHA256,
        )
        self.assertEqual(
            decoded["frozen_dependencies"]["safe_return_contract_sha256"],
            RETURN_CONTRACT_SHA256,
        )

    def test_private_manifest_coverage_is_chain_derived(self) -> None:
        support_only = build_private_artifact_manifest(
            development_artifact_manifest_sha256=DEVELOPMENT_SHA256,
            baseline_registry_manifest_sha256=BASELINE_SHA256,
            support_payload=self.support_payload,
        )
        through_certification = build_private_artifact_manifest(
            development_artifact_manifest_sha256=DEVELOPMENT_SHA256,
            baseline_registry_manifest_sha256=BASELINE_SHA256,
            support_payload=self.support_payload,
            certification_payload=self.certification_payload,
        )
        self.assertEqual(support_only.manifest["coverage"], "SUPPORT")
        self.assertEqual(
            through_certification.manifest["coverage"], "CERTIFICATION"
        )
        with self.assertRaises(PrivateArtifactManifestError):
            build_private_artifact_manifest(
                development_artifact_manifest_sha256=DEVELOPMENT_SHA256,
                baseline_registry_manifest_sha256=BASELINE_SHA256,
                support_payload=self.support_payload,
                final_payload=self.final_payload,
            )

    def test_bare_dict_and_extra_private_fields_fail_closed(self) -> None:
        with self.assertRaises(SafePayloadProjectorError):
            project_support_payload(
                dict(self.cert_support_projection.return_row),
                self.final_support_projection,
            )
        extra_support = _support_projection("CERTIFICATION", extra_field=True)
        with self.assertRaises(SafePayloadProjectorError):
            project_support_payload(extra_support, self.final_support_projection)
        extra_outcome = _outcome_projection("CERTIFICATION", extra_field=True)
        with self.assertRaises(SafePayloadProjectorError):
            project_certification_payload(self.support_payload, extra_outcome)

    def test_payload_mapping_digest_and_chain_tamper_fail_closed(self) -> None:
        tampered = dict(self.support_payload.support)
        tampered["extra"] = "SECRET-COMPOUND"
        with self.assertRaises(SafePayloadProjectorError):
            dataclasses.replace(
                self.support_payload,
                support=MappingProxyType(tampered),
            )
        with self.assertRaises(SafePayloadProjectorError):
            dataclasses.replace(self.final_payload, payload_sha256="f" * 64)
        second_support = project_support_payload(
            self.cert_support_projection,
            self.final_support_projection,
        )
        second_certification = project_certification_payload(
            second_support,
            self.cert_outcome_projection,
        )
        with self.assertRaises(SafePayloadProjectorError):
            project_final_payload(
                self.support_payload,
                second_certification,
                self.final_outcome_projection,
            )

    def test_partition_swap_or_registry_replacement_fails_closed(self) -> None:
        with self.assertRaises(SafePayloadProjectorError):
            project_support_payload(
                self.final_support_projection,
                self.cert_support_projection,
            )
        with self.assertRaises(SafePayloadProjectorError):
            project_certification_payload(
                self.support_payload,
                self.final_outcome_projection,
            )
        row = dict(self.cert_outcome_projection.return_row)
        provenance = dict(self.cert_outcome_projection.provenance)
        row["committed_primary_registry_sha256"] = _h(5)
        provenance["primary_registry_sha256"] = _h(5)
        replaced = _make_outcome_projection(row, provenance)
        with self.assertRaises(SafePayloadProjectorError):
            project_certification_payload(self.support_payload, replaced)

    def test_undefined_technical_diagnostics_require_exact_nulls(self) -> None:
        zero = _outcome_projection("CERTIFICATION", zero_diagnostics=True)
        projected = project_certification_payload(self.support_payload, zero)
        diagnostics = projected.certification["twelve_group_diagnostics"]
        self.assertTrue(diagnostics["zero_absolute_contribution_denominator"])
        self.assertIsNone(diagnostics["absolute_contribution_share_min"])
        invalid_row = dict(zero.return_row)
        invalid_diagnostics = dict(invalid_row["twelve_group_diagnostics"])
        invalid_diagnostics["absolute_contribution_share_min"] = 0.01
        invalid_row["twelve_group_diagnostics"] = invalid_diagnostics
        invalid = _make_outcome_projection(invalid_row, dict(zero.provenance))
        with self.assertRaises(SafePayloadProjectorError) as caught:
            project_certification_payload(self.support_payload, invalid)
        self.assertEqual(
            caught.exception.code, "STOP_SAFE_PAYLOAD_RETURN_CONTRACT"
        )

    def test_impossible_e0_count_is_rejected_by_return_contract(self) -> None:
        invalid = _outcome_projection(
            "CERTIFICATION", selected_unevaluable=501
        )
        with self.assertRaises(SafePayloadProjectorError) as caught:
            project_certification_payload(self.support_payload, invalid)
        self.assertEqual(
            caught.exception.code, "STOP_SAFE_PAYLOAD_RETURN_CONTRACT"
        )

    def test_closed_failure_never_leaks_exception_text(self) -> None:
        failure = sanitize_closed_failure(
            ModelContractError(ModelFailureCode.STOP_CONTRACT_BINDING)
        )
        self.assertEqual(failure.code, "STOP_CONTRACT_BINDING")

        class HostileFailure(Exception):
            def __str__(self) -> str:
                raise AssertionError("must not format")

        with self.assertRaises(SafePayloadProjectorError) as caught:
            sanitize_closed_failure(
                HostileFailure("/secret/source.gctx direct-id value=0.123")
            )
        self.assertEqual(
            caught.exception.code, "STOP_SAFE_PAYLOAD_UNKNOWN_FAILURE"
        )

    def test_frozen_dependency_drift_fails_closed(self) -> None:
        with mock.patch(
            "EXECUTION.safe_payload_projector.MODEL_MODULE_MANIFEST_SHA256",
            "f" * 64,
        ):
            with self.assertRaises(SafePayloadProjectorError) as caught:
                validate_safe_support_payload(self.support_payload)
        self.assertEqual(caught.exception.code, "STOP_SAFE_PAYLOAD_DEPENDENCY")

    def test_private_manifest_tamper_and_extra_inputs_fail_closed(self) -> None:
        artifact = build_private_artifact_manifest(
            development_artifact_manifest_sha256=DEVELOPMENT_SHA256,
            baseline_registry_manifest_sha256=BASELINE_SHA256,
            support_payload=self.support_payload,
            certification_payload=self.certification_payload,
            final_payload=self.final_payload,
        )
        with self.assertRaises(PrivateArtifactManifestError):
            dataclasses.replace(artifact, manifest_sha256="f" * 64)
        with self.assertRaises(PrivateArtifactManifestError):
            build_private_artifact_manifest(
                development_artifact_manifest_sha256=DEVELOPMENT_SHA256,
                baseline_registry_manifest_sha256=BASELINE_SHA256,
                support_payload=self.support_payload,
                private_path="/secret/source.gctx",
            )


if __name__ == "__main__":
    unittest.main()
