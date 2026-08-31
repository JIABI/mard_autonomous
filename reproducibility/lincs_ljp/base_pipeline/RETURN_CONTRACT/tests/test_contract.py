from __future__ import annotations

import json
import os
import stat
import tempfile
import unittest
import warnings
import zipfile
from pathlib import Path

from safe_return_contract import (
    CLAIM_CEILING,
    ContractError,
    ESTIMAND_SCOPE,
    MANIFESTED_FILES,
    MISSING_ONLY_GENERALIZATION,
    PACKABLE_FILES,
    PRIMARY_REGISTRY_KEYS,
    PROTOCOL_ID,
    SCHEMA_VERSION,
    build_manifest,
    build_primary_registry_commitment_hashes,
    canonical_json_bytes,
    validate_documents,
    validate_return_directory,
)
from synthetic_fixtures import ROUTE_STAGE, make_documents
from validate_return_archive import validate_archive


def decoded(documents: dict[str, bytes], name: str) -> dict:
    return json.loads(documents[name].decode("ascii"))


def resign(documents: dict[str, bytes]) -> None:
    status = decoded(documents, "RETURN_STATUS.json")
    nonmanifest = {name: documents[name] for name in MANIFESTED_FILES}
    documents["RETURN_MANIFEST.json"] = canonical_json_bytes(
        build_manifest(nonmanifest, status["stage"], status["route"])
    )


def replace_json(
    documents: dict[str, bytes],
    name: str,
    value: dict,
    *,
    update_manifest: bool = True,
) -> None:
    documents[name] = canonical_json_bytes(value)
    if update_manifest and name != "RETURN_MANIFEST.json":
        resign(documents)


def write_directory(root: Path, documents: dict[str, bytes]) -> None:
    root.mkdir()
    for name, data in documents.items():
        (root / name).write_bytes(data)


def write_archive(
    path: Path,
    documents: dict[str, bytes],
    *,
    extras: list[tuple[zipfile.ZipInfo, bytes]] | None = None,
) -> None:
    with zipfile.ZipFile(path, "w") as handle:
        for name in PACKABLE_FILES:
            member = zipfile.ZipInfo(name, date_time=(2026, 8, 20, 0, 0, 0))
            member.create_system = 3
            member.external_attr = (stat.S_IFREG | 0o600) << 16
            member.compress_type = zipfile.ZIP_DEFLATED
            handle.writestr(member, documents[name])
        for member, data in extras or []:
            handle.writestr(member, data)


class V2ClosedSchemaTests(unittest.TestCase):
    def assert_code(self, expected: str, function, *args) -> None:
        with self.assertRaises(ContractError) as caught:
            function(*args)
        self.assertEqual(caught.exception.code, expected)

    def test_all_registered_routes_validate(self) -> None:
        self.assertEqual(len(ROUTE_STAGE), 16)
        self.assertNotIn(
            "PASS_CONDITIONAL_OBSERVED_M_ROBUSTNESS_HOLD", ROUTE_STAGE
        )
        for route, stage in ROUTE_STAGE.items():
            with self.subTest(route=route):
                result = validate_documents(make_documents(route))
                self.assertEqual((result.route, result.stage), (route, stage))

    def test_v2_protocol_and_claim_are_exact(self) -> None:
        documents = make_documents()
        status = decoded(documents, "RETURN_STATUS.json")
        self.assertEqual(PROTOCOL_ID, "LINCS_LJP_GATE1_SAFE_RETURN_V2_20260820")
        self.assertEqual(SCHEMA_VERSION, "2.0")
        self.assertEqual(status["estimand_scope"], ESTIMAND_SCOPE)
        self.assertEqual(status["claim_ceiling"], CLAIM_CEILING)
        self.assertEqual(
            status["missing_only_generalization"],
            MISSING_ONLY_GENERALIZATION,
        )
        self.assertEqual(status["route"], "FINAL_PASS_COMPLETE_CASE_ONLY")

    def test_v1_documents_are_not_accepted_as_v2(self) -> None:
        documents = make_documents()
        status = decoded(documents, "RETURN_STATUS.json")
        status["protocol_id"] = "LINCS_LJP_GATE1_SAFE_RETURN_V1_20260818"
        status["schema_version"] = "1.0"
        replace_json(documents, "RETURN_STATUS.json", status)
        self.assert_code("SCHEMA_PROTOCOL_INVALID", validate_documents, documents)

    def test_v1_final_routes_are_not_valid_v2_enums(self) -> None:
        for old_route in (
            "FINAL_PASS_WITHIN_CLAIM_CEILING",
            "PASS_CONDITIONAL_OBSERVED_M_ROBUSTNESS_HOLD",
        ):
            documents = make_documents()
            status = decoded(documents, "RETURN_STATUS.json")
            status["route"] = old_route
            replace_json(
                documents,
                "RETURN_STATUS.json",
                status,
                update_manifest=False,
            )
            with self.subTest(route=old_route):
                self.assert_code(
                    "SCHEMA_ENUM_INVALID", validate_documents, documents
                )

    def test_structural_complete_case_skeleton_is_exact(self) -> None:
        aggregate = decoded(make_documents(), "SAFE_AGGREGATES.json")
        structural = aggregate["structural"]
        self.assertEqual(structural["estimand_scope"], ESTIMAND_SCOPE)
        self.assertEqual(
            structural["primary_totals"],
            {"components": 105, "direct_ids": 105, "episodes": 4049},
        )
        self.assertEqual(
            structural["excluded_xz_without_m"],
            {
                "action_authorized": False,
                "components": 2,
                "cross_source_candidate_inventory_direct_ids": 1,
                "direct_ids": 2,
                "episodes": 70,
                "identifiers_returned": False,
                "overlap_with_primary_components": 0,
                "overlap_with_primary_direct_ids": 0,
                "partitioned": False,
                "registry_authorized": False,
                "role": "DESCRIPTIVE_OUT_OF_ESTIMAND_LIMITATION",
                "sensitivity_authorized": False,
                "signature_only_direct_ids": 1,
            },
        )
        self.assertEqual(
            structural["missing_only_generalization"], "NOT_CLAIMED"
        )
        self.assertEqual(
            set(structural["partitions"]["LEARN"]),
            {"components", "primary_episodes", "nonpositive_dose_count"},
        )

    def test_pre_mapping_counts_are_hidden(self) -> None:
        for route in ("HOLD_STRUCTURAL_PREFLIGHT", "STOP_STRUCTURAL_CONTRACT"):
            aggregate = decoded(make_documents(route), "SAFE_AGGREGATES.json")
            structural = aggregate["structural"]
            self.assertTrue(
                all(value is None for value in structural["primary_totals"].values())
            )
            excluded = structural["excluded_xz_without_m"]
            numeric = {
                "components",
                "direct_ids",
                "episodes",
                "overlap_with_primary_components",
                "overlap_with_primary_direct_ids",
                "cross_source_candidate_inventory_direct_ids",
                "signature_only_direct_ids",
            }
            self.assertTrue(all(excluded[key] is None for key in numeric))
            self.assertFalse(excluded["identifiers_returned"])

    def test_mapping_pass_requires_exact_fixed_counts(self) -> None:
        documents = make_documents("GO_STRUCTURAL_PREFLIGHT")
        aggregate = decoded(documents, "SAFE_AGGREGATES.json")
        aggregate["structural"]["primary_totals"]["episodes"] = 4050
        replace_json(documents, "SAFE_AGGREGATES.json", aggregate)
        self.assert_code("SCHEMA_RANGE_INVALID", validate_documents, documents)

    def test_pre_mapping_count_disclosure_is_rejected(self) -> None:
        documents = make_documents("HOLD_STRUCTURAL_PREFLIGHT")
        aggregate = decoded(documents, "SAFE_AGGREGATES.json")
        aggregate["structural"]["primary_totals"]["components"] = 105
        replace_json(documents, "SAFE_AGGREGATES.json", aggregate)
        self.assert_code(
            "STRUCTURAL_EXCLUSION_INVALID", validate_documents, documents
        )

        documents = make_documents("HOLD_STRUCTURAL_PREFLIGHT")
        aggregate = decoded(documents, "SAFE_AGGREGATES.json")
        aggregate["structural"]["partitions"]["LEARN"]["components"] = 42
        replace_json(documents, "SAFE_AGGREGATES.json", aggregate)
        self.assert_code(
            "STRUCTURAL_EXCLUSION_INVALID", validate_documents, documents
        )

    def test_partition_known70_field_is_rejected(self) -> None:
        documents = make_documents("GO_STRUCTURAL_PREFLIGHT")
        aggregate = decoded(documents, "SAFE_AGGREGATES.json")
        aggregate["structural"]["partitions"]["LEARN"][
            "known70_episodes"
        ] = 28
        replace_json(documents, "SAFE_AGGREGATES.json", aggregate)
        self.assert_code("SCHEMA_FIELD_SET_INVALID", validate_documents, documents)

    def test_support_known70_fields_are_rejected(self) -> None:
        for field, value in (
            ("known70_episodes", 14),
            ("activated_known70_episodes", 8),
            ("known70_action_registry_sha256", "a" * 64),
        ):
            documents = make_documents()
            aggregate = decoded(documents, "SAFE_AGGREGATES.json")
            aggregate["support"]["CERTIFICATION"][field] = value
            replace_json(documents, "SAFE_AGGREGATES.json", aggregate)
            with self.subTest(field=field):
                self.assert_code(
                    "SCHEMA_FIELD_SET_INVALID", validate_documents, documents
                )

    def test_known70_sensitivity_is_rejected(self) -> None:
        documents = make_documents()
        aggregate = decoded(documents, "SAFE_AGGREGATES.json")
        aggregate["final"]["known70_sensitivity"] = {}
        replace_json(documents, "SAFE_AGGREGATES.json", aggregate)
        self.assert_code("SCHEMA_FIELD_SET_INVALID", validate_documents, documents)

    def test_primary_registry_commitment_golden_vector(self) -> None:
        registries = {
            "CERTIFICATION/PRIMARY": "1" * 64,
            "FINAL_LOCK/PRIMARY": "3" * 64,
        }
        self.assertEqual(set(registries), set(PRIMARY_REGISTRY_KEYS))
        actual = build_primary_registry_commitment_hashes(
            registries,
            calibration_rule_sha256="5" * 64,
            model_pair_sha256="6" * 64,
        )
        self.assertEqual(
            actual,
            {
                "primary_action_registry_manifest_sha256": (
                    "1703dd541c4db0cfc8093ff28103684630ff647a4d63d515572db91e49fe5e51"
                ),
                "all_methods_action_registry_manifest_sha256": (
                    "4636601f199c9f99ef6913ef2de38e80c6981b90fb6815ae1494a6266a74a12d"
                ),
            },
        )

    def test_primary_registry_root_tamper_is_rejected(self) -> None:
        for root in (
            "primary_action_registry_manifest_sha256",
            "all_methods_action_registry_manifest_sha256",
        ):
            documents = make_documents()
            aggregate = decoded(documents, "SAFE_AGGREGATES.json")
            aggregate["support"]["artifact_hashes"][root] = "f" * 64
            replace_json(documents, "SAFE_AGGREGATES.json", aggregate)
            with self.subTest(root=root):
                self.assert_code(
                    "REGISTRY_COMMITMENT_INVALID",
                    validate_documents,
                    documents,
                )

    def test_primary_registry_leaves_must_be_distinct(self) -> None:
        documents = make_documents()
        aggregate = decoded(documents, "SAFE_AGGREGATES.json")
        aggregate["support"]["FINAL_LOCK"][
            "primary_action_registry_sha256"
        ] = aggregate["support"]["CERTIFICATION"][
            "primary_action_registry_sha256"
        ]
        replace_json(documents, "SAFE_AGGREGATES.json", aggregate)
        self.assert_code("REGISTRY_COMMITMENT_INVALID", validate_documents, documents)

    def test_outcome_registry_binding_is_primary_only(self) -> None:
        documents = make_documents()
        aggregate = decoded(documents, "SAFE_AGGREGATES.json")
        aggregate["final"]["committed_primary_registry_sha256"] = "e" * 64
        replace_json(documents, "SAFE_AGGREGATES.json", aggregate)
        self.assert_code("OUTCOME_PROVENANCE_INVALID", validate_documents, documents)

    def test_selected_primary_e0_is_retained_least_favourably(self) -> None:
        documents = make_documents()
        aggregate = decoded(documents, "SAFE_AGGREGATES.json")
        aggregate["final"]["selected_unevaluable_primary_episodes"] = 501
        replace_json(documents, "SAFE_AGGREGATES.json", aggregate)
        self.assert_code("OUTCOME_STATE_INVALID", validate_documents, documents)

    def test_primary_fdp_value_and_technical_routes_are_preserved(self) -> None:
        expected = {
            "STOP_CERTIFICATION_FDP",
            "STOP_CERTIFICATION_VALUE",
            "HOLD_CERTIFICATION_TECHNICAL_INFLUENCE",
            "FINAL_FAIL_PRIMARY_GATE",
            "HOLD_FINAL_TECHNICAL_INFLUENCE",
            "FINAL_PASS_COMPLETE_CASE_ONLY",
        }
        self.assertTrue(expected.issubset(ROUTE_STAGE))

    def test_route_tamper_is_rejected(self) -> None:
        documents = make_documents()
        status = decoded(documents, "RETURN_STATUS.json")
        status["route"] = "FINAL_FAIL_PRIMARY_GATE"
        status["route_detail"] = "FINAL_FDP_UCB_ABOVE_LIMIT"
        status["scientific_gate"] = "FINAL_FAIL"
        replace_json(documents, "RETURN_STATUS.json", status)
        self.assert_code("ROUTE_MISMATCH", validate_documents, documents)

    def test_unknown_or_private_fields_are_rejected(self) -> None:
        for field, value in (
            ("compound_id", "BRD-secret"),
            ("excluded_identifiers", ["secret"]),
            ("source_locator", "/private/source"),
        ):
            documents = make_documents()
            aggregate = decoded(documents, "SAFE_AGGREGATES.json")
            aggregate["structural"][field] = value
            replace_json(documents, "SAFE_AGGREGATES.json", aggregate)
            with self.subTest(field=field):
                self.assert_code(
                    "SCHEMA_FIELD_SET_INVALID", validate_documents, documents
                )

    def test_development_model_value_fields_are_rejected(self) -> None:
        for field in ("threshold", "lambda", "coefficient", "prediction"):
            documents = make_documents("GO_DEVELOPMENT_RULE_FROZEN")
            aggregate = decoded(documents, "SAFE_AGGREGATES.json")
            aggregate["development"][field] = 0.1
            replace_json(documents, "SAFE_AGGREGATES.json", aggregate)
            with self.subTest(field=field):
                self.assert_code(
                    "SCHEMA_FIELD_SET_INVALID", validate_documents, documents
                )

    def test_boolean_and_nonfinite_numeric_values_are_rejected(self) -> None:
        documents = make_documents()
        aggregate = decoded(documents, "SAFE_AGGREGATES.json")
        aggregate["final"]["fdp_ucb"] = True
        replace_json(documents, "SAFE_AGGREGATES.json", aggregate)
        self.assert_code("SCHEMA_TYPE_INVALID", validate_documents, documents)
        for token in (b"NaN", b"Infinity", b"-Infinity"):
            documents = make_documents()
            documents["SAFE_AGGREGATES.json"] = b'{"x":' + token + b"}\n"
            with self.subTest(token=token):
                self.assert_code(
                    "JSON_NONFINITE_CONSTANT", validate_documents, documents
                )

    def test_support_and_outcome_count_contradictions_are_rejected(self) -> None:
        documents = make_documents()
        aggregate = decoded(documents, "SAFE_AGGREGATES.json")
        aggregate["support"]["CERTIFICATION"]["activated_components"] = 16
        replace_json(documents, "SAFE_AGGREGATES.json", aggregate)
        self.assert_code("OUTCOME_STATE_INVALID", validate_documents, documents)

        documents = make_documents()
        aggregate = decoded(documents, "SAFE_AGGREGATES.json")
        aggregate["support"]["FINAL_LOCK"]["activated_primary_episodes"] = 0
        replace_json(documents, "SAFE_AGGREGATES.json", aggregate)
        self.assert_code("SUPPORT_STATE_INVALID", validate_documents, documents)

    def test_technical_undefined_values_require_exact_nulls(self) -> None:
        documents = make_documents("HOLD_FINAL_TECHNICAL_INFLUENCE")
        aggregate = decoded(documents, "SAFE_AGGREGATES.json")
        diagnostics = aggregate["final"]["twelve_group_diagnostics"]
        diagnostics["zero_absolute_contribution_denominator"] = True
        replace_json(documents, "SAFE_AGGREGATES.json", aggregate)
        self.assert_code("OUTCOME_STATE_INVALID", validate_documents, documents)

    def test_custody_final_atomic_and_privacy_tamper_are_rejected(self) -> None:
        for field, value in (
            ("final_atomic_claim", "NOT_CLAIMED"),
            ("manual_value_preview", True),
            ("private_identifiers_or_rows_returned", True),
            ("scientific_episode_values_returned", True),
        ):
            documents = make_documents()
            custody = decoded(documents, "CUSTODY_SUMMARY.json")
            custody[field] = value
            replace_json(documents, "CUSTODY_SUMMARY.json", custody)
            with self.subTest(field=field):
                self.assert_code(
                    "CUSTODY_STATE_INVALID", validate_documents, documents
                )

    def test_duplicate_and_noncanonical_json_are_rejected(self) -> None:
        documents = make_documents()
        documents["RETURN_STATUS.json"] = b'{"a":1,"a":2}\n'
        self.assert_code("JSON_DUPLICATE_KEY", validate_documents, documents)
        documents = make_documents()
        status = decoded(documents, "RETURN_STATUS.json")
        documents["RETURN_STATUS.json"] = json.dumps(status, indent=2).encode()
        self.assert_code("JSON_NOT_CANONICAL", validate_documents, documents)

    def test_manifest_tamper_is_rejected(self) -> None:
        documents = make_documents()
        status = decoded(documents, "RETURN_STATUS.json")
        status["route_detail"] = "tampered"
        replace_json(
            documents,
            "RETURN_STATUS.json",
            status,
            update_manifest=False,
        )
        self.assert_code("ROUTE_DETAIL_MISMATCH", validate_documents, documents)

    def test_manifest_bytes_and_digest_are_exact(self) -> None:
        for field, value in (("bytes", 1), ("sha256", "f" * 64)):
            documents = make_documents()
            manifest = decoded(documents, "RETURN_MANIFEST.json")
            manifest["files"]["RETURN_STATUS.json"][field] = value
            replace_json(documents, "RETURN_MANIFEST.json", manifest)
            with self.subTest(field=field):
                self.assert_code(
                    "MANIFEST_MISMATCH", validate_documents, documents
                )


class FilesystemAndArchiveTests(unittest.TestCase):
    def assert_code(self, expected: str, function, *args) -> None:
        with self.assertRaises(ContractError) as caught:
            function(*args)
        self.assertEqual(caught.exception.code, expected)

    def test_exact_four_file_directory_validates(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "RETURN"
            write_directory(root, make_documents())
            self.assertEqual(
                validate_return_directory(root).route,
                "FINAL_PASS_COMPLETE_CASE_ONLY",
            )

    def test_directory_extra_and_symlink_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "RETURN"
            write_directory(root, make_documents())
            (root / "extra.txt").write_text("x")
            self.assert_code(
                "RETURN_MEMBER_SET_INVALID", validate_return_directory, root
            )

    def test_directory_hardlink_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "RETURN"
            write_directory(root, make_documents())
            original = root / "RETURN_STATUS.json"
            os.link(original, Path(temporary) / "outside-hardlink.json")
            self.assert_code(
                "RETURN_MEMBER_NOT_EXACT_REGULAR_FILE",
                validate_return_directory,
                root,
            )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "RETURN"
            write_directory(root, make_documents())
            target = root / "RETURN_STATUS.json"
            saved = root / "saved.json"
            target.rename(saved)
            os.symlink(saved.name, target)
            self.assert_code(
                "RETURN_MEMBER_SET_INVALID", validate_return_directory, root
            )

    def test_exact_four_member_archive_validates(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "return.zip"
            write_archive(path, make_documents())
            self.assertEqual(
                validate_archive(path).route,
                "FINAL_PASS_COMPLETE_CASE_ONLY",
            )

    def test_archive_extra_member_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "return.zip"
            extra = zipfile.ZipInfo("extra.json")
            extra.create_system = 3
            extra.external_attr = (stat.S_IFREG | 0o600) << 16
            write_archive(path, make_documents(), extras=[(extra, b"{}\n")])
            self.assert_code("ARCHIVE_MEMBER_SET_INVALID", validate_archive, path)

    def test_archive_duplicate_member_and_comment_are_rejected(self) -> None:
        documents = make_documents()
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "duplicate.zip"
            write_archive(path, documents)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                with zipfile.ZipFile(path, "a") as handle:
                    handle.writestr(
                        "RETURN_STATUS.json",
                        documents["RETURN_STATUS.json"],
                    )
            self.assert_code("ARCHIVE_DUPLICATE_MEMBER", validate_archive, path)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "comment.zip"
            write_archive(path, documents)
            with zipfile.ZipFile(path, "a") as handle:
                handle.comment = b"forbidden"
            self.assert_code("ARCHIVE_COMMENT_FORBIDDEN", validate_archive, path)

    def test_archive_member_extra_metadata_is_rejected(self) -> None:
        documents = make_documents()
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "metadata.zip"
            with zipfile.ZipFile(path, "w") as handle:
                for name in PACKABLE_FILES:
                    member = zipfile.ZipInfo(name)
                    member.create_system = 3
                    member.external_attr = (stat.S_IFREG | 0o600) << 16
                    if name == "RETURN_STATUS.json":
                        member.extra = b"\x01\x00\x00\x00"
                    handle.writestr(member, documents[name])
            self.assert_code(
                "ARCHIVE_NONCONTENT_METADATA_FORBIDDEN",
                validate_archive,
                path,
            )

    def test_archive_symlink_member_is_rejected(self) -> None:
        documents = make_documents()
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "return.zip"
            with zipfile.ZipFile(path, "w") as handle:
                for name in PACKABLE_FILES:
                    member = zipfile.ZipInfo(name)
                    member.create_system = 3
                    member.external_attr = (
                        (stat.S_IFLNK | 0o777) << 16
                        if name == "RETURN_STATUS.json"
                        else (stat.S_IFREG | 0o600) << 16
                    )
                    handle.writestr(member, documents[name])
            self.assert_code(
                "ARCHIVE_MEMBER_NOT_EXACT_REGULAR_FILE",
                validate_archive,
                path,
            )


if __name__ == "__main__":
    unittest.main()
