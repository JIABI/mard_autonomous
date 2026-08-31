"""Synthetic integration tests for the fixed production backend wiring.

No test in this module opens official inputs.  The small fakes exercise stage
ordering, receipt cardinality and sealed object plumbing at the backend's
public boundary.
"""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from EXECUTION import production_backend as backend_module
from RETURN_CONTRACT.safe_return_contract import _validate_development, _validate_structural
from gate1lib.source_verifier import (
    Gate1SafeError,
    Gate1SourceCheckError,
    Gate1SourceUnavailableError,
)
from gate1model.errors import ModelContractError, ModelFailureCode


SHA = {
    "feature": "1" * 64,
    "frame": "2" * 64,
    "plan": "3" * 64,
    "source": "4" * 64,
}


class _Frame:
    retained_frame_sha256 = SHA["frame"]
    required_signatures = SimpleNamespace(plan_sha256=SHA["plan"])
    structural_custody = backend_module._STRUCTURAL_CUSTODY
    partition_components = {
        partition: tuple(f"{partition}-{index}" for index in range(count))
        for partition, count in backend_module.EXPECTED_COMPONENTS.items()
    }

    def private_internal_summary(self):
        primary = {
            "LEARN": 1_620,
            "CALIBRATION": 810,
            "CERTIFICATION": 810,
            "FINAL_LOCK": 809,
        }
        return {
            "singleton_component_count": 105,
            "primary_episode_count": 4_049,
            "excluded_xz_without_m": {
                "components": 2,
                "direct_ids": 2,
                "episodes": 70,
                "overlap_with_primary_components": 0,
                "overlap_with_primary_direct_ids": 0,
                "cross_source_candidate_inventory_direct_ids": 1,
                "signature_only_direct_ids": 1,
                "role": "DESCRIPTIVE_OUT_OF_ESTIMAND_LIMITATION",
                "identifiers_returned": False,
                "partitioned": False,
                "action_authorized": False,
                "registry_authorized": False,
                "sensitivity_authorized": False,
            },
            "partition_component_counts": dict(backend_module.EXPECTED_COMPONENTS),
            "partition_episode_counts": {
                partition: {
                    "primary_episode_count": primary[partition],
                }
                for partition in backend_module.PARTITIONS
            },
        }


class _Capability:
    def __init__(self, stage: str):
        self.stage = stage
        self.accessed: list[tuple[str, str]] = []
        self.sealed_payload = None
        self.projected_payload = None

    def mark_nonvalue_access(self, partition: str, timepoint: str) -> None:
        self.accessed.append((partition, timepoint))

    def seal(self, payload):
        self.sealed_payload = payload
        return payload

    def seal_projected_payload(self, payload):
        self.projected_payload = payload
        return payload


class _FakeLibrary:
    Gate1SafeError = Gate1SafeError
    Gate1SourceCheckError = Gate1SourceCheckError
    Gate1SourceUnavailableError = Gate1SourceUnavailableError

    def __init__(self, root: Path, *, m_drift: bool = False):
        self.root = root
        self.frame = _Frame()
        self.verified = SimpleNamespace(private_manifest_sha256=SHA["source"])
        self.structure = SimpleNamespace(
            matrix_shape=(118_050, 12_328),
            ordered_feature_ids_sha256=SHA["feature"],
            orientation="GENE_BY_SIGNATURE",
        )
        self.m_drift = m_drift
        self.issue_calls: list[tuple[str, str]] = []
        self.binding_calls: list[tuple[str, str, str, str | None]] = []

    def load_official_source_contract(self, path):
        del path
        return object()

    def verify_exact_source_directory(self, inputs_root, contract):
        del inputs_root, contract
        return self.verified

    def build_official_retained_frame(self, verified):
        self._same(verified, self.verified)
        return self.frame

    def decompress_verified_gctx(self, verified, destination):
        self._same(verified, self.verified)
        descriptor = os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            os.write(descriptor, b"synthetic-gctx")
            os.fchmod(descriptor, 0o400)
        finally:
            os.close(descriptor)
        return SimpleNamespace(path=destination)

    def inspect_official_gctx(self, decompressed, verified):
        self._same(verified, self.verified)
        if not decompressed.path.is_file():
            raise AssertionError("synthetic GCTX was not materialized")
        return self.structure

    def build_official_feature_manifest_from_frame(self, structure, frame, *, verified):
        self._same(structure, self.structure)
        self._same(frame, self.frame)
        self._same(verified, self.verified)
        return object()

    def issue_partition_value_grant(self, frame, capability, *, partition, timepoint):
        self._same(frame, self.frame)
        self.issue_calls.append((partition, timepoint))
        capability.accessed.append((partition, timepoint))
        return SimpleNamespace(partition=partition, timepoint=timepoint)

    def scan_partition_gctx_finiteness(self, structure, frame, grant, *, verified):
        self._same(structure, self.structure)
        self._same(frame, self.frame)
        self._same(verified, self.verified)
        return SimpleNamespace(
            status="PASS",
            signature_count=10,
            finite_signature_count=10,
            nonfinite_value_count=0,
            partition=grant.partition,
            timepoint=grant.timepoint,
        )

    def read_partition_gctx_values(self, structure, frame, grant, *, verified):
        self._same(structure, self.structure)
        self._same(frame, self.frame)
        self._same(verified, self.verified)
        return SimpleNamespace(
            partition=grant.partition,
            timepoint=grant.timepoint,
        )

    def read_partition_gr_values(self, frame, grant):
        self._same(frame, self.frame)
        if self.m_drift:
            raise Gate1SafeError("STOP_DEVELOPMENT_M_FRAME_DRIFT")
        return SimpleNamespace(partition=grant.partition)

    def issue_model_binding_pair(
        self,
        frame,
        capability,
        *,
        partition,
        frame_kind,
        use_scope,
        preoutcome_registry_sha256=None,
    ):
        self._same(frame, self.frame)
        del capability
        self.binding_calls.append(
            (partition, frame_kind, use_scope, preoutcome_registry_sha256)
        )
        return SimpleNamespace(partition_binding=object(), frame_binding=object())

    @staticmethod
    def _same(observed, expected):
        if observed is not expected:
            raise AssertionError("synthetic object identity changed")


def _context(root: Path, stage: str, *, prior=()):
    active = root / f"active-{stage.lower()}"
    active.mkdir(mode=0o700)
    inputs = root / "inputs"
    inputs.mkdir(mode=0o700, exist_ok=True)
    return SimpleNamespace(
        stage=stage,
        inputs_root=inputs,
        active_artifact_dir=active,
        prior_artifact_dirs=tuple(prior),
    )


def _write_commitment(path: Path, value) -> None:
    path.write_bytes(backend_module._canonical_json_bytes(value))
    path.chmod(0o400)


class ProductionBackendTests(unittest.TestCase):
    def test_issued_backend_scope_set_excludes_reserved_calibration_prediction(self):
        expected = {
            "LEARN_PRIMARY_FIT",
            "CALIBRATION_PRIMARY_FIT",
            "COMPARATOR_LEARN_PRIMARY_FIT",
            "COMPARATOR_CALIBRATION_PRIMARY_FIT",
            "CERTIFICATION_PRIMARY_X_PREDICTION",
            "FINAL_LOCK_PRIMARY_X_PREDICTION",
            "CERTIFICATION_PRIMARY_PREOUTCOME_SUPPORT",
            "FINAL_LOCK_PRIMARY_PREOUTCOME_SUPPORT",
            "CERTIFICATION_PRIMARY_OUTCOME_PREDICTION",
            "CERTIFICATION_PRIMARY_EVALUATION",
            "FINAL_LOCK_PRIMARY_OUTCOME_PREDICTION",
            "FINAL_LOCK_PRIMARY_EVALUATION",
        }
        self.assertEqual(backend_module._ISSUED_MODEL_BINDING_SCOPES, expected)
        reserved = "CALIBRATION_PRIMARY_OUTCOME_PREDICTION"
        self.assertNotIn(reserved, backend_module._ISSUED_MODEL_BINDING_SCOPES)
        library = _FakeLibrary(Path("."))
        with self.assertRaisesRegex(
            backend_module.ProductionBackendError,
            "PRODUCTION_MODEL_BINDING_SCOPE_INVALID",
        ):
            backend_module._issue_binding_pair(
                library,
                library.frame,
                _Capability("DEVELOPMENT"),
                partition="CALIBRATION",
                frame_kind="PRIMARY",
                use_scope=reserved,
            )
        self.assertEqual(library.binding_calls, [])

    def test_import_is_standard_library_only_before_runtime_initialization(self):
        build_root = Path(__file__).resolve().parents[2]
        environment = dict(os.environ)
        environment["PYTHONDONTWRITEBYTECODE"] = "1"
        environment["PYTHONPATH"] = os.pathsep.join(
            (str(build_root), str(build_root / "EXECUTION"))
        )
        program = "\n".join(
            (
                "import json, sys",
                "import EXECUTION.production_backend",
                "blocked = sorted(name for name in ('numpy', 'scipy', 'h5py') if name in sys.modules)",
                "print(json.dumps(blocked))",
            )
        )
        completed = subprocess.run(
            (sys.executable, "-B", "-c", program),
            check=False,
            capture_output=True,
            env=environment,
            text=True,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(json.loads(completed.stdout), [])

    def test_backend_source_has_no_network_or_process_api(self):
        source = Path(backend_module.__file__).read_text(encoding="utf-8")
        for forbidden in (
            "import socket",
            "import subprocess",
            "import urllib",
            "import requests",
            "http://",
            "https://",
        ):
            with self.subTest(forbidden=forbidden):
                self.assertNotIn(forbidden, source)

    def test_structural_go_consumes_exact_eleven_and_removes_temporary_gctx(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            context = _context(root, "STRUCTURAL")
            capability = _Capability("STRUCTURAL")
            library = _FakeLibrary(root)
            backend = backend_module.ProductionBackend()
            with patch.object(backend_module, "_load_gate1lib", return_value=library):
                result = backend.structural(context, capability)
            self.assertIs(result, capability.sealed_payload)
            expected = set(backend_module._RECONSTITUTION_LABELS) | {
                (partition, timepoint)
                for partition in backend_module.PARTITIONS
                for timepoint in ("X_3H_STRUCTURE", "Z_24H_STRUCTURE")
            }
            self.assertEqual(set(capability.accessed), expected)
            self.assertEqual(len(capability.accessed), 11)
            self.assertFalse(
                (
                    context.active_artifact_dir / backend_module.PRIVATE_GCTX_NAME
                ).exists()
            )
            commitment = (
                context.active_artifact_dir / backend_module.STRUCTURAL_COMMITMENT_NAME
            )
            self.assertTrue(commitment.is_file())
            self.assertEqual(stat.S_IMODE(commitment.stat().st_mode), 0o600)
            commitment_document = json.loads(commitment.read_bytes())
            self.assertEqual(
                backend_module.STRUCTURAL_COMMITMENT_PROTOCOL,
                "LINCS_LJP_GATE1_STRUCTURAL_RECONSTITUTION_COMMITMENT_V3_20260821",
            )
            self.assertEqual(
                commitment_document["protocol"],
                backend_module.STRUCTURAL_COMMITMENT_PROTOCOL,
            )
            self.assertEqual(commitment_document["matrix_shape"], [118_050, 12_328])
            self.assertEqual(
                capability.sealed_payload["structural"]["representation_check"],
                "PASS",
            )
            self.assertEqual(
                _validate_structural(capability.sealed_payload["structural"])[0],
                "GO_STRUCTURAL_PREFLIGHT",
            )

    def test_missing_exact_source_set_is_closed_structural_hold(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            context = _context(root, "STRUCTURAL")
            capability = _Capability("STRUCTURAL")
            library = _FakeLibrary(root)

            def missing(inputs_root, contract):
                del inputs_root, contract
                raise Gate1SafeError("SOURCE_SET_INCOMPLETE")

            library.verify_exact_source_directory = missing
            backend = backend_module.ProductionBackend()
            with patch.object(backend_module, "_load_gate1lib", return_value=library):
                result = backend.structural(context, capability)
            structural = result["structural"]
            self.assertEqual(capability.accessed, [])
            self.assertTrue(
                all(value is None for value in structural["source_checks"].values())
            )
            self.assertIsNone(structural["mapping_check"])
            self.assertEqual(
                _validate_structural(structural)[0], "HOLD_STRUCTURAL_PREFLIGHT"
            )
            self.assertFalse(
                (
                    context.active_artifact_dir / backend_module.PRIVATE_GCTX_NAME
                ).exists()
            )

    def test_extra_source_is_closed_structural_stop_not_hold(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            context = _context(root, "STRUCTURAL")
            capability = _Capability("STRUCTURAL")
            library = _FakeLibrary(root)

            def extra(inputs_root, contract):
                del inputs_root, contract
                raise Gate1SafeError("SOURCE_SET_CONTRADICTION")

            library.verify_exact_source_directory = extra
            backend = backend_module.ProductionBackend()
            with patch.object(backend_module, "_load_gate1lib", return_value=library):
                result = backend.structural(context, capability)
            structural = result["structural"]
            self.assertEqual(capability.accessed, [])
            self.assertTrue(
                all(value == "FAIL" for value in structural["source_checks"].values())
            )
            self.assertEqual(
                _validate_structural(structural),
                ("STOP_STRUCTURAL_CONTRACT", "SOURCE_CONTRACT_FAIL"),
            )
            outward = json.dumps(structural, sort_keys=True)
            self.assertNotIn("extra", outward.lower())
            self.assertNotIn("SOURCE_SET_CONTRADICTION", outward)

    def test_unreadable_source_holds_after_only_preceding_source_checks(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            context = _context(root, "STRUCTURAL")
            capability = _Capability("STRUCTURAL")
            library = _FakeLibrary(root)

            def unreadable(inputs_root, contract):
                del inputs_root, contract
                raise Gate1SourceUnavailableError(
                    "SOURCE_FILE_UNREADABLE", "SIGNATURE_METADATA"
                )

            library.verify_exact_source_directory = unreadable
            backend = backend_module.ProductionBackend()
            with patch.object(backend_module, "_load_gate1lib", return_value=library):
                result = backend.structural(context, capability)
            structural = result["structural"]
            self.assertEqual(capability.accessed, [])
            self.assertEqual(
                structural["source_checks"],
                {
                    "level5_matrix": "PASS",
                    "gene_info": "PASS",
                    "sig_info": None,
                    "pert_info": None,
                    "cell_info": None,
                    "gr_data2": None,
                },
            )
            self.assertEqual(
                _validate_structural(structural)[0], "HOLD_STRUCTURAL_PREFLIGHT"
            )

    def test_wrong_source_hash_is_role_specific_structural_stop(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            context = _context(root, "STRUCTURAL")
            capability = _Capability("STRUCTURAL")
            library = _FakeLibrary(root)

            def wrong_hash(inputs_root, contract):
                del inputs_root, contract
                raise Gate1SourceCheckError("SOURCE_HASH_OR_SIZE_MISMATCH", "GR_DATA2")

            library.verify_exact_source_directory = wrong_hash
            backend = backend_module.ProductionBackend()
            with patch.object(backend_module, "_load_gate1lib", return_value=library):
                result = backend.structural(context, capability)
            source_checks = result["structural"]["source_checks"]
            self.assertEqual(capability.accessed, [])
            self.assertEqual(source_checks["gr_data2"], "FAIL")
            self.assertTrue(
                all(
                    source_checks[key] == "PASS"
                    for key in backend_module.SOURCE_KEYS[:-1]
                )
            )
            self.assertEqual(
                _validate_structural(result["structural"])[0],
                "STOP_STRUCTURAL_CONTRACT",
            )

    def test_allowlisted_mapping_schema_error_is_structural_stop(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            context = _context(root, "STRUCTURAL")
            capability = _Capability("STRUCTURAL")
            library = _FakeLibrary(root)

            def invalid_frame(verified):
                del verified
                raise Gate1SafeError("CELL_METADATA_HEADER_INVALID")

            library.build_official_retained_frame = invalid_frame
            backend = backend_module.ProductionBackend()
            with patch.object(backend_module, "_load_gate1lib", return_value=library):
                result = backend.structural(context, capability)
            structural = result["structural"]
            self.assertEqual(
                capability.accessed, [backend_module._RECONSTITUTION_LABELS[0]]
            )
            self.assertEqual(structural["mapping_check"], "FAIL")
            self.assertTrue(
                all(value == "PASS" for value in structural["source_checks"].values())
            )
            self.assertIsNone(structural["representation_check"])
            self.assertTrue(
                all(value is None for value in structural["primary_totals"].values())
            )
            self.assertTrue(
                all(
                    row[key] is None
                    for row in structural["partitions"].values()
                    for key in ("components", "primary_episodes", "nonpositive_dose_count")
                )
            )
            self.assertTrue(
                all(
                    structural["excluded_xz_without_m"][key] is None
                    for key in (
                        "components",
                        "direct_ids",
                        "episodes",
                        "overlap_with_primary_components",
                        "overlap_with_primary_direct_ids",
                        "cross_source_candidate_inventory_direct_ids",
                        "signature_only_direct_ids",
                    )
                )
            )
            self.assertEqual(
                _validate_structural(structural)[0], "STOP_STRUCTURAL_CONTRACT"
            )

    def test_allowlisted_gctx_schema_error_is_representation_stop_and_cleanup(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            context = _context(root, "STRUCTURAL")
            capability = _Capability("STRUCTURAL")
            library = _FakeLibrary(root)

            def invalid_structure(decompressed, verified):
                del decompressed, verified
                raise Gate1SafeError("GCTX_ORIENTATION_INVALID")

            library.inspect_official_gctx = invalid_structure
            backend = backend_module.ProductionBackend()
            with patch.object(backend_module, "_load_gate1lib", return_value=library):
                result = backend.structural(context, capability)
            structural = result["structural"]
            self.assertEqual(
                capability.accessed,
                list(backend_module._RECONSTITUTION_LABELS[:2]),
            )
            self.assertEqual(structural["representation_check"], "FAIL")
            self.assertEqual(structural["mapping_check"], "PASS")
            self.assertEqual(
                _validate_structural(structural)[0], "STOP_STRUCTURAL_CONTRACT"
            )
            self.assertFalse(
                (
                    context.active_artifact_dir / backend_module.PRIVATE_GCTX_NAME
                ).exists()
            )

    def test_gctx_io_runtime_umbrella_errors_are_not_projected(self):
        for code, operation in (
            ("GCTX_DECOMPRESSION_FAILED", "decompress_verified_gctx"),
            ("GCTX_OPEN_OR_STRUCTURE_FAILED", "inspect_official_gctx"),
        ):
            with self.subTest(code=code), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                context = _context(root, "STRUCTURAL")
                capability = _Capability("STRUCTURAL")
                library = _FakeLibrary(root)

                def io_runtime_failure(*args, **kwargs):
                    del args, kwargs
                    raise Gate1SafeError(code)

                setattr(library, operation, io_runtime_failure)
                backend = backend_module.ProductionBackend()
                with (
                    patch.object(
                        backend_module, "_load_gate1lib", return_value=library
                    ),
                    self.assertRaises(Gate1SafeError) as raised,
                ):
                    backend.structural(context, capability)
                self.assertEqual(raised.exception.code, code)
                self.assertIsNone(capability.sealed_payload)
                self.assertFalse(
                    (
                        context.active_artifact_dir / backend_module.PRIVATE_GCTX_NAME
                    ).exists()
                )

    def test_nonfinite_structural_scan_is_status_stop_after_exact_eleven(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            context = _context(root, "STRUCTURAL")
            capability = _Capability("STRUCTURAL")
            library = _FakeLibrary(root)
            original = library.scan_partition_gctx_finiteness
            calls = 0

            def one_nonfinite(structure, frame, grant, *, verified):
                nonlocal calls
                calls += 1
                scan = original(structure, frame, grant, verified=verified)
                if calls == 1:
                    scan.status = "FAIL_NONFINITE"
                    scan.finite_signature_count = 9
                    scan.nonfinite_value_count = 1
                return scan

            library.scan_partition_gctx_finiteness = one_nonfinite
            backend = backend_module.ProductionBackend()
            with patch.object(backend_module, "_load_gate1lib", return_value=library):
                result = backend.structural(context, capability)
            self.assertEqual(len(capability.accessed), 11)
            self.assertEqual(result["structural"]["representation_check"], "FAIL")
            self.assertEqual(
                _validate_structural(result["structural"])[0],
                "STOP_STRUCTURAL_CONTRACT",
            )
            self.assertFalse(
                (
                    context.active_artifact_dir
                    / backend_module.STRUCTURAL_COMMITMENT_NAME
                ).exists()
            )

    def test_missing_required_signature_is_allowlisted_representation_stop(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            context = _context(root, "STRUCTURAL")
            capability = _Capability("STRUCTURAL")
            library = _FakeLibrary(root)

            def missing_signature(structure, frame, grant, *, verified):
                del structure, frame, grant, verified
                raise Gate1SafeError("GCTX_SIGNATURE_REQUEST_MISSING")

            library.scan_partition_gctx_finiteness = missing_signature
            backend = backend_module.ProductionBackend()
            with patch.object(backend_module, "_load_gate1lib", return_value=library):
                result = backend.structural(context, capability)
            self.assertEqual(result["structural"]["representation_check"], "FAIL")
            self.assertEqual(
                _validate_structural(result["structural"])[0],
                "STOP_STRUCTURAL_CONTRACT",
            )
            self.assertEqual(
                capability.accessed[:3], list(backend_module._RECONSTITUTION_LABELS)
            )
            self.assertEqual(len(capability.accessed), 4)

    def test_unknown_structural_error_is_not_projected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            context = _context(root, "STRUCTURAL")
            capability = _Capability("STRUCTURAL")
            library = _FakeLibrary(root)

            def internal_failure(verified):
                del verified
                raise Gate1SafeError("INTERNAL_FRAME_ERROR")

            library.build_official_retained_frame = internal_failure
            backend = backend_module.ProductionBackend()
            with (
                patch.object(backend_module, "_load_gate1lib", return_value=library),
                self.assertRaisesRegex(Gate1SafeError, "INTERNAL_FRAME_ERROR"),
            ):
                backend.structural(context, capability)
            self.assertIsNone(capability.sealed_payload)

    def test_structural_cleanup_failure_suppresses_otherwise_safe_return(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            context = _context(root, "STRUCTURAL")
            capability = _Capability("STRUCTURAL")
            library = _FakeLibrary(root)
            backend = backend_module.ProductionBackend()
            cleanup_error = backend_module.ProductionBackendError(
                "PRODUCTION_STRUCTURAL_GCTX_CLEANUP_FAILED"
            )
            with (
                patch.object(backend_module, "_load_gate1lib", return_value=library),
                patch.object(
                    backend_module,
                    "_remove_generated_gctx",
                    side_effect=cleanup_error,
                ),
                self.assertRaisesRegex(
                    backend_module.ProductionBackendError,
                    "PRODUCTION_STRUCTURAL_GCTX_CLEANUP_FAILED",
                ),
            ):
                backend.structural(context, capability)
            self.assertIsNone(capability.sealed_payload)

    def test_development_numerical_environment_stop_has_zero_access(self):
        with tempfile.TemporaryDirectory() as temporary:
            context = _context(Path(temporary), "DEVELOPMENT")
            capability = _Capability("DEVELOPMENT")
            backend = backend_module.ProductionBackend()
            failure = ModelContractError(ModelFailureCode.STOP_NUMERICAL_ENVIRONMENT)
            with (
                patch.object(
                    backend_module, "_initialize_runtime", side_effect=failure
                ),
                patch.object(
                    backend_module,
                    "_load_gate1lib",
                    side_effect=AssertionError("gate1lib loaded after early stop"),
                ),
            ):
                result = backend.development(context, capability)
            self.assertIs(result, capability.sealed_payload)
            self.assertEqual(capability.accessed, [])
            self.assertEqual(
                result["development"]["numerical_environment_check"], "FAIL"
            )

    def test_development_numerical_contract_stop_has_zero_access(self):
        with tempfile.TemporaryDirectory() as temporary:
            context = _context(Path(temporary), "DEVELOPMENT")
            capability = _Capability("DEVELOPMENT")
            backend = backend_module.ProductionBackend()
            failure = ModelContractError(ModelFailureCode.STOP_NUMERICAL_CONTRACT)
            with (
                patch.object(
                    backend_module, "_initialize_runtime", side_effect=failure
                ),
                patch.object(
                    backend_module,
                    "_load_gate1lib",
                    side_effect=AssertionError("gate1lib loaded after early stop"),
                ),
            ):
                result = backend.development(context, capability)
            self.assertIs(result, capability.sealed_payload)
            self.assertEqual(capability.accessed, [])
            self.assertEqual(
                result["development"]["numerical_environment_check"], "PASS"
            )
            self.assertEqual(
                result["development"]["numerical_contract_check"], "FAIL"
            )

    def test_reconstitution_mismatch_is_safe_three_label_split_stop(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            prior = root / "prior"
            prior.mkdir(mode=0o700)
            context = _context(root, "DEVELOPMENT", prior=(prior,))
            capability = _Capability("DEVELOPMENT")
            library = _FakeLibrary(root)
            expected = backend_module._structural_commitment(
                library.verified, library.frame, library.structure
            )
            expected["retained_frame_sha256"] = "5" * 64
            _write_commitment(
                prior / backend_module.STRUCTURAL_COMMITMENT_NAME, expected
            )
            prior.chmod(0o500)
            backend = backend_module.ProductionBackend()
            with (
                patch.object(
                    backend_module, "_initialize_runtime", return_value=object()
                ),
                patch.object(backend_module, "_load_gate1lib", return_value=library),
                patch.object(backend_module, "_load_model", return_value=object()),
                patch.object(backend_module, "_load_projector", return_value=object()),
            ):
                result = backend.development(context, capability)
            self.assertEqual(
                capability.accessed,
                list(backend_module._RECONSTITUTION_LABELS),
            )
            self.assertEqual(library.issue_calls, [])
            self.assertEqual(result["development"]["split_and_crossfit_check"], "FAIL")
            self.assertIsNone(backend._session)

    def test_v2_logical_shape_commitment_stops_before_numeric_access(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            prior = root / "prior"
            prior.mkdir(mode=0o700)
            context = _context(root, "DEVELOPMENT", prior=(prior,))
            capability = _Capability("DEVELOPMENT")
            library = _FakeLibrary(root)
            prior_v2 = backend_module._structural_commitment(
                library.verified, library.frame, library.structure
            )
            prior_v2["protocol"] = (
                "LINCS_LJP_GATE1_STRUCTURAL_RECONSTITUTION_COMMITMENT_V2_20260820"
            )
            prior_v2["matrix_shape"] = [12_328, 118_050]
            _write_commitment(
                prior / backend_module.STRUCTURAL_COMMITMENT_NAME, prior_v2
            )
            prior.chmod(0o500)
            backend = backend_module.ProductionBackend()
            with (
                patch.object(
                    backend_module, "_initialize_runtime", return_value=object()
                ),
                patch.object(backend_module, "_load_gate1lib", return_value=library),
                patch.object(backend_module, "_load_model", return_value=object()),
                patch.object(backend_module, "_load_projector", return_value=object()),
            ):
                result = backend.development(context, capability)
            self.assertEqual(
                capability.accessed,
                list(backend_module._RECONSTITUTION_LABELS),
            )
            self.assertEqual(library.issue_calls, [])
            self.assertEqual(
                _validate_development(result["development"]),
                (
                    "STOP_SPLIT_OR_CROSSFIT_LEAKAGE",
                    "SPLIT_OR_CROSSFIT_LEAKAGE",
                ),
            )
            self.assertIsNone(backend._session)

    def test_development_m_drift_consumes_all_nine_before_safe_stop(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            prior = root / "prior"
            prior.mkdir(mode=0o700)
            context = _context(root, "DEVELOPMENT", prior=(prior,))
            capability = _Capability("DEVELOPMENT")
            library = _FakeLibrary(root, m_drift=True)
            expected = backend_module._structural_commitment(
                library.verified, library.frame, library.structure
            )
            _write_commitment(
                prior / backend_module.STRUCTURAL_COMMITMENT_NAME, expected
            )
            prior.chmod(0o500)
            backend = backend_module.ProductionBackend()
            with (
                patch.object(
                    backend_module, "_initialize_runtime", return_value=object()
                ),
                patch.object(backend_module, "_load_gate1lib", return_value=library),
                patch.object(backend_module, "_load_model", return_value=object()),
                patch.object(backend_module, "_load_projector", return_value=object()),
            ):
                result = backend.development(context, capability)
            expected_numeric = {
                (partition, timepoint)
                for partition in backend_module.DEVELOPMENT_PARTITIONS
                for timepoint in (
                    "X_3H_OUTCOME",
                    "Z_24H_OUTCOME",
                    "M_72H_OUTCOME",
                )
            }
            self.assertEqual(
                set(capability.accessed),
                set(backend_module._RECONSTITUTION_LABELS) | expected_numeric,
            )
            self.assertEqual(len(capability.accessed), 9)
            self.assertEqual(set(library.issue_calls), expected_numeric)
            self.assertEqual(result["development"]["development_m_frame_check"], "FAIL")
            self.assertIsNone(backend._session)

    def test_reading_0400_commitment_preserves_mode_and_identity(self):
        with tempfile.TemporaryDirectory() as temporary:
            prior = Path(temporary) / "prior"
            prior.mkdir(mode=0o700)
            path = prior / backend_module.STRUCTURAL_COMMITMENT_NAME
            value = {
                "protocol": "SYNTHETIC",
                "sha256": "6" * 64,
            }
            _write_commitment(path, value)
            prior.chmod(0o500)
            before = path.stat()
            self.assertEqual(
                backend_module._read_structural_commitment((prior,)), value
            )
            after = path.stat()
            self.assertEqual(stat.S_IMODE(after.st_mode), 0o400)
            self.assertEqual(
                (before.st_dev, before.st_ino, before.st_size, before.st_ctime_ns),
                (after.st_dev, after.st_ino, after.st_size, after.st_ctime_ns),
            )

    def test_support_builds_and_commits_two_primary_registries(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            context = _context(root, "SUPPORT")
            capability = _Capability("SUPPORT")
            library = _FakeLibrary(root)
            primary_support: list[str] = []
            registry_index = 0

            def assemble(frame, batch, *, partition):
                del frame, batch, partition
                return (object(),)

            def build_registry(*args):
                nonlocal registry_index
                del args
                registry_index += 1
                digest = f"{registry_index:064x}"
                return SimpleNamespace(
                    registry_sha256=digest,
                    records={
                        "PRIMARY": SimpleNamespace(
                            action=SimpleNamespace(
                                action_result_sha256=f"{registry_index + 10:064x}"
                            )
                        )
                    },
                )

            def preoutcome(*args, partition, frame_kind):
                del args
                self.assertEqual(frame_kind, "PRIMARY")
                primary_support.append(partition)

            library.assemble_partition_x_only_rows = assemble
            library.consume_partition_decision_metadata_access = lambda frame, grant: (
                None
            )
            model = SimpleNamespace(
                predict_x_only=lambda runtime, models, rows, manifest, *bindings, **kwargs: (
                    SimpleNamespace(rows=rows)
                ),
                generate_x_only_action_map=lambda *args: object(),
                build_preoutcome_action_registry=build_registry,
                primary_registry_aggregate_commitment=lambda registries: self.assertEqual(
                    set(registries),
                    {"CERTIFICATION/PRIMARY", "FINAL_LOCK/PRIMARY"},
                ),
                preoutcome_support=preoutcome,
                support_return_projection=lambda rows, registry, *, method_id: (
                    SimpleNamespace(
                        partition="SYNTHETIC",
                        rows=rows,
                        method_id=method_id,
                    )
                ),
            )
            envelope = object()
            projector = SimpleNamespace(
                project_support_payload=lambda certification, final: envelope
            )
            backend = backend_module.ProductionBackend()
            backend._session = backend_module._Session(
                library,
                model,
                projector,
                object(),
                library.verified,
                library.frame,
                library.structure,
                object(),
                object(),
                object(),
                object(),
            )
            result = backend.support(context, capability)
            self.assertIs(result, envelope)
            self.assertEqual(
                set(primary_support), set(backend_module.EVALUATION_PARTITIONS)
            )
            self.assertEqual(len(library.binding_calls), 4)
            self.assertEqual(len(capability.accessed), 4)

    def test_confirmatory_evaluation_reads_primary_z_m_only(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            capability = _Capability("CERTIFICATION")
            library = _FakeLibrary(root)
            library.assemble_partition_outcome_rows = lambda *args, **kwargs: (
                object(),
            )
            def registry(index):
                return SimpleNamespace(
                    registry_sha256=f"{index:064x}",
                    records={
                        "PRIMARY": SimpleNamespace(
                            action=SimpleNamespace(
                                action_result_sha256=f"{index + 10:064x}"
                            )
                        )
                    },
                )

            primary_evaluation = object()
            model = SimpleNamespace(
                predict_outcomes=lambda *args, **kwargs: object(),
                evaluate_partition=lambda *args, **kwargs: primary_evaluation,
                outcome_return_projection=lambda primary: primary,
            )
            session = backend_module._Session(
                library,
                model,
                object(),
                object(),
                library.verified,
                library.frame,
                library.structure,
                object(),
                object(),
                object(),
                object(),
            )
            session.x_batches["CERTIFICATION"] = object()
            session.registries["CERTIFICATION/PRIMARY"] = registry(1)
            backend = backend_module.ProductionBackend()
            outcome = backend._evaluate_partition(
                session, capability, partition="CERTIFICATION"
            )
            self.assertIs(outcome, primary_evaluation)
            self.assertEqual(
                library.issue_calls,
                [
                    ("CERTIFICATION", "Z_24H_OUTCOME"),
                    ("CERTIFICATION", "M_72H_OUTCOME"),
                ],
            )
            self.assertEqual(
                [row[2] for row in library.binding_calls],
                [
                    "CERTIFICATION_PRIMARY_OUTCOME_PREDICTION",
                    "CERTIFICATION_PRIMARY_EVALUATION",
                ],
            )


if __name__ == "__main__":
    unittest.main()
