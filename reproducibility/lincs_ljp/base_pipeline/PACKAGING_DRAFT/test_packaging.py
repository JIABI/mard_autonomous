from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

from PACKAGING_DRAFT.build_gate1_package import (
    PackageBuildError,
    _validate_zip_structure,
    build_issued_package,
    project_package_tree,
    seal_projected_tree,
)
from PACKAGING_DRAFT.package_spec import (
    AUTHORIZED_PYTHON_FLAGS,
    INTEGRATION_AUDIT_CHECKLIST_SHA256,
    MAX_ADVANCE_INVOCATIONS,
    NUMERICAL_PREFLIGHT_STATIC_RELATIVES,
    PACKAGE_ARCHIVE_NAME,
    PACKAGE_ISSUANCE_RELATIVE,
    PACKAGE_ROOT_DIRNAME,
    PACKAGE_SIDECAR_NAME,
    PRIOR_ARCHIVE_SHA256,
    PROJECTED_STATIC_FILES,
    REVISION_CHAIN_RELATIVE,
    RUNTIME_COMPONENT_RELATIVES,
    RETURN_CHECKLIST_SHA256,
    RUNNER_INTEGRATION_PLAN_SHA256,
    RUNNER_PROTOCOL_ID,
    TECHNICAL_REVISION_IMMEDIATE_CAUSE_STATUS,
    TECHNICAL_REVISION_PUBLIC_ROUTE,
    TECHNICAL_REVISION_SCOPE,
    V1_ARCHIVE_SHA256,
    V1_1_ARCHIVE_SHA256,
    V1_2_SAFE_RETURN_SHA256,
    V1_3_SAFE_RETURN_SHA256,
    V1_4_SAFE_RETURN_SHA256,
    make_issuance_document,
    make_revision_chain_document,
    static_allowlist_sha256,
)
from PACKAGING_DRAFT.verify_package_freeze import (
    PackageFreezeError,
    verify_package,
    verify_package_numerical_preflight_static,
    verify_package_runtime,
)


RUNNER_ROOT = Path(__file__).resolve().parents[1]
DESIGN_ROOT = RUNNER_ROOT.parent / "lincs_ljp_gate1_design_freeze_20260818"
UNRESOLVED = re.compile(
    rb"\{\{[^{}\r\n]+\}\}|\bTODO\b|\bTBD\b|"
    rb"\bPLACEHOLDER\b|INTERNAL[ _-]+PACKAGER",
    re.IGNORECASE,
)
SOURCE_ROLES = (
    "LEVEL5_MATRIX",
    "GENE_ANNOTATION",
    "SIGNATURE_METADATA",
    "PERTURBAGEN_METADATA",
    "CELL_METADATA",
    "GR_DATA2",
)
GENERIC_FAIL_CLOSED = {
    "code": "SEALED_RUNNER_FAIL_CLOSED",
    "result": "FAIL_CLOSED",
    "return_index": None,
    "route": None,
    "runner_protocol_id": RUNNER_PROTOCOL_ID,
    "stage": None,
    "terminal": True,
}

V1_5_FROZEN_CORE_SHA256 = {
    "DATA_CONTRACT/OFFICIAL_PAYLOAD_LOCK.json": "c345a8f2866b2121be3187df05d160838b80b111039d90cfb6482a6dc63d1c0f",
    "DATA_CONTRACT/XZ_REPRESENTATION_FREEZE.md": "e636694185efece86e34c23bef539c242526514c02b9358107c0727b4ee3140d",
    "DATA_CONTRACT/COMPLETE_CASE_EXCLUSION_CONTRACT_V2.json": "c6787cd5dbfc1ecfa1aab0cd361c4685ec1e9d6fc112b576a856ccfe6783c359",
    "EXECUTION/frame_state_authority.py": "6ba9fa98246d6a7d45cdf1e7fdb8b70c2637b771d9bb8d0b80ed6e1a72b86bd0",
    "EXECUTION/gate1lib/frame_builder.py": "5b215e3b3123e41b94078acd7d520c8d94a5e987491e2d4f2f007f0ae1495f7a",
    "EXECUTION/gate1lib/gctx_reader.py": "760732806c1b0dc2a72c31c5bfcaf6fab4e7a2fcbca42b77c10de48ec84823c5",
    "EXECUTION/private_artifact_manifest.py": "0a79a6d92556423c05b5e336b9593c534e9f86481e2d72b69db7b6b54be99a8b",
    "EXECUTION/NUMERICAL_REQUIREMENTS_V1.txt": "c978ecf7dadfa524999c91b46643f2c56a2aa5a8c487d6d8de333bbc6d65b871",
    "EXECUTION/numerical_bootstrap.py": "b69a6de7a025ef43260bfebe4773d8a18cfe56726af73694379e7923291b344a",
    "EXECUTION/numerical_preflight.py": "e367db174d5eebc873d159e11f59f4990f1d96fb744a8c94a7e8354bb5a0f8e9",
    "EXECUTION/production_backend.py": "040ea41a7e89ba463ed83f0e4a9f8fb69b23c8846d7287bbbaa136bbea8b3af5",
    "EXECUTION/run_gate1.py": "a17bc872b157ec5e399151adeab89f42a5965419d3e7f2cda4fc50fc413af625",
    "EXECUTION/run_gate1.sh": "05594c3bc319ae9d14f74ea1c57e200307a0aaa44a379cfd094bc080f14405bd",
    "EXECUTION/safe_payload_projector.py": "f7f31cc9d9896f932738f3f438eb75dd8324b44a0ea32f2e86bb2d18f1ecc7db",
    "EXECUTION/state_machine.py": "7e4ed3684664db3fb425011f0969f5a861a4182ba211a5604f7f6357d66f9918",
    "EXECUTION/gate1model/NUMERICAL_RUNTIME_LOCK_V1.json": "87d88c1dcce167de33780d0d1103da3e059aee2d86c1a4e4f5bb37a88923cfc0",
    "EXECUTION/gate1model/AUTHORITY_INTEGRATION.md": "0db207442abd5103a98560117179313553e73c2ee73731bcdbc5f1024b4c1991",
    "EXECUTION/gate1model/EXECUTION_CLARIFICATION_ADDENDUM.md": "d56ccf5288f5f2f2c8c0cb6557d51643fb3ba6b3ef6f10fa202d6bbee86afdf5",
    "EXECUTION/gate1model/README.md": "be30a296b6d78bc50fd5d83dde162e7cfd5a0e44678927db44a699b609c0b946",
    "EXECUTION/gate1model/SIGN.json": "c2bec4e798a5081aafaddee96fd0455d85bcbbd1179b63b5f9e053f629f1da76",
    "EXECUTION/gate1model/binding.py": "942d4b4f4d9eecd8ccfc94ef32403ce3b981f91bcac16930acc1594950e0ae66",
    "EXECUTION/gate1model/runtime_environment.py": "444a9839ea5cd91e97df16663ddf6747210fbde91eeea703024dba1eda228d72",
    "EXECUTION/gate1model/tests/helpers.py": "7e01b55d86937d02c5817a5dc0a5a26b8b7de15cc20ddc73d60db41bfa2d1233",
    "EXECUTION/gate1model/tests/test_binding_features.py": "88bea05539daaacf9dcdb1bb23443b8e8556d772904d19f7d5833964cd32dff5",
    "EXECUTION/gate1model/tests/test_numerical_preflight.py": "6a9f8b9a40c04ef1c7537988183953f77c0efd8c686960d5ece79d0e2a324d07",
    "EXECUTION/gate1model/validate_sign.py": "6d32d537d9ade64cd47c89e5527f070738a0bec90899ca65ad045f6a99fc99db",
    "INTEGRATION_AUDIT_CHECKLIST.md": INTEGRATION_AUDIT_CHECKLIST_SHA256,
    "MODEL_CONTRACT/GATE1_MODEL_CONTRACT_V1.json": "09087a7cd9fc5084f0b8bd71a90781d923ed288138de61053d7c0091a08897c2",
    "MODEL_CONTRACT/EXECUTION_CLARIFICATION_ADDENDUM_V2.json": "fa24f4a65b732c0c7d0ffb51ee08572b517154c925644a1df15aa22b7aaf80ca",
    "MODEL_CONTRACT/validate_contract.py": "2767f18be7af35f39252ed4e45909bdc8fba5ed4a4282ebd436b5468f9257651",
    "MODEL_CONTRACT/ISSUANCE_STATUS.json": "7aed38d10dbc17fdd6fb33e6b96babe25c21c06b08ac22de3a7dc57199fdc94a",
    "RETURN_CONTRACT/safe_return_contract.py": "73a9cd5909807d978dc3fd2a1f2957ff80dd24fc09c84543a0548e04eebac1f0",
    "RETURN_CHECKLIST.md": RETURN_CHECKLIST_SHA256,
    "RUNNER_INTEGRATION_PLAN.md": RUNNER_INTEGRATION_PLAN_SHA256,
    "SCIENCE/GATE1_SCIENCE_FREEZE.md": "d0453d9df2675dad4aa0424887f21d1b1f616552b34e0ee371a1e44b9df1567d",
    "STATISTICS/COUNT_ONLY_NUMERIC_FREEZE_V2.json": "a97afc43c405aa3fffe8a9e9062688e92d28a2281ae4c31d46056778a4930b9f",
}

STATE_MACHINE_TEST_SHA256 = (
    "6dc49dacf1e978ed76ca8607c8d9522c31b1088bfc809374b17784ba64f59d37"
)
RETURN_CODE_V1_3_FROZEN_SHA256 = {
    "RETURN_CONTRACT/safe_return_contract.py": "73a9cd5909807d978dc3fd2a1f2957ff80dd24fc09c84543a0548e04eebac1f0",
    "RETURN_CONTRACT/validate_return_archive.py": "3adb701faccace5e906d2e0d903e45fae67ac40c4ba2cb0ab1361cab54fd8850",
}


class ProjectionTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="gate1_v15_packaging_")
        self.addCleanup(self.temporary.cleanup)
        self.parent = Path(self.temporary.name)
        self.root = project_package_tree(RUNNER_ROOT, DESIGN_ROOT, self.parent)

    def _sealed(self) -> None:
        result = seal_projected_tree(self.root)
        self.assertEqual(result.file_count, len(PROJECTED_STATIC_FILES))

    def test_projection_exact_allowlist_and_bindings(self) -> None:
        self._sealed()
        verified = verify_package(self.root)
        self.assertEqual(verified.file_count, len(PROJECTED_STATIC_FILES))
        self.assertNotEqual(verified.canonical_root_sha256, "0" * 64)
        self.assertFalse((self.root / "STATUS.json").exists())
        self.assertTrue((self.root / "MODEL_CONTRACT/ISSUANCE_STATUS.json").is_file())
        self.assertTrue(
            (
                self.root / "DATA_CONTRACT/COMPLETE_CASE_EXCLUSION_CONTRACT_V2.json"
            ).is_file()
        )
        self.assertTrue(
            (self.root / "STATISTICS/COUNT_ONLY_NUMERIC_FREEZE_V2.json").is_file()
        )
        self.assertFalse(
            (self.root / "STATISTICS/COUNT_ONLY_NUMERIC_FREEZE_V1.json").exists()
        )

    def test_final_v1_5_core_hashes(self) -> None:
        observed = {
            relative: hashlib.sha256((self.root / relative).read_bytes()).hexdigest()
            for relative in V1_5_FROZEN_CORE_SHA256
        }
        self.assertEqual(observed, V1_5_FROZEN_CORE_SHA256)
        self.assertEqual(
            hashlib.sha256(
                (RUNNER_ROOT / "EXECUTION/tests/test_state_machine.py").read_bytes()
            ).hexdigest(),
            STATE_MACHINE_TEST_SHA256,
        )

    def test_return_contract_code_is_byte_identical_to_v1_3(self) -> None:
        observed = {
            relative: hashlib.sha256((self.root / relative).read_bytes()).hexdigest()
            for relative in RETURN_CODE_V1_3_FROZEN_SHA256
        }
        self.assertEqual(observed, RETURN_CODE_V1_3_FROZEN_SHA256)

    def test_v5_protocol_and_invocation_cap_are_exact_and_v4_is_stale(self) -> None:
        self._sealed()
        issuance = self._issuance()
        authorization = issuance["authorization"]
        bindings = issuance["bindings"]
        self.assertEqual(authorization["allowed_invocation_count"], 2)
        self.assertEqual(MAX_ADVANCE_INVOCATIONS, 2)
        self.assertEqual(authorization["runner_protocol_id"], RUNNER_PROTOCOL_ID)
        self.assertEqual(bindings["runner_protocol_id"], RUNNER_PROTOCOL_ID)
        self.assertTrue(
            authorization["first_structural_hold_or_stop_forbids_second_advance"]
        )
        self.assertTrue(authorization["second_advance_requires_first_structural_go"])
        self.assertTrue(authorization["third_advance_forbidden"])
        self.assertTrue(authorization["private_state_invocation_limit_enforced"])
        self.assertTrue(
            authorization[
                "invocation_rejection_preserves_private_state_ledger_and_outbox"
            ]
        )
        state_machine = (self.root / "EXECUTION/state_machine.py").read_text(
            encoding="utf-8"
        )
        self.assertIn(f'RUNNER_PROTOCOL_ID = "{RUNNER_PROTOCOL_ID}"', state_machine)
        self.assertIn("MAX_ADVANCE_INVOCATIONS = 2", state_machine)
        stale_protocol = b"LINCS_LJP_GATE1_SEALED_RUNNER_V4_20260821"
        for relative in PROJECTED_STATIC_FILES:
            with self.subTest(relative=relative):
                self.assertNotIn(stale_protocol, (self.root / relative).read_bytes())

    def test_projected_v5_state_machine_rejection_and_completion_harness(
        self,
    ) -> None:
        self._sealed()
        test_names = (
            "EXECUTION.tests.test_state_machine.RunnerCase."
            "test_two_advances_run_structural_then_auto_cert_final",
            "EXECUTION.tests.test_state_machine.RunnerCase."
            "test_third_advance_is_rejected_without_state_outbox_or_backend_mutation",
            "EXECUTION.tests.test_state_machine.RunnerCase."
            "test_structural_hold_rejects_second_advance_without_any_mutation_or_access",
            "EXECUTION.tests.test_state_machine.RunnerCase."
            "test_confirmatory_z_structural_failure_routes_contract_stop",
        )
        bootstrap = (
            "import sys\n"
            "import unittest\n"
            "paths = sys.argv[1:7]\n"
            "for path in reversed(paths):\n"
            "    sys.path.insert(0, path)\n"
            "suite = unittest.defaultTestLoader.loadTestsFromNames(sys.argv[7:])\n"
            "result = unittest.TextTestRunner(verbosity=1).run(suite)\n"
            "raise SystemExit(0 if result.wasSuccessful() else 1)\n"
        )
        completed = subprocess.run(
            [
                sys.executable,
                "-I",
                "-S",
                "-B",
                "-c",
                bootstrap,
                str(self.root),
                str(self.root / "EXECUTION"),
                str(self.root / "RETURN_CONTRACT"),
                str(RUNNER_ROOT),
                str(RUNNER_ROOT / "EXECUTION"),
                str(RUNNER_ROOT / "RETURN_CONTRACT"),
                *test_names,
            ],
            cwd=self.root,
            env={
                "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONHASHSEED": "0",
            },
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=180,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr.decode("utf-8"))
        self.assertIn(b"Ran 4 tests", completed.stderr)

    def test_two_source_preparation_surfaces_are_exact(self) -> None:
        expected = {
            "SOURCE_ACQUISITION/SOURCE_SPEC.json",
            "SOURCE_ACQUISITION/acquire_sources.py",
            "SOURCE_ACQUISITION/acquire_sources.sh",
            "SOURCE_RESTORATION/RESTORATION_SPEC.json",
            "SOURCE_RESTORATION/__init__.py",
            "SOURCE_RESTORATION/restore_v12_cache.py",
            "SOURCE_RESTORATION/restore_v12_cache.sh",
        }
        self.assertTrue(expected.issubset(PROJECTED_STATIC_FILES))
        acquisition = json.loads(
            (self.root / "SOURCE_ACQUISITION/SOURCE_SPEC.json").read_text(
                encoding="utf-8"
            )
        )
        restoration = json.loads(
            (self.root / "SOURCE_RESTORATION/RESTORATION_SPEC.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(acquisition["schema_version"], "1.5")
        self.assertEqual(acquisition["package_root_dirname"], PACKAGE_ROOT_DIRNAME)
        self.assertEqual(restoration["v15_package_root_dirname"], PACKAGE_ROOT_DIRNAME)
        self.assertEqual(
            restoration["v12_cache_contract"]["package_root_dirname"],
            "LINCS_LJP_GATE1_YUFEI_V1_2_20260820",
        )
        self.assertEqual(acquisition["sources"], restoration["sources"])
        self.assertEqual(
            [source["role"] for source in acquisition["sources"]],
            list(SOURCE_ROLES),
        )
        source_docs = (self.root / "SOURCE_DOWNLOADS.md").read_text(encoding="utf-8")
        self.assertIn("SOURCE_RESTORATION/restore_v12_cache.sh", source_docs)
        self.assertIn("SOURCE_ACQUISITION/acquire_sources.sh", source_docs)
        self.assertIn("exit 75 后绝对不要重复这一段", source_docs)
        self.assertIn("不重复一次性 cache-nonexistence preflight", source_docs)
        self.assertIn("EXACTLY_ONE", json.dumps(self._issuance()["authorization"]))
        wrapper = (self.root / "SOURCE_ACQUISITION/acquire_sources.sh").read_text(
            encoding="utf-8"
        )
        self.assertIn(
            '"$venv_python" -I -S -B -X pycache_prefix=/dev/null', wrapper
        )

    def _issuance(self) -> dict[str, object]:
        return json.loads(
            (self.root / PACKAGE_ISSUANCE_RELATIVE).read_text(encoding="ascii")
        )

    def test_authorization_separates_source_helpers_from_two_advances(self) -> None:
        authorization = self._issuance()["authorization"]
        self.assertEqual(
            authorization["allowed_entrypoint"],
            "/bin/sh -p EXECUTION/run_gate1.sh advance",
        )
        self.assertEqual(
            authorization["allowed_source_acquisition_entrypoint"],
            "/bin/sh -p SOURCE_ACQUISITION/acquire_sources.sh "
            "--cache-dir ABSOLUTE_PATH",
        )
        self.assertEqual(
            authorization["allowed_v1_2_cache_restoration_entrypoint"],
            "/bin/sh -p SOURCE_RESTORATION/restore_v12_cache.sh "
            "--v12-cache ABSOLUTE_PATH",
        )
        self.assertEqual(
            authorization["fixed_custody_venv_python_relative"],
            "environment/venv/bin/python",
        )
        self.assertTrue(authorization["path_python_lookup_forbidden_in_wrappers"])
        self.assertTrue(authorization["path_dirname_lookup_forbidden_in_wrappers"])
        self.assertTrue(
            authorization["privileged_absolute_sh_required_for_all_wrappers"]
        )
        self.assertEqual(
            authorization["shell_startup_environment_must_not_execute"],
            ["BASH_ENV", "ENV", "PS4", "SHELLOPTS"],
        )
        self.assertEqual(authorization["allowed_invocation_count"], 2)
        self.assertEqual(authorization["runner_protocol_id"], RUNNER_PROTOCOL_ID)
        self.assertTrue(
            authorization["first_structural_hold_or_stop_forbids_second_advance"]
        )
        self.assertTrue(authorization["second_advance_requires_first_structural_go"])
        self.assertTrue(authorization["third_advance_forbidden"])
        self.assertTrue(authorization["private_state_invocation_limit_enforced"])
        self.assertFalse(
            authorization["source_acquisition_invocations_count_toward_advance_limit"]
        )
        self.assertFalse(
            authorization[
                "v1_2_cache_restoration_invocations_count_toward_advance_limit"
            ]
        )
        self.assertEqual(authorization["v1_2_cache_restoration_hold_codes"], [])
        self.assertEqual(
            authorization["v1_2_cache_restoration_retry_authorization"],
            "NO_RETRY_AFTER_ANY_STOP_FRESH_V1_5_CUSTODY_REQUIRED",
        )
        self.assertEqual(
            authorization["source_acquisition_resumable_hold_codes"],
            [
                *(f"HOLD_SOURCE_TRANSFER_INCOMPLETE_{role}" for role in SOURCE_ROLES),
                "HOLD_SOURCE_CACHE_SPACE_INSUFFICIENT",
                "HOLD_SOURCE_DESTINATION_SPACE_INSUFFICIENT",
            ],
        )

    def test_all_direct_package_freeze_invocations_are_isolated(self) -> None:
        readme = (self.root / "README_YUFEI_START_HERE.md").read_text(encoding="utf-8")
        runner = (self.root / "EXECUTION/run_gate1.sh").read_text(encoding="utf-8")
        acquisition = (self.root / "SOURCE_ACQUISITION/acquire_sources.sh").read_text(
            encoding="utf-8"
        )
        restoration = (self.root / "SOURCE_RESTORATION/restore_v12_cache.sh").read_text(
            encoding="utf-8"
        )
        self.assertIn(
            '"$gate1_python" -I -S -B -X pycache_prefix=/dev/null',
            readme,
        )
        self.assertIn(
            '"$venv_python" -I -S -B -X pycache_prefix=/dev/null', runner
        )
        for wrapper in (acquisition, restoration):
            self.assertIn(
                '"$venv_python" -I -S -B -X pycache_prefix=/dev/null -c',
                wrapper,
            )
        combined = "\n".join((readme, runner, acquisition, restoration))
        self.assertNotRegex(combined, r"python3\s+-B\s+[^\n]*verify_package_freeze")

    def test_all_authorized_shell_and_doc_python_commands_use_exact_flags(
        self,
    ) -> None:
        surfaces = (
            "README_YUFEI_START_HERE.md",
            "RETURN_CHECKLIST.md",
            "RETURN_CONTRACT/README.md",
            "SOURCE_ACQUISITION/acquire_sources.sh",
            "SOURCE_RESTORATION/restore_v12_cache.sh",
            "EXECUTION/run_gate1.sh",
        )
        command = re.compile(
            r'^(?!#!).*?(?:python3|"\$(?:gate1_(?:python|venv_python)|venv_python)")\s+-'
        )
        observed = 0
        for relative in surfaces:
            for number, line in enumerate(
                (self.root / relative).read_text(encoding="utf-8").splitlines(), 1
            ):
                if command.search(line) is None:
                    continue
                observed += 1
                with self.subTest(relative=relative, line=number):
                    self.assertIn(AUTHORIZED_PYTHON_FLAGS, line)
        self.assertGreaterEqual(observed, 12)

    def test_security_critical_documented_system_tools_are_absolute(self) -> None:
        surfaces = (
            "README_YUFEI_START_HERE.md",
            "SOURCE_DOWNLOADS.md",
            "RETURN_CHECKLIST.md",
            "RETURN_CONTRACT/README.md",
        )
        tool_token = re.compile(
            r"\b(?:awk|basename|chmod|cp|env|find|grep|mkdir|sed|shasum|sort|"
            r"stat|sw_vers|tr|uname|unzip|wc)\b"
        )
        observed = 0
        for relative in surfaces:
            document = (self.root / relative).read_text(encoding="utf-8")
            for match in tool_token.finditer(document):
                observed += 1
                prefix = document[: match.start()]
                with self.subTest(
                    relative=relative,
                    line=document.count("\n", 0, match.start()) + 1,
                    tool=match.group(0),
                ):
                    self.assertTrue(
                        prefix.endswith("/usr/bin/") or prefix.endswith("/bin/")
                    )
        self.assertGreaterEqual(observed, 45)

    def test_readme_preflight_classifier_preserves_only_five_exact_stops(
        self,
    ) -> None:
        readme = (self.root / "README_YUFEI_START_HERE.md").read_text(
            encoding="utf-8"
        )
        block_start = readme.index("gate1_expected_preflight='")
        block_end = readme.index(
            "\nfi\nif /usr/bin/find \"$gate1_venv\"", block_start
        ) + len("\nfi")
        classifier = readme[block_start:block_end]
        capture_start = classifier.index("gate1_preflight_capture=$(")
        capture_end = classifier.index("\n)\nif test", capture_start) + len("\n)")
        injected = (
            'gate1_preflight_capture="${gate1_test_payload}\n'
            '${gate1_preflight_sentinel}${gate1_test_status}"'
        )
        classifier = (
            classifier[:capture_start] + injected + classifier[capture_end:]
        )

        protocol = "LINCS_LJP_GATE1_NUMERICAL_PREFLIGHT_V1_20260821"
        results = (
            (
                {
                    "code": "NUMERICAL_PREFLIGHT_PASS",
                    "environment_check": "PASS",
                    "implementation_check": "PASS",
                    "official_data_accessed": False,
                    "parity_check": "PASS",
                    "preflight_protocol_id": protocol,
                    "result": "PASS",
                },
                0,
            ),
            (
                {
                    "code": "STOP_NUMERICAL_ENVIRONMENT",
                    "environment_check": "FAIL",
                    "implementation_check": "NOT_REACHED",
                    "official_data_accessed": False,
                    "parity_check": "NOT_REACHED",
                    "preflight_protocol_id": protocol,
                    "result": "STOP",
                },
                2,
            ),
            (
                {
                    "code": "STOP_NUMERICAL_ENVIRONMENT",
                    "environment_check": "FAIL",
                    "implementation_check": "PASS",
                    "official_data_accessed": False,
                    "parity_check": "NOT_REACHED",
                    "preflight_protocol_id": protocol,
                    "result": "STOP",
                },
                2,
            ),
            (
                {
                    "code": "STOP_NUMERICAL_ENVIRONMENT",
                    "environment_check": "FAIL",
                    "implementation_check": "PASS",
                    "official_data_accessed": False,
                    "parity_check": "PASS",
                    "preflight_protocol_id": protocol,
                    "result": "STOP",
                },
                2,
            ),
            (
                {
                    "code": "STOP_NUMERICAL_CONTRACT",
                    "environment_check": "NOT_REACHED",
                    "implementation_check": "FAIL",
                    "official_data_accessed": False,
                    "parity_check": "NOT_REACHED",
                    "preflight_protocol_id": protocol,
                    "result": "STOP",
                },
                2,
            ),
            (
                {
                    "code": "STOP_NUMERICAL_CONTRACT",
                    "environment_check": "PASS",
                    "implementation_check": "PASS",
                    "official_data_accessed": False,
                    "parity_check": "FAIL",
                    "preflight_protocol_id": protocol,
                    "result": "STOP",
                },
                2,
            ),
        )
        shells = tuple(
            path
            for path in (Path("/bin/sh"), Path("/bin/zsh"))
            if path.is_file()
        )
        self.assertTrue(shells)
        for index, (result, status) in enumerate(results):
            payload = json.dumps(result, sort_keys=True, separators=(",", ":"))
            script = self.parent / f"preflight-classifier-{index}.sh"
            script.write_text(
                f"gate1_test_payload='{payload}'\n"
                f"gate1_test_status='{status}'\n"
                f"{classifier}\n",
                encoding="utf-8",
            )
            for shell in shells:
                with self.subTest(shell=shell, payload=payload):
                    completed = subprocess.run(
                        [str(shell), str(script)],
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        timeout=30,
                        check=False,
                    )
                    self.assertEqual(completed.returncode, status)
                    self.assertEqual(completed.stdout, f"{payload}\n".encode())
                    self.assertEqual(completed.stderr, b"")

        malformed = self.parent / "preflight-classifier-malformed.sh"
        malformed.write_text(
            "gate1_test_payload='TRACE /private/custody/path'\n"
            "gate1_test_status='2'\n"
            f"{classifier}\n",
            encoding="utf-8",
        )
        for shell in shells:
            completed = subprocess.run(
                [str(shell), str(malformed)],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=30,
                check=False,
            )
            self.assertEqual(completed.returncode, 2)
            self.assertEqual(
                completed.stdout, b"STOP_NUMERICAL_PREFLIGHT_NOT_PASS\n"
            )
            self.assertEqual(completed.stderr, b"")

    def test_direct_freeze_ignores_pythonpath_sitecustomize(self) -> None:
        self._sealed()
        evil = self.parent / "evil_site"
        evil.mkdir()
        sentinel = self.parent / "sitecustomize-ran"
        (evil / "sitecustomize.py").write_text(
            "import os, pathlib\n"
            "pathlib.Path(os.environ['GATE1_TEST_SENTINEL']).write_text('ran')\n",
            encoding="utf-8",
        )
        environment = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "PYTHONPATH": str(evil),
            "GATE1_TEST_SENTINEL": str(sentinel),
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        completed = subprocess.run(
            [
                sys.executable,
                "-I",
                "-S",
                "-B",
                str(self.root / "EXECUTION/verify_package_freeze.py"),
                "--package-root",
                str(self.root),
            ],
            cwd=self.root,
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=120,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertTrue(completed.stdout.startswith(b"PACKAGE FREEZE PASS "))
        self.assertEqual(completed.stderr, b"")
        self.assertFalse(sentinel.exists())

    def test_issued_return_validation_docs_are_exact_and_isolated(self) -> None:
        checklist = (self.root / "RETURN_CHECKLIST.md").read_text(encoding="utf-8")
        readme = (self.root / "RETURN_CONTRACT/README.md").read_text(encoding="utf-8")
        for document in (checklist, readme):
            self.assertIn(
                "-I -S -B -X pycache_prefix=/dev/null -c", document
            )
            self.assertIn("runpy.run_path", document)
            self.assertIn("sys.path.insert(0, str(script.parent))", document)
        self.assertNotIn('"$gate1_venv_python" -B', checklist)
        self.assertNotIn("python3 -B validate_return_archive.py", readme)
        self.assertNotIn("validate_safe_return.py", readme)
        self.assertNotIn("synthetic_fixtures.py", readme)
        self.assertNotIn("-m unittest", readme)
        self.assertEqual(
            {
                path.name
                for path in (self.root / "RETURN_CONTRACT").iterdir()
                if path.is_file()
            },
            {
                "README.md",
                "safe_return_contract.py",
                "validate_return_archive.py",
            },
        )

    def test_isolated_return_validator_ignores_pythonpath_sitecustomize(
        self,
    ) -> None:
        evil = self.parent / "evil_return_site"
        evil.mkdir()
        sentinel = self.parent / "return-sitecustomize-ran"
        (evil / "sitecustomize.py").write_text(
            "import os, pathlib\n"
            "pathlib.Path(os.environ['GATE1_TEST_SENTINEL']).write_text('ran')\n",
            encoding="utf-8",
        )
        report = self.parent / "closed-validation-report.json"
        environment = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "PYTHONPATH": str(evil),
            "GATE1_TEST_SENTINEL": str(sentinel),
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        bootstrap = (
            "import runpy\n"
            "import sys\n"
            "from pathlib import Path\n"
            "script = Path(sys.argv[1]).resolve(strict=True)\n"
            "sys.argv = [str(script), *sys.argv[2:]]\n"
            "sys.path.insert(0, str(script.parent))\n"
            'runpy.run_path(str(script), run_name="__main__")\n'
        )
        completed = subprocess.run(
            [
                sys.executable,
                "-I",
                "-S",
                "-B",
                "-c",
                bootstrap,
                str(self.root / "RETURN_CONTRACT/validate_return_archive.py"),
                str(self.parent / "nonexistent-safe-return.zip"),
                "--report",
                str(report),
            ],
            cwd=self.root,
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=120,
            check=False,
        )
        self.assertEqual(completed.returncode, 2)
        self.assertEqual(completed.stderr, b"")
        payload = json.loads(completed.stdout.decode("ascii"))
        self.assertEqual(payload["result"], "FAIL")
        self.assertEqual(payload["code"], "ARCHIVE_ACCESS_INVALID")
        self.assertFalse(sentinel.exists())

    def test_revision_history_and_complete_case_scope(self) -> None:
        issuance = self._issuance()
        revision = issuance["technical_revision"]
        self.assertEqual(revision["from_package_version"], "V1.4")
        self.assertEqual(revision["to_package_version"], "V1.5")
        self.assertEqual(revision["prior_archive_sha256"], PRIOR_ARCHIVE_SHA256)
        self.assertEqual(
            revision["safe_return_archive_sha256"], V1_4_SAFE_RETURN_SHA256
        )
        self.assertEqual(
            revision["immediate_cause_status"],
            TECHNICAL_REVISION_IMMEDIATE_CAUSE_STATUS,
        )
        self.assertEqual(revision["public_route"], TECHNICAL_REVISION_PUBLIC_ROUTE)
        self.assertFalse(
            revision["environment_vs_exact_parity_cause_resolvable_from_safe_return"]
        )
        self.assertTrue(revision["failure_classifier_corrected"])
        self.assertFalse(revision["scientific_outcomes_accessed_or_assessed"])
        self.assertEqual(revision["scope"], TECHNICAL_REVISION_SCOPE)
        self.assertEqual(
            revision["replacement_estimand_scope"],
            "FIXED_COMPLETE_CASE_105_COMPONENT_FRAME_ONLY",
        )
        self.assertEqual(
            revision["safe_return_evidence"],
            {
                "environment_vs_exact_parity": "NOT_DISTINGUISHABLE",
                "outcome_access": "ALL_UNOPENED",
                "public_route": "STOP_NUMERICAL_CONTRACT",
                "scientific_gate": "NOT_ASSESSED",
                "scientific_outcomes_assessed": False,
                "terminal": True,
                "validation": "PASS",
            },
        )
        self.assertEqual(
            revision["outcome_access"],
            {
                "calibration": "UNOPENED",
                "certification": "UNOPENED",
                "development": "UNOPENED",
                "final": "UNOPENED",
            },
        )
        history = issuance["revision_history"]
        self.assertEqual(len(history), 5)
        self.assertEqual(history[0]["prior_archive_sha256"], V1_ARCHIVE_SHA256)
        self.assertEqual(history[1]["prior_archive_sha256"], V1_1_ARCHIVE_SHA256)
        self.assertEqual(
            history[1]["failure_code"], "STOP_OFFICIAL_SOURCE_DOWNLOAD_FAILED"
        )
        self.assertEqual(history[2]["safe_return_archive_sha256"], V1_2_SAFE_RETURN_SHA256)
        self.assertEqual(history[3]["safe_return_archive_sha256"], V1_3_SAFE_RETURN_SHA256)
        self.assertEqual(history[4]["prior_archive_sha256"], PRIOR_ARCHIVE_SHA256)
        self.assertEqual(history[4]["safe_return_archive_sha256"], V1_4_SAFE_RETURN_SHA256)
        chain = json.loads((self.root / REVISION_CHAIN_RELATIVE).read_text("ascii"))
        self.assertEqual(chain, make_revision_chain_document())
        self.assertEqual(chain["revisions"], history)

    def test_dotenv_extra_and_git_tree_are_rejected(self) -> None:
        for relative in (".env", "EXTRA.txt", ".git/config"):
            with self.subTest(relative=relative), tempfile.TemporaryDirectory() as tmp:
                root = project_package_tree(RUNNER_ROOT, DESIGN_ROOT, tmp)
                seal_projected_tree(root)
                target = root / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text("extra\n", encoding="utf-8")
                with self.assertRaises(PackageFreezeError):
                    verify_package(root)

    def test_symlink_and_nonempty_inputs_are_rejected(self) -> None:
        self._sealed()
        link = self.root / "unexpected-link"
        os.symlink(self.root / "README_YUFEI_START_HERE.md", link)
        with self.assertRaises(PackageFreezeError) as caught:
            verify_package(self.root)
        self.assertEqual(caught.exception.code, "PACKAGE_SYMLINK_FORBIDDEN")
        link.unlink()
        (self.root / "INPUTS/unexpected").write_bytes(b"opaque-test")
        with self.assertRaises(PackageFreezeError) as caught:
            verify_package(self.root)
        self.assertEqual(caught.exception.code, "INPUTS_DIRECTORY_NOT_EMPTY")

    def test_runtime_verifier_keeps_inputs_opaque(self) -> None:
        self._sealed()
        input_path = self.root / "INPUTS/opaque-official-source"
        input_path.write_bytes(b"opaque-test-sentinel")
        before = input_path.stat()
        real_scandir = os.scandir

        def guarded_scandir(path):
            if Path(path) == self.root / "INPUTS":
                raise AssertionError("runtime verifier enumerated INPUTS")
            return real_scandir(path)

        with mock.patch(
            "PACKAGING_DRAFT.verify_package_freeze.os.scandir",
            side_effect=guarded_scandir,
        ):
            verified = verify_package_runtime(self.root)
        after = input_path.stat()
        self.assertEqual(before.st_atime_ns, after.st_atime_ns)
        self.assertEqual(before.st_mtime_ns, after.st_mtime_ns)
        self.assertEqual(verified.file_count, len(PROJECTED_STATIC_FILES))

    def test_numerical_preflight_static_subset_is_exact(self) -> None:
        model_sources = {
            "__init__.py",
            "authority.py",
            "binding.py",
            "calibration.py",
            "comparators.py",
            "constants.py",
            "errors.py",
            "features.py",
            "modeling.py",
            "policy.py",
            "private_types.py",
            "projections.py",
            "runtime_environment.py",
            "statistics.py",
            "support.py",
        }
        expected = {
            "EXECUTION/PACKAGE_SHA256SUMS",
            "PACKAGE_ISSUANCE.json",
            "EXECUTION/verify_package_freeze.py",
            "EXECUTION/package_spec.py",
            "EXECUTION/numerical_bootstrap.py",
            "EXECUTION/numerical_preflight.py",
            "EXECUTION/gate1model/SIGN.json",
            "EXECUTION/gate1model/NUMERICAL_RUNTIME_LOCK_V1.json",
            *(f"EXECUTION/gate1model/{name}" for name in model_sources),
            "DATA_CONTRACT/OFFICIAL_PAYLOAD_LOCK.json",
            "MODEL_CONTRACT/EXECUTION_CLARIFICATION_ADDENDUM_V2.json",
            "MODEL_CONTRACT/GATE1_MODEL_CONTRACT_V1.json",
            "MODEL_CONTRACT/NUMERICAL_IMPLEMENTATION_CONTRACT.json",
            "MODEL_CONTRACT/deterministic_ridge.py",
        }
        self.assertEqual(set(NUMERICAL_PREFLIGHT_STATIC_RELATIVES), expected)
        self.assertEqual(len(expected), 28)
        forbidden = (
            "INPUTS",
            ".gate1_runtime",
            "OUTBOX",
            "SOURCE_ACQUISITION",
            "SOURCE_RESTORATION",
            "RETURN_CONTRACT",
            "EXECUTION/gate1lib",
            "EXECUTION/production_backend.py",
            "EXECUTION/state_machine.py",
            "EXECUTION/run_gate1.py",
        )
        for relative in expected:
            self.assertFalse(relative.startswith(forbidden), relative)

    def test_numerical_preflight_static_verifier_reads_only_exact_subset(
        self,
    ) -> None:
        self._sealed()
        (self.root / "INPUTS/opaque-official-source").write_bytes(b"opaque")
        for relative in (".gate1_runtime/private", "OUTBOX/private"):
            target = self.root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"private")

        root_absolute = self.root.absolute()
        exact_allowed = set(NUMERICAL_PREFLIGHT_STATIC_RELATIVES)
        allowed_directories = {"", "."}
        for relative in exact_allowed:
            parts = Path(relative).parts
            for index in range(1, len(parts)):
                allowed_directories.add(Path(*parts[:index]).as_posix())
        allowed_lstat = exact_allowed | allowed_directories
        opened: set[str] = set()
        audited: list[tuple[str, str]] = []
        audit_active = [True]

        def package_relative(path: object) -> str | None:
            if isinstance(path, int):
                return None
            try:
                candidate = Path(os.fspath(path))
            except TypeError:
                return None
            if not candidate.is_absolute():
                candidate = Path.cwd() / candidate
            try:
                return candidate.absolute().relative_to(root_absolute).as_posix()
            except ValueError:
                return None

        def audit_hook(event: str, arguments: tuple[object, ...]) -> None:
            if not audit_active[0] or event not in {"open", "os.scandir"}:
                return
            relative = package_relative(arguments[0]) if arguments else None
            if relative is not None:
                audited.append((event, relative))
                if event == "os.scandir" or relative not in exact_allowed:
                    raise AssertionError(
                        f"preflight static verifier audited forbidden path: "
                        f"{event} {relative}"
                    )

        sys.addaudithook(audit_hook)
        real_lstat = Path.lstat
        real_stat = Path.stat
        real_os_lstat = os.lstat
        real_os_stat = os.stat
        real_os_open = os.open

        def guarded_path_lstat(path: Path):
            relative = package_relative(path)
            if relative is not None and relative not in allowed_lstat:
                raise AssertionError(f"forbidden lstat: {relative}")
            return real_lstat(path)

        def guarded_path_stat(path: Path, *args, **kwargs):
            relative = package_relative(path)
            if relative is not None and relative not in allowed_lstat:
                raise AssertionError(f"forbidden stat: {relative}")
            return real_stat(path, *args, **kwargs)

        def guarded_os_lstat(path, *args, **kwargs):
            relative = package_relative(path)
            if relative is not None and relative not in allowed_lstat:
                raise AssertionError(f"forbidden os.lstat: {relative}")
            return real_os_lstat(path, *args, **kwargs)

        def guarded_os_stat(path, *args, **kwargs):
            relative = package_relative(path)
            if relative is not None and relative not in allowed_lstat:
                raise AssertionError(f"forbidden os.stat: {relative}")
            return real_os_stat(path, *args, **kwargs)

        def guarded_os_open(path, *args, **kwargs):
            relative = package_relative(path)
            if relative is not None:
                if relative not in exact_allowed:
                    raise AssertionError(f"forbidden os.open: {relative}")
                opened.add(relative)
            return real_os_open(path, *args, **kwargs)

        try:
            with (
                mock.patch(
                    "PACKAGING_DRAFT.verify_package_freeze.Path.lstat",
                    new=guarded_path_lstat,
                ),
                mock.patch(
                    "PACKAGING_DRAFT.verify_package_freeze.Path.stat",
                    new=guarded_path_stat,
                ),
                mock.patch(
                    "PACKAGING_DRAFT.verify_package_freeze.os.lstat",
                    new=guarded_os_lstat,
                ),
                mock.patch(
                    "PACKAGING_DRAFT.verify_package_freeze.os.stat",
                    new=guarded_os_stat,
                ),
                mock.patch(
                    "PACKAGING_DRAFT.verify_package_freeze.os.open",
                    new=guarded_os_open,
                ),
                mock.patch(
                    "PACKAGING_DRAFT.verify_package_freeze.os.scandir",
                    side_effect=AssertionError(
                        "numerical preflight static verifier called scandir"
                    ),
                ),
            ):
                verified = verify_package_numerical_preflight_static(self.root)
        finally:
            audit_active[0] = False

        self.assertEqual(verified.file_count, len(PROJECTED_STATIC_FILES))
        self.assertEqual(opened, exact_allowed)
        self.assertTrue(audited)
        self.assertFalse(any(event == "os.scandir" for event, _ in audited))

    def test_numerical_preflight_static_dependency_tamper_is_rejected(self) -> None:
        self._sealed()
        target = self.root / "EXECUTION/numerical_preflight.py"
        target.write_bytes(target.read_bytes() + b"\n# dependency tamper\n")
        with self.assertRaises(PackageFreezeError) as caught:
            verify_package_numerical_preflight_static(self.root)
        self.assertEqual(caught.exception.code, "MANIFEST_HASH_MISMATCH")

    def test_static_tamper_is_rejected_in_runtime_mode(self) -> None:
        self._sealed()
        (self.root / "INPUTS/opaque").write_bytes(b"opaque")
        verify_package_runtime(self.root)
        backend = self.root / "EXECUTION/production_backend.py"
        backend.write_bytes(backend.read_bytes() + b"\n# test tamper\n")
        with self.assertRaises(PackageFreezeError) as caught:
            verify_package_runtime(self.root)
        self.assertEqual(caught.exception.code, "MANIFEST_HASH_MISMATCH")

    def test_outer_issuance_tamper_is_rejected(self) -> None:
        path = self.root / PACKAGE_ISSUANCE_RELATIVE
        issuance = json.loads(path.read_text(encoding="ascii"))
        issuance["authorization"]["allowed_invocation_count"] = 3
        path.write_text(
            json.dumps(issuance, sort_keys=True, separators=(",", ":")) + "\n",
            encoding="ascii",
        )
        with self.assertRaises(PackageBuildError) as caught:
            seal_projected_tree(self.root)
        self.assertEqual(caught.exception.code, "ISSUANCE_DOCUMENT_MISMATCH")

    def test_custody_hash_blank_and_no_draft_markers(self) -> None:
        custody = (self.root / "CUSTODY_DECLARATION_TEMPLATE.md").read_text(
            encoding="utf-8"
        )
        hash_line = next(
            line
            for line in custody.splitlines()
            if line.startswith("- Package SHA-256:")
        )
        self.assertNotRegex(hash_line, r"[0-9a-f]{64}")
        self.assertIn("保持空白", hash_line)
        for name in (
            "README_YUFEI_START_HERE.md",
            "SOURCE_DOWNLOADS.md",
            "CUSTODY_DECLARATION_TEMPLATE.md",
            "RETURN_CHECKLIST.md",
            "PACKAGE_AUTHORIZATION_BOUNDARY.md",
        ):
            self.assertIsNone(UNRESOLVED.search((self.root / name).read_bytes()), name)

    def test_fixed_root_name_is_required(self) -> None:
        renamed = self.parent / "wrong-root"
        self.root.rename(renamed)
        with self.assertRaises(PackageBuildError) as caught:
            seal_projected_tree(renamed)
        self.assertEqual(caught.exception.code, "BUILD_PACKAGE_ROOT_NAME_INVALID")

    def test_template_and_schema_track_generated_issuance(self) -> None:
        template = json.loads(
            (RUNNER_ROOT / "PACKAGING_DRAFT/PACKAGE_ISSUANCE_TEMPLATE.json").read_text(
                encoding="utf-8"
            )
        )
        schema = json.loads(
            (RUNNER_ROOT / "PACKAGING_DRAFT/PACKAGE_ISSUANCE_SCHEMA.json").read_text(
                encoding="utf-8"
            )
        )
        generated = make_issuance_document(
            {relative: "1" * 64 for relative in RUNTIME_COMPONENT_RELATIVES}
        )
        self.assertTrue(generated["authorization"]["gate1_outcome_access_authorized"])
        self.assertEqual(
            generated["authorization"]["outer_package_issuance"], "ISSUED"
        )
        self.assertTrue(generated["authorization"]["package_issuable"])
        expected_template = json.loads(json.dumps(generated))
        for relative in RUNTIME_COMPONENT_RELATIVES:
            expected_template["runtime_component_sha256"][relative] = None
        for field in (
            "gate1_outcome_access_authorized",
            "outer_package_issuance",
            "package_issuable",
        ):
            self.assertIsNone(template["authorization"][field])
            expected_template["authorization"][field] = None
        self.assertEqual(template, expected_template)
        self.assertEqual(
            schema["properties"]["authorization"]["const"],
            generated["authorization"],
        )
        self.assertEqual(
            schema["properties"]["bindings"]["const"], generated["bindings"]
        )
        self.assertEqual(
            schema["properties"]["manifest"]["const"]["static_allowlist_sha256"],
            static_allowlist_sha256(),
        )
        runtime_schema = schema["properties"]["runtime_component_sha256"]
        self.assertEqual(
            set(runtime_schema["required"]), set(RUNTIME_COMPONENT_RELATIVES)
        )
        self.assertEqual(
            set(runtime_schema["properties"]), set(RUNTIME_COMPONENT_RELATIVES)
        )


class ArchiveTest(unittest.TestCase):
    def test_temporary_build_is_deterministic_and_fresh_verified(self) -> None:
        with (
            tempfile.TemporaryDirectory() as first_dir,
            tempfile.TemporaryDirectory() as second_dir,
        ):
            first = build_issued_package(RUNNER_ROOT, DESIGN_ROOT, first_dir)
            second = build_issued_package(RUNNER_ROOT, DESIGN_ROOT, second_dir)
            self.assertEqual(first, second)
            first_zip = Path(first_dir) / PACKAGE_ARCHIVE_NAME
            self.assertEqual(
                hashlib.sha256(first_zip.read_bytes()).hexdigest(), first.zip_sha256
            )
            self.assertEqual(
                (Path(first_dir) / PACKAGE_SIDECAR_NAME).read_text(encoding="ascii"),
                f"{first.zip_sha256}  {PACKAGE_ARCHIVE_NAME}\n",
            )
            with zipfile.ZipFile(first_zip) as archive:
                self.assertEqual(
                    {name.split("/", 1)[0] for name in archive.namelist() if name},
                    {PACKAGE_ROOT_DIRNAME},
                )

    def test_wrong_or_multiple_zip_roots_are_rejected(self) -> None:
        cases = (
            ("wrong-root/", "wrong-root/INPUTS/"),
            (
                f"{PACKAGE_ROOT_DIRNAME}/",
                f"{PACKAGE_ROOT_DIRNAME}/INPUTS/",
                "other-root/",
            ),
        )
        for names in cases:
            with self.subTest(names=names), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / PACKAGE_ARCHIVE_NAME
                with zipfile.ZipFile(path, "w") as archive:
                    for name in names:
                        archive.writestr(name, b"")
                with self.assertRaises(PackageBuildError):
                    _validate_zip_structure(
                        path,
                        set(PROJECTED_STATIC_FILES) | {"EXECUTION/PACKAGE_SHA256SUMS"},
                    )


class RunnerEntrypointTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="gate1_v15_entrypoint_")
        self.addCleanup(self.temporary.cleanup)
        self.root = project_package_tree(RUNNER_ROOT, DESIGN_ROOT, self.temporary.name)
        seal_projected_tree(self.root)
        venv_bin = self.root.parent / "environment/venv/bin"
        venv_bin.mkdir(parents=True, mode=0o700)
        os.symlink(Path(sys.executable).resolve(strict=True), venv_bin / "python")

    def _run(
        self, extra_environment: dict[str, str] | None = None
    ) -> subprocess.CompletedProcess[bytes]:
        environment = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONHASHSEED": "0",
        }
        if extra_environment is not None:
            environment.update(extra_environment)
        return subprocess.run(
            ["/bin/sh", "-p", "EXECUTION/run_gate1.sh", "advance"],
            cwd=self.root,
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=120,
            check=False,
        )

    @staticmethod
    def _single_json(
        completed: subprocess.CompletedProcess[bytes],
    ) -> dict[str, object]:
        if completed.stderr != b"" or len(completed.stdout.splitlines()) != 1:
            raise AssertionError((completed.stdout, completed.stderr))
        return json.loads(completed.stdout.decode("ascii"))

    def _private_snapshot(self) -> tuple[tuple[object, ...], ...]:
        rows: list[tuple[object, ...]] = []
        for top_level in (".gate1_runtime", "OUTBOX"):
            root = self.root / top_level
            if not root.exists():
                rows.append((top_level, "ABSENT"))
                continue
            for path in (root, *sorted(root.rglob("*"))):
                relative = path.relative_to(self.root).as_posix()
                stat_result = path.lstat()
                if path.is_dir():
                    rows.append((relative, "DIR", stat_result.st_mode & 0o7777))
                else:
                    payload = path.read_bytes()
                    rows.append(
                        (
                            relative,
                            "FILE",
                            stat_result.st_mode & 0o7777,
                            len(payload),
                            hashlib.sha256(payload).hexdigest(),
                        )
                    )
        return tuple(rows)

    def test_unqualified_fixed_interpreter_stops_before_runtime(self) -> None:
        completed = self._run()
        self.assertEqual(completed.returncode, 2)
        self.assertEqual(self._single_json(completed), GENERIC_FAIL_CLOSED)
        self.assertFalse((self.root / ".gate1_runtime").exists())
        self.assertFalse((self.root / "OUTBOX").exists())

    def test_pre_first_static_tamper_fails_before_runtime(self) -> None:
        backend = self.root / "EXECUTION/production_backend.py"
        backend.write_bytes(backend.read_bytes() + b"\n# test tamper\n")
        completed = self._run()
        self.assertEqual(completed.returncode, 2)
        self.assertEqual(self._single_json(completed), GENERIC_FAIL_CLOSED)
        self.assertFalse((self.root / ".gate1_runtime").exists())
        self.assertFalse((self.root / "OUTBOX").exists())

    def test_absolute_sh_ignores_startup_hooks_and_preserves_entry_order(
        self,
    ) -> None:
        tools = Path(self.temporary.name) / "startup-hook-tools"
        tools.mkdir()
        marker = Path(self.temporary.name) / "startup-hook-executed"
        ps4_marker = Path(self.temporary.name) / "ps4-hook-executed"
        fake_python_marker = Path(self.temporary.name) / "fake-python-executed"
        fake_dirname_marker = Path(self.temporary.name) / "fake-dirname-executed"
        call_log = Path(self.temporary.name) / "python-call-log"
        startup = tools / "startup.sh"
        startup.write_text(
            'printf "%s\\n" startup > "$GATE1_TEST_STARTUP_MARKER"\n',
            encoding="utf-8",
        )
        fake_python = tools / "python3"
        fake_python.write_text(
            "#!/bin/sh\n"
            'printf "%s\\n" forged > "$GATE1_TEST_FAKE_PYTHON_MARKER"\n'
            "printf '%s\\n' "
            "'{\"code\":\"PASS\",\"result\":\"PASS\",\"route\":\"FINAL_PASS_COMPLETE_CASE_ONLY\"}'\n"
            "exit 0\n",
            encoding="utf-8",
        )
        fake_dirname = tools / "dirname"
        fake_dirname.write_text(
            "#!/bin/sh\n"
            'printf "%s\\n" forged > "$GATE1_TEST_FAKE_DIRNAME_MARKER"\n'
            "exec /usr/bin/dirname \"$@\"\n",
            encoding="utf-8",
        )
        fake_python.chmod(0o755)
        fake_dirname.chmod(0o755)

        verifier = self.root / "EXECUTION/verify_package_freeze.py"
        verifier.write_text(
            "import os\n"
            "with open(os.environ['GATE1_TEST_CALL_LOG'], 'a', encoding='utf-8') as handle:\n"
            "    handle.write('static\\n')\n"
            "raise SystemExit(0)\n",
            encoding="utf-8",
        )
        bootstrap = self.root / "EXECUTION/numerical_bootstrap.py"
        bootstrap.write_text(
            "import os\n"
            "import sys\n"
            "mode = sys.argv[1]\n"
            "with open(os.environ['GATE1_TEST_CALL_LOG'], 'a', encoding='utf-8') as handle:\n"
            "    handle.write(mode + '\\n')\n"
            "if mode == 'preflight':\n"
            "    print('{\"code\":\"NUMERICAL_PREFLIGHT_PASS\",\"environment_check\":\"PASS\",\"implementation_check\":\"PASS\",\"official_data_accessed\":false,\"parity_check\":\"PASS\",\"preflight_protocol_id\":\"LINCS_LJP_GATE1_NUMERICAL_PREFLIGHT_V1_20260821\",\"result\":\"PASS\"}')\n"
            "    raise SystemExit(0)\n"
            "print('{\"code\":\"SEALED_RUNNER_FAIL_CLOSED\",\"result\":\"FAIL_CLOSED\",\"return_index\":null,\"route\":null,\"runner_protocol_id\":\"LINCS_LJP_GATE1_SEALED_RUNNER_V5_20260821\",\"stage\":null,\"terminal\":true}')\n"
            "raise SystemExit(2)\n",
            encoding="utf-8",
        )
        completed = self._run(
            {
                "PATH": f"{tools}:/usr/bin:/bin",
                "BASH_ENV": str(startup),
                "ENV": str(startup),
                "GATE1_TEST_FAKE_DIRNAME_MARKER": str(fake_dirname_marker),
                "GATE1_TEST_FAKE_PYTHON_MARKER": str(fake_python_marker),
                "GATE1_TEST_PS4_MARKER": str(ps4_marker),
                "GATE1_TEST_STARTUP_MARKER": str(marker),
                "GATE1_TEST_CALL_LOG": str(call_log),
                "PS4": '$(/usr/bin/touch "$GATE1_TEST_PS4_MARKER")+',
                "SHELLOPTS": "xtrace",
            }
        )
        self.assertEqual(completed.returncode, 2)
        self.assertEqual(self._single_json(completed), GENERIC_FAIL_CLOSED)
        self.assertFalse(marker.exists())
        self.assertFalse(ps4_marker.exists())
        self.assertFalse(fake_python_marker.exists())
        self.assertFalse(fake_dirname_marker.exists())
        calls = call_log.read_text(encoding="utf-8").splitlines()
        self.assertEqual(calls, ["static", "preflight", "runner"])


if __name__ == "__main__":
    unittest.main()
