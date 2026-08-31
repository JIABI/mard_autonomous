from __future__ import annotations

import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from gate1lib import source_verifier as verifier_module

from gate1lib.source_verifier import (
    EXPECTED_ROLES,
    ROLE_CELL,
    ROLE_GENE,
    ROLE_GR,
    ROLE_MATRIX,
    ROLE_PERT,
    ROLE_SIG,
    VerifiedSourceSet,
    Gate1SafeError,
    Gate1SourceCheckError,
    Gate1SourceUnavailableError,
    _load_bound_source_contract,
    _verify_synthetic_source_directory,
    verify_exact_source_directory,
)


SOURCE_NAMES = {
    ROLE_MATRIX: "tiny_matrix.gctx.gz",
    ROLE_GENE: "tiny_gene_info.txt.gz",
    ROLE_SIG: "tiny_sig_info.txt.gz",
    ROLE_PERT: "tiny_pert_info.txt.gz",
    ROLE_CELL: "tiny_cell_info.txt.gz",
    ROLE_GR: "tiny_gr.txt",
}


def _hash_bytes(payload: bytes, algorithm: str) -> str:
    digest = hashlib.new(algorithm)
    digest.update(payload)
    return digest.hexdigest()


def _synthetic_lock(payloads: dict[str, bytes]) -> dict[str, object]:
    def hashes(role: str) -> dict[str, object]:
        payload = payloads[role]
        return {
            "byte_size": len(payload),
            "filename": SOURCE_NAMES[role],
            "role": role,
            "sha256": _hash_bytes(payload, "sha256"),
            "sha512": _hash_bytes(payload, "sha512"),
        }

    return {
        "feature_contract": {"feature_count": 978},
        "gate0_join_sources": [hashes(ROLE_SIG), hashes(ROLE_PERT), hashes(ROLE_CELL)],
        "gene_annotation": {
            "filename": SOURCE_NAMES[ROLE_GENE],
            "sha512": _hash_bytes(payloads[ROLE_GENE], "sha512"),
        },
        "gr_outcome": {
            "byte_size": len(payloads[ROLE_GR]),
            "filename": SOURCE_NAMES[ROLE_GR],
            "role": ROLE_GR,
            "sha256": _hash_bytes(payloads[ROLE_GR], "sha256"),
        },
        "join_contract": {
            "l1000_fields": [
                "sig_id",
                "pert_id",
                "pert_iname",
                "pert_type",
                "cell_id",
                "pert_idose",
                "pert_itime",
                "distil_id",
            ]
        },
        "matrix": {
            "filename": SOURCE_NAMES[ROLE_MATRIX],
            "sha512": _hash_bytes(payloads[ROLE_MATRIX], "sha512"),
        },
        "protocol_id": "SYNTHETIC_TEST_PROTOCOL",
        "schema_version": "1.0",
    }


class SourceVerifierTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name).resolve(strict=True)
        self.source_directory = self.root / "sources"
        self.source_directory.mkdir(mode=0o700)
        self.payloads = {
            role: ("fixture:" + role).encode("ascii") for role in EXPECTED_ROLES
        }
        for role, payload in self.payloads.items():
            (self.source_directory / SOURCE_NAMES[role]).write_bytes(payload)
        self.lock_path = self.root / "synthetic_lock.json"
        lock_bytes = json.dumps(
            _synthetic_lock(self.payloads),
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        self.lock_path.write_bytes(lock_bytes)
        self.contract = _load_bound_source_contract(
            self.lock_path,
            hashlib.sha256(lock_bytes).hexdigest(),
            require_official_relative_name=False,
        )

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def assert_safe_error(self, expected: str, callback: object) -> None:
        with self.assertRaises(Gate1SafeError) as raised:
            callback()  # type: ignore[operator]
        self.assertEqual(raised.exception.code, expected)
        self.assertEqual(str(raised.exception), expected)

    def test_exact_six_sources_pass_and_gr_access_is_distinguished(self) -> None:
        verified = _verify_synthetic_source_directory(
            self.source_directory, self.contract
        )
        summary = verified.private_internal_summary()
        self.assertTrue(summary["all_sources_pass"])
        self.assertEqual(
            summary["gr_access"],
            {"endpoint_indexing": False, "whole_file_hash_access": True},
        )
        self.assertEqual(set(summary["source_status_by_role"]), set(EXPECTED_ROLES))
        self.assertRegex(summary["private_manifest_sha256"], r"^[0-9a-f]{64}$")
        self.assertNotIn(str(self.source_directory), repr(verified))

    def test_extra_source_is_rejected(self) -> None:
        (self.source_directory / "extra.txt").write_text("extra", encoding="utf-8")
        self.assert_safe_error(
            "SOURCE_SET_CONTRADICTION",
            lambda: _verify_synthetic_source_directory(
                self.source_directory, self.contract
            ),
        )

    def test_missing_source_is_distinct_incomplete(self) -> None:
        (self.source_directory / SOURCE_NAMES[ROLE_CELL]).unlink()
        self.assert_safe_error(
            "SOURCE_SET_INCOMPLETE",
            lambda: _verify_synthetic_source_directory(
                self.source_directory, self.contract
            ),
        )

    def test_unreadable_source_is_distinct_from_source_contradiction(self) -> None:
        original_open = verifier_module._regular_file_descriptor_at

        def unavailable(*args: object, **kwargs: object):
            if args[1] == SOURCE_NAMES[ROLE_SIG]:
                raise Gate1SafeError("SOURCE_FILE_UNREADABLE")
            return original_open(*args, **kwargs)

        with mock.patch.object(
            verifier_module,
            "_regular_file_descriptor_at",
            side_effect=unavailable,
        ):
            with self.assertRaises(Gate1SourceUnavailableError) as raised:
                _verify_synthetic_source_directory(self.source_directory, self.contract)
        self.assertEqual(raised.exception.code, "SOURCE_FILE_UNREADABLE")
        self.assertEqual(raised.exception.role, ROLE_SIG)
        self.assertNotIn(SOURCE_NAMES[ROLE_SIG], str(raised.exception))

    def test_unstable_or_runtime_hash_failures_are_not_projectable_source_stops(
        self,
    ) -> None:
        for code in (
            "SOURCE_CHANGED_DURING_VERIFICATION",
            "SOURCE_DESCRIPTOR_STAT_FAILED",
            "HASH_ALGORITHM_UNAVAILABLE",
            "SOURCE_HASH_READ_FAILED",
            "SOURCE_REWIND_FAILED",
        ):
            with (
                self.subTest(code=code),
                mock.patch.object(
                    verifier_module,
                    "_verify_open_source",
                    side_effect=Gate1SafeError(code),
                ),
                self.assertRaises(Gate1SafeError) as raised,
            ):
                _verify_synthetic_source_directory(self.source_directory, self.contract)
            self.assertIs(type(raised.exception), Gate1SafeError)
            self.assertEqual(raised.exception.code, code)

    def test_bad_source_hash_is_rejected_without_identifier_detail(self) -> None:
        original = self.payloads[ROLE_GR]
        changed = bytes([original[0] ^ 1]) + original[1:]
        self.assertEqual(len(changed), len(original))
        (self.source_directory / SOURCE_NAMES[ROLE_GR]).write_bytes(changed)
        with self.assertRaises(Gate1SourceCheckError) as raised:
            _verify_synthetic_source_directory(self.source_directory, self.contract)
        self.assertEqual(raised.exception.code, "SOURCE_HASH_OR_SIZE_MISMATCH")
        self.assertEqual(raised.exception.role, ROLE_GR)
        self.assertEqual(str(raised.exception), "SOURCE_HASH_OR_SIZE_MISMATCH")
        self.assertNotIn(SOURCE_NAMES[ROLE_GR], str(raised.exception))

    def test_verified_maps_are_immutable_and_token_cannot_be_forged_accidentally(
        self,
    ) -> None:
        verified = _verify_synthetic_source_directory(
            self.source_directory, self.contract
        )
        with self.assertRaises(TypeError):
            self.contract.specs_by_role[ROLE_GR] = self.contract.specs_by_role[ROLE_GR]  # type: ignore[index]
        with self.assertRaises(TypeError):
            self.contract.specs_by_role[ROLE_GR].hashes["sha256"] = "0" * 64  # type: ignore[index]
        with self.assertRaises(TypeError):
            verified.source_paths_by_role[ROLE_GR] = self.source_directory  # type: ignore[index]
        self.assert_safe_error(
            "VERIFIED_SOURCE_TOKEN_INVALID",
            lambda: VerifiedSourceSet(
                contract=self.contract,
                source_paths_by_role=verified.source_paths_by_role,
                source_file_identities_by_role=verified.source_file_identities_by_role,
                source_directory=verified.source_directory,
                source_directory_identity=verified.source_directory_identity,
                private_manifest_sha256=verified.private_manifest_sha256,
                provenance="SYNTHETIC_TEST_ONLY",
            ),
        )

    def test_public_verifier_rejects_synthetic_contract(self) -> None:
        self.assert_safe_error(
            "OFFICIAL_DATA_CONTRACT_REQUIRED",
            lambda: verify_exact_source_directory(self.source_directory, self.contract),
        )

    def test_source_symlink_is_rejected(self) -> None:
        target = self.root / "outside.bin"
        target.write_bytes(self.payloads[ROLE_CELL])
        source = self.source_directory / SOURCE_NAMES[ROLE_CELL]
        source.unlink()
        source.symlink_to(target)
        self.assert_safe_error(
            "SOURCE_FILE_NOT_REGULAR",
            lambda: _verify_synthetic_source_directory(
                self.source_directory, self.contract
            ),
        )

    def test_source_directory_symlink_is_rejected(self) -> None:
        alias = self.root / "source_alias"
        alias.symlink_to(self.source_directory, target_is_directory=True)
        self.assert_safe_error(
            "SOURCE_DIRECTORY_NOT_PRIVATE_DIRECTORY",
            lambda: _verify_synthetic_source_directory(alias, self.contract),
        )

    def test_source_ancestor_symlink_is_rejected(self) -> None:
        real_parent = self.root / "real_parent"
        real_parent.mkdir(mode=0o700)
        nested = real_parent / "nested"
        self.source_directory.rename(nested)
        alias_parent = self.root / "alias_parent"
        alias_parent.symlink_to(real_parent, target_is_directory=True)
        self.assert_safe_error(
            "SOURCE_DIRECTORY_NOT_PRIVATE_DIRECTORY",
            lambda: _verify_synthetic_source_directory(
                alias_parent / "nested", self.contract
            ),
        )

    def test_shared_writable_source_directory_and_file_are_rejected(self) -> None:
        self.source_directory.chmod(0o720)
        self.assert_safe_error(
            "SOURCE_DIRECTORY_PERMISSIONS_INVALID",
            lambda: _verify_synthetic_source_directory(
                self.source_directory, self.contract
            ),
        )
        self.source_directory.chmod(0o700)
        source = self.source_directory / SOURCE_NAMES[ROLE_CELL]
        source.chmod(0o664)
        self.assert_safe_error(
            "SOURCE_FILE_PERMISSIONS_INVALID",
            lambda: _verify_synthetic_source_directory(
                self.source_directory, self.contract
            ),
        )

    def test_owner_writable_but_not_shared_writable_sources_are_accepted(self) -> None:
        for name in SOURCE_NAMES.values():
            (self.source_directory / name).chmod(0o600)
        verified = _verify_synthetic_source_directory(
            self.source_directory, self.contract
        )
        self.assertEqual(verified.provenance, "SYNTHETIC_TEST_ONLY")

    def test_source_ownership_mismatch_is_rejected(self) -> None:
        with mock.patch.object(
            verifier_module.os, "geteuid", return_value=os.geteuid() + 1
        ):
            self.assert_safe_error(
                "SOURCE_DIRECTORY_PERMISSIONS_INVALID",
                lambda: _verify_synthetic_source_directory(
                    self.source_directory, self.contract
                ),
            )

    def test_source_hardlink_is_rejected(self) -> None:
        source = self.source_directory / SOURCE_NAMES[ROLE_CELL]
        os.link(source, self.root / "outside_hardlink.bin")
        self.assert_safe_error(
            "SOURCE_FILE_LINK_COUNT_INVALID",
            lambda: _verify_synthetic_source_directory(
                self.source_directory, self.contract
            ),
        )

    def test_source_directory_path_replacement_during_verification_is_rejected(
        self,
    ) -> None:
        original_verify = verifier_module._verify_open_source
        replaced = False

        def replace_after_first_read(*args: object, **kwargs: object):
            nonlocal replaced
            result = original_verify(*args, **kwargs)
            if not replaced:
                replaced = True
                old_directory = self.root / "sources_original"
                self.source_directory.rename(old_directory)
                self.source_directory.mkdir(mode=0o700)
            return result

        with mock.patch.object(
            verifier_module, "_verify_open_source", side_effect=replace_after_first_read
        ):
            self.assert_safe_error(
                "SOURCE_DIRECTORY_CHANGED_DURING_VERIFICATION",
                lambda: _verify_synthetic_source_directory(
                    self.source_directory, self.contract
                ),
            )

    def test_source_file_path_replacement_during_verification_is_rejected(self) -> None:
        original_verify = verifier_module._verify_open_source
        replaced = False

        def replace_after_first_read(*args: object, **kwargs: object):
            nonlocal replaced
            result = original_verify(*args, **kwargs)
            if not replaced:
                replaced = True
                spec = args[1]
                role = spec.role  # type: ignore[union-attr]
                replacement = self.source_directory / "replacement.tmp"
                replacement.write_bytes(self.payloads[role])
                os.replace(replacement, self.source_directory / SOURCE_NAMES[role])
            return result

        with mock.patch.object(
            verifier_module, "_verify_open_source", side_effect=replace_after_first_read
        ):
            self.assert_safe_error(
                "SOURCE_FILE_CHANGED_DURING_VERIFICATION",
                lambda: _verify_synthetic_source_directory(
                    self.source_directory, self.contract
                ),
            )

    def test_lock_hash_and_bound_relative_path_fail_closed(self) -> None:
        self.assert_safe_error(
            "DATA_CONTRACT_HASH_MISMATCH",
            lambda: _load_bound_source_contract(
                self.lock_path,
                "0" * 64,
                require_official_relative_name=False,
            ),
        )
        self.assert_safe_error(
            "DATA_CONTRACT_BOUND_PATH_MISMATCH",
            lambda: _load_bound_source_contract(
                self.lock_path,
                hashlib.sha256(self.lock_path.read_bytes()).hexdigest(),
                require_official_relative_name=True,
            ),
        )

    def test_lock_symlink_is_rejected(self) -> None:
        alias = self.root / "lock_alias.json"
        alias.symlink_to(self.lock_path)
        expected = hashlib.sha256(self.lock_path.read_bytes()).hexdigest()
        self.assert_safe_error(
            "SOURCE_NOT_REGULAR_FILE",
            lambda: _load_bound_source_contract(
                alias,
                expected,
                require_official_relative_name=False,
            ),
        )

    def test_lock_ancestor_symlink_and_shared_write_are_rejected(self) -> None:
        real_parent = self.root / "contract_parent"
        real_parent.mkdir(mode=0o700)
        real_lock = real_parent / "lock.json"
        real_lock.write_bytes(self.lock_path.read_bytes())
        expected = hashlib.sha256(real_lock.read_bytes()).hexdigest()
        alias_parent = self.root / "contract_alias"
        alias_parent.symlink_to(real_parent, target_is_directory=True)
        self.assert_safe_error(
            "SOURCE_PATH_ANCESTRY_INVALID",
            lambda: _load_bound_source_contract(
                alias_parent / "lock.json",
                expected,
                require_official_relative_name=False,
            ),
        )
        real_lock.chmod(0o666)
        self.assert_safe_error(
            "DATA_CONTRACT_PERMISSIONS_INVALID",
            lambda: _load_bound_source_contract(
                real_lock,
                expected,
                require_official_relative_name=False,
            ),
        )

    def test_lock_path_replacement_during_read_is_rejected(self) -> None:
        original_permissions = verifier_module._assert_owned_not_shared_writable
        original_payload = self.lock_path.read_bytes()
        replaced = False

        def replace_after_permission_check(*args: object, **kwargs: object) -> None:
            nonlocal replaced
            original_permissions(*args, **kwargs)
            if not replaced:
                replaced = True
                self.lock_path.rename(self.root / "synthetic_lock_original.json")
                self.lock_path.write_bytes(original_payload)

        expected = hashlib.sha256(original_payload).hexdigest()
        with mock.patch.object(
            verifier_module,
            "_assert_owned_not_shared_writable",
            side_effect=replace_after_permission_check,
        ):
            self.assert_safe_error(
                "DATA_CONTRACT_PATH_CHANGED",
                lambda: _load_bound_source_contract(
                    self.lock_path,
                    expected,
                    require_official_relative_name=False,
                ),
            )

    @unittest.skipUnless(hasattr(os, "symlink"), "symlink support required")
    def test_duplicate_json_key_is_rejected(self) -> None:
        raw = self.lock_path.read_text(encoding="utf-8")
        duplicate = raw[:-1] + ',"schema_version":"1.0"}'
        self.lock_path.write_text(duplicate, encoding="utf-8")
        expected = hashlib.sha256(duplicate.encode("utf-8")).hexdigest()
        self.assert_safe_error(
            "DATA_CONTRACT_DUPLICATE_JSON_KEY",
            lambda: _load_bound_source_contract(
                self.lock_path,
                expected,
                require_official_relative_name=False,
            ),
        )


if __name__ == "__main__":
    unittest.main()
