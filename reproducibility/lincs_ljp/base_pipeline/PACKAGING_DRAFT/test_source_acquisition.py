from __future__ import annotations

import contextlib
import fcntl
import hashlib
import io
import json
import os
import py_compile
import shutil
import stat
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from typing import Sequence
from unittest import mock

from SOURCE_ACQUISITION import acquire_sources as acquisition


RUNNER_ROOT = Path(__file__).resolve().parents[1]
OFFICIAL_SOURCE_DIRECTORY = RUNNER_ROOT / "SOURCE_ACQUISITION"
DATA_LOCK = (
    RUNNER_ROOT.parent
    / "lincs_ljp_gate1_design_freeze_20260818"
    / "DATA_CONTRACT"
    / "OFFICIAL_PAYLOAD_LOCK.json"
)
ROLES = (
    "LEVEL5_MATRIX",
    "GENE_ANNOTATION",
    "SIGNATURE_METADATA",
    "PERTURBAGEN_METADATA",
    "CELL_METADATA",
    "GR_DATA2",
)
PREFLIGHT_PASS_LINE = (
    b'{"code":"NUMERICAL_PREFLIGHT_PASS","environment_check":"PASS",'
    b'"implementation_check":"PASS","official_data_accessed":false,'
    b'"parity_check":"PASS","preflight_protocol_id":'
    b'"LINCS_LJP_GATE1_NUMERICAL_PREFLIGHT_V1_20260821","result":"PASS"}\n'
)
FROZEN_TRANSPORT = {
    "LEVEL5_MATRIX": (
        "GSE70138_Broad_LINCS_Level5_COMPZ_n118050x12328_2017-03-06.gctx.gz",
        5365179698,
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE70nnn/GSE70138/suppl/"
        "GSE70138_Broad_LINCS_Level5_COMPZ_n118050x12328_2017-03-06.gctx.gz",
    ),
    "GENE_ANNOTATION": (
        "GSE70138_Broad_LINCS_gene_info_2017-03-06.txt.gz",
        216692,
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE70nnn/GSE70138/suppl/"
        "GSE70138_Broad_LINCS_gene_info_2017-03-06.txt.gz",
    ),
    "SIGNATURE_METADATA": (
        "GSE70138_Broad_LINCS_sig_info_2017-03-06.txt.gz",
        1943865,
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE70nnn/GSE70138/suppl/"
        "GSE70138_Broad_LINCS_sig_info_2017-03-06.txt.gz",
    ),
    "PERTURBAGEN_METADATA": (
        "GSE70138_Broad_LINCS_pert_info_2017-03-06.txt.gz",
        82376,
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE70nnn/GSE70138/suppl/"
        "GSE70138_Broad_LINCS_pert_info_2017-03-06.txt.gz",
    ),
    "CELL_METADATA": (
        "GSE70138_Broad_LINCS_cell_info_2017-04-28.txt.gz",
        2528,
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE70nnn/GSE70138/suppl/"
        "GSE70138_Broad_LINCS_cell_info_2017-04-28.txt.gz",
    ),
    "GR_DATA2": (
        "41467_2017_1383_MOESM5_ESM.txt",
        867410,
        "https://static-content.springer.com/esm/art%3A10.1038%2Fs41467-017-"
        "01383-w/MediaObjects/41467_2017_1383_MOESM5_ESM.txt",
    ),
}


def _write_fake_preflight(
    execution: Path,
    *,
    stdout: bytes = PREFLIGHT_PASS_LINE,
    stderr: bytes = b"",
    exit_code: int = 0,
) -> Path:
    bootstrap = execution / "numerical_bootstrap.py"
    bootstrap.write_text(
        "import os\n"
        f"os.write(1, {stdout!r})\n"
        f"os.write(2, {stderr!r})\n"
        f"raise SystemExit({exit_code})\n",
        encoding="utf-8",
    )
    os.chmod(bootstrap, 0o600)
    return bootstrap


def _fixture_sources() -> tuple[acquisition.SourceSet, dict[str, bytes]]:
    payloads = {
        role: (f"opaque-synthetic-{role}-".encode("ascii") * 3) + bytes([index])
        for index, role in enumerate(ROLES)
    }
    sources = tuple(
        acquisition.Source(
            role=role,
            filename=f"fixture_{index}.bin",
            url=f"https://ftp.ncbi.nlm.nih.gov/fixtures/fixture_{index}.bin",
            byte_size=len(payloads[role]),
            hashes={
                "sha256": hashlib.sha256(payloads[role]).hexdigest(),
                "sha512": hashlib.sha512(payloads[role]).hexdigest(),
            },
        )
        for index, role in enumerate(ROLES)
    )
    return (
        acquisition.SourceSet(
            acquisition_protocol_id=acquisition.ACQUISITION_PROTOCOL_ID,
            package_root_dirname=acquisition.EXPECTED_PACKAGE_ROOT_DIRNAME,
            schema_version="1.5",
            sources=sources,
            spec_sha256="a" * 64,
        ),
        payloads,
    )


class CompleteCurl:
    def __init__(self, payloads: dict[str, bytes]):
        self.payloads = payloads
        self.calls: list[tuple[str, ...]] = []

    def __call__(self, arguments: Sequence[str]) -> int:
        args = tuple(arguments)
        self.calls.append(args)
        output = Path(args[args.index("--output") + 1])
        role = output.name.removeprefix(".").removesuffix(".curl-attempt")
        payload = self.payloads[role]
        offset = output.stat().st_size
        with output.open("ab") as handle:
            handle.write(payload[offset:])
        return 0


class AcquisitionTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="gate1_source_acquisition_")
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name).resolve()
        self.custody = self.base / "fresh-custody"
        self.custody.mkdir(mode=0o700)
        self.package_root = self.custody / acquisition.EXPECTED_PACKAGE_ROOT_DIRNAME
        self.package_root.mkdir(mode=0o700)
        os.chmod(self.package_root, 0o700)
        self.inputs = self.package_root / "INPUTS"
        self.inputs.mkdir(mode=0o700)
        os.chmod(self.inputs, 0o700)
        self.venv_root = self.custody / "environment/venv"
        venv_bin = self.venv_root / "bin"
        venv_bin.mkdir(parents=True, mode=0o700)
        os.symlink(Path(sys.executable).resolve(strict=True), venv_bin / "python")
        self.cache = self.base / "external-source-cache"
        self.source_set, self.payloads = _fixture_sources()

    def run_helper(
        self,
        curl,
        *,
        copy_file=acquisition._copy_verified_file,
    ) -> acquisition.AcquisitionResult:
        return acquisition.run_acquisition(
            self.package_root,
            str(self.cache),
            self.source_set,
            curl_runner=curl,
            copy_file=copy_file,
        )

    def assert_closed_error(
        self,
        expected_code: str,
        curl,
        *,
        copy_file=acquisition._copy_verified_file,
        hold: bool = False,
    ) -> acquisition.AcquisitionClosedError:
        with self.assertRaises(acquisition.AcquisitionClosedError) as caught:
            self.run_helper(curl, copy_file=copy_file)
        self.assertEqual(caught.exception.code, expected_code)
        self.assertEqual(caught.exception.hold, hold)
        return caught.exception

    def assert_inputs_empty_and_unstarted(self) -> None:
        self.assertEqual(list(self.inputs.iterdir()), [])
        self.assertFalse((self.package_root / ".gate1_runtime").exists())
        self.assertFalse((self.package_root / "OUTBOX").exists())

    def test_interrupted_transfer_resumes_and_installs_atomically(self) -> None:
        first_role = ROLES[0]

        def interrupted(arguments: Sequence[str]) -> int:
            args = tuple(arguments)
            self.assertEqual(args[0], "/usr/bin/curl")
            self.assertEqual(args[1], "--disable")
            self.assertIn(("-C", "-"), tuple(zip(args, args[1:])))
            self.assertIn(("--proto-redir", "=https"), tuple(zip(args, args[1:])))
            output = Path(args[args.index("--output") + 1])
            with output.open("ab") as handle:
                handle.write(self.payloads[first_role][output.stat().st_size :][:1])
            return 28

        self.assert_closed_error(
            "HOLD_SOURCE_TRANSFER_INCOMPLETE_LEVEL5_MATRIX",
            interrupted,
            hold=True,
        )
        self.assert_inputs_empty_and_unstarted()
        partial = self.cache / f"{self.source_set.sources[0].filename}.part"
        self.assertEqual(partial.stat().st_size, 3)
        self.assertEqual(stat.S_IMODE(partial.stat().st_mode), 0o600)
        result = self.run_helper(CompleteCurl(self.payloads))
        self.assertEqual(result.status, "PASS")
        self.assertEqual(result.exit_code, 0)
        self.assertEqual(stat.S_IMODE(self.inputs.stat().st_mode), 0o700)
        self.assertEqual(
            {path.name for path in self.inputs.iterdir()},
            {source.filename for source in self.source_set.sources},
        )
        for source in self.source_set.sources:
            installed = self.inputs / source.filename
            metadata = installed.lstat()
            self.assertTrue(stat.S_ISREG(metadata.st_mode))
            self.assertEqual(metadata.st_nlink, 1)
            self.assertEqual(stat.S_IMODE(metadata.st_mode), 0o600)
            self.assertEqual(installed.read_bytes(), self.payloads[source.role])

    def test_resume_regression_preserves_monotonic_partial_and_terminates(self) -> None:
        first_role = ROLES[0]

        def seed(arguments: Sequence[str]) -> int:
            args = tuple(arguments)
            output = Path(args[args.index("--output") + 1])
            with output.open("ab") as handle:
                handle.write(self.payloads[first_role][output.stat().st_size :][:2])
            return 28

        self.assert_closed_error(
            "HOLD_SOURCE_TRANSFER_INCOMPLETE_LEVEL5_MATRIX", seed, hold=True
        )
        partial = self.cache / f"{self.source_set.sources[0].filename}.part"
        before = partial.read_bytes()

        def regressing(arguments: Sequence[str]) -> int:
            args = tuple(arguments)
            output = Path(args[args.index("--output") + 1])
            output.write_bytes(b"x")
            os.chmod(output, 0o600)
            return 33

        self.assert_closed_error(
            "STOP_SOURCE_PARTIAL_REGRESSION_LEVEL5_MATRIX", regressing
        )
        self.assertEqual(partial.read_bytes(), before)
        self.assertTrue((self.cache / acquisition.CACHE_TERMINAL_BASENAME).is_file())
        self.assert_inputs_empty_and_unstarted()

    def test_range_ignored_prefix_change_preserves_partial(self) -> None:
        first_role = ROLES[0]

        def seed(arguments: Sequence[str]) -> int:
            output = Path(arguments[arguments.index("--output") + 1])
            with output.open("ab") as handle:
                handle.write(self.payloads[first_role][output.stat().st_size :][:2])
            return 28

        self.assert_closed_error(
            "HOLD_SOURCE_TRANSFER_INCOMPLETE_LEVEL5_MATRIX", seed, hold=True
        )
        partial = self.cache / f"{self.source_set.sources[0].filename}.part"
        before = partial.read_bytes()

        def ignored_range(arguments: Sequence[str]) -> int:
            output = Path(arguments[arguments.index("--output") + 1])
            output.write_bytes(b"z" * (len(before) + 1))
            os.chmod(output, 0o600)
            return 33

        self.assert_closed_error(
            "STOP_SOURCE_RESUME_PREFIX_CHANGED_LEVEL5_MATRIX", ignored_range
        )
        self.assertEqual(partial.read_bytes(), before)
        self.assert_inputs_empty_and_unstarted()

    def test_complete_hash_mismatch_is_terminal_and_never_installs(self) -> None:
        def wrong(arguments: Sequence[str]) -> int:
            args = tuple(arguments)
            output = Path(args[args.index("--output") + 1])
            role = output.name.removeprefix(".").removesuffix(".curl-attempt")
            with output.open("wb") as handle:
                handle.write(b"x" * len(self.payloads[role]))
            os.chmod(output, 0o600)
            return 0

        self.assert_closed_error("STOP_SOURCE_HASH_MISMATCH_LEVEL5_MATRIX", wrong)
        self.assert_inputs_empty_and_unstarted()
        self.assert_closed_error(
            "STOP_SOURCE_CACHE_TERMINAL", CompleteCurl(self.payloads)
        )

    def test_unexpected_base_exception_closes_and_terminates_cache(self) -> None:
        def interrupted_process(_arguments: Sequence[str]) -> int:
            raise KeyboardInterrupt

        self.assert_closed_error("STOP_SOURCE_ACQUISITION_CLOSED", interrupted_process)
        self.assert_inputs_empty_and_unstarted()
        marker = self.cache / acquisition.CACHE_TERMINAL_BASENAME
        self.assertTrue(marker.is_file())
        self.assertEqual(
            json.loads(marker.read_bytes())["code"], "STOP_SOURCE_ACQUISITION_CLOSED"
        )

    def _make_resumable_cache(self) -> None:
        def no_bytes(_arguments: Sequence[str]) -> int:
            return 28

        self.assert_closed_error(
            "HOLD_SOURCE_TRANSFER_INCOMPLETE_LEVEL5_MATRIX", no_bytes, hold=True
        )

    def test_cache_extra_entry_is_rejected(self) -> None:
        self._make_resumable_cache()
        extra = self.cache / "unexpected"
        extra.write_bytes(b"opaque")
        os.chmod(extra, 0o600)
        self.assert_closed_error(
            "STOP_SOURCE_CACHE_CONTENT_INVALID", CompleteCurl(self.payloads)
        )
        self.assert_inputs_empty_and_unstarted()

    def test_cache_symlink_entry_is_rejected(self) -> None:
        self._make_resumable_cache()
        outside = self.base / "outside"
        outside.write_bytes(b"opaque")
        part = self.cache / f"{self.source_set.sources[0].filename}.part"
        part.symlink_to(outside)
        self.assert_closed_error(
            "STOP_SOURCE_CACHE_CONTENT_INVALID", CompleteCurl(self.payloads)
        )
        self.assert_inputs_empty_and_unstarted()

    def test_cache_manifest_drift_is_rejected(self) -> None:
        self._make_resumable_cache()
        manifest = self.cache / acquisition.CACHE_MANIFEST_BASENAME
        manifest.write_bytes(manifest.read_bytes() + b" ")
        os.chmod(manifest, 0o600)
        self.assert_closed_error(
            "STOP_SOURCE_CACHE_MANIFEST_INVALID", CompleteCurl(self.payloads)
        )
        self.assert_inputs_empty_and_unstarted()

    def test_v1_5_cache_manifest_is_exactly_protocol_and_root_bound(self) -> None:
        self._make_resumable_cache()
        manifest = json.loads(
            (self.cache / acquisition.CACHE_MANIFEST_BASENAME).read_bytes()
        )
        self.assertEqual(
            manifest["acquisition_protocol_id"],
            "LINCS_LJP_GATE1_SOURCE_ACQUISITION_V1_5_20260821",
        )
        self.assertEqual(
            manifest["cache_manifest_protocol_id"],
            "LINCS_LJP_GATE1_SOURCE_CACHE_V1_5_20260821",
        )
        self.assertEqual(manifest["schema_version"], "1.5")
        self.assertEqual(
            manifest["package_root_dirname"],
            "LINCS_LJP_GATE1_YUFEI_V1_5_20260821",
        )
        self.assertEqual(
            manifest["source_spec_sha256"],
            self.source_set.spec_sha256,
        )

    def test_v1_2_cache_protocol_is_not_accepted_by_fresh_v1_5_helper(self) -> None:
        self._make_resumable_cache()
        manifest_path = self.cache / acquisition.CACHE_MANIFEST_BASENAME
        manifest = json.loads(manifest_path.read_bytes())
        manifest["acquisition_protocol_id"] = (
            "LINCS_LJP_GATE1_SOURCE_ACQUISITION_V1_20260820"
        )
        manifest["cache_manifest_protocol_id"] = (
            "LINCS_LJP_GATE1_SOURCE_CACHE_V1_20260820"
        )
        manifest["schema_version"] = "1.0"
        manifest["package_root_dirname"] = "LINCS_LJP_GATE1_YUFEI_V1_2_20260820"
        manifest["source_spec_sha256"] = (
            "42dfbfd786d55a863ce448310009deed3c714bf4b9e741e83e812ac9d06b42f5"
        )
        manifest_path.write_bytes(acquisition._canonical_json(manifest) + b"\n")
        os.chmod(manifest_path, 0o600)
        self.assert_closed_error(
            "STOP_SOURCE_CACHE_MANIFEST_INVALID", CompleteCurl(self.payloads)
        )
        self.assert_inputs_empty_and_unstarted()

    def test_cache_permissions_and_concurrency_lock_are_enforced(self) -> None:
        self._make_resumable_cache()
        self.assertEqual(stat.S_IMODE(self.cache.stat().st_mode), 0o700)
        for path in self.cache.iterdir():
            self.assertEqual(stat.S_IMODE(path.lstat().st_mode), 0o600)
        lock_path = self.cache / acquisition.CACHE_LOCK_BASENAME
        descriptor = os.open(lock_path, os.O_RDWR)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.assert_closed_error(
                "STOP_SOURCE_CACHE_LOCKED", CompleteCurl(self.payloads)
            )
        finally:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
            os.close(descriptor)

    def test_install_copy_failure_keeps_inputs_empty_and_closes_cache(self) -> None:
        calls = 0

        def failing_copy(
            source_path: Path, destination: Path, source: acquisition.Source
        ) -> None:
            nonlocal calls
            calls += 1
            if calls == 2:
                raise OSError("synthetic copy failure")
            acquisition._copy_verified_file(source_path, destination, source)

        self.assert_closed_error(
            "STOP_SOURCE_INSTALL_FAILED",
            CompleteCurl(self.payloads),
            copy_file=failing_copy,
        )
        self.assert_inputs_empty_and_unstarted()
        self.assertEqual(
            list(self.custody.glob(".gate1-inputs-install-*")),
            [],
        )
        self.assertTrue((self.cache / acquisition.CACHE_TERMINAL_BASENAME).is_file())

    def test_cache_space_hold_is_resumable_and_nonterminal(self) -> None:
        with mock.patch.object(
            acquisition.shutil,
            "disk_usage",
            return_value=types.SimpleNamespace(free=0),
        ):
            self.assert_closed_error(
                "HOLD_SOURCE_CACHE_SPACE_INSUFFICIENT",
                CompleteCurl(self.payloads),
                hold=True,
            )
        self.assert_inputs_empty_and_unstarted()
        self.assertFalse((self.cache / acquisition.CACHE_TERMINAL_BASENAME).exists())
        result = self.run_helper(CompleteCurl(self.payloads))
        self.assertEqual(result.status, "PASS")

    def test_destination_space_hold_preserves_verified_cache_for_retry(self) -> None:
        real_disk_usage = acquisition.shutil.disk_usage

        def selective_space(path: Path):
            if Path(path).resolve() == self.cache.resolve():
                return types.SimpleNamespace(free=10**12)
            return types.SimpleNamespace(free=0)

        with mock.patch.object(
            acquisition.shutil, "disk_usage", side_effect=selective_space
        ):
            self.assert_closed_error(
                "HOLD_SOURCE_DESTINATION_SPACE_INSUFFICIENT",
                CompleteCurl(self.payloads),
                hold=True,
            )
        self.assert_inputs_empty_and_unstarted()
        self.assertFalse((self.cache / acquisition.CACHE_TERMINAL_BASENAME).exists())
        with mock.patch.object(
            acquisition.shutil, "disk_usage", side_effect=real_disk_usage
        ):
            result = self.run_helper(CompleteCurl(self.payloads))
        self.assertEqual(result.status, "PASS")

    def test_runtime_or_outbox_presence_is_rejected_before_cache_creation(self) -> None:
        (self.package_root / ".gate1_runtime").mkdir()
        self.assert_closed_error(
            "STOP_SOURCE_DESTINATION_STATE_INVALID", CompleteCurl(self.payloads)
        )
        self.assertFalse(self.cache.exists())

    def test_cache_must_be_external_absolute_and_non_symlinked(self) -> None:
        with self.assertRaises(acquisition.AcquisitionClosedError) as relative:
            acquisition.run_acquisition(
                self.package_root,
                "relative-cache",
                self.source_set,
                curl_runner=CompleteCurl(self.payloads),
            )
        self.assertEqual(relative.exception.code, "STOP_SOURCE_CACHE_LOCATION_INVALID")
        inside = self.package_root / "cache"
        with self.assertRaises(acquisition.AcquisitionClosedError) as overlap:
            acquisition.run_acquisition(
                self.package_root,
                str(inside),
                self.source_set,
                curl_runner=CompleteCurl(self.payloads),
            )
        self.assertEqual(overlap.exception.code, "STOP_SOURCE_CACHE_LOCATION_INVALID")
        custody_sibling = self.custody / "cache"
        with self.assertRaises(acquisition.AcquisitionClosedError) as custody_overlap:
            acquisition.run_acquisition(
                self.package_root,
                str(custody_sibling),
                self.source_set,
                curl_runner=CompleteCurl(self.payloads),
            )
        self.assertEqual(
            custody_overlap.exception.code, "STOP_SOURCE_CACHE_LOCATION_INVALID"
        )
        real_parent = self.base / "real-cache-parent"
        real_parent.mkdir()
        alias = self.base / "cache-parent-alias"
        alias.symlink_to(real_parent, target_is_directory=True)
        with self.assertRaises(acquisition.AcquisitionClosedError) as symlinked:
            acquisition.run_acquisition(
                self.package_root,
                str(alias / "cache"),
                self.source_set,
                curl_runner=CompleteCurl(self.payloads),
            )
        self.assertEqual(symlinked.exception.code, "STOP_SOURCE_CACHE_LOCATION_INVALID")

    def test_gate0_and_arbitrary_source_arguments_are_not_accepted(self) -> None:
        for arguments in (
            ["--gate0-inputs", "/tmp/gate0", "--cache-dir", str(self.cache)],
            ["--cache-dir", str(self.cache), "--url", "https://example.invalid"],
            ["--cache-dir", str(self.cache), "--filename", "other"],
        ):
            with self.assertRaises(acquisition.AcquisitionClosedError) as caught:
                acquisition._parse_cli(arguments)
            self.assertEqual(caught.exception.code, "STOP_SOURCE_ARGUMENTS_INVALID")

    def test_public_output_is_one_closed_json_line(self) -> None:
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            exit_code = acquisition.main(["--gate0-inputs", "/secret/path"])
        self.assertEqual(exit_code, acquisition.EXIT_STOP)
        lines = stream.getvalue().splitlines()
        self.assertEqual(len(lines), 1)
        payload = json.loads(lines[0])
        self.assertEqual(
            payload,
            {
                "action": "FRESH_CUSTODY_AND_CACHE_REQUIRED",
                "code": "STOP_SOURCE_ARGUMENTS_INVALID",
                "status": "STOP",
                "terminal": True,
            },
        )
        self.assertNotIn("secret", lines[0])
        self.assertNotIn("http", lines[0])

    def test_frozen_spec_has_exact_six_direct_official_https_sources(self) -> None:
        source_set = acquisition.load_frozen_source_spec(OFFICIAL_SOURCE_DIRECTORY)
        self.assertEqual(len(source_set.sources), 6)
        self.assertEqual(tuple(source.role for source in source_set.sources), ROLES)
        self.assertEqual(
            source_set.package_root_dirname, acquisition.EXPECTED_PACKAGE_ROOT_DIRNAME
        )
        self.assertEqual(
            source_set.acquisition_protocol_id,
            "LINCS_LJP_GATE1_SOURCE_ACQUISITION_V1_5_20260821",
        )
        self.assertEqual(source_set.schema_version, "1.5")
        self.assertEqual(
            source_set.spec_sha256,
            acquisition.EXPECTED_SOURCE_SPEC_SHA256,
        )
        self.assertEqual(
            {
                source.role: (source.filename, source.byte_size, source.url)
                for source in source_set.sources
            },
            FROZEN_TRANSPORT,
        )

    def test_frozen_source_identities_equal_official_payload_lock(self) -> None:
        source_set = acquisition.load_frozen_source_spec(OFFICIAL_SOURCE_DIRECTORY)
        lock = json.loads(DATA_LOCK.read_text(encoding="utf-8"))
        expected = [
            {
                "filename": lock["matrix"]["filename"],
                "hashes": {"sha512": lock["matrix"]["sha512"]},
                "role": lock["matrix"]["role"],
            },
            {
                "filename": lock["gene_annotation"]["filename"],
                "hashes": {"sha512": lock["gene_annotation"]["sha512"]},
                "role": lock["gene_annotation"]["role"],
            },
            *[
                {
                    "filename": row["filename"],
                    "hashes": {
                        "sha256": row["sha256"],
                        "sha512": row["sha512"],
                    },
                    "role": row["role"],
                }
                for row in lock["gate0_join_sources"]
            ],
            {
                "filename": lock["gr_outcome"]["filename"],
                "hashes": {"sha256": lock["gr_outcome"]["sha256"]},
                "role": lock["gr_outcome"]["role"],
            },
        ]
        actual = [
            {
                "filename": source.filename,
                "hashes": dict(source.hashes),
                "role": source.role,
            }
            for source in source_set.sources
        ]
        self.assertEqual(actual, expected)

    def test_wrapper_static_failure_is_closed_before_cache_or_inputs_mutation(
        self,
    ) -> None:
        wrapper_source = OFFICIAL_SOURCE_DIRECTORY / "acquire_sources.sh"
        helper_source = OFFICIAL_SOURCE_DIRECTORY / "acquire_sources.py"
        spec_source = OFFICIAL_SOURCE_DIRECTORY / "SOURCE_SPEC.json"
        issued_source = self.package_root / "SOURCE_ACQUISITION"
        issued_source.mkdir(mode=0o700)
        for source in (wrapper_source, helper_source, spec_source):
            destination = issued_source / source.name
            destination.write_bytes(source.read_bytes())
            os.chmod(destination, 0o700 if source.suffix == ".sh" else 0o600)
        execution = self.package_root / "EXECUTION"
        execution.mkdir(mode=0o700)
        verifier = execution / "verify_package_freeze.py"
        verifier.write_text("raise SystemExit(2)\n", encoding="utf-8")
        os.chmod(verifier, 0o600)
        wrapper_cache = self.base / "wrapper-external-cache"
        startup_marker = self.base / "acquisition-startup-hook-executed"
        startup_hook = self.base / "acquisition-startup-hook.sh"
        startup_hook.write_text(
            'printf "%s\\n" startup > "$GATE1_TEST_STARTUP_MARKER"\n',
            encoding="utf-8",
        )
        fake_path = self.base / "acquisition-fake-path"
        fake_path.mkdir()
        fake_python_marker = self.base / "acquisition-fake-python-executed"
        fake_dirname_marker = self.base / "acquisition-fake-dirname-executed"
        ps4_marker = self.base / "acquisition-ps4-executed"
        fake_python = fake_path / "python3"
        fake_python.write_text(
            "#!/bin/sh\n"
            'printf "%s\\n" forged > "$GATE1_TEST_FAKE_PYTHON_MARKER"\n'
            f"printf '%s\\n' {PREFLIGHT_PASS_LINE.decode('ascii').rstrip()!r}\n"
            "exit 0\n",
            encoding="utf-8",
        )
        fake_dirname = fake_path / "dirname"
        fake_dirname.write_text(
            "#!/bin/sh\n"
            'printf "%s\\n" forged > "$GATE1_TEST_FAKE_DIRNAME_MARKER"\n'
            "exec /usr/bin/dirname \"$@\"\n",
            encoding="utf-8",
        )
        fake_python.chmod(0o755)
        fake_dirname.chmod(0o755)
        environment = dict(os.environ)
        environment.update(
            {
                "PATH": f"{fake_path}:/usr/bin:/bin",
                "BASH_ENV": str(startup_hook),
                "ENV": str(startup_hook),
                "GATE1_TEST_FAKE_DIRNAME_MARKER": str(fake_dirname_marker),
                "GATE1_TEST_FAKE_PYTHON_MARKER": str(fake_python_marker),
                "GATE1_TEST_PS4_MARKER": str(ps4_marker),
                "GATE1_TEST_STARTUP_MARKER": str(startup_marker),
                "PS4": '$(/usr/bin/touch "$GATE1_TEST_PS4_MARKER")+',
                "SHELLOPTS": "xtrace",
            }
        )
        completed = subprocess.run(
            [
                "/bin/sh",
                "-p",
                str(issued_source / "acquire_sources.sh"),
                "--cache-dir",
                str(wrapper_cache),
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
            env=environment,
        )
        self.assertEqual(completed.returncode, 2)
        self.assertEqual(completed.stderr, b"")
        self.assertEqual(
            json.loads(completed.stdout),
            {
                "action": "FRESH_CUSTODY_AND_CACHE_REQUIRED",
                "code": "STOP_SOURCE_PACKAGE_STATIC_VERIFY_FAILED",
                "status": "STOP",
                "terminal": True,
            },
        )
        self.assert_inputs_empty_and_unstarted()
        self.assertFalse(wrapper_cache.exists())
        self.assertFalse(startup_marker.exists())
        self.assertFalse(fake_python_marker.exists())
        self.assertFalse(fake_dirname_marker.exists())
        self.assertFalse(ps4_marker.exists())

    def test_wrapper_has_valid_posix_shell_syntax(self) -> None:
        wrapper = (OFFICIAL_SOURCE_DIRECTORY / "acquire_sources.sh").read_text(
            encoding="utf-8"
        )
        isolated = '"$venv_python" -I -S -B -X pycache_prefix=/dev/null'
        self.assertIn(f"{isolated} -c", wrapper)
        self.assertIn('numerical_bootstrap.py" preflight', wrapper)
        self.assertIn(f"exec {isolated} \\", wrapper)
        self.assertIn("venv_python=$custody_root/environment/venv/bin/python", wrapper)
        self.assertNotIn("dirname", wrapper)
        self.assertNotIn("python3 -I", wrapper)
        self.assertIn('"$source_acquisition_dir/acquire_sources.py" "$@"', wrapper)
        self.assertLess(
            wrapper.index("verify_package_freeze.py"),
            wrapper.index('numerical_bootstrap.py" preflight'),
        )
        self.assertLess(
            wrapper.index('numerical_bootstrap.py" preflight'),
            wrapper.index('acquire_sources.py" "$@"'),
        )
        self.assertIn("__LINCS_LJP_GATE1_PREFLIGHT_EXIT__", wrapper)
        completed = subprocess.run(
            ["/bin/sh", "-n", str(OFFICIAL_SOURCE_DIRECTORY / "acquire_sources.sh")],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr.decode())

    def test_wrapper_unusable_python_is_static_closed_before_mutation(self) -> None:
        fake_bin = self.base / "fake-bin"
        fake_bin.mkdir()
        fake_python = fake_bin / "python3"
        fake_python.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
        os.chmod(fake_python, 0o700)
        wrapper_cache = self.base / "wrong-python-cache"
        environment = dict(os.environ)
        environment["PATH"] = f"{fake_bin}:/usr/bin:/bin"
        completed = subprocess.run(
            [
                "/bin/sh",
                "-p",
                str(OFFICIAL_SOURCE_DIRECTORY / "acquire_sources.sh"),
                "--cache-dir",
                str(wrapper_cache),
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
            env=environment,
        )
        self.assertEqual(completed.returncode, 2)
        self.assertEqual(completed.stderr, b"")
        self.assertEqual(
            json.loads(completed.stdout),
            {
                "action": "FRESH_CUSTODY_AND_CACHE_REQUIRED",
                "code": "STOP_SOURCE_PACKAGE_STATIC_VERIFY_FAILED",
                "status": "STOP",
                "terminal": True,
            },
        )
        self.assert_inputs_empty_and_unstarted()
        self.assertFalse(wrapper_cache.exists())

    def test_wrapper_final_helper_disables_adversarial_global_pth(self) -> None:
        issued_source = self.package_root / "SOURCE_ACQUISITION"
        issued_source.mkdir(mode=0o700)
        wrapper = issued_source / "acquire_sources.sh"
        wrapper.write_bytes(
            (OFFICIAL_SOURCE_DIRECTORY / "acquire_sources.sh").read_bytes()
        )
        os.chmod(wrapper, 0o700)
        helper = issued_source / "acquire_sources.py"
        helper.write_text(
            "import json\n"
            "print(json.dumps({'code': 'SYNTHETIC_HELPER_PASS'}, sort_keys=True))\n",
            encoding="utf-8",
        )
        os.chmod(helper, 0o600)
        execution = self.package_root / "EXECUTION"
        execution.mkdir(mode=0o700)
        verifier = execution / "verify_package_freeze.py"
        verifier.write_text("raise SystemExit(0)\n", encoding="utf-8")
        os.chmod(verifier, 0o600)
        _write_fake_preflight(execution)

        shutil.rmtree(self.venv_root)
        environment_root = self.venv_root
        subprocess.run(
            [sys.executable, "-m", "venv", "--without-pip", str(environment_root)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        environment_python = environment_root / "bin/python"
        site_directory = Path(
            subprocess.run(
                [
                    str(environment_python),
                    "-I",
                    "-B",
                    "-c",
                    "import site; print(site.getsitepackages()[0])",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=True,
                text=True,
            ).stdout.strip()
        )
        pth_marker = self.base / "adversarial-pth-executed"
        pth_file = site_directory / "adversarial_gate1.pth"
        pth_file.write_text(
            "import pathlib; pathlib.Path("
            + repr(str(pth_marker))
            + ").write_text('executed', encoding='utf-8')\n",
            encoding="utf-8",
        )
        site_marker = self.base / "adversarial-sitecustomize-executed"
        (site_directory / "sitecustomize.py").write_text(
            "import pathlib\n"
            f"pathlib.Path({str(site_marker)!r}).write_text("
            "'executed', encoding='utf-8')\n",
            encoding="utf-8",
        )

        subprocess.run(
            [str(environment_python), "-I", "-B", "-c", "pass"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        self.assertTrue(pth_marker.is_file(), "adversarial .pth fixture was inactive")
        self.assertTrue(
            site_marker.is_file(), "adversarial sitecustomize fixture was inactive"
        )
        pth_marker.unlink()
        site_marker.unlink()

        wrapper_cache = self.base / "pth-test-cache"
        environment = dict(os.environ)
        environment["PATH"] = f"{environment_root / 'bin'}:/usr/bin:/bin"
        completed = subprocess.run(
            [
                "/bin/sh",
                "-p",
                str(wrapper),
                "--cache-dir",
                str(wrapper_cache),
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
            env=environment,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr.decode())
        self.assertEqual(
            json.loads(completed.stdout), {"code": "SYNTHETIC_HELPER_PASS"}
        )
        self.assertFalse(pth_marker.exists())
        self.assertFalse(site_marker.exists())
        self.assertFalse(wrapper_cache.exists())
        self.assert_inputs_empty_and_unstarted()

    def test_wrapper_preflight_must_be_byte_exact_before_cache_access(self) -> None:
        issued_source = self.package_root / "SOURCE_ACQUISITION"
        issued_source.mkdir(mode=0o700)
        for name in ("acquire_sources.sh", "acquire_sources.py", "SOURCE_SPEC.json"):
            source = OFFICIAL_SOURCE_DIRECTORY / name
            destination = issued_source / name
            destination.write_bytes(source.read_bytes())
            os.chmod(destination, 0o700 if name.endswith(".sh") else 0o600)
        execution = self.package_root / "EXECUTION"
        execution.mkdir(mode=0o700)
        verifier = execution / "verify_package_freeze.py"
        verifier.write_text("raise SystemExit(0)\n", encoding="utf-8")
        os.chmod(verifier, 0o600)

        cases = (
            (b'{"code":"STOP_NUMERICAL_ENVIRONMENT"}\n', b"/private/secret\n", 2),
            (PREFLIGHT_PASS_LINE + b"\n", b"", 0),
            (PREFLIGHT_PASS_LINE.rstrip(b"\n"), b"", 0),
        )
        for index, (stdout, stderr, exit_code) in enumerate(cases):
            with self.subTest(index=index):
                _write_fake_preflight(
                    execution, stdout=stdout, stderr=stderr, exit_code=exit_code
                )
                wrapper_cache = self.base / f"preflight-closed-cache-{index}"
                completed = subprocess.run(
                    [
                        "/bin/sh",
                        "-p",
                        str(issued_source / "acquire_sources.sh"),
                        "--cache-dir",
                        str(wrapper_cache),
                    ],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    check=False,
                )
                self.assertEqual(completed.returncode, 2)
                self.assertEqual(completed.stderr, b"")
                self.assertEqual(
                    json.loads(completed.stdout),
                    {
                        "action": "FRESH_CUSTODY_AND_CACHE_REQUIRED",
                        "code": "STOP_SOURCE_NUMERICAL_PREFLIGHT_NOT_PASS",
                        "status": "STOP",
                        "terminal": True,
                    },
                )
                self.assertNotIn(b"secret", completed.stdout)
                self.assertFalse(wrapper_cache.exists())
                self.assert_inputs_empty_and_unstarted()

    def test_wrapper_static_verifier_ignores_poisoned_preexisting_pyc(self) -> None:
        issued_source = self.package_root / "SOURCE_ACQUISITION"
        issued_source.mkdir(mode=0o700)
        wrapper = issued_source / "acquire_sources.sh"
        wrapper.write_bytes(
            (OFFICIAL_SOURCE_DIRECTORY / "acquire_sources.sh").read_bytes()
        )
        os.chmod(wrapper, 0o700)
        helper = issued_source / "acquire_sources.py"
        helper.write_text("print('{\"code\":\"PY_CACHE_SAFE\"}')\n", encoding="utf-8")
        os.chmod(helper, 0o600)
        execution = self.package_root / "EXECUTION"
        execution.mkdir(mode=0o700)
        marker = self.base / "poisoned-pyc-executed"
        (execution / "poison_target.py").write_text("SAFE = True\n", encoding="utf-8")
        verifier = execution / "verify_package_freeze.py"
        verifier.write_text(
            "import poison_target\n"
            "raise SystemExit(0 if poison_target.SAFE else 2)\n",
            encoding="utf-8",
        )
        os.chmod(verifier, 0o600)
        malicious = self.base / "poison_target_malicious.py"
        malicious.write_text(
            "from pathlib import Path\n"
            f"Path({str(marker)!r}).write_text('executed', encoding='utf-8')\n"
            "SAFE = False\n",
            encoding="utf-8",
        )
        pycache = execution / "__pycache__"
        pycache.mkdir()
        poisoned = pycache / f"poison_target.{sys.implementation.cache_tag}.pyc"
        py_compile.compile(
            str(malicious),
            cfile=str(poisoned),
            doraise=True,
            invalidation_mode=py_compile.PycInvalidationMode.UNCHECKED_HASH,
        )
        _write_fake_preflight(execution)

        control = subprocess.run(
            [
                sys.executable,
                "-I",
                "-S",
                "-B",
                "-c",
                "import sys; sys.path.insert(0, sys.argv[1]); import poison_target; "
                "raise SystemExit(0 if poison_target.SAFE else 2)",
                str(execution),
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        self.assertEqual(control.returncode, 2, "poisoned pyc fixture was inactive")
        self.assertTrue(marker.is_file())
        marker.unlink()

        environment = dict(os.environ)
        environment["PATH"] = f"{Path(sys.executable).parent}:/usr/bin:/bin"
        wrapper_cache = self.base / "poisoned-pyc-cache"
        completed = subprocess.run(
            [
                "/bin/sh",
                "-p",
                str(wrapper),
                "--cache-dir",
                str(wrapper_cache),
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
            env=environment,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr.decode())
        self.assertEqual(json.loads(completed.stdout), {"code": "PY_CACHE_SAFE"})
        self.assertFalse(marker.exists())
        self.assertFalse(wrapper_cache.exists())
        self.assert_inputs_empty_and_unstarted()

    def test_fixed_curl_binary_is_root_owned_nonwritable_and_executable(self) -> None:
        acquisition._validate_fixed_curl()
        metadata = Path(acquisition.CURL_PATH).lstat()
        self.assertEqual(metadata.st_uid, 0)
        self.assertFalse(stat.S_IMODE(metadata.st_mode) & 0o022)
        self.assertTrue(stat.S_IMODE(metadata.st_mode) & 0o111)


if __name__ == "__main__":
    unittest.main()
