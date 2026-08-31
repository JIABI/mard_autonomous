from __future__ import annotations

import contextlib
import fcntl
import hashlib
import io
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from typing import Callable

from SOURCE_RESTORATION import restore_v12_cache as restoration


RUNNER_ROOT = Path(__file__).resolve().parents[1]
RESTORATION_DIRECTORY = RUNNER_ROOT / "SOURCE_RESTORATION"
ACQUISITION_SPEC = RUNNER_ROOT / "SOURCE_ACQUISITION" / "SOURCE_SPEC.json"
PREFLIGHT_PASS_LINE = (
    b'{"code":"NUMERICAL_PREFLIGHT_PASS","environment_check":"PASS",'
    b'"implementation_check":"PASS","official_data_accessed":false,'
    b'"parity_check":"PASS","preflight_protocol_id":'
    b'"LINCS_LJP_GATE1_NUMERICAL_PREFLIGHT_V1_20260821","result":"PASS"}\n'
)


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


def _fixture_spec() -> tuple[restoration.RestorationSpec, dict[str, bytes]]:
    payloads = {
        role: (f"opaque-restoration-fixture-{role}-".encode("ascii") * 2)
        + bytes([index])
        for index, role in enumerate(restoration.EXPECTED_ROLES)
    }
    sources = tuple(
        restoration.Source(
            role=role,
            filename=f"fixture_{index}.bin",
            url=f"https://ftp.ncbi.nlm.nih.gov/fixtures/fixture_{index}.bin",
            byte_size=len(payloads[role]),
            hashes={
                "sha256": hashlib.sha256(payloads[role]).hexdigest(),
                "sha512": hashlib.sha512(payloads[role]).hexdigest(),
            },
        )
        for index, role in enumerate(restoration.EXPECTED_ROLES)
    )
    provisional = restoration.RestorationSpec(
        restoration_protocol_id=restoration.RESTORATION_PROTOCOL_ID,
        schema_version="1.5",
        v15_package_root_dirname="fixture-v15-package",
        v12_acquisition_protocol_id=restoration.V12_ACQUISITION_PROTOCOL_ID,
        v12_cache_manifest_protocol_id=restoration.V12_CACHE_MANIFEST_PROTOCOL_ID,
        v12_package_root_dirname=restoration.V12_PACKAGE_ROOT_DIRNAME,
        v12_source_set_sha256="0" * 64,
        v12_source_spec_sha256=restoration.V12_SOURCE_SPEC_SHA256,
        sources=sources,
        spec_sha256="f" * 64,
    )
    return (
        replace(
            provisional,
            v12_source_set_sha256=provisional.computed_source_set_sha256(),
        ),
        payloads,
    )


def _manifest_bytes(
    spec: restoration.RestorationSpec, *, binding: str = "b" * 64
) -> bytes:
    document = {
        "acquisition_protocol_id": spec.v12_acquisition_protocol_id,
        "cache_manifest_protocol_id": spec.v12_cache_manifest_protocol_id,
        "package_root_binding_sha256": binding,
        "package_root_dirname": spec.v12_package_root_dirname,
        "schema_version": "1.0",
        "source_set_sha256": spec.v12_source_set_sha256,
        "source_spec_sha256": spec.v12_source_spec_sha256,
        "sources": [source.document() for source in spec.sources],
    }
    return restoration._canonical_json(document) + b"\n"


def _write_private(path: Path, content: bytes) -> None:
    path.write_bytes(content)
    os.chmod(path, 0o600)


def _byte_tree(path: Path) -> tuple[tuple[object, ...], ...]:
    rows: list[tuple[object, ...]] = []
    for candidate in sorted([path, *path.rglob("*")], key=lambda item: str(item)):
        metadata = candidate.lstat()
        relative = "." if candidate == path else candidate.relative_to(path).as_posix()
        if stat.S_ISREG(metadata.st_mode):
            kind = "file"
            digest = hashlib.sha256(candidate.read_bytes()).hexdigest()
        elif stat.S_ISDIR(metadata.st_mode):
            kind = "directory"
            digest = None
        elif stat.S_ISLNK(metadata.st_mode):
            kind = "symlink"
            digest = os.readlink(candidate)
        else:
            kind = "other"
            digest = None
        rows.append(
            (
                relative,
                kind,
                stat.S_IMODE(metadata.st_mode),
                metadata.st_uid,
                metadata.st_nlink,
                metadata.st_size,
                digest,
            )
        )
    return tuple(rows)


class SourceRestorationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(
            prefix="gate1-v12-cache-restoration-test-"
        )
        # macOS exposes the temporary root through /var -> /private/var.  The
        # restoration contract intentionally rejects symlinked path components,
        # so tests use the physical spelling that a compliant invocation needs.
        self.base = Path(self.temporary.name).resolve(strict=True)
        self.custody = self.base / "fresh-v15-custody"
        self.custody.mkdir(mode=0o700)
        self.package_root = self.custody / "fixture-v15-package"
        self.package_root.mkdir(mode=0o700)
        self.inputs = self.package_root / "INPUTS"
        self.inputs.mkdir(mode=0o700)
        self.venv_root = self.custody / "environment/venv"
        venv_bin = self.venv_root / "bin"
        venv_bin.mkdir(parents=True, mode=0o700)
        os.symlink(Path(sys.executable).resolve(strict=True), venv_bin / "python")
        self.cache = self.base / "completed-v12-cache"
        self.cache.mkdir(mode=0o700)
        self.spec, self.payloads = _fixture_spec()
        _write_private(self.cache / restoration.CACHE_LOCK_BASENAME, b"")
        _write_private(
            self.cache / restoration.CACHE_MANIFEST_BASENAME,
            _manifest_bytes(self.spec),
        )
        for source in self.spec.sources:
            _write_private(
                self.cache / f"{source.filename}.part",
                self.payloads[source.role],
            )

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def run_restoration(
        self,
        *,
        cache: Path | None = None,
        copy_file: restoration.CopyFile = restoration._copy_readonly_cache_file,
        replace_directory: restoration.ReplaceDirectory = os.replace,
    ) -> restoration.RestorationResult:
        return restoration.run_restoration(
            self.package_root,
            str(cache or self.cache),
            self.spec,
            copy_file=copy_file,
            replace_directory=replace_directory,
            expected_root_name=None,
        )

    def assert_closed(
        self,
        code: str,
        operation: Callable[[], object] | None = None,
    ) -> restoration.RestorationClosedError:
        if operation is None:
            operation = self.run_restoration
        before = _byte_tree(self.cache)
        with self.assertRaises(restoration.RestorationClosedError) as caught:
            operation()
        self.assertEqual(caught.exception.code, code)
        self.assertEqual(_byte_tree(self.cache), before)
        return caught.exception

    def assert_inputs_empty_and_no_staging(self) -> None:
        self.assertTrue(self.inputs.is_dir())
        self.assertEqual(list(self.inputs.iterdir()), [])
        self.assertEqual(
            list(self.custody.glob(".gate1-v12-cache-restore-*")),
            [],
        )

    def test_complete_cache_is_adopted_atomically_and_remains_byte_identical(
        self,
    ) -> None:
        before = _byte_tree(self.cache)
        result = self.run_restoration()
        self.assertEqual(
            result.payload(),
            {
                "action": "RUN_GATE1_ADVANCE",
                "code": "SOURCE_RESTORATION_PASS",
                "source_count": 6,
                "status": "PASS",
                "terminal": False,
            },
        )
        self.assertEqual(result.exit_code, 0)
        self.assertEqual(_byte_tree(self.cache), before)
        self.assertEqual(stat.S_IMODE(self.inputs.stat().st_mode), 0o700)
        self.assertEqual(
            {path.name for path in self.inputs.iterdir()},
            {source.filename for source in self.spec.sources},
        )
        for source in self.spec.sources:
            installed = self.inputs / source.filename
            metadata = installed.lstat()
            self.assertTrue(stat.S_ISREG(metadata.st_mode))
            self.assertEqual(stat.S_IMODE(metadata.st_mode), 0o600)
            self.assertEqual(metadata.st_nlink, 1)
            self.assertEqual(installed.read_bytes(), self.payloads[source.role])

    def test_manifest_tamper_is_rejected(self) -> None:
        manifest = self.cache / restoration.CACHE_MANIFEST_BASENAME
        _write_private(manifest, manifest.read_bytes() + b" ")
        self.assert_closed("STOP_SOURCE_RESTORATION_CACHE_MANIFEST_INVALID")
        self.assert_inputs_empty_and_no_staging()

    def test_manifest_contract_drift_is_rejected(self) -> None:
        document = json.loads(
            (self.cache / restoration.CACHE_MANIFEST_BASENAME).read_bytes()
        )
        document["source_set_sha256"] = "0" * 64
        _write_private(
            self.cache / restoration.CACHE_MANIFEST_BASENAME,
            restoration._canonical_json(document) + b"\n",
        )
        self.assert_closed("STOP_SOURCE_RESTORATION_CACHE_MANIFEST_INVALID")

    def test_manifest_package_binding_is_format_only(self) -> None:
        _write_private(
            self.cache / restoration.CACHE_MANIFEST_BASENAME,
            _manifest_bytes(self.spec, binding="0" * 64),
        )
        result = self.run_restoration()
        self.assertEqual(result.status, "PASS")

    def test_manifest_package_binding_format_is_strict(self) -> None:
        document = json.loads(
            (self.cache / restoration.CACHE_MANIFEST_BASENAME).read_bytes()
        )
        document["package_root_binding_sha256"] = "A" * 64
        _write_private(
            self.cache / restoration.CACHE_MANIFEST_BASENAME,
            restoration._canonical_json(document) + b"\n",
        )
        self.assert_closed("STOP_SOURCE_RESTORATION_CACHE_MANIFEST_INVALID")

    def test_cache_symlink_entry_is_rejected(self) -> None:
        source = self.spec.sources[0]
        entry = self.cache / f"{source.filename}.part"
        entry.unlink()
        outside = self.base / "outside.bin"
        outside.write_bytes(self.payloads[source.role])
        entry.symlink_to(outside)
        self.assert_closed("STOP_SOURCE_RESTORATION_CACHE_ENTRY_INVALID_LEVEL5_MATRIX")
        self.assert_inputs_empty_and_no_staging()

    def test_cache_extra_entry_is_rejected(self) -> None:
        _write_private(self.cache / "unexpected", b"opaque")
        self.assert_closed("STOP_SOURCE_RESTORATION_CACHE_CONTENT_INVALID")
        self.assert_inputs_empty_and_no_staging()

    def test_terminal_cache_is_rejected(self) -> None:
        _write_private(self.cache / restoration.CACHE_TERMINAL_BASENAME, b"{}\n")
        self.assert_closed("STOP_SOURCE_RESTORATION_CACHE_TERMINAL")
        self.assert_inputs_empty_and_no_staging()

    def test_missing_cache_entry_is_rejected(self) -> None:
        source = self.spec.sources[0]
        (self.cache / f"{source.filename}.part").unlink()
        self.assert_closed("STOP_SOURCE_RESTORATION_CACHE_CONTENT_INVALID")
        self.assert_inputs_empty_and_no_staging()

    def test_incomplete_cache_entry_is_rejected(self) -> None:
        source = self.spec.sources[0]
        entry = self.cache / f"{source.filename}.part"
        _write_private(entry, self.payloads[source.role][:-1])
        self.assert_closed("STOP_SOURCE_RESTORATION_CACHE_ENTRY_INVALID_LEVEL5_MATRIX")
        self.assert_inputs_empty_and_no_staging()

    def test_cache_hash_mismatch_is_rejected(self) -> None:
        source = self.spec.sources[0]
        entry = self.cache / f"{source.filename}.part"
        _write_private(entry, b"x" * source.byte_size)
        caught = self.assert_closed(
            "STOP_SOURCE_RESTORATION_CACHE_HASH_MISMATCH_LEVEL5_MATRIX"
        )
        self.assertEqual(caught.role, "LEVEL5_MATRIX")
        self.assert_inputs_empty_and_no_staging()

    def test_cache_file_mode_is_enforced(self) -> None:
        source = self.spec.sources[0]
        os.chmod(self.cache / f"{source.filename}.part", 0o640)
        self.assert_closed("STOP_SOURCE_RESTORATION_CACHE_ENTRY_INVALID_LEVEL5_MATRIX")
        self.assert_inputs_empty_and_no_staging()

    def test_cache_directory_mode_is_enforced(self) -> None:
        os.chmod(self.cache, 0o750)
        self.assert_closed("STOP_SOURCE_RESTORATION_CACHE_LOCATION_INVALID")
        self.assert_inputs_empty_and_no_staging()

    def test_cache_lock_is_held_exclusively_but_opened_read_only(self) -> None:
        lock = self.cache / restoration.CACHE_LOCK_BASENAME
        descriptor = os.open(lock, os.O_RDONLY)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.assert_closed("STOP_SOURCE_RESTORATION_CACHE_LOCKED")
        finally:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
            os.close(descriptor)
        source = (RESTORATION_DIRECTORY / "restore_v12_cache.py").read_text(
            encoding="utf-8"
        )
        self.assertIn("os.open(lock_path, os.O_RDONLY | _NOFOLLOW)", source)

    def test_cache_inside_v15_custody_is_rejected_before_read(self) -> None:
        inside = self.custody / "old-cache"
        shutil.copytree(self.cache, inside)
        with self.assertRaises(restoration.RestorationClosedError) as caught:
            self.run_restoration(cache=inside)
        self.assertEqual(
            caught.exception.code,
            "STOP_SOURCE_RESTORATION_CACHE_LOCATION_INVALID",
        )
        self.assert_inputs_empty_and_no_staging()

    def test_known_prior_issued_root_component_is_rejected_before_read(self) -> None:
        prior_root = self.base / restoration.V13_PACKAGE_ROOT_DIRNAME
        prior_cache = prior_root / "external-cache-alias"
        prior_root.mkdir(mode=0o700)
        shutil.copytree(self.cache, prior_cache)
        with self.assertRaises(restoration.RestorationClosedError) as caught:
            self.run_restoration(cache=prior_cache)
        self.assertEqual(
            caught.exception.code,
            "STOP_SOURCE_RESTORATION_CACHE_LOCATION_INVALID",
        )
        self.assert_inputs_empty_and_no_staging()

    def test_cache_symlink_component_is_rejected(self) -> None:
        alias = self.base / "cache-alias"
        alias.symlink_to(self.cache, target_is_directory=True)
        with self.assertRaises(restoration.RestorationClosedError) as caught:
            self.run_restoration(cache=alias)
        self.assertEqual(
            caught.exception.code,
            "STOP_SOURCE_RESTORATION_CACHE_LOCATION_INVALID",
        )
        self.assert_inputs_empty_and_no_staging()

    def test_copy_failure_leaves_inputs_empty_and_cache_unchanged(self) -> None:
        calls = 0

        def fail_second(
            source_path: Path,
            destination: Path,
            source: restoration.Source,
        ) -> None:
            nonlocal calls
            calls += 1
            if calls == 2:
                raise OSError("synthetic copy failure")
            restoration._copy_readonly_cache_file(source_path, destination, source)

        self.assert_closed(
            "STOP_SOURCE_RESTORATION_INSTALL_FAILED",
            lambda: self.run_restoration(copy_file=fail_second),
        )
        self.assert_inputs_empty_and_no_staging()

    def test_destination_second_hash_rejects_bad_copy_before_promotion(self) -> None:
        def wrong_copy(
            _source_path: Path,
            destination: Path,
            source: restoration.Source,
        ) -> None:
            _write_private(destination, b"z" * source.byte_size)

        self.assert_closed(
            "STOP_SOURCE_RESTORATION_DESTINATION_HASH_MISMATCH_LEVEL5_MATRIX",
            lambda: self.run_restoration(copy_file=wrong_copy),
        )
        self.assert_inputs_empty_and_no_staging()

    def test_atomic_promotion_failure_leaves_original_inputs_empty(self) -> None:
        def fail_replace(_source: Path, _destination: Path) -> None:
            raise OSError("synthetic atomic promotion failure")

        self.assert_closed(
            "STOP_SOURCE_RESTORATION_INSTALL_ATOMIC_PROMOTION_FAILED",
            lambda: self.run_restoration(replace_directory=fail_replace),
        )
        self.assert_inputs_empty_and_no_staging()

    def test_runtime_or_outbox_presence_is_rejected_without_cache_change(self) -> None:
        before = _byte_tree(self.cache)
        (self.package_root / ".gate1_runtime").mkdir(mode=0o700)
        with self.assertRaises(restoration.RestorationClosedError) as caught:
            self.run_restoration()
        self.assertEqual(
            caught.exception.code,
            "STOP_SOURCE_RESTORATION_DESTINATION_STATE_INVALID",
        )
        self.assertEqual(_byte_tree(self.cache), before)

    def test_only_absolute_v12_cache_argument_is_accepted(self) -> None:
        for arguments in (
            [],
            ["--v12-cache"],
            ["--cache-dir", str(self.cache)],
            ["--v12-cache", str(self.cache), "--repair"],
            ["--v12-cache", "relative-cache"],
        ):
            if len(arguments) == 2 and arguments[0] == "--v12-cache":
                with self.assertRaises(restoration.RestorationClosedError) as caught:
                    restoration.run_restoration(
                        self.package_root,
                        arguments[1],
                        self.spec,
                        expected_root_name=None,
                    )
                self.assertEqual(
                    caught.exception.code,
                    "STOP_SOURCE_RESTORATION_CACHE_LOCATION_INVALID",
                )
            else:
                with self.assertRaises(restoration.RestorationClosedError) as caught:
                    restoration._parse_cli(arguments)
                self.assertEqual(
                    caught.exception.code,
                    "STOP_SOURCE_RESTORATION_ARGUMENTS_INVALID",
                )

    def test_public_failure_output_is_one_closed_json_line(self) -> None:
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            exit_code = restoration.main(["--v12-cache", "/secret/not-present"])
        self.assertEqual(exit_code, restoration.EXIT_STOP)
        lines = stream.getvalue().splitlines()
        self.assertEqual(len(lines), 1)
        payload = json.loads(lines[0])
        self.assertEqual(
            payload,
            {
                "action": "FRESH_V1_5_CUSTODY_REQUIRED",
                "code": "STOP_SOURCE_RESTORATION_DESTINATION_STATE_INVALID",
                "status": "STOP",
                "terminal": True,
            },
        )
        self.assertNotIn("secret", lines[0])

    def test_frozen_spec_exactly_reexpresses_v12_source_contract(self) -> None:
        spec = restoration.load_frozen_restoration_spec(RESTORATION_DIRECTORY)
        acquisition = json.loads(ACQUISITION_SPEC.read_text(encoding="utf-8"))
        self.assertEqual(
            [source.document() for source in spec.sources], acquisition["sources"]
        )
        self.assertEqual(
            spec.computed_source_set_sha256(), restoration.V12_SOURCE_SET_SHA256
        )
        self.assertEqual(spec.spec_sha256, restoration.EXPECTED_RESTORATION_SPEC_SHA256)

    def test_wrapper_static_failure_is_closed_before_cache_access(self) -> None:
        issued = self.package_root / "SOURCE_RESTORATION"
        issued.mkdir(mode=0o700)
        for name in (
            "restore_v12_cache.sh",
            "restore_v12_cache.py",
            "RESTORATION_SPEC.json",
        ):
            source = RESTORATION_DIRECTORY / name
            destination = issued / name
            destination.write_bytes(source.read_bytes())
            os.chmod(destination, 0o700 if name.endswith(".sh") else 0o600)
        execution = self.package_root / "EXECUTION"
        execution.mkdir(mode=0o700)
        verifier = execution / "verify_package_freeze.py"
        verifier.write_text("raise SystemExit(2)\n", encoding="utf-8")
        os.chmod(verifier, 0o600)
        before = _byte_tree(self.cache)
        startup_marker = self.base / "restoration-startup-hook-executed"
        startup_hook = self.base / "restoration-startup-hook.sh"
        startup_hook.write_text(
            'printf "%s\\n" startup > "$GATE1_TEST_STARTUP_MARKER"\n',
            encoding="utf-8",
        )
        fake_path = self.base / "restoration-fake-path"
        fake_path.mkdir()
        fake_python_marker = self.base / "restoration-fake-python-executed"
        fake_dirname_marker = self.base / "restoration-fake-dirname-executed"
        ps4_marker = self.base / "restoration-ps4-executed"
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
                str(issued / "restore_v12_cache.sh"),
                "--v12-cache",
                str(self.cache),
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
                "action": "FRESH_V1_5_CUSTODY_REQUIRED",
                "code": "STOP_SOURCE_RESTORATION_PACKAGE_STATIC_VERIFY_FAILED",
                "status": "STOP",
                "terminal": True,
            },
        )
        self.assertEqual(_byte_tree(self.cache), before)
        self.assert_inputs_empty_and_no_staging()
        self.assertFalse(startup_marker.exists())
        self.assertFalse(fake_python_marker.exists())
        self.assertFalse(fake_dirname_marker.exists())
        self.assertFalse(ps4_marker.exists())

    def test_wrapper_and_helper_ignore_adversarial_pth_and_sitecustomize(self) -> None:
        issued = self.package_root / "SOURCE_RESTORATION"
        issued.mkdir(mode=0o700)
        wrapper = issued / "restore_v12_cache.sh"
        wrapper.write_bytes(
            (RESTORATION_DIRECTORY / "restore_v12_cache.sh").read_bytes()
        )
        os.chmod(wrapper, 0o700)
        helper = issued / "restore_v12_cache.py"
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
        pth_marker = self.base / "restoration-pth-executed"
        (site_directory / "adversarial_gate1.pth").write_text(
            "import pathlib; pathlib.Path("
            + repr(str(pth_marker))
            + ").write_text('executed', encoding='utf-8')\n",
            encoding="utf-8",
        )
        site_marker = self.base / "restoration-sitecustomize-executed"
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
        self.assertTrue(pth_marker.is_file())
        self.assertTrue(site_marker.is_file())
        pth_marker.unlink()
        site_marker.unlink()

        before = _byte_tree(self.cache)
        environment = dict(os.environ)
        environment["PATH"] = f"{environment_root / 'bin'}:/usr/bin:/bin"
        completed = subprocess.run(
            [
                "/bin/sh",
                "-p",
                str(wrapper),
                "--v12-cache",
                str(self.cache),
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
        self.assertEqual(_byte_tree(self.cache), before)
        self.assert_inputs_empty_and_no_staging()

    def test_wrapper_runtime_and_shell_contract(self) -> None:
        wrapper = (RESTORATION_DIRECTORY / "restore_v12_cache.sh").read_text(
            encoding="utf-8"
        )
        isolated = '"$venv_python" -I -S -B -X pycache_prefix=/dev/null'
        self.assertIn(f"{isolated} -c", wrapper)
        self.assertIn('numerical_bootstrap.py" preflight', wrapper)
        self.assertIn(f"exec {isolated} \\", wrapper)
        self.assertIn("venv_python=$custody_root/environment/venv/bin/python", wrapper)
        self.assertNotIn("dirname", wrapper)
        self.assertNotIn("python3 -I", wrapper)
        self.assertIn('"$source_restoration_dir/restore_v12_cache.py" "$@"', wrapper)
        self.assertLess(
            wrapper.index("verify_package_freeze.py"),
            wrapper.index('numerical_bootstrap.py" preflight'),
        )
        self.assertLess(
            wrapper.index('numerical_bootstrap.py" preflight'),
            wrapper.index('restore_v12_cache.py" "$@"'),
        )
        self.assertIn("__LINCS_LJP_GATE1_PREFLIGHT_EXIT__", wrapper)
        for shell in ("/bin/sh", "/bin/zsh"):
            completed = subprocess.run(
                [shell, "-n", str(RESTORATION_DIRECTORY / "restore_v12_cache.sh")],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr.decode())

    def test_wrapper_preflight_must_be_byte_exact_before_cache_access(self) -> None:
        issued = self.package_root / "SOURCE_RESTORATION"
        issued.mkdir(mode=0o700)
        for name in (
            "restore_v12_cache.sh",
            "restore_v12_cache.py",
            "RESTORATION_SPEC.json",
        ):
            source = RESTORATION_DIRECTORY / name
            destination = issued / name
            destination.write_bytes(source.read_bytes())
            os.chmod(destination, 0o700 if name.endswith(".sh") else 0o600)
        execution = self.package_root / "EXECUTION"
        execution.mkdir(mode=0o700)
        verifier = execution / "verify_package_freeze.py"
        verifier.write_text("raise SystemExit(0)\n", encoding="utf-8")
        os.chmod(verifier, 0o600)

        before = _byte_tree(self.cache)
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
                completed = subprocess.run(
                    [
                        "/bin/sh",
                        "-p",
                        str(issued / "restore_v12_cache.sh"),
                        "--v12-cache",
                        str(self.cache),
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
                        "action": "FRESH_V1_5_CUSTODY_REQUIRED",
                        "code": "STOP_SOURCE_RESTORATION_NUMERICAL_PREFLIGHT_NOT_PASS",
                        "status": "STOP",
                        "terminal": True,
                    },
                )
                self.assertNotIn(b"secret", completed.stdout)
                self.assertEqual(_byte_tree(self.cache), before)
                self.assert_inputs_empty_and_no_staging()


if __name__ == "__main__":
    unittest.main()
