from __future__ import annotations

import json
import os
from pathlib import Path
import py_compile
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from EXECUTION import numerical_bootstrap
from EXECUTION import run_gate1


class NumericalBootstrapTests(unittest.TestCase):
    def test_run_shell_uses_only_custody_derived_interpreter(self) -> None:
        shell = (
            Path(__file__).resolve().parents[1] / "run_gate1.sh"
        ).read_text(encoding="utf-8")
        self.assertIn("venv_python=$custody_root/environment/venv/bin/python", shell)
        self.assertNotIn("python3 -I", shell)
        self.assertNotIn("dirname", shell)

    def test_site_packages_project_stdlib_and_numeric_shadows_are_rejected(self) -> None:
        expected = numerical_bootstrap._SITE_PACKAGES_TOP_LEVEL
        for shadow in ("gate1model.py", "json.py", "numpy.py"):
            with self.subTest(shadow=shadow), tempfile.TemporaryDirectory() as temporary:
                site = Path(temporary)
                for name in expected:
                    (site / name).mkdir()
                (site / shadow).write_bytes(b"raise RuntimeError('shadow')\n")
                with self.assertRaises(numerical_bootstrap.BootstrapError):
                    numerical_bootstrap._verify_site_packages_surface(site)

    def test_static_verifier_supports_dataclasses_and_cleans_module(self) -> None:
        module_name = "_lincs_ljp_numerical_bootstrap_freeze_verifier"
        with tempfile.TemporaryDirectory() as temporary:
            package_root = Path(temporary)
            execution = package_root / "EXECUTION"
            execution.mkdir()
            (execution / "verify_package_freeze.py").write_text(
                "from dataclasses import dataclass\n"
                "@dataclass(frozen=True)\n"
                "class Result:\n"
                "    canonical_root_sha256: str\n"
                "def verify_package_numerical_preflight_static(root):\n"
                "    return Result('1' * 64)\n",
                encoding="ascii",
            )
            numerical_bootstrap._runtime_static_verify(
                package_root, preflight_only=True
            )
        self.assertNotIn(module_name, sys.modules)

    def test_direct_bootstrap_static_verify_precedes_preflight_import(self) -> None:
        package_root = Path(__file__).resolve().parents[2]
        bootstrap = package_root / "EXECUTION/numerical_bootstrap.py"
        events: list[str] = []
        with (
            mock.patch.object(
                numerical_bootstrap,
                "_configure",
                return_value=(package_root, bootstrap),
            ),
            mock.patch.object(
                numerical_bootstrap,
                "_runtime_static_verify",
                side_effect=lambda *args, **kwargs: events.append("static"),
            ),
            mock.patch.object(
                numerical_bootstrap,
                "_preflight",
                side_effect=lambda *args: events.append("preflight") or 0,
            ),
        ):
            code = numerical_bootstrap.main(
                ("preflight", "--package-root", str(package_root))
            )
        self.assertEqual(code, 0)
        self.assertEqual(events, ["static", "preflight"])

    def test_direct_bootstrap_static_failure_cannot_reach_preflight(self) -> None:
        package_root = Path(__file__).resolve().parents[2]
        bootstrap = package_root / "EXECUTION/numerical_bootstrap.py"
        writes: list[bytes] = []
        with (
            mock.patch.object(
                numerical_bootstrap,
                "_configure",
                return_value=(package_root, bootstrap),
            ),
            mock.patch.object(
                numerical_bootstrap,
                "_runtime_static_verify",
                side_effect=numerical_bootstrap.BootstrapError("tamper"),
            ),
            mock.patch.object(numerical_bootstrap, "_preflight") as preflight,
            mock.patch.object(
                numerical_bootstrap.os,
                "write",
                side_effect=lambda descriptor, raw: writes.append(raw) or len(raw),
            ),
        ):
            code = numerical_bootstrap.main(
                ("preflight", "--package-root", str(package_root))
            )
        self.assertEqual(code, 2)
        preflight.assert_not_called()
        self.assertEqual(json.loads(writes[0])["code"], "STOP_NUMERICAL_CONTRACT")

    def test_package_root_symlink_alias_is_rejected_before_static_verify(self) -> None:
        package_root = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory() as temporary:
            alias = Path(temporary) / "package-alias"
            alias.symlink_to(package_root, target_is_directory=True)
            with self.assertRaises(numerical_bootstrap.BootstrapError):
                numerical_bootstrap._canonical_package_root(
                    str(alias), package_root
                )

    def test_dangling_stdlib_zip_entry_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dangling = root / "python312.zip"
            dangling.symlink_to(root / "missing.zip")
            with self.assertRaises(numerical_bootstrap.BootstrapError):
                numerical_bootstrap._require_lstat_absent(dangling)

    def test_fixed_directory_rejects_leaf_and_ancestor_symlinks(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve(strict=True)
            physical = root / "physical"
            child = physical / "child"
            child.mkdir(parents=True)
            leaf_alias = root / "leaf-alias"
            leaf_alias.symlink_to(child, target_is_directory=True)
            ancestor_alias = root / "ancestor-alias"
            ancestor_alias.symlink_to(physical, target_is_directory=True)
            for candidate in (leaf_alias, ancestor_alias / "child"):
                with self.subTest(candidate=candidate), self.assertRaises(
                    numerical_bootstrap.BootstrapError
                ):
                    numerical_bootstrap._require_fixed_directory(candidate)

    def test_redirected_pycache_ignores_valid_poisoned_normal_cache(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "poisoned.py"
            source.write_text("VALUE='poison'\n", encoding="ascii")
            metadata = source.stat()
            py_compile.compile(str(source), doraise=True)
            source.write_text("VALUE='source'\n", encoding="ascii")
            os.utime(source, ns=(metadata.st_atime_ns, metadata.st_mtime_ns))
            script = (
                "import sys;"
                f"sys.path.insert(0,{str(root)!r});"
                "import poisoned;"
                "print(poisoned.VALUE)"
            )
            ordinary = subprocess.run(
                [sys.executable, "-S", "-B", "-c", script],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            redirected = subprocess.run(
                [
                    sys.executable,
                    "-S",
                    "-B",
                    "-X",
                    "pycache_prefix=/dev/null",
                    "-c",
                    script,
                ],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            self.assertEqual(ordinary.stdout.strip(), "poison")
            self.assertEqual(redirected.stdout.strip(), "source")

    def test_active_pth_and_sitecustomize_never_execute_in_bootstrap(self) -> None:
        runner_root = Path(__file__).resolve().parents[2]
        bootstrap = runner_root / "EXECUTION/numerical_bootstrap.py"
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            venv = root / "venv"
            subprocess.run(
                [sys.executable, "-m", "venv", "--without-pip", str(venv)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            site_packages = (
                venv
                / "lib"
                / f"python{sys.version_info.major}.{sys.version_info.minor}"
                / "site-packages"
            )
            pth_marker = root / "PTH_EXECUTED"
            customize_marker = root / "SITECUSTOMIZE_EXECUTED"
            (site_packages / "active.pth").write_text(
                f"import pathlib;pathlib.Path({str(pth_marker)!r}).write_text('x')\n",
                encoding="ascii",
            )
            (site_packages / "sitecustomize.py").write_text(
                "from pathlib import Path\n"
                f"Path({str(customize_marker)!r}).write_text('x')\n",
                encoding="ascii",
            )
            environment = {
                key: value
                for key, value in os.environ.items()
                if not key.startswith(
                    (
                        "BLAS_",
                        "DYLD_",
                        "HDF5_",
                        "LAPACK_",
                        "MKL_",
                        "NPY_",
                        "OMP_",
                        "OPENBLAS_",
                        "SCIPY_",
                        "VECLIB_",
                    )
                )
            }
            for name in (
                "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS",
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
            ):
                environment[name] = "1"
            completed = subprocess.run(
                [
                    str(venv / "bin/python"),
                    "-I",
                    "-S",
                    "-B",
                    "-X",
                    "pycache_prefix=/dev/null",
                    str(bootstrap),
                    "preflight",
                    "--package-root",
                    str(runner_root),
                ],
                check=False,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=environment,
                text=True,
            )
            self.assertEqual(completed.returncode, 2)
            self.assertEqual(completed.stderr, "")
            payload = json.loads(completed.stdout)
            self.assertEqual(payload["code"], "STOP_NUMERICAL_ENVIRONMENT")
            self.assertFalse(pth_marker.exists())
            self.assertFalse(customize_marker.exists())

    def test_runner_requires_child_preflight_before_state_import(self) -> None:
        package_root = Path(__file__).resolve().parents[2]
        bootstrap = package_root / "EXECUTION/numerical_bootstrap.py"
        events: list[str] = []

        class _Engine:
            @classmethod
            def for_production(cls, root, backend):
                del cls, root, backend
                return SimpleNamespace(
                    advance=lambda: SimpleNamespace(
                        as_dict=lambda: {
                            "runner_protocol_id": run_gate1.RUNNER_PROTOCOL_ID,
                            "result": "RETURN_READY",
                            "code": "PASS",
                            "stage": "STRUCTURAL_PREFLIGHT",
                            "route": "GO_STRUCTURAL_PREFLIGHT",
                            "terminal": False,
                            "return_index": 1,
                        },
                        exit_code=0,
                    )
                )

        state = SimpleNamespace(
            BACKEND_PROTOCOL_ID=run_gate1.BACKEND_PROTOCOL_ID,
            Gate1Engine=_Engine,
        )
        with (
            mock.patch.object(run_gate1, "_runtime_static_preflight"),
            mock.patch.object(
                run_gate1,
                "_invoke_preflight",
                side_effect=lambda *args: events.append("preflight"),
            ),
            mock.patch.object(
                run_gate1,
                "_load_state_module",
                side_effect=lambda: events.append("state") or state,
            ),
            mock.patch.object(run_gate1, "_assert_runner_preimport_clean"),
            mock.patch.object(run_gate1, "load_production_backend", return_value=object()),
            mock.patch.object(run_gate1.os, "write", return_value=1),
        ):
            code = run_gate1._isolated_main(
                ("advance",), package_root, bootstrap
            )
        self.assertEqual(code, 0)
        self.assertEqual(events, ["preflight", "state"])

    def test_direct_runner_static_verify_precedes_isolated_child(self) -> None:
        events: list[str] = []
        child_result = run_gate1._PublicResult(
            result="RETURN_READY",
            code="PASS",
            stage="STRUCTURAL_PREFLIGHT",
            route="GO_STRUCTURAL_PREFLIGHT",
            terminal=False,
            return_index=1,
            exit_code=0,
        )
        completed = subprocess.CompletedProcess(
            (),
            0,
            run_gate1._canonical_json_bytes(child_result.as_dict()),
            b"",
        )

        def static_verify(*args):
            del args
            events.append("static")
            return "a" * 64

        def child_environment():
            self.assertEqual(events, ["static"])
            events.append("environment")
            return {}

        def invoke_child(*args, **kwargs):
            del args, kwargs
            self.assertEqual(events, ["static", "environment"])
            events.append("child")
            return completed

        with (
            mock.patch.dict(
                sys.modules, {"numerical_bootstrap": numerical_bootstrap}
            ),
            mock.patch.object(
                run_gate1,
                "_runtime_static_preflight",
                side_effect=static_verify,
            ),
            mock.patch.object(
                numerical_bootstrap,
                "child_environment",
                side_effect=child_environment,
            ),
            mock.patch.object(
                run_gate1.subprocess,
                "run",
                side_effect=invoke_child,
            ),
            mock.patch.object(run_gate1.os, "write", return_value=1),
        ):
            code = run_gate1.main(("advance",))
        self.assertEqual(code, 0)
        self.assertEqual(events, ["static", "environment", "child"])

    def test_preflight_child_pass_precedes_fixed_model_load(self) -> None:
        package_root = Path(__file__).resolve().parents[2]
        bootstrap = package_root / "EXECUTION/numerical_bootstrap.py"
        events: list[str] = []
        completed = subprocess.CompletedProcess(
            (),
            0,
            run_gate1._canonical_json_bytes(run_gate1._PREFLIGHT_PASS),
            b"",
        )
        bootstrap_module = SimpleNamespace(
            invoke_preflight_child=lambda *args: events.append("child") or completed,
            _load_fixed_gate1model=lambda *args: events.append("model"),
        )
        with mock.patch.dict(
            sys.modules, {"numerical_bootstrap": bootstrap_module}
        ):
            run_gate1._invoke_preflight(package_root, bootstrap)
        self.assertEqual(events, ["child", "model"])

    def test_runner_preimport_contamination_fails_before_state(self) -> None:
        with mock.patch.dict(sys.modules, {"numpy": object()}):
            with self.assertRaisesRegex(RuntimeError, "RUNNER_PREIMPORT_CONTAMINATED"):
                run_gate1._assert_runner_preimport_clean()


if __name__ == "__main__":
    unittest.main()
