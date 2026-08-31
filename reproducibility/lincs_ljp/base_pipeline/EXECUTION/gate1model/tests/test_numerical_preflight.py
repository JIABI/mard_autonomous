from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest import mock

from gate1model import binding
from gate1model.errors import ModelContractError, ModelFailureCode
from gate1model import runtime_environment


class NumericalPreflightTests(unittest.TestCase):
    def setUp(self) -> None:
        self.reference = SimpleNamespace(np=object(), scipy=object())
        self.expected_parity = "a" * 64
        self.original_assert_clean_preimport = binding.assert_clean_preimport
        self.enterContext(
            mock.patch.object(binding, "verify_contract_bundle", return_value={})
        )
        self.enterContext(mock.patch.object(binding, "load_runtime_lock", return_value={}))
        self.enterContext(
            mock.patch.object(
                binding, "expected_parity_sha256", return_value=self.expected_parity
            )
        )
        self.enterContext(mock.patch.object(binding, "assert_clean_preimport"))
        self.enterContext(mock.patch.object(binding, "verify_preimport_profile"))
        self.enterContext(
            mock.patch.object(binding, "_load_reference", return_value=self.reference)
        )
        self.enterContext(
            mock.patch.object(
                binding,
                "_verify_reference_environment",
                return_value={"profile_sha256": "b" * 64},
            )
        )
        self.enterContext(mock.patch.object(binding, "verify_loaded_profile"))
        self.enterContext(
            mock.patch.object(binding, "_install_reference_environment_guard")
        )
        self.enterContext(
            mock.patch.object(
                binding, "run_synthetic_parity", return_value=self.expected_parity
            )
        )

    def test_pass_has_one_closed_safe_status(self) -> None:
        result = binding.run_numerical_preflight(Path("/public/package"))
        self.assertEqual(
            result,
            {
                "code": "NUMERICAL_PREFLIGHT_PASS",
                "environment_check": "PASS",
                "implementation_check": "PASS",
                "official_data_accessed": False,
                "parity_check": "PASS",
                "preflight_protocol_id": (
                    "LINCS_LJP_GATE1_NUMERICAL_PREFLIGHT_V1_20260821"
                ),
                "result": "PASS",
            },
        )

    def test_contract_binding_failure_is_not_mislabeled_environment(self) -> None:
        with mock.patch.object(
            binding, "verify_contract_bundle", side_effect=RuntimeError("binding")
        ):
            result = binding.run_numerical_preflight(Path("/public/package"))
        self.assertEqual(result["code"], "STOP_NUMERICAL_CONTRACT")
        self.assertEqual(result["implementation_check"], "FAIL")
        self.assertEqual(result["environment_check"], "NOT_REACHED")
        self.assertEqual(result["parity_check"], "NOT_REACHED")

    def test_profile_or_import_failure_is_environment_not_contract(self) -> None:
        for target in ("verify_preimport_profile", "_load_reference"):
            with self.subTest(target=target), mock.patch.object(
                binding, target, side_effect=RuntimeError("environment")
            ):
                result = binding.run_numerical_preflight(Path("/public/package"))
            self.assertEqual(result["code"], "STOP_NUMERICAL_ENVIRONMENT")
            self.assertEqual(result["implementation_check"], "PASS")
            self.assertEqual(result["environment_check"], "FAIL")
            self.assertEqual(result["parity_check"], "NOT_REACHED")

    def test_exact_parity_mismatch_is_contract_only_after_environment_pass(self) -> None:
        with mock.patch.object(
            binding, "run_synthetic_parity", return_value="c" * 64
        ):
            result = binding.run_numerical_preflight(Path("/public/package"))
        self.assertEqual(result["code"], "STOP_NUMERICAL_CONTRACT")
        self.assertEqual(result["implementation_check"], "PASS")
        self.assertEqual(result["environment_check"], "PASS")
        self.assertEqual(result["parity_check"], "FAIL")

    def test_environment_drift_inside_parity_remains_environment(self) -> None:
        failure = ModelContractError(ModelFailureCode.STOP_NUMERICAL_ENVIRONMENT)
        with mock.patch.object(
            binding, "run_synthetic_parity", side_effect=failure
        ):
            result = binding.run_numerical_preflight(Path("/public/package"))
        self.assertEqual(result["code"], "STOP_NUMERICAL_ENVIRONMENT")
        self.assertEqual(result["environment_check"], "FAIL")
        self.assertEqual(result["parity_check"], "NOT_REACHED")

    def test_post_parity_rehash_drift_preserves_completed_parity_status(self) -> None:
        with mock.patch.object(
            binding,
            "verify_preimport_profile",
            side_effect=("preflight-profile", RuntimeError("post-drift")),
        ):
            result = binding.run_numerical_preflight(Path("/public/package"))
        self.assertEqual(result["code"], "STOP_NUMERICAL_ENVIRONMENT")
        self.assertEqual(result["environment_check"], "FAIL")
        self.assertEqual(result["parity_check"], "PASS")

    def test_initializer_uses_the_same_disjoint_failure_codes(self) -> None:
        with mock.patch.object(
            binding, "verify_preimport_profile", side_effect=RuntimeError("version")
        ):
            with self.assertRaises(ModelContractError) as context:
                binding.initialize_official_runtime(Path("/public/package"))
        self.assertEqual(
            context.exception.code, ModelFailureCode.STOP_NUMERICAL_ENVIRONMENT
        )
        with mock.patch.object(
            binding, "run_synthetic_parity", return_value="d" * 64
        ):
            with self.assertRaises(ModelContractError) as context:
                binding.initialize_official_runtime(Path("/public/package"))
        self.assertEqual(context.exception.code, ModelFailureCode.STOP_NUMERICAL_CONTRACT)

    def test_machine_version_wheel_build_and_load_policy_drift_stop(self) -> None:
        lock = runtime_environment.load_runtime_lock(
            Path(__file__).resolve().parents[1] / "NUMERICAL_RUNTIME_LOCK_V1.json"
        )
        expected = runtime_environment._runtime_expectation(lock)
        variants: list[tuple[str, dict[str, object]]] = []
        for label, path, value in (
            ("machine", ("interpreter", "machine"), "x86_64"),
            ("version", ("distributions", "numpy", "version"), "2.1.4"),
            (
                "wheel-build",
                ("distributions", "scipy", "wheel_metadata_sha256"),
                "f" * 64,
            ),
            (
                "hazard-env",
                ("load_policy", "hazardous_environment_controls_absent"),
                False,
            ),
            (
                "stdlib",
                ("interpreter", "stdlib_tree_sha256"),
                "1" * 64,
            ),
            (
                "lib-dynload",
                ("interpreter", "stdlib_native_manifest_sha256"),
                "2" * 64,
            ),
            (
                "private-dylib",
                ("interpreter", "framework_private_dylib_manifest_sha256"),
                "3" * 64,
            ),
        ):
            changed = deepcopy(expected)
            target = changed
            for key in path[:-1]:
                target = target[key]  # type: ignore[index,assignment]
            target[path[-1]] = value  # type: ignore[index]
            variants.append((label, changed))
        shadow = deepcopy(expected)
        shadow["load_policy"]["permitted_site_packages_top_level"].append(  # type: ignore[index,union-attr]
            "sitecustomize.py"
        )
        variants.append(("shadow", shadow))
        for label, observed in variants:
            with self.subTest(label=label), mock.patch.object(
                runtime_environment,
                "observe_preimport_profile",
                return_value=observed,
            ):
                with self.assertRaises(
                    runtime_environment.RuntimeEnvironmentMismatch
                ):
                    runtime_environment.verify_preimport_profile(lock)

    def test_blas_and_numpy_config_profile_drift_stop(self) -> None:
        lock = runtime_environment.load_runtime_lock(
            Path(__file__).resolve().parents[1] / "NUMERICAL_RUNTIME_LOCK_V1.json"
        )
        for label, observed in (
            (
                "blas",
                {
                    "blas": "openblas",
                    "canonical_config_sha256": lock["numpy_build_profile"][
                        "canonical_config_sha256"
                    ],
                    "lapack": "accelerate",
                },
            ),
            (
                "config",
                {
                    "blas": "accelerate",
                    "canonical_config_sha256": "e" * 64,
                    "lapack": "accelerate",
                },
            ),
        ):
            with self.subTest(label=label), mock.patch.object(
                runtime_environment, "observe_loaded_profile", return_value=observed
            ):
                with self.assertRaises(
                    runtime_environment.RuntimeEnvironmentMismatch
                ):
                    runtime_environment.verify_loaded_profile(lock, object())

    def test_sitecustomize_preimport_is_rejected_before_parity(self) -> None:
        with mock.patch.dict("sys.modules", {"sitecustomize": object()}):
            with self.assertRaises(ModelContractError) as context:
                self.original_assert_clean_preimport()
        self.assertEqual(
            context.exception.code, ModelFailureCode.STOP_NUMERICAL_ENVIRONMENT
        )

    def test_preflight_sources_are_official_data_blind(self) -> None:
        execution = Path(__file__).resolve().parents[2]
        for relative in (
            "gate1model/binding.py",
            "gate1model/runtime_environment.py",
            "numerical_bootstrap.py",
            "numerical_preflight.py",
        ):
            text = (execution / relative).read_text(encoding="utf-8")
            for forbidden in (
                "INPUTS/",
                "/INPUTS",
                ".gate1_runtime",
                "OUTBOX",
                "LEVEL5_PRIVATE",
                "GR_DATA2",
            ):
                self.assertNotIn(forbidden, text, (relative, forbidden))

    def test_invalid_cli_arguments_emit_one_closed_line_without_usage(self) -> None:
        from EXECUTION import numerical_preflight

        writes: list[bytes] = []
        marker = "/private/secret/path"
        with mock.patch.object(
            numerical_preflight.os,
            "write",
            side_effect=lambda descriptor, raw: writes.append(raw) or len(raw),
        ):
            code = numerical_preflight.main(("--wrong", marker))
        self.assertEqual(code, 2)
        self.assertEqual(len(writes), 1)
        self.assertTrue(writes[0].endswith(b"\n"))
        self.assertNotIn(marker, writes[0].decode("ascii"))
        self.assertEqual(json.loads(writes[0]), numerical_preflight._closed_contract_stop())

    def test_hazardous_environment_controls_are_detected(self) -> None:
        with mock.patch.dict(os.environ, {"HDF5_PLUGIN_PATH": "/private/plugin"}):
            self.assertFalse(runtime_environment._environment_controls_are_clean())

    def test_site_packages_collision_symlink_and_hardlink_stop(self) -> None:
        class _Entry:
            def __init__(self, name: str):
                self.name = name

            def is_symlink(self) -> bool:
                return False

            def is_dir(self, *, follow_symlinks: bool) -> bool:
                self.assert_follow_symlinks_false(follow_symlinks)
                return True

            def is_file(self, *, follow_symlinks: bool) -> bool:
                self.assert_follow_symlinks_false(follow_symlinks)
                return False

            @staticmethod
            def assert_follow_symlinks_false(value: bool) -> None:
                if value:
                    raise AssertionError("symlink following unexpectedly enabled")

        class _Entries:
            def __enter__(self):
                return iter((_Entry("numpy"), _Entry("NUMPY")))

            def __exit__(self, *args):
                return False

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with (
                mock.patch.object(
                    runtime_environment.os, "scandir", return_value=_Entries()
                ),
                self.assertRaises(runtime_environment.RuntimeEnvironmentMismatch),
            ):
                runtime_environment._site_packages_top_level(root)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            target = root / "target"
            target.mkdir()
            (root / "numpy").symlink_to(target, target_is_directory=True)
            with self.assertRaises(runtime_environment.RuntimeEnvironmentMismatch):
                runtime_environment._site_packages_top_level(root)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first = root / "first.bin"
            second = root / "second.bin"
            first.write_bytes(b"fixed")
            os.link(first, second)
            with self.assertRaises(runtime_environment.RuntimeEnvironmentMismatch):
                runtime_environment._safe_regular_digest(first)

    def test_projection_rejects_extra_and_symlinked_distribution_files(self) -> None:
        for mode in ("empty-directory", "extra", "symlink"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as temporary:
                site = Path(temporary)
                package = site / "numpy"
                package.mkdir()
                allowed = package / "__init__.py"
                allowed.write_bytes(b"fixed")
                record_root = site / "numpy-1.0.dist-info"
                record_root.mkdir()
                record = record_root / "RECORD"
                record.write_bytes(b"")
                if mode == "empty-directory":
                    (package / "unrecorded-empty-directory").mkdir()
                elif mode == "extra":
                    (package / "shadow.py").write_bytes(b"shadow")
                else:
                    (package / "shadow.py").symlink_to(allowed)
                with self.assertRaises(
                    runtime_environment.RuntimeEnvironmentMismatch
                ):
                    runtime_environment._walk_projection_roots(
                        site,
                        ("numpy", "numpy-1.0.dist-info"),
                        frozenset({"numpy/__init__.py"}),
                        "numpy-1.0.dist-info/RECORD",
                    )

    def test_dangling_stdlib_zip_is_not_absent(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dangling = root / "python312.zip"
            dangling.symlink_to(root / "missing.zip")
            self.assertFalse(runtime_environment._path_absent_by_lstat(dangling))

    def test_runtime_directory_rejects_leaf_and_ancestor_symlinks(self) -> None:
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
                    runtime_environment.RuntimeEnvironmentMismatch
                ):
                    runtime_environment._fixed_directory(candidate)

    def test_loaded_module_outside_pinned_root_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            site = root / "site-packages"
            outside = root / "outside"
            outside.mkdir()
            modules: dict[str, object] = {}
            reference = SimpleNamespace()
            for name, attribute in (
                ("h5py", "h5py"),
                ("numpy", "np"),
                ("scipy", "scipy"),
            ):
                package = site / name
                package.mkdir(parents=True, exist_ok=True)
                module = SimpleNamespace(
                    __file__=str(package / "__init__.py"),
                    __path__=(str(package),),
                )
                (package / "__init__.py").write_bytes(b"")
                modules[name] = module
                setattr(reference, attribute, module)
            evil = outside / "evil.py"
            evil.write_bytes(b"")
            modules["numpy.evil"] = SimpleNamespace(__file__=str(evil))
            with (
                mock.patch.object(
                    runtime_environment, "_site_packages_root", return_value=site
                ),
                mock.patch.dict("sys.modules", modules, clear=True),
                self.assertRaises(runtime_environment.RuntimeEnvironmentMismatch),
            ):
                runtime_environment._validate_loaded_module_origins(reference)


if __name__ == "__main__":
    unittest.main()
