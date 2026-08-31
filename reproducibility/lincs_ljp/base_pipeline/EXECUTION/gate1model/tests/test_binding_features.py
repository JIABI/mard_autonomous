from __future__ import annotations

import sys
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from gate1model.binding import (
    EXPECTED_EXECUTION_CLARIFICATION,
    _validate_execution_clarification,
    assert_clean_preimport,
    run_synthetic_parity,
    verify_contract_bundle,
)
from gate1model.errors import ModelContractError, ModelFailureCode
from gate1model.features import _build_manifest, design_x
from gate1model.private_types import PrivateEpisode

from .helpers import (
    DESIGN,
    _resolve_test_design_and_reference,
    manifest,
    runtime,
    synthetic_rows,
)


class BindingAndFeatureTests(unittest.TestCase):
    def test_packaged_reference_precedes_bounded_workspace_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            parent = Path(temporary).resolve(strict=True)
            source = parent / "lincs_ljp_gate1_runner_build_20260818"
            helper = source / "EXECUTION/gate1model/tests/helpers.py"
            helper.parent.mkdir(parents=True)
            helper.write_bytes(b"# synthetic helper location\n")
            sibling_reference = (
                parent
                / "lincs_ljp_gate1_design_freeze_20260818"
                / "MODEL_CONTRACT/deterministic_ridge.py"
            )
            sibling_reference.parent.mkdir(parents=True)
            sibling_reference.write_bytes(b"external sibling\n")

            design, reference = _resolve_test_design_and_reference(helper)
            self.assertEqual(design, sibling_reference.parents[1])
            self.assertEqual(reference, sibling_reference)

            packaged_reference = source / "MODEL_CONTRACT/deterministic_ridge.py"
            packaged_reference.parent.mkdir(parents=True)
            packaged_reference.write_bytes(b"package local\n")
            design, reference = _resolve_test_design_and_reference(helper)
            self.assertEqual(design, source)
            self.assertEqual(reference, packaged_reference)
            self.assertEqual(reference.read_bytes(), b"package local\n")

            unknown = parent / "renamed-source"
            unknown_helper = unknown / "EXECUTION/gate1model/tests/helpers.py"
            unknown_helper.parent.mkdir(parents=True)
            unknown_helper.write_bytes(b"# unknown helper location\n")
            with self.assertRaisesRegex(
                RuntimeError, "SYNTHETIC_REFERENCE_FALLBACK_FORBIDDEN"
            ):
                _resolve_test_design_and_reference(unknown_helper)

    def test_six_frozen_contract_hashes_bind(self) -> None:
        observed = verify_contract_bundle(DESIGN)
        self.assertEqual(len(observed), 6)

    def test_machine_clarification_rejects_excluded_frame_authorization(self) -> None:
        changed = dict(EXPECTED_EXECUTION_CLARIFICATION)
        changed["excluded_xz_without_m"] = dict(
            EXPECTED_EXECUTION_CLARIFICATION["excluded_xz_without_m"]
        )
        changed["excluded_xz_without_m"]["action_authorized"] = True
        with self.assertRaises(ModelContractError) as context:
            _validate_execution_clarification(changed)
        self.assertEqual(context.exception.code, ModelFailureCode.STOP_CONTRACT_BINDING)

    def test_preimport_guard_rejects_loaded_numerical_dependency(self) -> None:
        with mock.patch.dict(sys.modules, {"numpy": object()}):
            with self.assertRaises(ModelContractError) as context:
                assert_clean_preimport()
        self.assertEqual(context.exception.code, ModelFailureCode.STOP_NUMERICAL_ENVIRONMENT)

    def test_signed_synthetic_parity(self) -> None:
        value = run_synthetic_parity(runtime().reference)
        self.assertRegex(value, r"^[0-9a-f]{64}$")

    def test_manifest_order_full_one_hot_and_dose_log10(self) -> None:
        frozen = manifest()
        self.assertEqual(frozen.feature_ids, (b"1", b"2"))
        self.assertEqual(frozen.cells, (b"A", b"B"))
        rows = synthetic_rows(1)
        design = design_x(runtime().numpy, rows, frozen)
        cell_start = 3
        self.assertTrue((design[:, cell_start : cell_start + 2].sum(axis=1) == 1.0).all())
        self.assertAlmostEqual(float(design[3, 2]), runtime().numpy.log10(4.0))

    def test_unknown_category_and_noncanonical_feature_order_stop(self) -> None:
        with self.assertRaises(ModelContractError):
            _build_manifest((b"2", b"1"), (b"A", b"B"), (b"LJP005", b"LJP006"), expected_features=2, expected_cells=2)
        original = synthetic_rows(1)[0]
        bad = PrivateEpisode(
            original.episode_bytes,
            original.component_bytes,
            original.batch,
            b"UNKNOWN",
            original.dose_um,
            original.x,
            original.z,
            original.m_raw,
        )
        with self.assertRaises(ModelContractError):
            design_x(runtime().numpy, [bad], manifest())


if __name__ == "__main__":
    unittest.main()
