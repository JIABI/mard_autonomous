from __future__ import annotations

import gzip
import hashlib
import json
import os
import stat
import tempfile
import traceback
import unittest
from pathlib import Path
from unittest import mock

import h5py
import numpy as np

import gate1lib
from gate1lib import gctx_reader as gctx_module
from gate1lib import source_verifier as source_module
from gate1lib.gctx_reader import (
    COL_ID_PATH,
    MATRIX_PATH,
    ROW_ID_PATH,
    RetainedFramePlanBinding,
    _decompress_synthetic_verified_gctx,
    _inspect_gctx,
    _read_landmark_submatrix_for_test,
    _read_required_xz_landmark_matrix_for_test,
    _scan_landmark_submatrix_finiteness,
    _seal_official_retained_frame_plan,
    _seal_synthetic_retained_frame_plan,
    decompress_verified_gctx,
)
from gate1lib.source_verifier import (
    EXPECTED_ROLES,
    ROLE_CELL,
    ROLE_GENE,
    ROLE_GR,
    ROLE_MATRIX,
    ROLE_PERT,
    ROLE_SIG,
    Gate1SafeError,
    SourceSpec,
    _load_bound_source_contract,
    _verify_synthetic_source_directory,
)


FIELDS = (
    "sig_id",
    "pert_id",
    "pert_iname",
    "pert_type",
    "cell_id",
    "pert_idose",
    "pert_itime",
    "distil_id",
)
GENE_METADATA_ORDER = ("10", "2", "5", "20")
MATRIX_GENE_ORDER = ("20", "10", "2", "5")
SIGNATURE_METADATA_ORDER = ("sig-A", "sig-B", "sig-C")
MATRIX_SIGNATURE_ORDER = ("sig-C", "sig-A", "sig-B")
LANDMARK_IDS_NUMERIC_ORDER = ("5", "10")
SIGNATURE_CODE = {"sig-A": 1, "sig-B": 2, "sig-C": 3}


def _digest(label: str) -> str:
    return hashlib.sha256(label.encode("ascii")).hexdigest()


def _retained_plan_fields(
    *,
    x_ids: tuple[str, ...] = ("sig-A",),
    z_ids: tuple[str, ...] = ("sig-B",),
) -> dict[str, object]:
    return {
        "primary_episode_set_sha256": _digest("primary-4049"),
        "retained_frame_sha256": _digest("exact-retained-frame"),
        "required_x_signature_ids": x_ids,
        "required_z_signature_ids": z_ids,
        "singleton_component_set_sha256": _digest("components-105"),
    }


def _write_gzip_text(path: Path, text: str) -> None:
    with gzip.open(path, "wt", encoding="utf-8", newline="") as handle:
        handle.write(text)


def _write_metadata(root: Path) -> tuple[Path, Path]:
    gene_path = root / "gene_info.txt.gz"
    gene_lines = ["pr_gene_id\tpr_is_lm"]
    flags = {"10": "1", "2": "0", "5": "1", "20": "0"}
    gene_lines.extend(f"{identifier}\t{flags[identifier]}" for identifier in GENE_METADATA_ORDER)
    _write_gzip_text(gene_path, "\n".join(gene_lines) + "\n")

    sig_path = root / "sig_info.txt.gz"
    sig_lines = ["\t".join(FIELDS)]
    for identifier in SIGNATURE_METADATA_ORDER:
        sig_lines.append(
            "\t".join(
                (identifier, "p", "name", "trt_cp", "cell", "1 um", "3 h", "distil")
            )
        )
    _write_gzip_text(sig_path, "\n".join(sig_lines) + "\n")
    return gene_path, sig_path


def _scientific_value(gene_id: str, signature_id: str) -> float:
    return float(int(gene_id) + 100 * SIGNATURE_CODE[signature_id])


def _write_gctx(
    path: Path,
    orientation: str,
    *,
    row_ids: tuple[str, ...] | None = None,
    col_ids: tuple[str, ...] | None = None,
    nonfinite_pair: tuple[str, str] | None = None,
    omit_col_ids: bool = False,
    matrix_dtype: object = np.float32,
    cmap_py_transposed: bool = True,
) -> None:
    if orientation == "GENES_ON_ROWS":
        actual_rows = row_ids or MATRIX_GENE_ORDER
        actual_cols = col_ids or MATRIX_SIGNATURE_ORDER
        matrix = np.asarray(
            [
                [_scientific_value(gene_id, signature_id) for signature_id in actual_cols]
                for gene_id in actual_rows
            ],
            dtype=matrix_dtype,
        )
        if nonfinite_pair is not None:
            matrix[actual_rows.index(nonfinite_pair[0]), actual_cols.index(nonfinite_pair[1])] = np.nan
    elif orientation == "GENES_ON_COLUMNS":
        actual_rows = row_ids or MATRIX_SIGNATURE_ORDER
        actual_cols = col_ids or MATRIX_GENE_ORDER
        matrix = np.asarray(
            [
                [_scientific_value(gene_id, signature_id) for gene_id in actual_cols]
                for signature_id in actual_rows
            ],
            dtype=matrix_dtype,
        )
        if nonfinite_pair is not None:
            matrix[actual_rows.index(nonfinite_pair[1]), actual_cols.index(nonfinite_pair[0])] = np.inf
    else:
        raise AssertionError("unsupported test orientation")

    # cmapPy writes the physical HDF5 matrix transposed relative to the
    # logical /META/ROW and /META/COL axes.
    physical_matrix = matrix.T if cmap_py_transposed else matrix

    string_type = h5py.string_dtype(encoding="utf-8")
    with h5py.File(path, "w") as handle:
        handle.create_dataset(MATRIX_PATH, data=physical_matrix)
        handle.create_dataset(ROW_ID_PATH, data=np.asarray(actual_rows, dtype=object), dtype=string_type)
        if not omit_col_ids:
            handle.create_dataset(COL_ID_PATH, data=np.asarray(actual_cols, dtype=object), dtype=string_type)


def _minimal_verified_matrix(path: Path):
    source_directory = path.parent / (path.stem.replace(".", "_") + "_verified_sources")
    source_directory.mkdir(mode=0o700)
    matrix_path = source_directory / path.name
    matrix_payload = path.read_bytes()
    matrix_path.write_bytes(matrix_payload)
    names = {
        role: (path.name if role == ROLE_MATRIX else f"{role.lower()}.bin")
        for role in EXPECTED_ROLES
    }
    payloads = {
        role: (matrix_payload if role == ROLE_MATRIX else ("fixture:" + role).encode("ascii"))
        for role in EXPECTED_ROLES
    }
    for role in EXPECTED_ROLES:
        if role != ROLE_MATRIX:
            (source_directory / names[role]).write_bytes(payloads[role])
    gate_rows = [
        {
            "byte_size": len(payloads[role]),
            "filename": names[role],
            "role": role,
            "sha256": hashlib.sha256(payloads[role]).hexdigest(),
            "sha512": hashlib.sha512(payloads[role]).hexdigest(),
        }
        for role in (ROLE_SIG, ROLE_PERT, ROLE_CELL)
    ]
    lock = {
        "feature_contract": {"feature_count": 978},
        "gate0_join_sources": gate_rows,
        "gene_annotation": {
            "filename": names[ROLE_GENE],
            "sha512": hashlib.sha512(payloads[ROLE_GENE]).hexdigest(),
        },
        "gr_outcome": {
            "byte_size": len(payloads[ROLE_GR]),
            "filename": names[ROLE_GR],
            "role": ROLE_GR,
            "sha256": hashlib.sha256(payloads[ROLE_GR]).hexdigest(),
        },
        "join_contract": {"l1000_fields": list(FIELDS)},
        "matrix": {
            "filename": names[ROLE_MATRIX],
            "sha512": hashlib.sha512(payloads[ROLE_MATRIX]).hexdigest(),
        },
        "protocol_id": "SYNTHETIC_TEST_PROTOCOL",
        "schema_version": "1.0",
    }
    raw_lock = json.dumps(lock, sort_keys=True, separators=(",", ":")).encode("utf-8")
    lock_path = source_directory.parent / (source_directory.name + "_lock.json")
    lock_path.write_bytes(raw_lock)
    contract = _load_bound_source_contract(
        lock_path,
        hashlib.sha256(raw_lock).hexdigest(),
        require_official_relative_name=False,
    )
    return _verify_synthetic_source_directory(source_directory, contract)


class GctxReaderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name).resolve(strict=True)
        self.gene_path, self.sig_path = _write_metadata(self.root)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def assert_safe_error(self, expected: str, callback: object) -> None:
        with self.assertRaises(Gate1SafeError) as raised:
            callback()  # type: ignore[operator]
        self.assertEqual(raised.exception.code, expected)
        self.assertEqual(str(raised.exception), expected)

    def inspect(self, path: Path):
        return _inspect_gctx(
            path,
            self.gene_path,
            self.sig_path,
            FIELDS,
            expected_gene_count=4,
            expected_signature_count=3,
            expected_landmark_count=2,
        )

    def test_both_orientations_restore_requested_signature_and_numeric_gene_order(self) -> None:
        expected = np.asarray([[205.0, 210.0], [105.0, 110.0]])
        for orientation in ("GENES_ON_ROWS", "GENES_ON_COLUMNS"):
            with self.subTest(orientation=orientation):
                path = self.root / f"{orientation}.gctx"
                _write_gctx(path, orientation)
                structure = self.inspect(path)
                self.assertEqual(structure.orientation, orientation)
                expected_physical_shape = (
                    (len(MATRIX_SIGNATURE_ORDER), len(MATRIX_GENE_ORDER))
                    if orientation == "GENES_ON_ROWS"
                    else (len(MATRIX_GENE_ORDER), len(MATRIX_SIGNATURE_ORDER))
                )
                self.assertEqual(structure.physical_matrix_shape, expected_physical_shape)
                self.assertEqual(structure.matrix_shape, expected_physical_shape)
                with h5py.File(path, "r") as handle:
                    self.assertEqual(handle[MATRIX_PATH].shape, expected_physical_shape)
                self.assertEqual(structure.landmark_ids_in_numeric_order, LANDMARK_IDS_NUMERIC_ORDER)
                self.assertEqual(
                    structure.ordered_feature_ids_sha256,
                    hashlib.sha256(b"5\n10\n").hexdigest(),
                )
                result = _read_landmark_submatrix_for_test(
                    structure,
                    ("sig-B", "sig-A"),
                    chunk_size=1,
                )
                np.testing.assert_array_equal(result, expected)
                self.assertNotIn(str(path), repr(structure))

    def test_legacy_untransposed_physical_shape_is_rejected(self) -> None:
        for orientation in ("GENES_ON_ROWS", "GENES_ON_COLUMNS"):
            with self.subTest(orientation=orientation):
                path = self.root / f"legacy-untransposed-{orientation}.gctx"
                _write_gctx(path, orientation, cmap_py_transposed=False)
                self.assert_safe_error(
                    "GCTX_MATRIX_METADATA_SHAPE_MISMATCH",
                    lambda: self.inspect(path),
                )

    def test_structural_finiteness_scan_uses_cmap_py_physical_axes(self) -> None:
        for orientation in ("GENES_ON_ROWS", "GENES_ON_COLUMNS"):
            with self.subTest(orientation=orientation):
                path = self.root / f"scan-{orientation}.gctx"
                _write_gctx(path, orientation, nonfinite_pair=("5", "sig-B"))
                structure = self.inspect(path)
                self.assertEqual(
                    _scan_landmark_submatrix_finiteness(
                        structure,
                        ("sig-B", "sig-A"),
                    ),
                    (2, 1, 1),
                )
                self.assertEqual(
                    _scan_landmark_submatrix_finiteness(structure, ("sig-A",)),
                    (1, 1, 0),
                )

    def test_nonfinite_unrequested_signature_is_not_read(self) -> None:
        path = self.root / "narrow_read.gctx"
        _write_gctx(path, "GENES_ON_ROWS", nonfinite_pair=("5", "sig-C"))
        structure = self.inspect(path)
        result = _read_landmark_submatrix_for_test(structure, ("sig-A",))
        np.testing.assert_array_equal(result, np.asarray([[105.0, 110.0]]))

    def test_selected_nonfinite_is_rejected(self) -> None:
        path = self.root / "nonfinite.gctx"
        _write_gctx(path, "GENES_ON_COLUMNS", nonfinite_pair=("5", "sig-A"))
        structure = self.inspect(path)
        self.assert_safe_error(
            "GCTX_SELECTED_VALUE_NONFINITE",
            lambda: _read_landmark_submatrix_for_test(structure, ("sig-A",)),
        )

    def test_sealed_plan_reads_every_required_x_and_z_exactly_once(self) -> None:
        path = self.root / "required_once.gctx"
        _write_gctx(path, "GENES_ON_ROWS")
        structure = self.inspect(path)
        compressed = self.root / "required_once.gctx.gz"
        with path.open("rb") as source, gzip.open(compressed, "wb") as destination:
            destination.write(source.read())
        verified = _minimal_verified_matrix(compressed)
        plan = _seal_synthetic_retained_frame_plan(
            verified,
            **_retained_plan_fields(
                x_ids=("sig-B", "sig-A"),
                z_ids=("sig-C",),
            ),
        )
        original_reader = gctx_module._read_landmark_submatrix
        with mock.patch.object(
            gctx_module,
            "_read_landmark_submatrix",
            wraps=original_reader,
        ) as reader:
            result = _read_required_xz_landmark_matrix_for_test(
                structure,
                plan,
                chunk_size=1,
            )
        self.assertEqual(reader.call_count, 1)
        self.assertEqual(reader.call_args.args[1], ("sig-A", "sig-B", "sig-C"))
        np.testing.assert_array_equal(
            result,
            np.asarray(
                [
                    [105.0, 110.0],
                    [205.0, 210.0],
                    [305.0, 310.0],
                ]
            ),
        )
        summary = plan.private_internal_summary()
        self.assertEqual(summary["singleton_component_count"], 105)
        self.assertEqual(summary["primary_episode_count"], 4_049)
        self.assertNotIn("sig-A", repr(summary))

    def test_required_plan_cannot_skip_nonfinite_z_or_missing_signature(self) -> None:
        path = self.root / "required_nonfinite.gctx"
        _write_gctx(path, "GENES_ON_ROWS", nonfinite_pair=("5", "sig-B"))
        structure = self.inspect(path)
        compressed = self.root / "required_nonfinite.gctx.gz"
        with path.open("rb") as source, gzip.open(compressed, "wb") as destination:
            destination.write(source.read())
        verified = _minimal_verified_matrix(compressed)
        plan = _seal_synthetic_retained_frame_plan(
            verified,
            **_retained_plan_fields(),
        )
        self.assert_safe_error(
            "GCTX_SELECTED_VALUE_NONFINITE",
            lambda: _read_required_xz_landmark_matrix_for_test(structure, plan),
        )
        missing_plan = _seal_synthetic_retained_frame_plan(
            verified,
            **_retained_plan_fields(z_ids=("sig-not-present",)),
        )
        self.assert_safe_error(
            "GCTX_SIGNATURE_REQUEST_MISSING",
            lambda: _read_required_xz_landmark_matrix_for_test(structure, missing_plan),
        )

    def test_retained_plan_rejects_duplicates_overlap_and_direct_construction(self) -> None:
        compressed = self.root / "plan_token.gctx.gz"
        with gzip.open(compressed, "wb") as handle:
            handle.write(b"fixture")
        verified = _minimal_verified_matrix(compressed)
        self.assert_safe_error(
            "RETAINED_FRAME_SIGNATURE_DUPLICATE",
            lambda: _seal_synthetic_retained_frame_plan(
                verified,
                **_retained_plan_fields(x_ids=("sig-A", "sig-A")),
            ),
        )
        self.assert_safe_error(
            "RETAINED_FRAME_XZ_SIGNATURE_OVERLAP",
            lambda: _seal_synthetic_retained_frame_plan(
                verified,
                **_retained_plan_fields(x_ids=("sig-A",), z_ids=("sig-A",)),
            ),
        )
        self.assert_safe_error(
            "RETAINED_FRAME_PLAN_TOKEN_INVALID",
            lambda: RetainedFramePlanBinding(
                data_contract_sha256=verified.contract.contract_sha256,
                source_manifest_sha256=verified.private_manifest_sha256,
                singleton_component_count=105,
                singleton_component_set_sha256=_digest("components-105"),
                primary_episode_count=4_049,
                primary_episode_set_sha256=_digest("primary-4049"),
                retained_frame_sha256=_digest("exact-retained-frame"),
                partition_component_counts={
                    "LEARN": 42,
                    "CALIBRATION": 21,
                    "CERTIFICATION": 21,
                    "FINAL_LOCK": 21,
                },
                required_x_signature_ids=("sig-A",),
                required_z_signature_ids=("sig-B",),
                plan_sha256=_digest("unsealed"),
                provenance="SYNTHETIC_TEST_ONLY",
            ),
        )

    def test_synthetic_plan_cannot_enter_production_plan_or_read_api(self) -> None:
        path = self.root / "synthetic_api.gctx"
        _write_gctx(path, "GENES_ON_ROWS")
        structure = self.inspect(path)
        compressed = self.root / "synthetic_api.gctx.gz"
        with path.open("rb") as source, gzip.open(compressed, "wb") as destination:
            destination.write(source.read())
        verified = _minimal_verified_matrix(compressed)
        plan = _seal_synthetic_retained_frame_plan(
            verified,
            **_retained_plan_fields(),
        )
        self.assert_safe_error(
            "OFFICIAL_VERIFIED_SOURCE_REQUIRED",
            lambda: _seal_official_retained_frame_plan(
                verified,
                **_retained_plan_fields(),
            ),
        )
        self.assertFalse(hasattr(gate1lib, "read_required_xz_landmark_matrix"))
        self.assertFalse(hasattr(gate1lib, "read_landmark_submatrix"))
        self.assertFalse(hasattr(verified, "safe_summary"))
        self.assertFalse(hasattr(structure, "safe_summary"))
        self.assertFalse(hasattr(plan, "safe_summary"))

    def test_one_signature_official_plan_is_rejected(self) -> None:
        self.assert_safe_error(
            "RETAINED_FRAME_OFFICIAL_SIGNATURE_COUNT_MISMATCH",
            lambda: RetainedFramePlanBinding(
                data_contract_sha256=_digest("contract"),
                source_manifest_sha256=_digest("source"),
                singleton_component_count=105,
                singleton_component_set_sha256=_digest("components"),
                primary_episode_count=4_049,
                primary_episode_set_sha256=_digest("primary"),
                retained_frame_sha256=_digest("frame"),
                partition_component_counts={
                    "LEARN": 42,
                    "CALIBRATION": 21,
                    "CERTIFICATION": 21,
                    "FINAL_LOCK": 21,
                },
                required_x_signature_ids=("sig-A",),
                required_z_signature_ids=("sig-B",),
                plan_sha256=_digest("plan"),
                provenance="OFFICIAL",
                _seal=gctx_module._RETAINED_FRAME_PLAN_SEAL,
            ),
        )

    def test_complex_matrix_is_rejected(self) -> None:
        path = self.root / "complex.gctx"
        _write_gctx(path, "GENES_ON_ROWS", matrix_dtype=np.complex64)
        self.assert_safe_error("GCTX_MATRIX_TYPE_INVALID", lambda: self.inspect(path))

    def test_duplicate_hdf5_axis_identifier_is_rejected(self) -> None:
        path = self.root / "duplicate_axis.gctx"
        _write_gctx(
            path,
            "GENES_ON_ROWS",
            row_ids=("20", "10", "2", "10"),
        )
        self.assert_safe_error("GCTX_ROW_ID_DUPLICATE", lambda: self.inspect(path))

    def test_missing_required_hdf5_path_is_rejected(self) -> None:
        path = self.root / "missing_path.gctx"
        _write_gctx(path, "GENES_ON_ROWS", omit_col_ids=True)
        self.assert_safe_error("GCTX_REQUIRED_PATH_MISSING", lambda: self.inspect(path))

    def test_missing_and_duplicate_signature_requests_are_rejected(self) -> None:
        path = self.root / "requests.gctx"
        _write_gctx(path, "GENES_ON_ROWS")
        structure = self.inspect(path)
        self.assert_safe_error(
            "GCTX_SIGNATURE_REQUEST_MISSING",
            lambda: _read_landmark_submatrix_for_test(structure, ("not-present",)),
        )
        self.assert_safe_error(
            "GCTX_SIGNATURE_REQUEST_DUPLICATE",
            lambda: _read_landmark_submatrix_for_test(structure, ("sig-A", "sig-A")),
        )

    def test_safe_traceback_does_not_contain_missing_private_identifier(self) -> None:
        path = self.root / "traceback.gctx"
        _write_gctx(path, "GENES_ON_ROWS")
        structure = self.inspect(path)
        private_identifier = "PRIVATE_SENTINEL_SIGNATURE_914"
        try:
            _read_landmark_submatrix_for_test(structure, (private_identifier,))
        except Gate1SafeError as error:
            rendered = "".join(traceback.format_exception(error))
        else:
            self.fail("missing signature did not fail closed")
        self.assertNotIn(private_identifier, rendered)

    def test_replacing_gctx_after_inspection_is_rejected(self) -> None:
        path = self.root / "replace_after_inspection.gctx"
        _write_gctx(path, "GENES_ON_ROWS")
        structure = self.inspect(path)
        replacement = self.root / "replacement.gctx"
        _write_gctx(replacement, "GENES_ON_ROWS")
        os.replace(replacement, path)
        self.assert_safe_error(
            "GCTX_CHANGED_AFTER_INSPECTION",
            lambda: _read_landmark_submatrix_for_test(structure, ("sig-A",)),
        )

    def test_signature_position_map_is_immutable(self) -> None:
        path = self.root / "immutable.gctx"
        _write_gctx(path, "GENES_ON_ROWS")
        structure = self.inspect(path)
        with self.assertRaises(TypeError):
            structure.signature_positions["sig-A"] = 2  # type: ignore[index]

    def test_duplicate_gene_metadata_identifier_is_rejected(self) -> None:
        duplicate = "pr_gene_id\tpr_is_lm\n10\t1\n2\t0\n5\t1\n10\t0\n"
        _write_gzip_text(self.gene_path, duplicate)
        path = self.root / "duplicate_metadata.gctx"
        _write_gctx(path, "GENES_ON_ROWS")
        self.assert_safe_error("GENE_METADATA_DUPLICATE_ID", lambda: self.inspect(path))

    def test_replaced_bound_gene_metadata_is_rejected_before_parsing(self) -> None:
        original = self.gene_path.read_bytes()
        spec = SourceSpec(
            role="GENE_ANNOTATION",
            basename=self.gene_path.name,
            byte_size=len(original),
            hashes={"sha256": hashlib.sha256(original).hexdigest()},
        )
        changed = bytes([original[0] ^ 1]) + original[1:]
        self.gene_path.write_bytes(changed)
        path = self.root / "bound_metadata.gctx"
        _write_gctx(path, "GENES_ON_ROWS")
        self.assert_safe_error(
            "METADATA_SOURCE_BINDING_MISMATCH",
            lambda: _inspect_gctx(
                path,
                self.gene_path,
                self.sig_path,
                FIELDS,
                expected_gene_count=4,
                expected_signature_count=3,
                expected_landmark_count=2,
                gene_spec=spec,
            ),
        )

    def test_decompression_uses_new_explicit_private_destination(self) -> None:
        uncompressed = self.root / "source.gctx"
        _write_gctx(uncompressed, "GENES_ON_ROWS")
        compressed = self.root / "source.gctx.gz"
        with uncompressed.open("rb") as source, gzip.open(compressed, "wb") as destination:
            destination.write(source.read())
        uncompressed.unlink()
        destination = self.root / "private.gctx"
        verified = _minimal_verified_matrix(compressed)
        receipt = _decompress_synthetic_verified_gctx(verified, destination)
        self.assertEqual(receipt.byte_size, destination.stat().st_size)
        self.assertEqual(receipt.sha256, hashlib.sha256(destination.read_bytes()).hexdigest())
        self.assertEqual(stat.S_IMODE(destination.stat().st_mode), 0o400)
        self.assertEqual(destination.stat().st_uid, os.geteuid())
        self.assertFalse(hasattr(receipt, "safe_summary"))
        self.assertNotIn(str(destination), repr(receipt))
        self.assert_safe_error(
            "GCTX_PRIVATE_DESTINATION_EXISTS",
            lambda: _decompress_synthetic_verified_gctx(verified, destination),
        )

    def test_public_decompressor_rejects_synthetic_source_token(self) -> None:
        compressed = self.root / "synthetic_only.gctx.gz"
        with gzip.open(compressed, "wb") as handle:
            handle.write(b"small fixture")
        verified = _minimal_verified_matrix(compressed)
        self.assert_safe_error(
            "OFFICIAL_VERIFIED_SOURCE_REQUIRED",
            lambda: decompress_verified_gctx(verified, self.root / "forbidden.gctx"),
        )

    def test_replaced_verified_matrix_is_rejected_before_decompression(self) -> None:
        compressed = self.root / "replace_source.gctx.gz"
        with gzip.open(compressed, "wb") as handle:
            handle.write(b"small fixture")
        verified = _minimal_verified_matrix(compressed)
        verified_matrix = verified.path_for_role(ROLE_MATRIX)
        original = verified_matrix.read_bytes()
        verified_matrix.write_bytes(bytes([original[0] ^ 1]) + original[1:])
        destination = self.root / "must_not_exist.gctx"
        self.assert_safe_error(
            "SOURCE_CHANGED_AFTER_VERIFICATION",
            lambda: _decompress_synthetic_verified_gctx(verified, destination),
        )
        self.assertFalse(destination.exists())

    def test_source_set_mutation_after_verification_is_rejected(self) -> None:
        compressed = self.root / "source_set_change.gctx.gz"
        with gzip.open(compressed, "wb") as handle:
            handle.write(b"small fixture")
        verified = _minimal_verified_matrix(compressed)
        (verified.source_directory / "unexpected.bin").write_bytes(b"extra")
        destination = self.root / "must_not_decompress.gctx"
        self.assert_safe_error(
            "SOURCE_SET_CHANGED_AFTER_VERIFICATION",
            lambda: _decompress_synthetic_verified_gctx(verified, destination),
        )
        self.assertFalse(destination.exists())

    def test_truncated_gzip_removes_partial_destination(self) -> None:
        compressed = self.root / "truncated.gctx.gz"
        compressed.write_bytes(b"\x1f\x8b\x08\x00broken")
        verified = _minimal_verified_matrix(compressed)
        destination = self.root / "partial.gctx"
        self.assert_safe_error(
            "GCTX_DECOMPRESSION_FAILED",
            lambda: _decompress_synthetic_verified_gctx(verified, destination),
        )
        self.assertFalse(destination.exists())

    def test_nonprivate_or_symlink_destination_parent_is_rejected(self) -> None:
        compressed = self.root / "parent_check.gctx.gz"
        with gzip.open(compressed, "wb") as handle:
            handle.write(b"small fixture")
        verified = _minimal_verified_matrix(compressed)
        public_parent = self.root / "public_parent"
        public_parent.mkdir(mode=0o755)
        public_parent.chmod(0o755)
        self.assert_safe_error(
            "GCTX_PRIVATE_DESTINATION_PARENT_NOT_PRIVATE",
            lambda: _decompress_synthetic_verified_gctx(verified, public_parent / "output.gctx"),
        )
        real_parent = self.root / "real_parent"
        real_parent.mkdir(mode=0o700)
        parent_alias = self.root / "parent_alias"
        parent_alias.symlink_to(real_parent, target_is_directory=True)
        self.assert_safe_error(
            "GCTX_PRIVATE_DESTINATION_PARENT_INVALID",
            lambda: _decompress_synthetic_verified_gctx(verified, parent_alias / "output.gctx"),
        )
        nested_parent = real_parent / "nested"
        nested_parent.mkdir(mode=0o700)
        ancestor_alias = self.root / "ancestor_alias"
        ancestor_alias.symlink_to(real_parent, target_is_directory=True)
        self.assert_safe_error(
            "GCTX_PRIVATE_DESTINATION_PARENT_INVALID",
            lambda: _decompress_synthetic_verified_gctx(
                verified,
                ancestor_alias / "nested" / "output.gctx",
            ),
        )

    def test_destination_parent_path_replacement_during_decompression_is_rejected(self) -> None:
        compressed = self.root / "replace_output_parent.gctx.gz"
        with gzip.open(compressed, "wb") as handle:
            handle.write(b"small fixture")
        verified = _minimal_verified_matrix(compressed)
        output_parent = self.root / "output_parent"
        output_parent.mkdir(mode=0o700)
        destination = output_parent / "output.gctx"
        original_assert = gctx_module._assert_verified_source_role_current
        replaced = False

        def replace_parent_after_source_check(*args: object, **kwargs: object) -> None:
            nonlocal replaced
            original_assert(*args, **kwargs)
            if not replaced:
                replaced = True
                output_parent.rename(self.root / "output_parent_original")
                output_parent.mkdir(mode=0o700)

        with mock.patch.object(
            gctx_module,
            "_assert_verified_source_role_current",
            side_effect=replace_parent_after_source_check,
        ):
            self.assert_safe_error(
                "GCTX_PRIVATE_DESTINATION_PARENT_CHANGED",
                lambda: _decompress_synthetic_verified_gctx(verified, destination),
            )
        self.assertFalse(destination.exists())

    def test_destination_parent_ownership_mismatch_is_rejected(self) -> None:
        compressed = self.root / "owner_check.gctx.gz"
        with gzip.open(compressed, "wb") as handle:
            handle.write(b"small fixture")
        verified = _minimal_verified_matrix(compressed)
        real_uid = os.geteuid()
        with (
            mock.patch.object(source_module, "_assert_owned_not_shared_writable", return_value=None),
            mock.patch.object(gctx_module.os, "geteuid", return_value=real_uid + 1),
        ):
            self.assert_safe_error(
                "GCTX_PRIVATE_DESTINATION_PARENT_NOT_PRIVATE",
                lambda: _decompress_synthetic_verified_gctx(
                    verified,
                    self.root / "owner_mismatch.gctx",
                ),
            )

    @unittest.skipUnless(hasattr(os, "symlink"), "symlink support required")
    def test_decompression_rejects_symlink_destination(self) -> None:
        raw = self.root / "real.gctx.gz"
        with gzip.open(raw, "wb") as handle:
            handle.write(b"not-empty")
        verified = _minimal_verified_matrix(raw)
        destination_target = self.root / "target.gctx"
        destination_target.write_bytes(b"target")
        destination_alias = self.root / "destination.gctx"
        destination_alias.symlink_to(destination_target)
        self.assert_safe_error(
            "GCTX_PRIVATE_DESTINATION_EXISTS",
            lambda: _decompress_synthetic_verified_gctx(
                verified,
                destination_alias,
            ),
        )


if __name__ == "__main__":
    unittest.main()
