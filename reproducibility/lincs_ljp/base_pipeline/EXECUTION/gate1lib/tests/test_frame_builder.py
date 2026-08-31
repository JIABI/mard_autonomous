from __future__ import annotations

import dataclasses
import gzip
import hashlib
import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import MappingProxyType
from unittest import mock

import h5py
import numpy as np

from gate1lib import frame_builder as frame_module
from gate1lib.frame_builder import (
    OFFICIAL_COMPONENT_COUNT,
    OFFICIAL_EXCLUDED_CANDIDATE_INVENTORY_DIRECT_ID_COUNT,
    OFFICIAL_EXCLUDED_PRIMARY_OVERLAP_COMPONENT_COUNT,
    OFFICIAL_EXCLUDED_PRIMARY_OVERLAP_DIRECT_ID_COUNT,
    OFFICIAL_EXCLUDED_SIG_ONLY_DIRECT_ID_COUNT,
    OFFICIAL_EXCLUDED_XZ_WITHOUT_M_COMPONENT_COUNT,
    OFFICIAL_EXCLUDED_XZ_WITHOUT_M_DIRECT_ID_COUNT,
    OFFICIAL_EXCLUDED_XZ_WITHOUT_M_EPISODE_COUNT,
    OFFICIAL_PARTITION_COUNTS,
    OFFICIAL_PRIMARY_COUNT,
    PARTITIONS,
    EndpointObservation,
    PartitionEndpointCapability,
    _FrameExpectations,
    _OFFICIAL_EXPECTATIONS,
    _assign_partitions,
    _build_synthetic_retained_frame,
    _consume_state_value_grant,
    _issue_partition_endpoint_capability,
    _make_partition_endpoint_batch,
    _make_partition_gctx_batch,
    _model_component_bytes,
    assemble_partition_outcome_rows,
    assemble_partition_x_only_rows,
    consume_partition_decision_metadata_access,
    decode_partition_gr_values,
    issue_partition_value_grant,
    read_partition_gr_values,
    read_partition_gctx_values,
    scan_partition_gctx_finiteness,
)
from gate1lib.gctx_reader import COL_ID_PATH, MATRIX_PATH, ROW_ID_PATH, _inspect_gctx
from gate1lib.source_verifier import Gate1SafeError
from EXECUTION import state_machine as state_module
from EXECUTION.state_machine import (
    SafeRunnerError,
    _mint_synthetic_stage_access_capability_for_test,
)


L1000_FIELDS = (
    "sig_id",
    "pert_id",
    "pert_iname",
    "pert_type",
    "cell_id",
    "pert_idose",
    "pert_itime",
    "distil_id",
)
CELL_HEADER = ("cell_id", "cell_type", "base_cell_id")
PERT_HEADER = ("pert_id", "canonical_smiles", "inchi_key", "pert_iname", "pert_type")
GR_HEADER = (
    "CellLine",
    "DrugName",
    "LJPplate",
    "HMSLid",
    "BRDid",
    "Conc",
    "relcellcnt",
    "grvalue",
    "biological_replicate",
)
TARGET_CELLS = ("BT20", "HS578T", "MCF10A", "MCF7", "MDAMB231", "SKBR3")


def _gzip_tsv(header: tuple[str, ...], rows: list[tuple[str, ...]]) -> bytes:
    text = "\t".join(header) + "\n"
    text += "".join("\t".join(row) + "\n" for row in rows)
    return gzip.compress(text.encode("utf-8"), mtime=0)


def _ik(letter: str) -> str:
    return f"{letter * 14}-{letter * 10}-{letter}"


def _pert_row(
    direct_id: str,
    name: str,
    pert_type: str,
    inchikey: str,
    canonical_smiles: str,
    *,
    header: tuple[str, ...] = PERT_HEADER,
) -> tuple[str, ...]:
    values = {
        "pert_id": direct_id,
        "canonical_smiles": canonical_smiles,
        "inchi_key": inchikey,
        "pert_iname": name,
        "pert_type": pert_type,
    }
    return tuple(values[field] for field in header)


def _sig_row(
    direct_id: str,
    name: str,
    dose: str,
    time: str,
    serial: str,
    *,
    batch: str = "LJP005",
    cell: str = "BT20",
    sig_id: str | None = None,
) -> tuple[str, ...]:
    identifier = sig_id or f"{batch}:{direct_id}_{dose}_{time}_{serial}"
    return (
        identifier,
        direct_id,
        name,
        "trt_cp",
        cell,
        f"{dose} um",
        f"{time} h",
        f"DISTIL_{serial}_A|DISTIL_{serial}_B",
    )


def _gr_rows(
    direct_id: str,
    name: str,
    dose: str,
    endpoint_values: tuple[bytes, ...],
    *,
    batch: str = "LJP5",
    cell: str = "BT20",
    hmsl: str = "",
) -> list[tuple[bytes, ...]]:
    rows: list[tuple[bytes, ...]] = []
    for index, endpoint in enumerate(endpoint_values, start=1):
        rows.append(
            (
                cell.encode(),
                name.encode(),
                batch.encode(),
                hmsl.encode(),
                direct_id.encode(),
                dose.encode(),
                b"\xfeSTRUCTURAL_SKIP",
                endpoint,
                f"R{index}".encode(),
            )
        )
    return rows


def _gr_payload(rows: list[tuple[bytes, ...]]) -> bytes:
    output = bytearray(b"Synthetic preamble; not a table row\n")
    output.extend(b"\t".join(value.encode() for value in GR_HEADER) + b"\n")
    for row in rows:
        output.extend(b"\t".join(row) + b"\n")
    return bytes(output)


class Fixture:
    def __init__(
        self,
        *,
        endpoint_by_id: dict[str, tuple[bytes, ...]] | None = None,
        partition_counts: dict[str, int] | None = None,
    ) -> None:
        endpoint_by_id = endpoint_by_id or {}
        self.cell_rows = [(cell, "synthetic", cell) for cell in TARGET_CELLS]
        self.pert_rows = [
            _pert_row("BRD-A", "DrugA", "trt_cp", _ik("A"), "SMILES_A"),
            _pert_row("BRD-B", "DrugB", "trt_cp", _ik("B"), "SMILES_B"),
            _pert_row("BRD-C", "DrugC", "trt_cp", _ik("C"), "SMILES_C"),
            # Q1's invalid full InChIKey excludes the whole Q1/Q2 component.
            _pert_row(
                "BRD-Q1",
                "QualityOne",
                "trt_cp",
                "BAD-INCHIKEY",
                "SMILES_Q_SHARED",
            ),
            _pert_row(
                "BRD-Q2", "QualityTwo", "trt_cp", _ik("Q"), "SMILES_Q_SHARED"
            ),
            # The frozen prior seed on P1 excludes the whole P1/P2 component.
            _pert_row(
                "BRD-P1", "PriorDrug", "trt_cp", _ik("P"), "SMILES_P_SHARED"
            ),
            _pert_row(
                "BRD-P2", "PriorPeer", "trt_cp", _ik("R"), "SMILES_P_SHARED"
            ),
        ]
        episodes = [
            ("BRD-A", "DrugA", "1"),
            ("BRD-B", "DrugB", "2"),
            ("BRD-C", "DrugC", "3"),
            ("BRD-A", "DrugA", "4"),  # known X/Z-without-GR episode
            ("BRD-Q1", "QualityOne", "6"),
            ("BRD-Q2", "QualityTwo", "7"),
            ("BRD-P1", "PriorDrug", "5"),
            ("BRD-P2", "PriorPeer", "8"),
        ]
        self.sig_rows: list[tuple[str, ...]] = []
        serial = 0
        for direct_id, name, dose in episodes:
            for time in ("3", "24"):
                serial += 1
                self.sig_rows.append(_sig_row(direct_id, name, dose, time, str(serial)))
        self.gr_rows: list[tuple[bytes, ...]] = []
        for direct_id, name, dose in episodes:
            if direct_id == "BRD-A" and dose == "4":
                continue
            values = endpoint_by_id.get(direct_id, (b"0.1", b"0.2", b"0.3"))
            self.gr_rows.extend(_gr_rows(direct_id, name, dose, values))
        prior_digest = hashlib.sha256(b"BT20|PriorDrug|5").hexdigest()
        counts = partition_counts or {
            "LEARN": 3,
            "CALIBRATION": 0,
            "CERTIFICATION": 0,
            "FINAL_LOCK": 0,
        }
        self.expectations = _FrameExpectations(
            component_count=3,
            primary_count=3,
            excluded_xz_without_m_direct_id_count=1,
            excluded_xz_without_m_component_count=1,
            excluded_xz_without_m_episode_count=1,
            excluded_candidate_inventory_direct_id_count=1,
            excluded_sig_only_direct_id_count=0,
            excluded_primary_overlap_direct_id_count=1,
            excluded_primary_overlap_component_count=1,
            partition_counts=counts,
            batch_count=1,
            cell_count=1,
            batch_cell_count=1,
            prior_exposure_digests=frozenset({prior_digest}),
        )

    def build(self):
        return _build_synthetic_retained_frame(
            sig_raw_gzip=_gzip_tsv(L1000_FIELDS, self.sig_rows),
            pert_raw_gzip=_gzip_tsv(PERT_HEADER, self.pert_rows),
            cell_raw_gzip=_gzip_tsv(CELL_HEADER, self.cell_rows),
            gr_raw=_gr_payload(self.gr_rows),
            l1000_fields=L1000_FIELDS,
            expectations=self.expectations,
        )


def _grant(frame, stage: str, partition: str, timepoint: str):
    stage_capability = _mint_synthetic_stage_access_capability_for_test(stage)
    return issue_partition_value_grant(
        frame,
        stage_capability,
        partition=partition,
        timepoint=timepoint,
    )


def _endpoint_capability(frame, stage: str, partition: str):
    grant = _grant(frame, stage, partition, "M_72H_OUTCOME")
    return _issue_partition_endpoint_capability(frame, grant)


def _write_frame_gctx(
    root: Path,
    frame,
    *,
    nonfinite_signature: str | None = None,
    omit_signature: str | None = None,
    seal_matrix_before_inspect: bool = False,
):
    required_signature_ids = (
        frame.required_signatures.required_x_signature_ids
        + frame.required_signatures.required_z_signature_ids
    )
    signature_ids = tuple(
        item for item in required_signature_ids if item != omit_signature
    )
    gene_path = root / "gene.txt.gz"
    sig_path = root / "sig.txt.gz"
    gene_path.write_bytes(
        gzip.compress(b"pr_gene_id\tpr_is_lm\n1\t1\n2\t1\n", mtime=0)
    )
    sig_rows = ["\t".join(L1000_FIELDS)]
    sig_rows.extend(
        "\t".join((sig_id, "p", "n", "trt_cp", "BT20", "1 um", "3 h", "d"))
        for sig_id in signature_ids
    )
    sig_path.write_bytes(gzip.compress(("\n".join(sig_rows) + "\n").encode(), mtime=0))
    matrix_path = root / "matrix.gctx"
    matrix = np.arange(2 * len(signature_ids), dtype=np.float64).reshape(
        2, len(signature_ids)
    )
    if nonfinite_signature is not None:
        matrix[0, signature_ids.index(nonfinite_signature)] = np.nan
    string_type = h5py.string_dtype(encoding="utf-8")
    with h5py.File(matrix_path, "w") as handle:
        handle.create_dataset(MATRIX_PATH, data=matrix.T)
        handle.create_dataset(
            ROW_ID_PATH,
            data=np.asarray(("1", "2"), dtype=object),
            dtype=string_type,
        )
        handle.create_dataset(
            COL_ID_PATH,
            data=np.asarray(signature_ids, dtype=object),
            dtype=string_type,
        )
    if seal_matrix_before_inspect:
        matrix_path.chmod(0o400)
    return _inspect_gctx(
        matrix_path,
        gene_path,
        sig_path,
        L1000_FIELDS,
        expected_gene_count=2,
        expected_signature_count=len(signature_ids),
        expected_landmark_count=2,
    )


class FrameBuilderTests(unittest.TestCase):
    def assert_code(self, expected: str, call) -> None:
        with self.assertRaises(Gate1SafeError) as caught:
            call()
        self.assertEqual(caught.exception.code, expected)
        self.assertEqual(str(caught.exception), expected)

    def test_pert_exact_field_set_is_order_independent_and_semantic(self) -> None:
        headers = (
            PERT_HEADER,
            ("pert_id", "pert_iname", "pert_type", "inchi_key", "canonical_smiles"),
            ("pert_type", "inchi_key", "pert_id", "canonical_smiles", "pert_iname"),
        )
        for header in headers:
            with self.subTest(header=header):
                rows = [
                    _pert_row(
                        "BRD-A",
                        "DrugA",
                        "trt_cp",
                        _ik("A"),
                        "SMILES_A",
                        header=header,
                    ),
                    _pert_row(
                        "BRD-CONTROL",
                        "Control",
                        "ctl_vehicle",
                        _ik("C"),
                        "SMILES_CONTROL",
                        header=header,
                    ),
                ]
                parsed = frame_module._parse_pert(_gzip_tsv(header, rows))
                self.assertEqual(parsed.official_ids, frozenset({"BRD-A"}))
                self.assertEqual(
                    parsed.name_to_ids, {"DrugA": frozenset({"BRD-A"})}
                )
                self.assertEqual(
                    parsed.inchikeys, {"BRD-A": frozenset({_ik("A")})}
                )
                self.assertEqual(
                    parsed.smiles, {"BRD-A": frozenset({"SMILES_A"})}
                )
                self.assertEqual(parsed.invalid_inchikey_ids, frozenset())
                self.assertEqual(parsed.invalid_smiles_ids, frozenset())

    def test_pert_missing_extra_and_duplicate_fields_fail_closed(self) -> None:
        missing = PERT_HEADER[:-1]
        missing_row = _pert_row(
            "BRD-A", "DrugA", "trt_cp", _ik("A"), "SMILES_A", header=missing
        )
        self.assert_code(
            "PERT_METADATA_HEADER_INVALID",
            lambda: frame_module._parse_pert(_gzip_tsv(missing, [missing_row])),
        )

        extra = PERT_HEADER + ("unexpected",)
        extra_row = _pert_row(
            "BRD-A", "DrugA", "trt_cp", _ik("A"), "SMILES_A"
        ) + ("unexpected-value",)
        self.assert_code(
            "PERT_METADATA_HEADER_INVALID",
            lambda: frame_module._parse_pert(_gzip_tsv(extra, [extra_row])),
        )

        duplicate = (
            "pert_id",
            "canonical_smiles",
            "inchi_key",
            "pert_iname",
            "pert_id",
        )
        duplicate_row = _pert_row(
            "BRD-A", "DrugA", "trt_cp", _ik("A"), "SMILES_A", header=duplicate
        )
        self.assert_code(
            "PERT_METADATA_INVALID",
            lambda: frame_module._parse_pert(_gzip_tsv(duplicate, [duplicate_row])),
        )

    def test_structural_build_is_private_exact_and_excludes_whole_q_and_p_components(
        self,
    ) -> None:
        frame = Fixture().build()
        summary = frame.private_internal_summary()
        self.assertEqual(summary["singleton_component_count"], 3)
        self.assertEqual(summary["primary_episode_count"], 3)
        self.assertEqual(
            summary["excluded_xz_without_m"],
            {
                "role": "DESCRIPTIVE_OUT_OF_ESTIMAND_LIMITATION",
                "direct_ids": 1,
                "components": 1,
                "episodes": 1,
                "overlap_with_primary_direct_ids": 1,
                "overlap_with_primary_components": 1,
                "cross_source_candidate_inventory_direct_ids": 1,
                "signature_only_direct_ids": 0,
                "identifiers_returned": False,
                "partitioned": False,
                "action_authorized": False,
                "registry_authorized": False,
                "sensitivity_authorized": False,
            },
        )
        self.assertEqual(summary["batch_count"], 1)
        self.assertEqual(summary["cell_count"], 1)
        self.assertEqual(summary["batch_cell_group_count"], 1)
        self.assertEqual(
            summary["partition_component_counts"],
            {
                "LEARN": 3,
                "CALIBRATION": 0,
                "CERTIFICATION": 0,
                "FINAL_LOCK": 0,
            },
        )
        self.assertIsNone(frame.plan_binding)
        self.assertEqual(len(frame.required_signatures.required_x_signature_ids), 3)
        self.assertEqual(len(frame.required_signatures.required_z_signature_ids), 3)
        retained_ids = {record.key.direct_id for record in frame.records.values()}
        self.assertEqual(retained_ids, {"BRD-A", "BRD-B", "BRD-C"})
        self.assertNotIn("BRD-A", repr(frame))
        self.assertNotIn("DISTIL", repr(frame.required_signatures))
        self.assertEqual(
            {record.key.dose_um for record in frame.records.values()},
            {"1", "2", "3"},
        )
        custody = summary["structural_custody"]
        self.assertTrue(custody["metadata_fields_indexed"])
        self.assertTrue(custody["episode_membership_reduction"])
        self.assertFalse(custody["endpoint_tokens_decoded"])
        self.assertFalse(custody["relcellcnt_tokens_decoded"])
        self.assertFalse(custody["endpoint_reduction_executed"])
        self.assertFalse(custody["forbidden_fields_indexed_or_decoded"])
        self.assertFalse(custody["endpoint_byte_ranges_captured_for_stage_gating"])
        self.assertFalse(custody["endpoint_field_located_structurally"])
        self.assertTrue(custody["whole_row_byte_ranges_captured_for_stage_gating"])

    def test_non_utf8_endpoint_and_relcellcnt_are_not_decoded_structurally(
        self,
    ) -> None:
        fixture = Fixture(endpoint_by_id={"BRD-A": (b"\xff", b"0.2", b"0.3")})
        frame = fixture.build()
        capability = _endpoint_capability(frame, "DEVELOPMENT", "LEARN")
        self.assert_code(
            "STOP_DEVELOPMENT_M_FRAME_DRIFT",
            lambda: decode_partition_gr_values(frame, capability),
        )

    def test_development_decoder_exact_three_finite_mean_and_clip(self) -> None:
        fixture = Fixture(
            endpoint_by_id={
                "BRD-A": (b"2", b"2", b"2"),
                "BRD-B": (b"-2", b"-2", b"-2"),
                "BRD-C": (b"0.1", b"0.2", b"0.3"),
            }
        )
        frame = fixture.build()
        capability = _endpoint_capability(frame, "DEVELOPMENT", "LEARN")
        batch = decode_partition_gr_values(frame, capability)
        self.assertEqual(batch.decoded_episode_count, 3)
        self.assertEqual(batch.unevaluable_episode_count, 0)
        observed = {
            frame.records[key].key.direct_id: value
            for key, value in batch.observations.items()
        }
        self.assertEqual(observed["BRD-A"].m_star, 1.0)
        self.assertEqual(observed["BRD-B"].m_star, -1.0)
        self.assertAlmostEqual(observed["BRD-C"].m_star, 0.2)
        self.assertNotIn("BRD-A", repr(batch))

    def test_public_gr_wrapper_keeps_endpoint_capability_internal(self) -> None:
        frame = Fixture().build()
        grant = _grant(frame, "DEVELOPMENT", "LEARN", "M_72H_OUTCOME")
        with mock.patch.object(
            frame_module,
            "decode_partition_gr_values",
            wraps=frame_module.decode_partition_gr_values,
        ) as decoder:
            batch = read_partition_gr_values(frame, grant)
        self.assertEqual(batch.decoded_episode_count, 3)
        self.assertEqual(decoder.call_count, 1)
        endpoint = decoder.call_args.args[1]
        self.assertIsInstance(endpoint, PartitionEndpointCapability)
        self.assertTrue(endpoint._consumed)
        import gate1lib

        self.assertFalse(hasattr(gate1lib, "PartitionEndpointCapability"))
        self.assertFalse(hasattr(gate1lib, "decode_partition_gr_values"))

    def test_public_gr_wrapper_overflow_stops_development_but_maps_evaluation_e0(
        self,
    ) -> None:
        development = Fixture(
            endpoint_by_id={"BRD-A": (b"1e308", b"1e308", b"1e308")}
        ).build()
        development_grant = _grant(
            development, "DEVELOPMENT", "LEARN", "M_72H_OUTCOME"
        )
        self.assert_code(
            "STOP_DEVELOPMENT_M_FRAME_DRIFT",
            lambda: read_partition_gr_values(development, development_grant),
        )

        evaluation = Fixture(
            endpoint_by_id={"BRD-A": (b"1e308", b"1e308", b"1e308")},
            partition_counts={
                "LEARN": 0,
                "CALIBRATION": 0,
                "CERTIFICATION": 3,
                "FINAL_LOCK": 0,
            },
        ).build()
        evaluation_grant = _grant(
            evaluation,
            "CERTIFICATION",
            "CERTIFICATION",
            "M_72H_OUTCOME",
        )
        batch = read_partition_gr_values(evaluation, evaluation_grant)
        observation = next(
            value
            for episode, value in batch.observations.items()
            if evaluation.records[episode].key.direct_id == "BRD-A"
        )
        self.assertFalse(observation.m_is_finite_valid)
        self.assertIsNone(observation.m_star)

    def test_evaluation_invalid_value_becomes_e0_without_global_stop(self) -> None:
        fixture = Fixture(
            endpoint_by_id={"BRD-A": (b"nan", b"0.2", b"0.3")},
            partition_counts={
                "LEARN": 0,
                "CALIBRATION": 0,
                "CERTIFICATION": 3,
                "FINAL_LOCK": 0,
            },
        )
        frame = fixture.build()
        capability = _endpoint_capability(
            frame, "CERTIFICATION", "CERTIFICATION"
        )
        batch = decode_partition_gr_values(frame, capability)
        observed = {
            frame.records[key].key.direct_id: value
            for key, value in batch.observations.items()
        }
        self.assertFalse(observed["BRD-A"].m_is_finite_valid)
        self.assertIsNone(observed["BRD-A"].m_star)
        self.assertEqual(batch.unevaluable_episode_count, 1)

    def test_evaluation_overflow_becomes_e0_and_capability_is_one_use(self) -> None:
        fixture = Fixture(
            endpoint_by_id={"BRD-A": (b"1e308", b"1e308", b"1e308")},
            partition_counts={
                "LEARN": 0,
                "CALIBRATION": 0,
                "CERTIFICATION": 3,
                "FINAL_LOCK": 0,
            },
        )
        frame = fixture.build()
        capability = _endpoint_capability(
            frame, "CERTIFICATION", "CERTIFICATION"
        )
        batch = decode_partition_gr_values(frame, capability)
        observed = {
            frame.records[key].key.direct_id: value
            for key, value in batch.observations.items()
        }
        self.assertFalse(observed["BRD-A"].m_is_finite_valid)
        self.assertIsNone(observed["BRD-A"].m_star)
        self.assert_code(
            "PARTITION_ENDPOINT_CAPABILITY_REPLAYED",
            lambda: decode_partition_gr_values(frame, capability),
        )
        self.assert_code(
            "PARTITION_ENDPOINT_CAPABILITY_INVALID",
            lambda: setattr(capability, "_consumed", False),
        )

    def test_structural_parser_never_locates_endpoint_field(self) -> None:
        with mock.patch.object(
            frame_module,
            "_stage_gr_endpoint_span",
            side_effect=AssertionError("endpoint span touched structurally"),
        ):
            frame = Fixture().build()
        self.assertEqual(frame.private_internal_summary()["primary_episode_count"], 3)

    def test_gctx_structural_api_returns_counts_only(self) -> None:
        frame = Fixture().build()
        with tempfile.TemporaryDirectory() as directory:
            structure = _write_frame_gctx(Path(directory).resolve(strict=True), frame)
            grant = _grant(frame, "STRUCTURAL", "LEARN", "X_3H_STRUCTURE")
            scan = scan_partition_gctx_finiteness(structure, frame, grant)
        self.assertEqual(scan.status, "PASS")
        self.assertEqual(scan.signature_count, 3)
        self.assertEqual(scan.finite_signature_count, 3)
        self.assertFalse(
            any(isinstance(value, np.ndarray) for value in vars(scan).values())
        )

    def test_confirmatory_z_structural_scan_is_status_only_and_nonfinite_fails(
        self,
    ) -> None:
        frame = Fixture(
            partition_counts={
                "LEARN": 0,
                "CALIBRATION": 0,
                "CERTIFICATION": 3,
                "FINAL_LOCK": 0,
            }
        ).build()
        z_signature = frame.required_signatures.required_z_signature_ids[0]
        with tempfile.TemporaryDirectory() as directory:
            structure = _write_frame_gctx(
                Path(directory).resolve(strict=True),
                frame,
                nonfinite_signature=z_signature,
            )
            grant = _grant(
                frame, "STRUCTURAL", "CERTIFICATION", "Z_24H_STRUCTURE"
            )
            scan = scan_partition_gctx_finiteness(structure, frame, grant)
        self.assertEqual(scan.status, "FAIL_NONFINITE")
        self.assertEqual(scan.signature_count, 3)
        self.assertEqual(scan.finite_signature_count, 2)
        self.assertGreater(scan.nonfinite_value_count, 0)
        self.assertFalse(
            any(isinstance(value, np.ndarray) for value in vars(scan).values())
        )

    def test_missing_confirmatory_z_signature_fails_structural_scan(self) -> None:
        frame = Fixture(
            partition_counts={
                "LEARN": 0,
                "CALIBRATION": 0,
                "CERTIFICATION": 0,
                "FINAL_LOCK": 3,
            }
        ).build()
        missing = frame.required_signatures.required_z_signature_ids[0]
        with tempfile.TemporaryDirectory() as directory:
            structure = _write_frame_gctx(
                Path(directory).resolve(strict=True),
                frame,
                omit_signature=missing,
            )
            grant = _grant(
                frame, "STRUCTURAL", "FINAL_LOCK", "Z_24H_STRUCTURE"
            )
            self.assert_code(
                "GCTX_SIGNATURE_REQUEST_MISSING",
                lambda: scan_partition_gctx_finiteness(structure, frame, grant),
            )

    def test_gctx_partition_read_uses_exact_frame_set_and_rejects_shrink(self) -> None:
        frame = Fixture().build()
        with tempfile.TemporaryDirectory() as directory:
            structure = _write_frame_gctx(Path(directory).resolve(strict=True), frame)
            grant = _grant(frame, "DEVELOPMENT", "LEARN", "X_3H_OUTCOME")
            batch = read_partition_gctx_values(structure, frame, grant)
            primary = tuple(
                sorted(
                    episode
                    for episode, record in frame.records.items()
                    if record.partition == "LEARN"
                )
            )
            self.assertEqual(batch.episode_bytes, primary)
            self.assertEqual(batch.matrix.shape, (3, 2))
            self.assertFalse(batch.matrix.flags.writeable)

            x_mapping = dict(frame.required_signatures.x_by_episode)
            x_mapping.pop(next(iter(x_mapping)))
            object.__setattr__(
                frame.required_signatures,
                "x_by_episode",
                MappingProxyType(x_mapping),
            )
            second = _grant(frame, "DEVELOPMENT", "LEARN", "Z_24H_OUTCOME")
            self.assert_code(
                "PRIVATE_RETAINED_FRAME_SIGNATURE_FRAME_MISMATCH",
                lambda: read_partition_gctx_values(structure, frame, second),
            )

    def test_support_x_and_confirmatory_z_read_primary_only(self) -> None:
        frame = Fixture(
            partition_counts={
                "LEARN": 0,
                "CALIBRATION": 0,
                "CERTIFICATION": 3,
                "FINAL_LOCK": 0,
            }
        ).build()
        with tempfile.TemporaryDirectory() as directory:
            structure = _write_frame_gctx(Path(directory).resolve(strict=True), frame)
            support = read_partition_gctx_values(
                structure,
                frame,
                _grant(frame, "SUPPORT", "CERTIFICATION", "X_3H_DECISION"),
            )
            outcome = read_partition_gctx_values(
                structure,
                frame,
                _grant(frame, "CERTIFICATION", "CERTIFICATION", "Z_24H_OUTCOME"),
            )
        primary = {
            episode
            for episode, record in frame.records.items()
            if record.partition == "CERTIFICATION"
        }
        self.assertEqual(set(support.episode_bytes), primary)
        self.assertEqual(set(outcome.episode_bytes), primary)

    def test_read_only_gctx_identity_survives_artifact_seal_and_later_stages(
        self,
    ) -> None:
        frame = Fixture(
            partition_counts={
                "LEARN": 0,
                "CALIBRATION": 0,
                "CERTIFICATION": 3,
                "FINAL_LOCK": 0,
            }
        ).build()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve(strict=True)
            structure = _write_frame_gctx(
                root,
                frame,
                seal_matrix_before_inspect=True,
            )
            before = structure.file_identity
            real_chmod = os.chmod
            calls: list[Path] = []

            def recording_chmod(path, mode):
                calls.append(Path(path))
                return real_chmod(path, mode)

            with mock.patch.object(os, "chmod", side_effect=recording_chmod):
                state_module._seal_artifact_tree(root)
            self.assertEqual(structure.file_identity, before)
            self.assertNotIn(structure.path, calls)
            support = read_partition_gctx_values(
                structure,
                frame,
                _grant(frame, "SUPPORT", "CERTIFICATION", "X_3H_DECISION"),
            )
            certification = read_partition_gctx_values(
                structure,
                frame,
                _grant(
                    frame,
                    "CERTIFICATION",
                    "CERTIFICATION",
                    "Z_24H_OUTCOME",
                ),
            )
            self.assertEqual(len(support.episode_bytes), 3)
            self.assertEqual(len(certification.episode_bytes), 3)
            real_chmod(root, 0o700)
            for child in root.iterdir():
                real_chmod(child, 0o600)

    def test_public_row_adapters_exactly_join_sealed_primary_frame(
        self,
    ) -> None:
        frame = Fixture().build()
        primary = tuple(
            sorted(
                episode
                for episode, record in frame.records.items()
                if record.partition == "LEARN"
            )
        )
        x = _make_partition_gctx_batch(
            partition="LEARN",
            timepoint="X_3H_OUTCOME",
            episode_bytes=primary,
            matrix=np.zeros((len(primary), 978), dtype=np.float64),
            frame_sha256=frame.retained_frame_sha256,
            source_sha256=frame.source_manifest_sha256,
        )
        z = _make_partition_gctx_batch(
            partition="LEARN",
            timepoint="Z_24H_OUTCOME",
            episode_bytes=primary,
            matrix=np.ones((len(primary), 978), dtype=np.float64),
            frame_sha256=frame.retained_frame_sha256,
            source_sha256=frame.source_manifest_sha256,
        )
        observations = MappingProxyType(
            {episode: EndpointObservation(True, 0.25) for episode in primary}
        )
        endpoints = _make_partition_endpoint_batch(
            partition="LEARN",
            stage="DEVELOPMENT",
            observations=observations,
            decoded_episode_count=len(primary),
            unevaluable_episode_count=0,
            frame_sha256=frame.retained_frame_sha256,
            source_sha256=frame.source_manifest_sha256,
        )
        rows = assemble_partition_outcome_rows(
            frame,
            x,
            z,
            endpoints,
            partition="LEARN",
        )
        self.assertEqual(tuple(row.episode_bytes for row in rows), primary)
        self.assertTrue(all(row.z is not None and row.m_raw == 0.25 for row in rows))
        self.assertTrue(
            all(not row.x.flags.writeable and not row.z.flags.writeable for row in rows)
        )

        support_x = _make_partition_gctx_batch(
            partition="LEARN",
            timepoint="X_3H_OUTCOME",
            episode_bytes=primary,
            matrix=np.zeros((len(primary), 978), dtype=np.float64),
            frame_sha256=frame.retained_frame_sha256,
            source_sha256=frame.source_manifest_sha256,
        )
        x_only_rows = assemble_partition_x_only_rows(
            frame,
            support_x,
            partition="LEARN",
        )
        self.assertEqual(tuple(row.episode_bytes for row in x_only_rows), primary)

    def test_public_row_adapter_rejects_z_and_endpoint_mismatch(self) -> None:
        frame = Fixture().build()
        primary = tuple(
            sorted(
                episode
                for episode, record in frame.records.items()
                if record.partition == "LEARN"
            )
        )
        x = _make_partition_gctx_batch(
            partition="LEARN",
            timepoint="X_3H_OUTCOME",
            episode_bytes=primary,
            matrix=np.zeros((len(primary), 978), dtype=np.float64),
            frame_sha256=frame.retained_frame_sha256,
            source_sha256=frame.source_manifest_sha256,
        )
        incomplete_z = _make_partition_gctx_batch(
            partition="LEARN",
            timepoint="Z_24H_OUTCOME",
            episode_bytes=primary[:-1],
            matrix=np.ones((len(primary) - 1, 978), dtype=np.float64),
            frame_sha256=frame.retained_frame_sha256,
            source_sha256=frame.source_manifest_sha256,
        )
        endpoints = _make_partition_endpoint_batch(
            partition="LEARN",
            stage="DEVELOPMENT",
            observations=MappingProxyType(
                {episode: EndpointObservation(True, 0.25) for episode in primary}
            ),
            decoded_episode_count=len(primary),
            unevaluable_episode_count=0,
            frame_sha256=frame.retained_frame_sha256,
            source_sha256=frame.source_manifest_sha256,
        )
        self.assert_code(
            "PARTITION_MODEL_NUMERIC_BATCH_INVALID",
            lambda: assemble_partition_outcome_rows(
                frame,
                x,
                incomplete_z,
                endpoints,
                partition="LEARN",
            ),
        )
        invalid = dict(endpoints.observations)
        invalid[primary[0]] = EndpointObservation(False, None)
        bad_endpoints = _make_partition_endpoint_batch(
            partition="LEARN",
            stage="DEVELOPMENT",
            observations=MappingProxyType(invalid),
            decoded_episode_count=len(primary),
            unevaluable_episode_count=1,
            frame_sha256=frame.retained_frame_sha256,
            source_sha256=frame.source_manifest_sha256,
        )
        self.assert_code(
            "STOP_DEVELOPMENT_M_FRAME_DRIFT",
            lambda: assemble_partition_outcome_rows(
                frame,
                x,
                _make_partition_gctx_batch(
                    partition="LEARN",
                    timepoint="Z_24H_OUTCOME",
                    episode_bytes=primary,
                    matrix=np.ones((len(primary), 978), dtype=np.float64),
                    frame_sha256=frame.retained_frame_sha256,
                    source_sha256=frame.source_manifest_sha256,
                ),
                bad_endpoints,
                partition="LEARN",
            ),
        )

    def test_sealed_batches_reject_cross_episode_value_rebinding(self) -> None:
        frame = Fixture().build()
        primary = tuple(
            sorted(
                episode
                for episode, record in frame.records.items()
                if record.partition == "LEARN"
            )
        )
        matrix = np.arange(len(primary) * 978, dtype=np.float64).reshape(
            len(primary), 978
        )
        batch = _make_partition_gctx_batch(
            partition="LEARN",
            timepoint="X_3H_OUTCOME",
            episode_bytes=primary,
            matrix=matrix,
            frame_sha256=frame.retained_frame_sha256,
            source_sha256=frame.source_manifest_sha256,
        )
        swapped = np.array(batch.matrix, copy=True)
        swapped[[0, 1]] = swapped[[1, 0]]
        self.assert_code(
            "PARTITION_GCTX_BATCH_INVALID",
            lambda: dataclasses.replace(batch, matrix=swapped),
        )
        observations = MappingProxyType(
            {
                episode: EndpointObservation(True, float(index) / 10.0)
                for index, episode in enumerate(primary)
            }
        )
        endpoints = _make_partition_endpoint_batch(
            partition="LEARN",
            stage="DEVELOPMENT",
            observations=observations,
            decoded_episode_count=len(primary),
            unevaluable_episode_count=0,
            frame_sha256=frame.retained_frame_sha256,
            source_sha256=frame.source_manifest_sha256,
        )
        rebound = dict(observations)
        rebound[primary[0]], rebound[primary[1]] = (
            rebound[primary[1]],
            rebound[primary[0]],
        )
        self.assert_code(
            "PARTITION_ENDPOINT_BATCH_INVALID",
            lambda: dataclasses.replace(
                endpoints, observations=MappingProxyType(rebound)
            ),
        )

    def test_capability_cannot_be_forged_relabelled_or_cross_bound(self) -> None:
        frame = Fixture().build()
        self.assert_code(
            "PARTITION_ENDPOINT_CAPABILITY_INVALID",
            lambda: PartitionEndpointCapability(
                partition="LEARN",
                stage="DEVELOPMENT",
                frame_sha256=frame.retained_frame_sha256,
                source_sha256=frame.source_manifest_sha256,
            ),
        )
        capability = _endpoint_capability(frame, "DEVELOPMENT", "LEARN")
        self.assert_code(
            "PARTITION_ENDPOINT_CAPABILITY_INVALID",
            lambda: setattr(capability, "_partition", "CALIBRATION"),
        )
        other_fixture = Fixture(endpoint_by_id={"BRD-A": (b"0.4", b"0.5", b"0.6")})
        other_frame = other_fixture.build()
        self.assert_code(
            "PARTITION_ENDPOINT_CAPABILITY_FRAME_MISMATCH",
            lambda: decode_partition_gr_values(other_frame, capability),
        )

    def test_cert_and_final_require_real_stage_grant(self) -> None:
        frame = Fixture().build()
        self.assert_code(
            "STAGE_ACCESS_FORBIDDEN",
            lambda: _grant(
                frame,
                "CERTIFICATION",
                "FINAL_LOCK",
                "M_72H_OUTCOME",
            ),
        )
        certification_grant = _grant(
            frame,
            "CERTIFICATION",
            "CERTIFICATION",
            "M_72H_OUTCOME",
        )
        self.assert_code(
            "STAGE_VALUE_GRANT_BINDING_MISMATCH",
            lambda: _consume_state_value_grant(
                frame,
                certification_grant,
                partition="FINAL_LOCK",
                timepoint="M_72H_OUTCOME",
            ),
        )
        self.assert_code(
            "STAGE_VALUE_GRANT_REPLAYED",
            lambda: _issue_partition_endpoint_capability(
                frame,
                certification_grant,
            ),
        )
        with self.assertRaises(SafeRunnerError) as caught:
            setattr(certification_grant, "_consumed", False)
        self.assertEqual(caught.exception.code, "STAGE_VALUE_GRANT_INVALID")

    def test_access_receipt_records_grant_only_after_successful_consumption(self) -> None:
        frame = Fixture().build()
        stage_capability = _mint_synthetic_stage_access_capability_for_test(
            "DEVELOPMENT"
        )
        grant = issue_partition_value_grant(
            frame,
            stage_capability,
            partition="LEARN",
            timepoint="M_72H_OUTCOME",
        )
        self.assertEqual(stage_capability._receipt()["accessed"], [])
        endpoint = _issue_partition_endpoint_capability(frame, grant)
        self.assertEqual(
            stage_capability._receipt()["accessed"],
            [{"partition": "LEARN", "timepoint": "M_72H_OUTCOME"}],
        )
        decode_partition_gr_values(frame, endpoint)

    def test_support_decision_metadata_requires_consumed_grant(self) -> None:
        frame = Fixture(
            partition_counts={
                "LEARN": 0,
                "CALIBRATION": 0,
                "CERTIFICATION": 3,
                "FINAL_LOCK": 0,
            }
        ).build()
        stage_capability = _mint_synthetic_stage_access_capability_for_test("SUPPORT")
        grant = issue_partition_value_grant(
            frame,
            stage_capability,
            partition="CERTIFICATION",
            timepoint="DECISION_METADATA",
        )
        self.assertEqual(stage_capability._receipt()["accessed"], [])
        consume_partition_decision_metadata_access(frame, grant)
        self.assertEqual(
            stage_capability._receipt()["accessed"],
            [{"partition": "CERTIFICATION", "timepoint": "DECISION_METADATA"}],
        )

    def test_duplicate_l1000_episode_time_is_rejected(self) -> None:
        fixture = Fixture()
        first = fixture.sig_rows[0]
        fixture.sig_rows.append(("LJP005:DUPLICATE_EPISODE",) + first[1:])
        self.assert_code("L1000_EPISODE_TIME_NOT_UNIQUE", fixture.build)

    def test_duplicate_and_missing_gr_replicate_membership_are_rejected(self) -> None:
        duplicate = Fixture()
        duplicate.gr_rows.append(duplicate.gr_rows[0])
        self.assert_code("GR_DUPLICATE_REPLICATE_MEMBERSHIP", duplicate.build)

        missing = Fixture()
        missing.gr_rows = [
            row
            for row in missing.gr_rows
            if not (row[4] == b"BRD-A" and row[8] == b"R3")
        ]
        self.assert_code("PRIMARY_GR_REPLICATE_MEMBERSHIP_INVALID", missing.build)

    def test_fake_identity_is_rejected_without_name_fallback(self) -> None:
        fixture = Fixture()
        row = list(fixture.sig_rows[0])
        row[1] = "BRD-FAKE"
        fixture.sig_rows[0] = tuple(row)
        self.assert_code("SIG_DIRECT_ID_NOT_OFFICIAL", fixture.build)

    def test_nonpositive_primary_dose_is_rejected(self) -> None:
        with self.subTest(frame="primary"):
            fixture = Fixture()
            rewritten = []
            for row in fixture.sig_rows:
                if row[1] == "BRD-A" and row[5] == "1 um":
                    row = row[:5] + ("0 um",) + row[6:]
                rewritten.append(row)
            fixture.sig_rows = rewritten
            fixture.gr_rows = [
                row[:5]
                + ((b"0" if row[4] == b"BRD-A" and row[5] == b"1" else row[5]),)
                + row[6:]
                for row in fixture.gr_rows
            ]
            self.assert_code("NONPOSITIVE_DOSE", fixture.build)

    def test_missing_l1000_episode_time_mapping_fails_reconciliation(self) -> None:
        fixture = Fixture()
        fixture.sig_rows = [
            row
            for row in fixture.sig_rows
            if not (row[1] == "BRD-B" and row[6] == "24 h")
        ]
        self.assert_code("RETAINED_EPISODE_COUNT_MISMATCH", fixture.build)

    def test_candidate_without_complete_xz_episode_does_not_enter_frame(self) -> None:
        fixture = Fixture()
        fixture.pert_rows.append(
            _pert_row("BRD-D", "DrugD", "trt_cp", _ik("D"), "SMILES_D")
        )
        fixture.sig_rows.append(_sig_row("BRD-D", "DrugD", "9", "3", "D_ONLY_X"))
        fixture.gr_rows.extend(_gr_rows("BRD-D", "DrugD", "9", (b"1", b"2", b"3")))

        frame = fixture.build()
        self.assertEqual(frame.private_internal_summary()["singleton_component_count"], 3)
        self.assertEqual(frame.private_internal_summary()["primary_episode_count"], 3)
        self.assertEqual(
            frame.private_internal_summary()["excluded_xz_without_m"]["episodes"],
            1,
        )
        self.assertNotIn(
            "BRD-D", {record.key.direct_id for record in frame.records.values()}
        )

    def test_q_and_p_component_reentry_or_missing_seed_fail_closed(self) -> None:
        missing_prior = Fixture()
        missing_prior.sig_rows = [
            row for row in missing_prior.sig_rows if row[1] != "BRD-P1"
        ]
        self.assert_code("PRIOR_EXPOSURE_SET_NOT_FULLY_RESOLVED", missing_prior.build)

        broken_q_link = Fixture()
        row = list(broken_q_link.pert_rows[4])
        row[PERT_HEADER.index("canonical_smiles")] = "SMILES_Q2_NOT_SHARED"
        broken_q_link.pert_rows[4] = tuple(row)
        self.assert_code("RETAINED_EPISODE_COUNT_MISMATCH", broken_q_link.build)

    def test_build_is_deterministic_and_model_byte_adapter_matches_validator(
        self,
    ) -> None:
        first = Fixture().build()
        second = Fixture().build()
        self.assertEqual(first.retained_frame_sha256, second.retained_frame_sha256)
        self.assertEqual(
            first.singleton_component_set_sha256, second.singleton_component_set_sha256
        )
        self.assertEqual(
            first.primary_episode_set_sha256, second.primary_episode_set_sha256
        )
        self.assertEqual(
            first.required_signatures.plan_sha256,
            second.required_signatures.plan_sha256,
        )
        self.assertEqual(first.partition_components, second.partition_components)

        runner_root = Path(__file__).resolve().parents[3]
        validator_candidates = (
            runner_root / "MODEL_CONTRACT" / "validate_contract.py",
            runner_root.parent
            / "lincs_ljp_gate1_design_freeze_20260818"
            / "MODEL_CONTRACT"
            / "validate_contract.py",
        )
        validator_path = next(path for path in validator_candidates if path.is_file())
        spec = importlib.util.spec_from_file_location(
            "gate1_model_validator_for_test", validator_path
        )
        self.assertIsNotNone(spec)
        self.assertIsNotNone(spec.loader)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        official_ids = {
            value.encode()
            for members in first.component_members.values()
            for value in members
        }
        for component_bytes, members in first.component_members.items():
            self.assertEqual(
                component_bytes,
                module.encode_component(
                    [member.encode() for member in members], official_ids
                ),
            )
        for episode_bytes, record in first.records.items():
            members = first.component_members[record.component_bytes]
            self.assertEqual(
                episode_bytes,
                module.encode_episode(
                    [member.encode() for member in members],
                    record.key.batch.encode(),
                    record.key.cell.encode(),
                    record.key.direct_id.encode(),
                    record.key.dose_um.encode(),
                    official_ids,
                    {cell.encode() for cell in TARGET_CELLS},
                ),
            )

        synthetic_ids = {f"BRD-{index:03d}" for index in range(105)}
        synthetic_components = [
            _model_component_bytes([direct_id], synthetic_ids)
            for direct_id in synthetic_ids
        ]
        ours = _assign_partitions(synthetic_components, _OFFICIAL_EXPECTATIONS)
        reference = module.assign_partitions(
            [[direct_id.encode()] for direct_id in synthetic_ids],
            {direct_id.encode() for direct_id in synthetic_ids},
        )
        for partition in PARTITIONS:
            self.assertEqual(
                {
                    component
                    for component, assigned in ours.items()
                    if assigned == partition
                },
                set(reference[partition]),
            )

    def test_production_scale_constants_are_not_relaxed_by_test_seam(self) -> None:
        self.assertEqual(OFFICIAL_COMPONENT_COUNT, 105)
        self.assertEqual(OFFICIAL_PRIMARY_COUNT, 4_049)
        self.assertEqual(OFFICIAL_EXCLUDED_XZ_WITHOUT_M_DIRECT_ID_COUNT, 2)
        self.assertEqual(OFFICIAL_EXCLUDED_XZ_WITHOUT_M_COMPONENT_COUNT, 2)
        self.assertEqual(OFFICIAL_EXCLUDED_XZ_WITHOUT_M_EPISODE_COUNT, 70)
        self.assertEqual(OFFICIAL_EXCLUDED_CANDIDATE_INVENTORY_DIRECT_ID_COUNT, 1)
        self.assertEqual(OFFICIAL_EXCLUDED_SIG_ONLY_DIRECT_ID_COUNT, 1)
        self.assertEqual(OFFICIAL_EXCLUDED_PRIMARY_OVERLAP_DIRECT_ID_COUNT, 0)
        self.assertEqual(OFFICIAL_EXCLUDED_PRIMARY_OVERLAP_COMPONENT_COUNT, 0)
        self.assertEqual(
            dict(OFFICIAL_PARTITION_COUNTS),
            {
                "LEARN": 42,
                "CALIBRATION": 21,
                "CERTIFICATION": 21,
                "FINAL_LOCK": 21,
            },
        )
        self.assertEqual(_OFFICIAL_EXPECTATIONS.component_count, 105)
        self.assertEqual(_OFFICIAL_EXPECTATIONS.primary_count, 4_049)
        self.assertEqual(
            _OFFICIAL_EXPECTATIONS.excluded_xz_without_m_episode_count, 70
        )
        self.assertEqual(sum(_OFFICIAL_EXPECTATIONS.partition_counts.values()), 105)
        self.assertEqual(
            PARTITIONS, ("LEARN", "CALIBRATION", "CERTIFICATION", "FINAL_LOCK")
        )


if __name__ == "__main__":
    unittest.main()
