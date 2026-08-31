from __future__ import annotations

import unittest
import hashlib
import struct

from gate1model.errors import ModelContractError
from gate1model.features import encode_component, encode_episode
from gate1model.modeling import _partition_stamp_synthetic, _predict_x_only_synthetic
from gate1model.policy import (
    ACTION_DOMAIN,
    _generate_x_only_action_map_synthetic,
    _seal_synthetic_action_result,
    _serialize_action_map_bound,
    _threshold_actions,
    generate_x_only_action_map,
)
from gate1model.private_types import PrivateEpisode
from gate1model.statistics import _evaluate_partition_synthetic
from gate1model.support import _preoutcome_support_synthetic

from .helpers import frame_binding, manifest, partition_binding, partition_rows, runtime
from .test_model_calibration import calibrated, learned_models


def evaluation_fixture():
    np = runtime().numpy
    direct_ids = (b"CERT-000", b"CERT-001")
    official = frozenset(direct_ids)
    cells = tuple(f"C{index}".encode() for index in range(6))
    rows = []
    for direct_id in direct_ids:
        component = encode_component((direct_id,), official)
        for batch in (b"LJP005", b"LJP006"):
            for cell in cells:
                episode = encode_episode(
                    batch=batch,
                    cell=cell,
                    direct_id=direct_id,
                    canonical_dose_um=b"1",
                    component_members=frozenset({direct_id}),
                    official_cells=frozenset(cells),
                )
                rows.append(
                    PrivateEpisode(
                        episode,
                        component,
                        batch,
                        cell,
                        1.0,
                        np.asarray([0.0, 0.0]),
                        np.asarray([0.8, -0.4]),
                        0.8,
                        True,
                    )
                )
    actions = {row.episode_bytes: True for row in rows}
    px = {row.episode_bytes: 0.0 for row in rows}
    pxz = {row.episode_bytes: 0.8 for row in rows}
    return rows, actions, px, pxz


def sealed_actions(rows, actions, frame_kind="PRIMARY"):
    return _seal_synthetic_action_result(
        rows,
        actions,
        partition_binding("CERTIFICATION"),
        frame_binding("CERTIFICATION", frame_kind, rows),
        partition="CERTIFICATION",
        frame_kind=frame_kind,
    )


class PolicyAndStatisticsTests(unittest.TestCase):
    def test_x_only_action_generation_tie_and_exact_frame_binding(self) -> None:
        rows = partition_rows()["CERTIFICATION"]
        x_only_rows = [
            PrivateEpisode(
                row.episode_bytes,
                row.component_bytes,
                row.batch,
                row.cell,
                row.dose_um,
                row.x,
                None,
                None,
            )
            for row in rows
        ]
        binding = frame_binding("CERTIFICATION", "PRIMARY", x_only_rows)
        predictions = _predict_x_only_synthetic(
            runtime(),
            learned_models(),
            x_only_rows,
            manifest(),
            partition_binding("CERTIFICATION"),
            binding,
            partition="CERTIFICATION",
            frame_kind="PRIMARY",
        )
        result = _generate_x_only_action_map_synthetic(
            runtime(),
            calibrated(),
            predictions,
            manifest(),
        )
        self.assertTrue(_threshold_actions({b"synthetic": 0.0}, 0.0)[b"synthetic"])
        self.assertTrue(result.artifact.serialized.startswith(ACTION_DOMAIN))
        self.assertEqual(result.artifact.record_count, len(rows))
        with self.assertRaises(ModelContractError):
            generate_x_only_action_map(
                runtime(),
                calibrated(),
                predictions,
                manifest(),
            )

    def test_support_is_component_equal_and_outcome_free(self) -> None:
        rows = partition_rows()["CERTIFICATION"]
        actions = {row.episode_bytes: True for row in rows}
        result = _preoutcome_support_synthetic(
            rows,
            sealed_actions(rows, actions),
            partition_binding("CERTIFICATION"),
            frame_binding("CERTIFICATION", "PRIMARY", rows),
            partition="CERTIFICATION",
            frame_kind="PRIMARY",
            minimum_activated_components=2,
            minimum_activation_fraction=0.9,
            required_groups=4,
            required_batches=2,
            required_cells=2,
        )
        self.assertTrue(result.passed)
        self.assertEqual(result.component_equal_activation_fraction, 1.0)

    def test_action_map_v2_byte_contract_is_exact(self) -> None:
        rows = partition_rows()["FINAL_LOCK"][:2]
        episodes = tuple(sorted(row.episode_bytes for row in rows))
        binding = frame_binding("FINAL_LOCK", "PRIMARY", rows)
        stamp = _partition_stamp_synthetic(
            partition_binding("FINAL_LOCK"),
            partition_rows()["FINAL_LOCK"],
            partition="FINAL_LOCK",
        )
        from gate1model.authority import _verify_synthetic_frame_binding

        frame_stamp = _verify_synthetic_frame_binding(
            binding,
            episodes,
            frame_kind="PRIMARY",
            partition_stamp=stamp,
        )
        actions = {episodes[0]: False, episodes[1]: True}
        artifact = _serialize_action_map_bound(frame_stamp, actions)
        expected = bytearray(ACTION_DOMAIN)
        for label in (frame_stamp.frame_id, frame_stamp.partition.encode("ascii")):
            expected.extend(struct.pack(">I", len(label)))
            expected.extend(label)
        expected.extend(bytes.fromhex(frame_stamp.frame_sha256))
        expected.extend(struct.pack(">I", 2))
        for episode in episodes:
            expected.extend(struct.pack(">I", len(episode)))
            expected.extend(episode)
            expected.extend(b"\x01" if actions[episode] else b"\x00")
        self.assertEqual(artifact.serialized, bytes(expected))
        self.assertEqual(artifact.sha256, hashlib.sha256(expected).hexdigest())

    def test_stage_specific_e0_and_technical_influence(self) -> None:
        rows, actions, px, pxz = evaluation_fixture()
        evaluation = _evaluate_partition_synthetic(
            rows,
            sealed_actions(rows, actions),
            px,
            pxz,
            partition_binding("CERTIFICATION"),
            frame_binding("CERTIFICATION", "PRIMARY", rows),
            partition="CERTIFICATION",
        )
        self.assertTrue(evaluation.technical_pass)
        self.assertAlmostEqual(evaluation.value_mean, 0.78)
        self.assertEqual(evaluation.fdp_mean, 0.0)
        damaged = list(rows)
        source = damaged[0]
        damaged[0] = PrivateEpisode(
            source.episode_bytes,
            source.component_bytes,
            source.batch,
            source.cell,
            source.dose_um,
            source.x,
            None,
            None,
            False,
        )
        damaged_eval = _evaluate_partition_synthetic(
            damaged,
            sealed_actions(damaged, actions),
            px,
            pxz,
            partition_binding("CERTIFICATION"),
            frame_binding("CERTIFICATION", "PRIMARY", damaged),
            partition="CERTIFICATION",
        )
        contribution = next(value for value in damaged_eval.contributions if value.episode_bytes == source.episode_bytes)
        self.assertFalse(contribution.evaluable)
        self.assertEqual(contribution.false_indicator, 1)
        self.assertEqual(contribution.gross_gain, -2.0)
        self.assertEqual(contribution.net_value, -2.02)
        inactive = dict(actions)
        inactive[source.episode_bytes] = False
        inactive_eval = _evaluate_partition_synthetic(
            damaged,
            sealed_actions(damaged, inactive),
            px,
            pxz,
            partition_binding("CERTIFICATION"),
            frame_binding("CERTIFICATION", "PRIMARY", damaged),
            partition="CERTIFICATION",
        )
        contribution = next(value for value in inactive_eval.contributions if value.episode_bytes == source.episode_bytes)
        self.assertEqual(contribution.false_indicator, 0)
        self.assertEqual(contribution.net_value, 0.0)


if __name__ == "__main__":
    unittest.main()
