"""In-memory Remote Lab-shaped transport used only by offline tests.

It mirrors the documented Lab/new_experiment/Protocol/submit/get/download
lifecycle without importing or instantiating the networked official classes.
"""
from __future__ import annotations

import copy
import re

import numpy as np

from opal.remote_lab_offline import common as C
from opal.remote_lab_offline.api_contract import OfflineProtocolBuilder


class OfflineMockProtocol(OfflineProtocolBuilder):
    def __init__(self, lab, chamber_id: str, configuration: str, tag: str):
        super().__init__(chamber_id, configuration, tag)
        self._lab = lab

    def submit(self):
        return self._lab._submit(self.as_record())


class OfflineMockLab:
    """Deterministic mock; it has no endpoint or credential parameters."""

    def __init__(self, seed: int = 7712026):
        self._rng = np.random.default_rng(seed)
        self._experiments: dict[str, dict] = {}
        self.network_calls = 0
        self.physical_measurements = 0

    def new_experiment(
        self, chamber_id: str, config: str, tag: str = "offline-mock"
    ) -> OfflineMockProtocol:
        return OfflineMockProtocol(self, chamber_id, config, tag)

    def _submit(self, record: dict) -> dict:
        experiment_id = f"OFFLINE_MOCK_{len(self._experiments):05d}"
        data = self._execute(record["instructions"])
        experiment = {
            "experiment_id": experiment_id,
            "status": "COMPLETED_OFFLINE_SYNTHETIC",
            "chamber_id": record["chamber_id"],
            "config": record["configuration"],
            "tag": record["tag"],
            "instruction_sha256": record["instruction_sha256"],
            "data": data,
            "network_calls": 0,
            "physical_measurements": 0,
            "formal_evidence_eligible": False,
        }
        self._experiments[experiment_id] = experiment
        return {
            key: value for key, value in experiment.items() if key != "data"
        }

    def _execute(self, instructions: list[str]) -> list[dict]:
        state: dict[str, float] = {}
        rows = []
        measurement_index = 0
        for instruction in instructions:
            fields = instruction.split(",")
            if fields[0] == "SET":
                state[fields[1]] = float(fields[2])
            elif fields[0] == "WAIT":
                continue
            elif fields[0] == "MSR":
                n, delay = int(fields[1]), int(fields[2])
                for _ in range(n):
                    angle = np.deg2rad(state.get("pol_1", 0.0))
                    intensity = (
                        state.get("red", 128.0) / 128.0
                        * np.cos(angle) ** 2
                        + self._rng.normal(0, 0.005)
                    )
                    rows.append({
                        "measurement_index": measurement_index,
                        "delay_ms": delay,
                        "synthetic_response": float(intensity),
                        **state,
                        "physical_measurement": False,
                        "synthetic_fixture": True,
                    })
                    measurement_index += 1
            else:
                raise C.RemoteLabContractError(
                    f"unknown offline instruction {instruction!r}"
                )
        return rows

    def get_experiment(self, experiment_id: str) -> dict:
        if not re.fullmatch(r"OFFLINE_MOCK_\d{5}", experiment_id):
            raise C.RemoteLabContractError("invalid offline mock experiment id")
        if experiment_id not in self._experiments:
            raise KeyError(experiment_id)
        return {
            key: copy.deepcopy(value)
            for key, value in self._experiments[experiment_id].items()
            if key != "data"
        }

    def download_data(self, experiment_id: str) -> list[dict]:
        if experiment_id not in self._experiments:
            raise KeyError(experiment_id)
        return copy.deepcopy(self._experiments[experiment_id]["data"])

