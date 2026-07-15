"""Typed, hashable configuration loader for the paper pipeline."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from typing import Any, Mapping

import yaml


ALLOWED_MODES = {"frozen_v5_compat", "paper_v5_2_complete"}


def _canonical(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _canonical(value[k]) for k in sorted(value)}
    if isinstance(value, (list, tuple)):
        return [_canonical(v) for v in value]
    return value


@dataclass(frozen=True)
class PaperConfig:
    """Read-only facade over the YAML mapping.

    Scientific parameters remain visible in YAML.  The facade deliberately
    avoids hidden defaults: a missing key is an error at the access site.
    """

    data: Mapping[str, Any]
    source: Path

    def section(self, name: str) -> Mapping[str, Any]:
        value = self.data[name]
        if not isinstance(value, Mapping):
            raise TypeError(f"configuration section {name!r} is not a mapping")
        return value

    def get(self, dotted: str) -> Any:
        value: Any = self.data
        for token in dotted.split("."):
            if not isinstance(value, Mapping) or token not in value:
                raise KeyError(f"missing required configuration key: {dotted}")
            value = value[token]
        return value

    @property
    def hash(self) -> str:
        payload = json.dumps(_canonical(self.data), separators=(",", ":"), ensure_ascii=True)
        return sha256(payload.encode("utf-8")).hexdigest()

    @property
    def master_seed(self) -> int:
        return int(self.get("release.master_seed"))

    @property
    def alpha_grid(self) -> tuple[float, ...]:
        return tuple(float(x) for x in self.get("certificate.alpha_grid"))

    @property
    def decision_times(self) -> tuple[int, ...]:
        return tuple(int(x) for x in self.get("experiment.decision_times"))

    @property
    def coordinates(self) -> tuple[str, ...]:
        return tuple(str(x) for x in self.get("experiment.coordinates"))

    @property
    def lambda_weights(self) -> tuple[float, ...]:
        return tuple(float(x) for x in self.get("experiment.lambda_weights"))


def validate_config(config: PaperConfig) -> None:
    if str(config.get("release.default_mode")) not in ALLOWED_MODES:
        raise ValueError("release.default_mode must be a supported mode")
    if len(config.coordinates) != 3 or len(config.decision_times) != 3:
        raise ValueError("the paper contract requires exactly three coordinates and decisions")
    if len(config.lambda_weights) != len(config.decision_times):
        raise ValueError("lambda_weights must align with decision_times")
    if min(config.lambda_weights) < 0 or abs(sum(config.lambda_weights) - 1.0) > 1e-12:
        raise ValueError("lambda_weights must be non-negative and sum to one")
    if sorted(config.alpha_grid) != list(config.alpha_grid) or len(set(config.alpha_grid)) != 6:
        raise ValueError("certificate.alpha_grid must contain six unique ascending values")
    declared = config.section("cohorts")
    required = {"earlier_validation", "challenge", "confirmatory", "future"}
    if set(declared) != required:
        raise ValueError(f"cohorts must be exactly {sorted(required)}")
    for cohort, counts in declared.items():
        if sum(int(v) for v in counts.values()) <= 0:
            raise ValueError(f"cohort {cohort} is empty")
    stages = config.section("gate")
    if int(stages["probe_episodes_opportunity"]) <= 0 or int(stages["probe_episodes_capture"]) <= 0:
        raise ValueError("gate probe episode counts must be positive")


def load_config(path: str | Path) -> PaperConfig:
    source = Path(path).expanduser().resolve()
    with source.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, Mapping):
        raise TypeError("top-level YAML value must be a mapping")
    config = PaperConfig(data=data, source=source)
    validate_config(config)
    return config
