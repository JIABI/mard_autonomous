"""Config loading. A thin YAML -> nested-namespace wrapper with dotted access,
logged verbatim with every run for reproducibility (spec §8)."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml


class Cfg(dict):
    """dict with attribute + dotted access: cfg.belief.n_per_class."""

    def __getattr__(self, k: str) -> Any:
        try:
            v = self[k]
        except KeyError as e:
            raise AttributeError(k) from e
        return Cfg(v) if isinstance(v, dict) else v

    def __setattr__(self, k: str, v: Any) -> None:
        self[k] = v

    def get_path(self, dotted: str, default=None):
        cur: Any = self
        for part in dotted.split("."):
            if not isinstance(cur, dict) or part not in cur:
                return default
            cur = cur[part]
        return cur


def load(path: str | Path) -> Cfg:
    with open(path, "r") as f:
        data = yaml.safe_load(f) or {}
    return Cfg(data)


def dump(cfg: Cfg, path: str | Path) -> None:
    with open(path, "w") as f:
        yaml.safe_dump(_plain(cfg), f, sort_keys=False)


def _plain(obj):
    if isinstance(obj, dict):
        return {k: _plain(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_plain(v) for v in obj]
    return copy.deepcopy(obj)
