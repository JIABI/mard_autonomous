"""Atomic, schema-validated ledger I/O."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile
from typing import Mapping

import pandas as pd

from .schemas import SCHEMAS, ordered, validate_frame


@dataclass(frozen=True)
class RunPaths:
    root: Path
    statistics: Path
    figures: Path
    tables: Path
    logs: Path
    manifest: Path
    reports: Path

    @classmethod
    def create(cls, root: str | Path) -> "RunPaths":
        root = Path(root).resolve()
        values = cls(
            root=root,
            statistics=root / "statistics",
            figures=root / "figures",
            tables=root / "tables",
            logs=root / "logs",
            manifest=root / "manifest",
            reports=root / "reports",
        )
        for path in values.__dict__.values():
            Path(path).mkdir(parents=True, exist_ok=True)
        return values


def sha256_file(path: str | Path) -> str:
    return sha256(Path(path).read_bytes()).hexdigest()


class LedgerStore:
    def __init__(self, statistics: str | Path, mode: str):
        self.statistics = Path(statistics).resolve()
        self.statistics.mkdir(parents=True, exist_ok=True)
        self.mode = mode

    def path(self, number: int) -> Path:
        return self.statistics / SCHEMAS[number].filename

    def write(self, number: int, frame: pd.DataFrame, *, expected_rows: int | None = None) -> Path:
        frame = ordered(frame, number, self.mode)
        validate_frame(frame, number, self.mode, expected_rows=expected_rows)
        target = self.path(number)
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", suffix=".csv", dir=target.parent, delete=False
        ) as handle:
            temporary = Path(handle.name)
            frame.to_csv(handle, index=False, float_format="%.12g")
        try:
            os.replace(temporary, target)
        finally:
            if temporary.exists():
                temporary.unlink()
        return target

    def read(self, number: int, *, validate: bool = True) -> pd.DataFrame:
        frame = pd.read_csv(self.path(number))
        if validate:
            validate_frame(frame, number, self.mode)
        return frame

    def numbered_hashes(self, exclude: tuple[int, ...] = (12,)) -> Mapping[str, str]:
        result: dict[str, str] = {}
        for number, schema in SCHEMAS.items():
            if number in exclude:
                continue
            path = self.statistics / schema.filename
            if path.exists():
                result[path.name] = sha256_file(path)
        return dict(sorted(result.items()))

    def write_hash_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.numbered_hashes(), indent=2), encoding="utf-8")
