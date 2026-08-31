from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import stat

from gate1model.binding import _private_test_runtime
from gate1model.authority import _make_synthetic_binding_universe, _make_synthetic_frame_binding
from gate1model.features import _build_manifest, encode_component, encode_episode
from gate1model.private_types import PrivateEpisode


_SOURCE_WORKSPACE_NAME = "lincs_ljp_gate1_runner_build_20260818"
_SOURCE_DESIGN_SIBLING = "lincs_ljp_gate1_design_freeze_20260818"
_REFERENCE_RELATIVE = Path("MODEL_CONTRACT/deterministic_ridge.py")


def _require_regular_reference(path: Path) -> Path:
    try:
        info = path.lstat()
        resolved = path.resolve(strict=True)
    except OSError:
        raise RuntimeError("SYNTHETIC_REFERENCE_UNAVAILABLE") from None
    if (
        resolved != path
        or path.is_symlink()
        or not stat.S_ISREG(info.st_mode)
        or info.st_nlink != 1
    ):
        raise RuntimeError("SYNTHETIC_REFERENCE_UNSAFE")
    return path


def _resolve_test_design_and_reference(
    helper_path: Path = Path(__file__),
) -> tuple[Path, Path]:
    """Prefer the issued package; allow only the fixed source sibling fallback."""

    try:
        source_or_package_root = helper_path.resolve(strict=True).parents[3]
    except (OSError, IndexError):
        raise RuntimeError("SYNTHETIC_REFERENCE_ROOT_INVALID") from None
    package_reference = source_or_package_root / _REFERENCE_RELATIVE
    try:
        package_reference.lstat()
    except FileNotFoundError:
        pass
    except OSError:
        raise RuntimeError("SYNTHETIC_REFERENCE_UNAVAILABLE") from None
    else:
        return source_or_package_root, _require_regular_reference(package_reference)

    if source_or_package_root.name != _SOURCE_WORKSPACE_NAME:
        raise RuntimeError("SYNTHETIC_REFERENCE_FALLBACK_FORBIDDEN")
    design = source_or_package_root.parent / _SOURCE_DESIGN_SIBLING
    if design.parent != source_or_package_root.parent or design.name != _SOURCE_DESIGN_SIBLING:
        raise RuntimeError("SYNTHETIC_REFERENCE_FALLBACK_FORBIDDEN")
    return design, _require_regular_reference(design / _REFERENCE_RELATIVE)


DESIGN, REFERENCE = _resolve_test_design_and_reference()


@lru_cache(maxsize=1)
def runtime():
    return _private_test_runtime(REFERENCE)


@lru_cache(maxsize=1)
def manifest():
    return _build_manifest((b"1", b"2"), (b"A", b"B"), (b"LJP005", b"LJP006"), expected_features=2, expected_cells=2)


def synthetic_rows(
    component_count: int,
    *,
    include_m: bool = True,
    namespace: str = "BRD",
) -> list[PrivateEpisode]:
    np = runtime().numpy
    direct_ids = tuple(f"{namespace}-{index:03d}".encode() for index in range(component_count))
    official = frozenset(direct_ids)
    cells = frozenset({b"A", b"B"})
    rows: list[PrivateEpisode] = []
    for component_index, direct_id in enumerate(direct_ids):
        component = encode_component((direct_id,), official)
        for episode_index, (batch, cell, sign) in enumerate(
            (
                (b"LJP005", b"A", -1.0),
                (b"LJP005", b"B", 1.0),
                (b"LJP006", b"A", 1.0),
                (b"LJP006", b"B", -1.0),
            )
        ):
            dose_text = str(episode_index + 1).encode()
            episode = encode_episode(
                batch=batch,
                cell=cell,
                direct_id=direct_id,
                canonical_dose_um=dose_text,
                component_members=frozenset({direct_id}),
                official_cells=cells,
            )
            # Component-specific sign reversals make pre-action metadata
            # uninformative while Z remains an exact, learnable signal.
            m = 0.8 * sign * (1.0 if component_index % 2 == 0 else -1.0)
            rows.append(
                PrivateEpisode(
                    episode,
                    component,
                    batch,
                    cell,
                    float(episode_index + 1),
                    np.asarray([0.0, 0.0], dtype=np.float64),
                    np.asarray([m, -0.5 * m], dtype=np.float64),
                    m if include_m else None,
                    True,
                )
            )
    return rows


@lru_cache(maxsize=1)
def partition_rows():
    return {
        "LEARN": synthetic_rows(6, namespace="LEARN"),
        "CALIBRATION": synthetic_rows(7, namespace="CAL"),
        "CERTIFICATION": synthetic_rows(2, namespace="CERT"),
        "FINAL_LOCK": synthetic_rows(2, namespace="FINAL"),
    }


@lru_cache(maxsize=1)
def binding_universe():
    return _make_synthetic_binding_universe(
        {
            partition: tuple(sorted({row.component_bytes for row in rows}))
            for partition, rows in partition_rows().items()
        }
    )


def partition_binding(partition: str):
    return binding_universe()[partition]


def frame_binding(partition: str, frame_kind: str, rows):
    return _make_synthetic_frame_binding(
        partition_binding(partition),
        frame_kind=frame_kind,
        episodes=[row.episode_bytes for row in rows],
    )
