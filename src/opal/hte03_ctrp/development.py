"""HTE03 CTRP development-only model fitting.

This module implements the outcome-facing portion of the already frozen
HTE03 design.  It deliberately has no calibration or locked-evaluation entry
point.  The CTRP curve archive is monolithic, so response isolation is
implemented at the parser boundary: experiment and compound identifiers are
checked first and ``area_under_curve`` is converted to a number only for
registered DEVELOPMENT family--compound rows.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "config" / "opal_hte03_ctrp_design_calibration_v1.json"
DESIGN_FREEZE = ROOT / "governance" / "OPAL_HTE03_CTRP_DESIGN_FREEZE_V1.json"
DESIGN_READINESS = (
    ROOT / "governance" / "OPAL_HTE03_CTRP_DESIGN_READINESS_V1.json"
)
SOURCE_SNAPSHOT = ROOT / "governance" / "OPAL_HTE03_CTRP_SOURCE_SNAPSHOT_V1.json"
CORRIGENDUM_CONFIG = (
    ROOT / "config" / "opal_hte03_ctrp_auc_source_mapping_corrigendum_v1.json"
)
CORRIGENDUM_FREEZE = (
    ROOT / "governance" / "OPAL_HTE03_CTRP_AUC_SOURCE_CORRIGENDUM_FREEZE_V1.json"
)
DESIGN_REPORT = ROOT / "reports" / "opal_hte03_ctrp_design_v1"
CORRIGENDUM_REPORT = (
    ROOT / "reports" / "opal_hte03_ctrp_auc_source_corrigendum_v1"
)
PANEL_FILE = DESIGN_REPORT / "02_compound_panel_registry.csv"
PARTITION_FILE = DESIGN_REPORT / "03_family_partition.csv"
OBSERVABLE_FILE = DESIGN_REPORT / "05_family_observables.csv"
CORRECTED_FAMILY_FILE = CORRIGENDUM_REPORT / "02_corrected_family_registry.csv"

ACTION_SLOTS = {"K1": 1, "K2": 2, "K4": 4}
ACTION_ORDER = ["K1", "K2", "K4"]
FORMAL_ROLE = "HTE03_CTRP_DEVELOPMENT_MEASURED_OUTCOMES"
SMOKE_ROLE = "NON_EVIDENTIARY_SYNTHETIC_HTE03_DEVELOPMENT_SMOKE"


class HTE03DevelopmentError(RuntimeError):
    """Fail-closed HTE03 development error."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_obj(value: object) -> str:
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), default=_json_default
    ).encode()
    return hashlib.sha256(payload).hexdigest()


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    raise TypeError(type(value))


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, default=_json_default) + "\n"
    )


def write_csv(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    if not rows:
        path.write_text("")
        return
    columns: list[str] = []
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows([{key: row.get(key, "") for key in columns} for row in rows])


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def load_frozen_contract() -> dict:
    required = [
        CONFIG,
        DESIGN_FREEZE,
        DESIGN_READINESS,
        SOURCE_SNAPSHOT,
        CORRIGENDUM_CONFIG,
        CORRIGENDUM_FREEZE,
        PANEL_FILE,
        PARTITION_FILE,
        OBSERVABLE_FILE,
        CORRECTED_FAMILY_FILE,
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise HTE03DevelopmentError(f"frozen HTE03 input missing: {missing}")
    cfg = read_json(CONFIG)
    freeze = read_json(DESIGN_FREEZE)
    readiness = read_json(DESIGN_READINESS)
    if freeze.get("status") != "FROZEN_BEFORE_CTRP_RESPONSE_VALUE_ACCESS":
        raise HTE03DevelopmentError("HTE03 design freeze has the wrong status")
    if freeze.get("outcome_values_accessed") is not False:
        raise HTE03DevelopmentError("design freeze outcome-blindness is false")
    if readiness.get("status") != (
        "HTE03_DESIGN_FROZEN_DEVELOPMENT_IMPLEMENTATION_PENDING"
    ):
        raise HTE03DevelopmentError("HTE03 design readiness has the wrong status")
    if readiness.get("hte03_calibration_permitted") is not False:
        raise HTE03DevelopmentError("design readiness prematurely permits calibration")
    if readiness.get("hte04_locked_evaluation_permitted") is not False:
        raise HTE03DevelopmentError("design readiness prematurely permits HTE04")
    correction = read_json(CORRIGENDUM_FREEZE)
    if correction.get("status") != (
        "CORRECTIVE_SOURCE_MAPPING_FROZEN_BEFORE_REPLACEMENT_DEVELOPMENT"
    ):
        raise HTE03DevelopmentError("normalized-AUC corrigendum is not frozen")
    if correction.get("failed_attempt_consumed_development_run") is not False:
        raise HTE03DevelopmentError("failed legacy mapping consumed the run unexpectedly")
    correction_cfg = read_json(CORRIGENDUM_CONFIG)
    if correction.get("config_sha256") != sha256_file(CORRIGENDUM_CONFIG):
        raise HTE03DevelopmentError("normalized-AUC corrigendum config drift")
    normalized_source = ROOT / correction_cfg["source"]["local_path"]
    if (
        not normalized_source.is_file()
        or sha256_file(normalized_source)
        != correction_cfg["source"]["sha256"]
        or correction.get("normalized_auc_source_sha256")
        != correction_cfg["source"]["sha256"]
    ):
        raise HTE03DevelopmentError("normalized-AUC corrected source drift")
    bindings = freeze["bindings"]
    expected = {
        "protocol_sha256": sha256_file(
            ROOT / "protocol" / "OPAL_HTE03_CTRP_DESIGN_CALIBRATION_PROTOCOL_V1.md"
        ),
        "config_sha256": sha256_file(CONFIG),
        "design_code_sha256": sha256_file(
            ROOT / "design" / "hte_exact" / "build_ctrp_design.py"
        ),
        "runner_sha256": sha256_file(ROOT / "run_opal_hte03_ctrp_design.sh"),
        "behavior_test_sha256": sha256_file(
            ROOT / "tests" / "test_hte03_ctrp_design.py"
        ),
        "source_snapshot_sha256": sha256_file(SOURCE_SNAPSHOT),
    }
    drift = [
        key for key, value in expected.items() if bindings.get(key) != value
    ]
    if drift:
        raise HTE03DevelopmentError(f"frozen design drift: {drift}")
    return cfg


def frozen_registries() -> tuple[list[dict], pd.DataFrame, pd.DataFrame]:
    panel = read_csv(PANEL_FILE)
    partitions = pd.read_csv(
        CORRECTED_FAMILY_FILE, dtype=str, keep_default_na=False
    )
    observables = pd.read_csv(OBSERVABLE_FILE, dtype=str, keep_default_na=False)
    if len(panel) != 4 or set(partitions["partition"]) != {
        "DEVELOPMENT", "CALIBRATION", "LOCKED_EVALUATION"
    }:
        raise HTE03DevelopmentError("frozen panel or partition registry is invalid")
    if not set(partitions["family_id"]).issubset(set(observables["family_id"])):
        raise HTE03DevelopmentError(
            "corrected family registry is not a subset of observables"
        )
    observables = observables[
        observables["family_id"].isin(set(partitions["family_id"]))
    ].copy()
    return panel, partitions, observables


def verify_source(cfg: dict) -> Path:
    """Verify the pinned normalized-AUC reference source."""
    correction_cfg = read_json(CORRIGENDUM_CONFIG)
    correction = read_json(CORRIGENDUM_FREEZE)
    normalized = ROOT / correction_cfg["source"]["local_path"]
    expected = correction_cfg["source"]["sha256"]
    if (
        not normalized.is_file()
        or sha256_file(normalized) != expected
        or correction.get("normalized_auc_source_sha256") != expected
    ):
        raise HTE03DevelopmentError("normalized-AUC reference source hash drift")
    return normalized


def verify_legacy_source(cfg: dict) -> tuple[Path, Path, Path]:
    """Verify legacy files for incident reconstruction only, not formal fitting."""
    snapshot = read_json(SOURCE_SNAPSHOT)
    if snapshot.get("status") != (
        "PINNED_AFTER_PROTOCOL_FREEZE_BEFORE_OUTCOME_VALUE_ACCESS"
    ):
        raise HTE03DevelopmentError("CTRP source snapshot is not pinned")
    root = ROOT / cfg["source_root"]
    curve = root / cfg["files"]["coverage"]
    experiments = root / cfg["files"]["experiments"]
    cell_lines = root / cfg["files"]["cell_lines"]
    for role, path in (
        ("coverage", curve),
        ("experiments", experiments),
        ("cell_lines", cell_lines),
    ):
        expected = snapshot["members"][role]["sha256"]
        if not path.is_file() or sha256_file(path) != expected:
            raise HTE03DevelopmentError(f"CTRP source hash drift: {role}")
    return curve, experiments, cell_lines


def load_normalized_development_auc(
    normalized_path: Path,
    development_families: set[str],
    panel_ids: list[str],
) -> tuple[pd.DataFrame, dict]:
    """Decode normalized AUC only after corrected family/panel allowlisting."""
    panel = set(panel_ids)
    values: dict[tuple[str, str], list[float]] = defaultdict(list)
    row_hashes: dict[tuple[str, str], list[str]] = defaultdict(list)
    counts = Counter()
    with normalized_path.open("rb") as handle:
        header = [
            field.decode("utf-8")
            for field in handle.readline().rstrip(b"\r\n").split(b"\t")
        ]
        expected_header = [
            "area_under_curve",
            "ec50_log2_umol",
            "pred_pv_high_conc",
            "master_cpd_id",
            "experiment_id",
            "master_ccl_id",
            "growth_mode_id",
        ]
        if header != expected_header:
            raise HTE03DevelopmentError("normalized AUC source schema drift")
        for raw in handle:
            counts["normalized_auc_rows_streamed"] += 1
            fields = raw.rstrip(b"\r\n").split(b"\t")
            if len(fields) != len(header):
                raise HTE03DevelopmentError("normalized AUC row width drift")
            # Decode identifiers first. AUC bytes remain uninterpreted unless
            # both frozen DEVELOPMENT family and panel compound match.
            compound = fields[3].decode("utf-8")
            family = fields[5].decode("utf-8")
            if family not in development_families or compound not in panel:
                counts["rows_rejected_before_auc_decode"] += 1
                continue
            try:
                auc = float(fields[0].decode("ascii"))
            except (UnicodeDecodeError, ValueError) as exc:
                raise HTE03DevelopmentError(
                    f"invalid normalized DEVELOPMENT AUC: {family}/{compound}"
                ) from exc
            if not math.isfinite(auc):
                raise HTE03DevelopmentError(
                    f"non-finite normalized DEVELOPMENT AUC: {family}/{compound}"
                )
            key = (family, compound)
            values[key].append(auc)
            row_hashes[key].append(hashlib.sha256(raw).hexdigest())
            counts["semantic_normalized_auc_values_parsed"] += 1
    expected = {
        (family, compound)
        for family in development_families
        for compound in panel_ids
    }
    if set(values) != expected:
        raise HTE03DevelopmentError(
            "corrected DEVELOPMENT normalized-AUC panel support is incomplete"
        )
    rows = []
    for family, compound in sorted(expected):
        repeats = values[(family, compound)]
        auc = float(np.median(repeats))
        rows.append({
            "family_id": family,
            "partition": "DEVELOPMENT",
            "master_cpd_id": compound,
            "n_curve_repeats": len(repeats),
            "normalized_auc": auc,
            # Retain the generic column for downstream numerical code while
            # making the corrected source scale explicit.
            "median_auc": auc,
            "efficacy": 1.0 - auc,
            "source_rows_sha256": sha256_obj(sorted(row_hashes[(family, compound)])),
        })
    audit = {
        **dict(counts),
        "development_families_requested": len(development_families),
        "panel_compounds_requested": len(panel_ids),
        "aggregated_family_compound_rows": len(rows),
        "semantic_partitions_parsed": ["DEVELOPMENT"],
        "calibration_auc_values_parsed": 0,
        "locked_evaluation_auc_values_parsed": 0,
        "source_mapping": "BROAD_REFERENCE_NORMALIZED_AUC_COMMIT_C86E648B",
        "outcome_clipping": False,
        "isolation_rule": (
            "IDENTIFIERS_ALLOWLISTED_BEFORE_AREA_UNDER_CURVE_NUMERIC_CONVERSION"
        ),
    }
    return pd.DataFrame(rows), audit


def _eligible_experiment_map(
    experiment_path: Path, allowed_families: set[str]
) -> tuple[dict[str, str], dict[str, int]]:
    mapping: dict[str, str] = {}
    counts = Counter()
    with experiment_path.open(newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        required = {"experiment_id", "master_ccl_id", "snp_fp_status"}
        if not required.issubset(reader.fieldnames or []):
            raise HTE03DevelopmentError("CTRP experiment metadata schema drift")
        for row in reader:
            counts["experiment_rows"] += 1
            family = str(row["master_ccl_id"])
            if row["snp_fp_status"] != "SNP-matched-reference":
                continue
            if family not in allowed_families:
                continue
            experiment = str(row["experiment_id"])
            prior = mapping.get(experiment)
            if prior is not None and prior != family:
                raise HTE03DevelopmentError(
                    f"experiment maps to multiple families: {experiment}"
                )
            mapping[experiment] = family
    return mapping, dict(counts)


def load_development_auc(
    curve_path: Path,
    experiment_path: Path,
    development_families: set[str],
    panel_ids: list[str],
) -> tuple[pd.DataFrame, dict]:
    """Load only registered DEVELOPMENT AUC values from the monolithic table.

    The first and last tab fields identify experiment and compound.  The AUC
    field is decoded and converted only after both identifiers pass the frozen
    allowlists.  Sentinel values in calibration/locked rows are therefore
    never interpreted.
    """
    experiment_map, metadata_counts = _eligible_experiment_map(
        experiment_path, development_families
    )
    panel = set(panel_ids)
    values: dict[tuple[str, str], list[float]] = defaultdict(list)
    row_hashes: dict[tuple[str, str], list[str]] = defaultdict(list)
    counts = Counter(metadata_counts)
    with curve_path.open("rb") as handle:
        header_raw = handle.readline().rstrip(b"\r\n")
        header = [part.decode("utf-8") for part in header_raw.split(b"\t")]
        required = {"experiment_id", "master_cpd_id", "area_under_curve"}
        if not required.issubset(header):
            raise HTE03DevelopmentError("CTRP curve schema drift")
        exp_index = header.index("experiment_id")
        cpd_index = header.index("master_cpd_id")
        auc_index = header.index("area_under_curve")
        if exp_index != 0 or cpd_index != len(header) - 1:
            raise HTE03DevelopmentError(
                "isolation parser requires experiment first and compound last"
            )
        for raw in handle:
            counts["curve_rows_streamed"] += 1
            line = raw.rstrip(b"\r\n")
            first_tab = line.find(b"\t")
            last_tab = line.rfind(b"\t")
            if first_tab < 0 or last_tab <= first_tab:
                raise HTE03DevelopmentError("malformed CTRP curve row")
            experiment = line[:first_tab].decode("utf-8")
            family = experiment_map.get(experiment)
            if family is None:
                counts["rows_rejected_before_auc_decode"] += 1
                continue
            compound = line[last_tab + 1 :].decode("utf-8")
            if compound not in panel:
                counts["rows_rejected_before_auc_decode"] += 1
                continue
            fields = line.split(b"\t")
            if len(fields) != len(header):
                raise HTE03DevelopmentError("CTRP curve field count drift")
            try:
                auc = float(fields[auc_index].decode("ascii"))
            except (UnicodeDecodeError, ValueError) as exc:
                raise HTE03DevelopmentError(
                    f"invalid DEVELOPMENT AUC for family={family}, compound={compound}"
                ) from exc
            if not math.isfinite(auc) or not 0.0 <= auc <= 1.0:
                raise HTE03DevelopmentError(
                    f"DEVELOPMENT AUC outside [0,1]: {family}/{compound}/{auc}"
                )
            key = (family, compound)
            values[key].append(auc)
            row_hashes[key].append(hashlib.sha256(raw).hexdigest())
            counts["semantic_auc_values_parsed"] += 1
    expected = {
        (family, compound)
        for family in development_families
        for compound in panel_ids
    }
    observed = set(values)
    if observed != expected:
        missing = sorted(expected - observed)[:10]
        extra = sorted(observed - expected)[:10]
        raise HTE03DevelopmentError(
            f"incomplete DEVELOPMENT panel support; missing={missing}, extra={extra}"
        )
    rows = []
    for family, compound in sorted(expected):
        repeats = values[(family, compound)]
        auc = float(np.median(repeats))
        rows.append({
            "family_id": family,
            "partition": "DEVELOPMENT",
            "master_cpd_id": compound,
            "n_curve_repeats": len(repeats),
            "median_auc": auc,
            "efficacy": 1.0 - auc,
            "source_rows_sha256": sha256_obj(sorted(row_hashes[(family, compound)])),
        })
    audit = {
        **dict(counts),
        "eligible_development_experiments": len(experiment_map),
        "development_families_requested": len(development_families),
        "panel_compounds_requested": len(panel_ids),
        "aggregated_family_compound_rows": len(rows),
        "semantic_partitions_parsed": ["DEVELOPMENT"],
        "calibration_auc_values_parsed": 0,
        "locked_evaluation_auc_values_parsed": 0,
        "isolation_rule": (
            "IDENTIFIERS_ALLOWLISTED_BEFORE_AREA_UNDER_CURVE_NUMERIC_CONVERSION"
        ),
    }
    return pd.DataFrame(rows), audit


@dataclass
class Encoder:
    categorical: list[str]
    numeric: list[str]
    missing: list[str]
    levels: dict[str, list[str]]
    medians: dict[str, float]
    feature_names: list[str]

    def as_dict(self) -> dict:
        return {
            "categorical": self.categorical,
            "numeric": self.numeric,
            "missing": self.missing,
            "levels": self.levels,
            "medians": self.medians,
            "feature_names": self.feature_names,
        }

    @classmethod
    def from_dict(cls, value: dict) -> "Encoder":
        return cls(**value)


def fit_encoder(observables: pd.DataFrame, cfg: dict) -> Encoder:
    categorical = list(cfg["decision_observables"]["categorical"])
    numeric = [
        f"log1p_median_{name}"
        for name in cfg["decision_observables"]["numeric_transform_log1p_median"]
    ]
    missing = [f"{name}__missing" for name in categorical] + [
        f"{name}__missing"
        for name in cfg["decision_observables"]["numeric_transform_log1p_median"]
    ]
    levels: dict[str, list[str]] = {}
    feature_names: list[str] = []
    for name in categorical:
        observed = {
            str(value) if str(value) else cfg["decision_observables"]["missing_category"]
            for value in observables[name]
        }
        observed.add(cfg["decision_observables"]["unseen_category"])
        levels[name] = sorted(observed)
        feature_names.extend(f"{name}=={level}" for level in levels[name])
    medians = {}
    for name in numeric:
        values = pd.to_numeric(observables[name], errors="coerce")
        valid = values[np.isfinite(values)]
        if valid.empty:
            raise HTE03DevelopmentError(f"no finite DEVELOPMENT values for {name}")
        medians[name] = float(valid.median())
        feature_names.append(name)
    feature_names.extend(missing)
    return Encoder(categorical, numeric, missing, levels, medians, feature_names)


def transform_encoder(encoder: Encoder, observables: pd.DataFrame, cfg: dict) -> np.ndarray:
    rows: list[list[float]] = []
    other = cfg["decision_observables"]["unseen_category"]
    missing_category = cfg["decision_observables"]["missing_category"]
    for _, row in observables.iterrows():
        values: list[float] = []
        for name in encoder.categorical:
            value = str(row.get(name, "")) or missing_category
            if value not in encoder.levels[name]:
                value = other
            values.extend(float(value == level) for level in encoder.levels[name])
        for name in encoder.numeric:
            try:
                value = float(row.get(name, ""))
            except (TypeError, ValueError):
                value = encoder.medians[name]
            if not math.isfinite(value):
                value = encoder.medians[name]
            values.append(value)
        for name in encoder.missing:
            try:
                value = float(row.get(name, 1))
            except (TypeError, ValueError):
                value = 1.0
            values.append(value)
        rows.append(values)
    result = np.asarray(rows, dtype=float)
    if result.shape[1] != len(encoder.feature_names) or not np.isfinite(result).all():
        raise HTE03DevelopmentError("invalid encoded observable matrix")
    return result


@dataclass
class RidgeModel:
    intercept: float
    coef: np.ndarray
    alpha: float

    def predict(self, matrix: np.ndarray) -> np.ndarray:
        return self.intercept + matrix @ self.coef

    def as_dict(self) -> dict:
        return {
            "intercept": self.intercept,
            "coef": self.coef,
            "alpha": self.alpha,
        }


def fit_ridge(matrix: np.ndarray, target: np.ndarray, alpha: float) -> RidgeModel:
    matrix = np.asarray(matrix, dtype=float)
    target = np.asarray(target, dtype=float)
    if matrix.ndim != 2 or target.ndim != 1 or len(matrix) != len(target):
        raise HTE03DevelopmentError("ridge input dimensions are invalid")
    if len(target) < 2 or not np.isfinite(matrix).all() or not np.isfinite(target).all():
        raise HTE03DevelopmentError("ridge input is empty or non-finite")
    x_mean = matrix.mean(axis=0)
    y_mean = float(target.mean())
    x_centered = matrix - x_mean
    y_centered = target - y_mean
    n, p = x_centered.shape
    if p <= n:
        lhs = x_centered.T @ x_centered + float(alpha) * np.eye(p)
        coef = np.linalg.solve(lhs, x_centered.T @ y_centered)
    else:
        lhs = x_centered @ x_centered.T + float(alpha) * np.eye(n)
        coef = x_centered.T @ np.linalg.solve(lhs, y_centered)
    intercept = y_mean - float(x_mean @ coef)
    return RidgeModel(intercept, coef, float(alpha))


def stable_folds(
    family_ids: list[str], strata: list[str], n_folds: int, namespace: str
) -> np.ndarray:
    if len(family_ids) != len(strata) or len(family_ids) < n_folds:
        raise HTE03DevelopmentError("fold inputs are invalid")
    groups: dict[str, list[int]] = defaultdict(list)
    for index, stratum in enumerate(strata):
        groups[str(stratum)].append(index)
    folds = np.full(len(family_ids), -1, dtype=int)
    load = [0] * n_folds
    for stratum in sorted(groups, key=lambda key: (-len(groups[key]), key)):
        members = sorted(
            groups[stratum],
            key=lambda index: hashlib.sha256(
                f"{namespace}|{family_ids[index]}".encode()
            ).hexdigest(),
        )
        offset = int(
            hashlib.sha256(f"{namespace}|{stratum}".encode()).hexdigest(), 16
        ) % n_folds
        for local, index in enumerate(members):
            candidates = sorted(
                range(n_folds),
                key=lambda fold: (
                    load[fold],
                    (fold - offset - local) % n_folds,
                    fold,
                ),
            )
            chosen = candidates[0]
            folds[index] = chosen
            load[chosen] += 1
    if np.any(folds < 0) or set(folds) != set(range(n_folds)):
        raise HTE03DevelopmentError("fold construction failed")
    return folds


def fit_response_models(
    matrix: np.ndarray, efficacy: np.ndarray, alpha: float
) -> list[RidgeModel]:
    return [
        fit_ridge(matrix, efficacy[:, compound], alpha)
        for compound in range(efficacy.shape[1])
    ]


def predict_response(models: list[RidgeModel], matrix: np.ndarray) -> np.ndarray:
    prediction = np.column_stack([model.predict(matrix) for model in models])
    if not np.isfinite(prediction).all():
        raise HTE03DevelopmentError("non-finite response-ranker prediction")
    return prediction


def _one_se_alpha(metrics: list[dict], alpha_grid: list[float]) -> float:
    best = min(metrics, key=lambda row: (row["mean_mse"], row["alpha"]))
    threshold = best["mean_mse"] + best["se_mse"]
    eligible = [
        float(row["alpha"]) for row in metrics if row["mean_mse"] <= threshold
    ]
    return max(eligible)


def select_response_alpha(
    matrix: np.ndarray,
    efficacy: np.ndarray,
    family_ids: list[str],
    strata: list[str],
    alpha_grid: list[float],
    n_folds: int,
    namespace: str,
) -> tuple[float, list[dict]]:
    folds = stable_folds(family_ids, strata, n_folds, namespace)
    metrics = []
    for alpha in alpha_grid:
        errors = np.empty(len(family_ids), dtype=float)
        for fold in range(n_folds):
            train = folds != fold
            test = folds == fold
            models = fit_response_models(matrix[train], efficacy[train], alpha)
            prediction = predict_response(models, matrix[test])
            errors[test] = np.mean((prediction - efficacy[test]) ** 2, axis=1)
        metrics.append({
            "alpha": float(alpha),
            "mean_mse": float(errors.mean()),
            "se_mse": float(errors.std(ddof=1) / math.sqrt(len(errors))),
        })
    selected = _one_se_alpha(metrics, alpha_grid)
    for row in metrics:
        row["selected"] = bool(row["alpha"] == selected)
    return selected, metrics


def nested_response_oof(
    matrix: np.ndarray,
    efficacy: np.ndarray,
    family_ids: list[str],
    strata: list[str],
    outer_folds: np.ndarray,
    cfg: dict,
) -> tuple[np.ndarray, list[RidgeModel], list[dict], float]:
    alpha_grid = [float(value) for value in cfg["models"]["ridge_alpha_grid"]]
    prediction = np.empty_like(efficacy)
    ledger = []
    selected_by_fold = []
    for outer in sorted(set(outer_folds)):
        train = outer_folds != outer
        test = outer_folds == outer
        train_indices = np.where(train)[0]
        alpha, rows = select_response_alpha(
            matrix[train],
            efficacy[train],
            [family_ids[index] for index in train_indices],
            [strata[index] for index in train_indices],
            alpha_grid,
            int(cfg["models"]["inner_folds"]),
            f"HTE03_RESPONSE_INNER_OUTER_{outer}",
        )
        selected_by_fold.append(alpha)
        model = fit_response_models(matrix[train], efficacy[train], alpha)
        prediction[test] = predict_response(model, matrix[test])
        for row in rows:
            ledger.append({"outer_fold": int(outer), "model": "RESPONSE_RANKER", **row})
    counts = Counter(selected_by_fold)
    final_alpha = max(counts, key=lambda alpha: (counts[alpha], alpha))
    final_models = fit_response_models(matrix, efficacy, final_alpha)
    return prediction, final_models, ledger, float(final_alpha)


def ranked_compounds(prediction: np.ndarray) -> np.ndarray:
    return np.argsort(-prediction, axis=1, kind="mergesort")


def capacity_values(
    efficacy: np.ndarray, ranking: np.ndarray, lambda_value: float
) -> np.ndarray:
    result = np.empty((len(efficacy), len(ACTION_ORDER)), dtype=float)
    for row in range(len(efficacy)):
        for action_index, action in enumerate(ACTION_ORDER):
            slots = ACTION_SLOTS[action]
            selected = ranking[row, :slots]
            result[row, action_index] = (
                float(np.max(efficacy[row, selected]))
                - float(lambda_value) * (slots - 1)
            )
    return result


def select_value_alpha(
    matrix: np.ndarray,
    target: np.ndarray,
    family_ids: list[str],
    strata: list[str],
    alpha_grid: list[float],
    n_folds: int,
    namespace: str,
) -> tuple[float, list[dict]]:
    folds = stable_folds(family_ids, strata, n_folds, namespace)
    metrics = []
    for alpha in alpha_grid:
        errors = np.empty(len(target), dtype=float)
        for fold in range(n_folds):
            train = folds != fold
            test = folds == fold
            model = fit_ridge(matrix[train], target[train], alpha)
            errors[test] = (model.predict(matrix[test]) - target[test]) ** 2
        metrics.append({
            "alpha": float(alpha),
            "mean_mse": float(errors.mean()),
            "se_mse": float(errors.std(ddof=1) / math.sqrt(len(errors))),
        })
    selected = _one_se_alpha(metrics, alpha_grid)
    for row in metrics:
        row["selected"] = bool(row["alpha"] == selected)
    return selected, metrics


def nested_value_oof(
    matrix: np.ndarray,
    targets: np.ndarray,
    family_ids: list[str],
    strata: list[str],
    outer_folds: np.ndarray,
    cfg: dict,
) -> tuple[np.ndarray, dict[str, RidgeModel], list[dict], dict[str, float]]:
    alpha_grid = [float(value) for value in cfg["models"]["ridge_alpha_grid"]]
    prediction = np.empty_like(targets)
    ledger = []
    final_models = {}
    final_alphas = {}
    for action_index, action in enumerate(ACTION_ORDER):
        selected_by_fold = []
        for outer in sorted(set(outer_folds)):
            train = outer_folds != outer
            test = outer_folds == outer
            train_indices = np.where(train)[0]
            alpha, rows = select_value_alpha(
                matrix[train],
                targets[train, action_index],
                [family_ids[index] for index in train_indices],
                [strata[index] for index in train_indices],
                alpha_grid,
                int(cfg["models"]["inner_folds"]),
                f"HTE03_VALUE_{action}_INNER_OUTER_{outer}",
            )
            selected_by_fold.append(alpha)
            model = fit_ridge(
                matrix[train], targets[train, action_index], alpha
            )
            prediction[test, action_index] = model.predict(matrix[test])
            for row in rows:
                ledger.append({
                    "outer_fold": int(outer),
                    "model": "CAPACITY_VALUE",
                    "action": action,
                    **row,
                })
        counts = Counter(selected_by_fold)
        final_alpha = max(counts, key=lambda alpha: (counts[alpha], alpha))
        final_alphas[action] = float(final_alpha)
        final_models[action] = fit_ridge(
            matrix, targets[:, action_index], final_alpha
        )
    return prediction, final_models, ledger, final_alphas


def select_fixed_action(targets: np.ndarray) -> tuple[str, list[dict]]:
    means = targets.mean(axis=0)
    ses = targets.std(axis=0, ddof=1) / math.sqrt(len(targets))
    best_index = max(range(len(ACTION_ORDER)), key=lambda index: means[index])
    threshold = means[best_index] - ses[best_index]
    eligible = [
        index for index in range(len(ACTION_ORDER)) if means[index] >= threshold
    ]
    selected_index = min(eligible, key=lambda index: ACTION_SLOTS[ACTION_ORDER[index]])
    ledger = []
    for index, action in enumerate(ACTION_ORDER):
        ledger.append({
            "action": action,
            "slots": ACTION_SLOTS[action],
            "mean_development_oof_value": float(means[index]),
            "se_development_oof_value": float(ses[index]),
            "best_mean_action": bool(index == best_index),
            "within_one_se_of_best": bool(index in eligible),
            "selected_global_fixed_k": bool(index == selected_index),
        })
    return ACTION_ORDER[selected_index], ledger


def bootstrap_models(
    matrix: np.ndarray,
    efficacy: np.ndarray,
    family_ids: list[str],
    response_alpha: float,
    value_alphas: dict[str, float],
    fixed_action: str,
    lambda_value: float,
    reps: int,
    seed: int,
) -> tuple[dict[str, list[RidgeModel]], list[dict]]:
    rng = np.random.default_rng(seed)
    by_action = {action: [] for action in ACTION_ORDER}
    plan = []
    n = len(family_ids)
    canonical_hash = sha256_obj(family_ids)
    for bootstrap_id in range(reps):
        sample = rng.integers(0, n, size=n)
        sample_ids = [family_ids[index] for index in sample]
        response = fit_response_models(
            matrix[sample], efficacy[sample], response_alpha
        )
        rank = ranked_compounds(predict_response(response, matrix))
        targets = capacity_values(efficacy, rank, lambda_value)
        for action_index, action in enumerate(ACTION_ORDER):
            by_action[action].append(
                fit_ridge(
                    matrix[sample],
                    targets[sample, action_index],
                    value_alphas[action],
                )
            )
        plan.append({
            "bootstrap_id": bootstrap_id,
            "seed": seed,
            "canonical_family_index_sha256": canonical_hash,
            "sample_indices_sha256": sha256_obj(sample.tolist()),
            "sample_family_ids_sha256": sha256_obj(sample_ids),
            "n_draws": n,
            "n_unique_families": len(set(sample_ids)),
            "fixed_action_held": fixed_action,
        })
    return by_action, plan


def model_dict(model: RidgeModel) -> dict:
    return model.as_dict()


def score_rows(
    family_ids: list[str],
    oof_prediction: np.ndarray,
    matrix: np.ndarray,
    bootstrap: dict[str, list[RidgeModel]],
    fixed_action: str,
    se_floor: float,
) -> list[dict]:
    fixed_index = ACTION_ORDER.index(fixed_action)
    rows = []
    for index, family in enumerate(family_ids):
        candidate_index = max(
            range(len(ACTION_ORDER)),
            key=lambda action_index: (
                oof_prediction[index, action_index],
                -ACTION_SLOTS[ACTION_ORDER[action_index]],
            ),
        )
        candidate = ACTION_ORDER[candidate_index]
        contrast = (
            oof_prediction[index, candidate_index]
            - oof_prediction[index, fixed_index]
        )
        if candidate == fixed_action:
            se = 0.0
            score = 0.0
            fallback = True
            reason = "CANDIDATE_EQUALS_FIXED"
        else:
            boot_contrasts = np.asarray([
                bootstrap[candidate][rep].predict(matrix[index:index + 1])[0]
                - bootstrap[fixed_action][rep].predict(matrix[index:index + 1])[0]
                for rep in range(len(bootstrap[candidate]))
            ])
            se = float(boot_contrasts.std(ddof=1))
            if not math.isfinite(se) or se < se_floor:
                score = 0.0
                fallback = True
                reason = "DEGENERATE_SE_FORCE_FIXED"
            else:
                score = float(contrast / se)
                fallback = False
                reason = "SCORE_DEFINED"
        rows.append({
            "family_id": family,
            "partition": "DEVELOPMENT",
            "candidate_action": candidate,
            "fixed_action": fixed_action,
            "predicted_candidate_value_oof": float(
                oof_prediction[index, candidate_index]
            ),
            "predicted_fixed_value_oof": float(
                oof_prediction[index, fixed_index]
            ),
            "predicted_contrast_oof": float(contrast),
            "bootstrap_contrast_se": se,
            "score": score,
            "forced_fallback": fallback,
            "score_status": reason,
        })
    return rows


def _strata(observables: pd.DataFrame) -> list[str]:
    return [
        f"{row.ccle_primary_site}|{row.growth_mode}"
        for row in observables.itertuples(index=False)
    ]


def fit_development(
    observables: pd.DataFrame,
    auc_rows: pd.DataFrame,
    panel: list[dict],
    cfg: dict,
    bootstrap_reps: int | None = None,
) -> dict:
    observables = observables.copy()
    observables["family_id"] = observables["family_id"].astype(str)
    observables = observables.sort_values("family_id", kind="mergesort").reset_index(
        drop=True
    )
    if set(observables["partition"]) != {"DEVELOPMENT"}:
        raise HTE03DevelopmentError("fit_development received non-development observables")
    panel_ids = [str(row["master_cpd_id"]) for row in panel]
    families = observables["family_id"].tolist()
    efficacy_table = auc_rows.pivot(
        index="family_id", columns="master_cpd_id", values="efficacy"
    ).reindex(index=families, columns=panel_ids)
    if efficacy_table.isna().any().any():
        raise HTE03DevelopmentError("DEVELOPMENT efficacy matrix is incomplete")
    efficacy = efficacy_table.to_numpy(dtype=float)
    if not np.isfinite(efficacy).all():
        raise HTE03DevelopmentError("invalid DEVELOPMENT efficacy matrix")
    encoder = fit_encoder(observables, cfg)
    matrix = transform_encoder(encoder, observables, cfg)
    strata = _strata(observables)
    outer = stable_folds(
        families,
        strata,
        int(cfg["models"]["outer_folds"]),
        "HTE03_CTRP_DEVELOPMENT_OUTER_V1",
    )
    response_oof, response_final, response_cv, response_alpha = (
        nested_response_oof(
            matrix, efficacy, families, strata, outer, cfg
        )
    )
    oof_ranking = ranked_compounds(response_oof)
    lambda_value = float(cfg["value_contract"]["lambda_reference"])
    targets = capacity_values(efficacy, oof_ranking, lambda_value)
    value_oof, value_final, value_cv, value_alphas = nested_value_oof(
        matrix, targets, families, strata, outer, cfg
    )
    fixed_action, fixed_ledger = select_fixed_action(targets)
    reps = (
        int(cfg["models"]["bootstrap_family_reps"])
        if bootstrap_reps is None else int(bootstrap_reps)
    )
    bootstrap, bootstrap_plan = bootstrap_models(
        matrix,
        efficacy,
        families,
        response_alpha,
        value_alphas,
        fixed_action,
        lambda_value,
        reps,
        int(cfg["models"]["bootstrap_seed"]),
    )
    scores = score_rows(
        families,
        value_oof,
        matrix,
        bootstrap,
        fixed_action,
        float(cfg["models"]["se_floor"]),
    )
    response_rows = []
    value_target_rows = []
    value_prediction_rows = []
    for index, family in enumerate(families):
        rank = oof_ranking[index]
        for compound_index, compound in enumerate(panel_ids):
            response_rows.append({
                "family_id": family,
                "partition": "DEVELOPMENT",
                "outer_fold": int(outer[index]),
                "master_cpd_id": compound,
                "efficacy": float(efficacy[index, compound_index]),
                "response_prediction_oof": float(
                    response_oof[index, compound_index]
                ),
                "rank_oof": int(np.where(rank == compound_index)[0][0] + 1),
            })
        for action_index, action in enumerate(ACTION_ORDER):
            selected_indices = rank[:ACTION_SLOTS[action]]
            value_target_rows.append({
                "family_id": family,
                "partition": "DEVELOPMENT",
                "outer_fold": int(outer[index]),
                "action": action,
                "slots": ACTION_SLOTS[action],
                "selected_compound_ids_oof": "|".join(
                    panel_ids[item] for item in selected_indices
                ),
                "max_selected_efficacy": float(
                    np.max(efficacy[index, selected_indices])
                ),
                "incremental_cost": lambda_value * (ACTION_SLOTS[action] - 1),
                "measured_value": float(targets[index, action_index]),
            })
            value_prediction_rows.append({
                "family_id": family,
                "partition": "DEVELOPMENT",
                "outer_fold": int(outer[index]),
                "action": action,
                "measured_value": float(targets[index, action_index]),
                "predicted_value_oof": float(value_oof[index, action_index]),
            })
    fold_rows = [
        {
            "family_id": family,
            "partition": "DEVELOPMENT",
            "stratum": strata[index],
            "outer_fold": int(outer[index]),
        }
        for index, family in enumerate(families)
    ]
    bundle = {
        "schema": "OPAL_HTE03_CTRP_DEVELOPMENT_POLICY_BUNDLE_V1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "panel": panel,
        "action_order": ACTION_ORDER,
        "action_slots": ACTION_SLOTS,
        "encoder": encoder.as_dict(),
        "response_ranker": {
            "alpha": response_alpha,
            "compound_models": [model_dict(model) for model in response_final],
        },
        "capacity_value_models": {
            action: model_dict(value_final[action]) for action in ACTION_ORDER
        },
        "value_model_alpha": value_alphas,
        "fixed_action": fixed_action,
        "lambda_reference": lambda_value,
        "se_floor": float(cfg["models"]["se_floor"]),
        "bootstrap_family_reps": reps,
        "bootstrap_value_models": {
            action: [model_dict(model) for model in bootstrap[action]]
            for action in ACTION_ORDER
        },
        "training_family_index_sha256": sha256_obj(families),
        "training_feature_matrix_sha256": sha256_obj(matrix),
        "training_efficacy_matrix_sha256": sha256_obj(efficacy),
        "calibration_threshold_grid": cfg["calibration"]["threshold_grid"],
        "calibration_not_run": True,
        "hte04_locked_evaluation_permitted": False,
        "normalized_auc_source_mapping_corrigendum_sha256": sha256_file(
            CORRIGENDUM_FREEZE
        ),
        "outcome_clipping": False,
        "prediction_clipping": False,
    }
    return {
        "family_ids": families,
        "encoded_feature_count": matrix.shape[1],
        "fold_assignment": fold_rows,
        "response_cv": response_cv,
        "response_oof": response_rows,
        "value_targets": value_target_rows,
        "value_cv": value_cv,
        "value_oof": value_prediction_rows,
        "fixed_ledger": fixed_ledger,
        "bootstrap_plan": bootstrap_plan,
        "scores": scores,
        "bundle": bundle,
    }


def write_development_output(
    output_dir: Path,
    result: dict,
    auc_rows: pd.DataFrame,
    isolation_audit: dict,
    role: str,
    source_curve_sha256: str,
) -> dict:
    raw = output_dir / "raw"
    reports = output_dir / "reports"
    raw.mkdir(parents=True, exist_ok=False)
    reports.mkdir(parents=True, exist_ok=False)
    write_csv(raw / "development_response_outcomes.csv", auc_rows.to_dict("records"))
    write_csv(raw / "outer_fold_assignment.csv", result["fold_assignment"])
    write_csv(raw / "response_ranker_nested_cv.csv", result["response_cv"])
    write_csv(raw / "response_oof_predictions.csv", result["response_oof"])
    write_csv(raw / "capacity_value_targets.csv", result["value_targets"])
    write_csv(raw / "capacity_value_nested_cv.csv", result["value_cv"])
    write_csv(raw / "capacity_value_oof_predictions.csv", result["value_oof"])
    write_csv(raw / "global_fixed_k_selection_ledger.csv", result["fixed_ledger"])
    write_csv(raw / "bootstrap_resample_plan.csv", result["bootstrap_plan"])
    write_csv(raw / "development_policy_scores.csv", result["scores"])
    write_json(raw / "frozen_development_policy_bundle.json", result["bundle"])
    write_json(reports / "outcome_isolation_audit.json", isolation_audit)
    manifest = {
        "schema": "OPAL_HTE03_CTRP_DEVELOPMENT_MANIFEST_V1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "run_role": role,
        "formal_evidence_eligible": False,
        "development_artifact": True,
        "calibration_run": False,
        "hte04_locked_evaluation_run": False,
        "outcome_partitions_accessed": ["DEVELOPMENT"],
        "calibration_outcomes_accessed": False,
        "locked_evaluation_outcomes_accessed": False,
        "n_development_families": len(result["family_ids"]),
        "n_panel_compounds": len(result["bundle"]["panel"]),
        "fixed_action": result["bundle"]["fixed_action"],
        "bootstrap_family_reps": result["bundle"]["bootstrap_family_reps"],
        "encoded_feature_count": result["encoded_feature_count"],
        "source_curve_sha256": source_curve_sha256,
        "source_mapping": "BROAD_REFERENCE_NORMALIZED_AUC_COMMIT_C86E648B",
        "auc_normalized": True,
        "outcome_clipping": False,
        "design_freeze_sha256": sha256_file(DESIGN_FREEZE),
        "auc_source_corrigendum_freeze_sha256": sha256_file(
            CORRIGENDUM_FREEZE
        ),
        "config_sha256": sha256_file(CONFIG),
        "claims_not_evaluated": [
            "calibration false activation",
            "locked executed value",
            "HTE04 external-evidence claim",
        ],
    }
    write_json(reports / "manifest.json", manifest)
    return manifest


def synthetic_inputs(cfg: dict, n_development: int = 60) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    panel = [
        {"axis": axis, "master_cpd_id": compound, "cpd_name": name}
        for axis, compound, name in (
            ("MICROTUBULE", "26956", "paclitaxel"),
            ("TOPOISOMERASE", "36599", "doxorubicin"),
            ("PROTEASOME", "411737", "bortezomib"),
            ("HDAC", "56554", "vorinostat"),
        )
    ]
    rng = np.random.default_rng(2026072704)
    obs_rows = []
    auc_rows = []
    for index in range(n_development):
        family = f"SYNTH_DEV_{index:03d}"
        x = rng.normal()
        site = "SITE_A" if x < 0 else "SITE_B"
        growth = "adherent" if index % 2 == 0 else "suspension"
        obs_rows.append({
            "family_id": family,
            "partition": "DEVELOPMENT",
            "ccle_primary_site": site,
            "ccle_primary_site__missing": 0,
            "ccle_primary_hist": f"HIST_{index % 3}",
            "ccle_primary_hist__missing": 0,
            "ccle_hist_subtype_1": f"SUB_{index % 5}",
            "ccle_hist_subtype_1__missing": 0,
            "growth_mode": growth,
            "growth_mode__missing": 0,
            "culture_media": f"MEDIA_{index % 2}",
            "culture_media__missing": 0,
            "log1p_median_cells_per_well": 6.0 + 0.1 * x,
            "cells_per_well__missing": 0,
            "log1p_median_baseline_signal": 0.5 + 0.05 * x,
            "baseline_signal__missing": 0,
        })
        efficacy = np.clip(
            np.array([
                0.35 + 0.25 * (x < -0.4),
                0.38 + 0.27 * (x > 0.4),
                0.43 + 0.05 * math.sin(index),
                0.40 + 0.04 * math.cos(index),
            ]) + rng.normal(0, 0.015, 4),
            0,
            1,
        )
        for compound_index, compound in enumerate(panel):
            auc = 1.0 - float(efficacy[compound_index])
            auc_rows.append({
                "family_id": family,
                "partition": "DEVELOPMENT",
                "master_cpd_id": compound["master_cpd_id"],
                "n_curve_repeats": 1,
                "median_auc": auc,
                "efficacy": float(efficacy[compound_index]),
                "source_rows_sha256": sha256_obj(
                    [family, compound["master_cpd_id"], auc]
                ),
            })
    return pd.DataFrame(obs_rows), pd.DataFrame(auc_rows), panel


def make_isolation_fixture(root: Path) -> tuple[Path, Path, set[str], list[str]]:
    root.mkdir(parents=True, exist_ok=True)
    experiments = root / "experiments.tsv"
    curves = root / "curves.tsv"
    families = {
        "D001": "DEVELOPMENT",
        "D002": "DEVELOPMENT",
        "C001": "CALIBRATION",
        "L001": "LOCKED_EVALUATION",
    }
    with experiments.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            delimiter="\t",
            fieldnames=["experiment_id", "master_ccl_id", "snp_fp_status"],
        )
        writer.writeheader()
        for family in families:
            writer.writerow({
                "experiment_id": f"EXP_{family}",
                "master_ccl_id": family,
                "snp_fp_status": "SNP-matched-reference",
            })
    header = [
        "experiment_id", "conc_pts_fit", "fit_num_param", "p1_conf_int_high",
        "p1_conf_int_low", "p2_conf_int_high", "p2_conf_int_low",
        "p4_conf_int_high", "p4_conf_int_low", "p1_center", "p2_slope",
        "p3_total_decline", "p4_baseline", "apparent_ec50_umol",
        "pred_pv_high_conc", "area_under_curve", "master_cpd_id",
    ]
    panel = ["26956", "36599", "411737", "56554"]
    with curves.open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(header)
        for family, partition in families.items():
            for compound_index, compound in enumerate(panel):
                auc = (
                    f"{0.25 + 0.1 * compound_index:.4f}"
                    if partition == "DEVELOPMENT" else "LOCKED_SENTINEL"
                )
                writer.writerow(
                    [f"EXP_{family}"] + ["0"] * 14 + [auc, compound]
                )
    return curves, experiments, {"D001", "D002"}, panel


def make_normalized_isolation_fixture(
    root: Path,
) -> tuple[Path, set[str], list[str]]:
    root.mkdir(parents=True, exist_ok=True)
    source = root / "normalized_auc.tsv"
    families = {
        "D001": "DEVELOPMENT",
        "D002": "DEVELOPMENT",
        "C001": "CALIBRATION",
        "L001": "LOCKED_EVALUATION",
    }
    panel = ["26956", "36599", "411737", "56554"]
    with source.open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow([
            "area_under_curve",
            "ec50_log2_umol",
            "pred_pv_high_conc",
            "master_cpd_id",
            "experiment_id",
            "master_ccl_id",
            "growth_mode_id",
        ])
        for family, partition in families.items():
            for compound_index, compound in enumerate(panel):
                auc = (
                    f"{0.25 + 0.1 * compound_index:.4f}"
                    if partition == "DEVELOPMENT" else "LOCKED_SENTINEL"
                )
                writer.writerow([
                    auc, "0", "0", compound, f"EXP_{family}", family, "0"
                ])
    return source, {"D001", "D002"}, panel
