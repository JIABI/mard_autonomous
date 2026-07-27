"""Build and freeze the outcome-blind HTE03 CTRP design and power report."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta, binom, norm


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config" / "opal_hte03_ctrp_design_calibration_v1.json"
PROTOCOL = ROOT / "protocol" / "OPAL_HTE03_CTRP_DESIGN_CALIBRATION_PROTOCOL_V1.md"
RUNNER = ROOT / "run_opal_hte03_ctrp_design.sh"
TEST = ROOT / "tests" / "test_hte03_ctrp_design.py"
REPORT = ROOT / "reports" / "opal_hte03_ctrp_design_v1"
FREEZE = ROOT / "governance" / "OPAL_HTE03_CTRP_DESIGN_FREEZE_V1.json"
READINESS = ROOT / "governance" / "OPAL_HTE03_CTRP_DESIGN_READINESS_V1.json"
METADATA_FREEZE = (
    ROOT / "governance" / "OPAL_HTE03_CTRP_METADATA_PROTOCOL_FREEZE_V1.json"
)
SOURCE_SNAPSHOT = ROOT / "governance" / "OPAL_HTE03_CTRP_SOURCE_SNAPSHOT_V1.json"
AUDIT_SUMMARY = (
    ROOT / "reports" / "opal_hte03_ctrp_metadata_compatibility_v1"
    / "01_metadata_compatibility_summary.json"
)
PROTECTED_BASELINE = (
    ROOT / "governance" / "OPAL_HTE_IMPLEMENTATION_PROTECTED_BASELINE_V1.json"
)
PROTECTED_PATHS = {
    "d6_independent_validation": (
        ROOT / "outputs" / "opal_frontier_g3_d6_independent_validation_v1"
    ),
    "d6_validation_seal": (
        ROOT / "governance"
        / "OPAL_FRONTIER_G3_D6_INDEPENDENT_VALIDATION_SEAL_V1.json"
    ),
    "study4p_results": (
        ROOT / "outputs" / "opal_study4p_public_physical_constructibility_v1"
    ),
    "study4p_results_seal": (
        ROOT / "governance" / "OPAL_STUDY4P_RESULTS_SEAL_V1.json"
    ),
}


class DesignError(RuntimeError):
    """A fail-closed HTE03 design or governance violation."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_obj(value: object) -> str:
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode()
    return hashlib.sha256(payload).hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _tree_hash(path: Path) -> dict:
    if path.is_file():
        files = {path.name: sha256_file(path)}
    elif path.is_dir():
        files = {
            str(item.relative_to(path)): sha256_file(item)
            for item in sorted(path.rglob("*")) if item.is_file()
        }
    else:
        files = {}
    return {"n_files": len(files), "tree_sha256": sha256_obj(files)}


def protected_history_unchanged() -> bool:
    if not PROTECTED_BASELINE.is_file():
        return False
    baseline = json.loads(PROTECTED_BASELINE.read_text())
    return all(
        _tree_hash(path) == baseline["protected"].get(name)
        for name, path in PROTECTED_PATHS.items()
    )


def load_config(path: Path = CONFIG) -> dict:
    cfg = json.loads(path.read_text())
    if cfg.get("protocol_status") != "PROSPECTIVE_OUTCOME_BLIND_DESIGN_TO_FREEZE":
        raise DesignError("HTE03 CTRP design protocol status is invalid")
    if cfg.get("formal_hte04_evaluation_permitted") is not False:
        raise DesignError("HTE03 design may not authorize HTE04")
    return cfg


def _metadata_audit_module():
    path = ROOT / "design" / "hte_exact" / "audit_ctrp_metadata.py"
    spec = importlib.util.spec_from_file_location("hte03_metadata_audit", path)
    module = importlib.util.module_from_spec(spec)
    if spec.loader is None:
        raise DesignError("cannot load frozen metadata audit module")
    spec.loader.exec_module(module)
    return module


def preflight(cfg: dict) -> dict:
    required = [METADATA_FREEZE, SOURCE_SNAPSHOT, AUDIT_SUMMARY]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise DesignError(f"required frozen HTE03 inputs missing: {missing}")
    source = json.loads(SOURCE_SNAPSHOT.read_text())
    audit = json.loads(AUDIT_SUMMARY.read_text())
    if source.get("status") != (
        "PINNED_AFTER_PROTOCOL_FREEZE_BEFORE_OUTCOME_VALUE_ACCESS"
    ):
        raise DesignError("CTRP source snapshot is not pinned")
    if source.get("outcome_values_accessed") is not False:
        raise DesignError("source snapshot does not preserve outcome blindness")
    if audit.get("status") != "ELIGIBLE_FOR_HTE03_DESIGN_AND_CALIBRATION":
        raise DesignError("metadata audit did not authorize HTE03 design")
    if audit.get("source_hashes_bound") is not True:
        raise DesignError("metadata audit did not bind source hashes")
    if audit.get("outcome_values_accessed") is not False:
        raise DesignError("metadata audit outcome-blindness failure")
    source_root = ROOT / cfg["source_root"]
    members = source["members"]
    for role, relative in cfg["files"].items():
        path = source_root / relative
        if not path.is_file():
            raise DesignError(f"design source member missing: {path}")
        expected = members.get(role, {}).get("sha256")
        if expected is None or sha256_file(path) != expected:
            raise DesignError(f"design source member hash mismatch: {role}")
    return {
        "source_root": source_root,
        "source_snapshot": source,
        "metadata_audit": audit,
    }


def read_design_metadata(cfg: dict, state: dict) -> dict[str, pd.DataFrame]:
    root = state["source_root"]
    projection = cfg["identifier_projection"]
    module = _metadata_audit_module()
    tokens = list(json.loads(
        (ROOT / "config" / "opal_hte03_ctrp_metadata_audit_v1.json").read_text()
    )["outcome_column_tokens"])
    coverage = module.read_projected(
        root / cfg["files"]["coverage"],
        "\t",
        projection["coverage"],
        tokens,
    )
    # These are frozen metadata allowlists. The compound activity annotation is
    # semantically descriptive and is not an experimental response.
    experiments = pd.read_csv(
        root / cfg["files"]["experiments"],
        sep="\t",
        usecols=projection["experiments"],
        dtype=str,
        keep_default_na=False,
        low_memory=False,
    )
    cells = pd.read_csv(
        root / cfg["files"]["cell_lines"],
        sep="\t",
        usecols=projection["cell_lines"],
        dtype=str,
        keep_default_na=False,
        low_memory=False,
    )
    compounds = pd.read_csv(
        root / cfg["files"]["compounds"],
        sep="\t",
        usecols=projection["compounds"],
        dtype=str,
        keep_default_na=False,
        low_memory=False,
    )
    prohibited = set(cfg["outcome_columns_prohibited_during_design"])
    for name, frame in (
        ("coverage", coverage),
        ("experiments", experiments),
        ("cell_lines", cells),
        ("compounds", compounds),
    ):
        leaked = sorted(set(frame.columns) & prohibited)
        if leaked:
            raise DesignError(f"outcome columns loaded in {name}: {leaked}")
    return {
        "coverage": coverage,
        "experiments": experiments,
        "cell_lines": cells,
        "compounds": compounds,
    }


def family_partition(family: str, cfg: dict) -> str:
    family_cfg = cfg["family"]
    payload = f"{family_cfg['partition_namespace']}|{family}".encode()
    value = int(hashlib.sha256(payload).hexdigest(), 16) / (2**256)
    if value < float(family_cfg["development_upper"]):
        return "DEVELOPMENT"
    if value < float(family_cfg["calibration_upper"]):
        return "CALIBRATION"
    return "LOCKED_EVALUATION"


def _numeric_id(value: str) -> tuple[int, str]:
    try:
        return int(value), value
    except ValueError:
        return 2**63 - 1, value


def select_panel(cfg: dict, data: dict[str, pd.DataFrame]) -> tuple[list[dict], pd.DataFrame]:
    experiment_key = "experiment_id"
    family_key = cfg["family"]["key"]
    compound_key = "master_cpd_id"
    experiments = data["experiments"].copy()
    experiments = experiments[
        experiments[cfg["family"]["experiment_qc_column"]].eq(
            cfg["family"]["experiment_qc_value"]
        )
    ]
    mapping_counts = experiments.groupby(experiment_key)[family_key].nunique()
    if int(mapping_counts.max()) != 1:
        raise DesignError("eligible experiment maps to multiple families")
    experiment_map = experiments[
        [experiment_key, family_key]
    ].drop_duplicates()
    pairs = (
        data["coverage"]
        .merge(experiment_map, on=experiment_key, how="inner")
        [[family_key, compound_key]]
        .drop_duplicates()
    )
    support = pairs.groupby(compound_key)[family_key].nunique().to_dict()
    panel_cfg = cfg["panel_selection"]
    cpd = data["compounds"].copy()
    base = (
        cpd["cpd_status"].eq(panel_cfg["required_status"])
        & cpd["inclusion_rationale"].str.contains(
            panel_cfg["required_inclusion_token"], case=False, na=False
        )
        & ~cpd["cpd_name"].str.contains(":", regex=False, na=False)
    )
    selected = []
    for axis in panel_cfg["mechanism_axes"]:
        pattern = axis["target_activity_regex"]
        eligible = base & (
            cpd["target_or_activity_of_compound"].str.contains(
                pattern, case=False, na=False, regex=True
            )
            | cpd["gene_symbol_of_protein_target"].str.contains(
                pattern, case=False, na=False, regex=True
            )
        )
        rows = cpd.loc[eligible].copy()
        rows["family_coverage"] = (
            rows[compound_key].map(support).fillna(0).astype(int)
        )
        rows["_numeric_id"] = rows[compound_key].map(_numeric_id)
        rows = rows.sort_values(
            ["family_coverage", "_numeric_id"],
            ascending=[False, True],
            kind="mergesort",
        )
        if rows.empty:
            raise DesignError(f"no metadata candidate for axis {axis['axis']}")
        row = rows.iloc[0]
        selected.append({
            "axis": axis["axis"],
            "master_cpd_id": str(row[compound_key]),
            "cpd_name": str(row["cpd_name"]),
            "cpd_status": str(row["cpd_status"]),
            "inclusion_rationale": str(row["inclusion_rationale"]),
            "gene_symbol_of_protein_target": str(
                row["gene_symbol_of_protein_target"]
            ),
            "target_or_activity_of_compound": str(
                row["target_or_activity_of_compound"]
            ),
            "family_coverage": int(row["family_coverage"]),
            "selection_used_outcome_values": False,
        })
    if len({row["master_cpd_id"] for row in selected}) != len(selected):
        raise DesignError("mechanism axes selected duplicate compounds")
    ids = [row["master_cpd_id"] for row in selected]
    supports = [
        set(pairs.loc[pairs[compound_key].eq(compound), family_key])
        for compound in ids
    ]
    joint = set.intersection(*supports)
    if not joint:
        raise DesignError("selected panel has no joint family support")
    family_rows = pd.DataFrame({
        family_key: sorted(joint),
    })
    family_rows["partition"] = family_rows[family_key].map(
        lambda value: family_partition(value, cfg)
    )
    return selected, family_rows


def _mode(values: pd.Series) -> str:
    values = [
        str(value) if str(value) else "<MISSING>"
        for value in values
    ]
    counts = Counter(values)
    return sorted(counts, key=lambda value: (-counts[value], value))[0]


def build_family_observables(
    cfg: dict, data: dict[str, pd.DataFrame], families: pd.DataFrame
) -> tuple[list[dict], list[dict]]:
    family_key = cfg["family"]["key"]
    family_ids = set(families[family_key])
    experiments = data["experiments"]
    experiments = experiments[
        experiments[cfg["family"]["experiment_qc_column"]].eq(
            cfg["family"]["experiment_qc_value"]
        )
        & experiments[family_key].isin(family_ids)
    ].copy()
    cell = data["cell_lines"][
        data["cell_lines"][family_key].isin(family_ids)
    ].copy()
    if cell.groupby(family_key).size().max() != 1:
        raise DesignError("cell-line metadata key is not unique")
    observables = cfg["decision_observables"]
    categorical_cell = [
        name for name in observables["categorical"] if name in cell.columns
    ]
    categorical_exp = [
        name for name in observables["categorical"] if name in experiments.columns
    ]
    numeric = list(observables["numeric_transform_log1p_median"])
    rows = []
    cell_index = cell.set_index(family_key)
    for family in sorted(family_ids):
        exp_rows = experiments[experiments[family_key].eq(family)]
        row = {
            "family_id": family,
            "partition": family_partition(family, cfg),
        }
        for name in categorical_cell:
            value = str(cell_index.loc[family, name])
            row[name] = value if value else "<MISSING>"
            row[f"{name}__missing"] = int(not bool(value))
        for name in categorical_exp:
            row[name] = _mode(exp_rows[name])
            row[f"{name}__missing"] = int(
                all(not bool(str(value)) for value in exp_rows[name])
            )
        for name in numeric:
            values = pd.to_numeric(exp_rows[name], errors="coerce")
            valid = values[np.isfinite(values) & (values >= 0)]
            row[f"log1p_median_{name}"] = (
                float(np.log1p(valid).median()) if len(valid) else None
            )
            row[f"{name}__missing"] = int(len(valid) == 0)
        rows.append(row)
    registry = []
    for name in observables["categorical"]:
        registry.append({
            "feature": name,
            "type": "CATEGORICAL",
            "aggregation": "MODE_LEXICOGRAPHIC_TIE"
            if name in categorical_exp else "UNIQUE_CELL_METADATA",
            "available_before_decision": True,
            "outcome_derived": False,
        })
    for name in numeric:
        registry.append({
            "feature": f"log1p_median_{name}",
            "type": "NUMERIC",
            "aggregation": "LOG1P_THEN_MEDIAN_ELIGIBLE_EXPERIMENTS",
            "available_before_decision": True,
            "outcome_derived": False,
        })
    return registry, rows


def cp_upper(k: int, n: int, alpha: float) -> float:
    if n <= 0:
        return math.nan
    if k >= n:
        return 1.0
    return float(beta.ppf(1.0 - alpha, k + 1, n - k))


def max_qualifying_events(n: int, alpha: float, target: float) -> int:
    eligible = [k for k in range(n + 1) if cp_upper(k, n, alpha) <= target]
    return max(eligible, default=-1)


def power_tables(cfg: dict, partition_counts: Counter) -> dict[str, list[dict]]:
    calibration = int(partition_counts["CALIBRATION"])
    locked = int(partition_counts["LOCKED_EVALUATION"])
    cal_cfg = cfg["calibration"]
    minimum = int(cal_cfg["minimum_null_families"])
    prevalence_rows = []
    for p_null in np.arange(0.20, 0.801, 0.025):
        p_cal = float(binom.sf(minimum - 1, calibration, p_null))
        p_locked = float(binom.sf(minimum - 1, locked, p_null))
        prevalence_rows.append({
            "null_prevalence": round(float(p_null), 3),
            "calibration_n_total": calibration,
            "locked_n_total": locked,
            "minimum_null_each": minimum,
            "calibration_assurance": p_cal,
            "locked_assurance": p_locked,
            "joint_assurance": p_cal * p_locked,
        })
    risk_rows = []
    n_values = sorted({minimum, 125, 150, 200, calibration, locked})
    for n_null in n_values:
        k_max = max_qualifying_events(
            n_null, float(cal_cfg["risk_alpha"]), float(cal_cfg["risk_target"])
        )
        for true_fpr in (0.0, 0.01, 0.02, 0.03, 0.04, 0.05):
            qualification = (
                float(binom.cdf(k_max, n_null, true_fpr))
                if k_max >= 0 else 0.0
            )
            risk_rows.append({
                "n_null_families": n_null,
                "true_false_activation_rate": true_fpr,
                "maximum_events_with_cp_ucb_at_most_target": k_max,
                "cp_ucb_at_maximum_events": (
                    cp_upper(k_max, n_null, float(cal_cfg["risk_alpha"]))
                    if k_max >= 0 else None
                ),
                "probability_threshold_qualifies": qualification,
            })
    value_alpha = float(cfg["locked_evaluation"]["paired_value_claim_alpha"])
    z_alpha = float(norm.ppf(1.0 - value_alpha))
    value_rows = []
    for active_rate in (0.10, 0.20, 0.30, 0.50):
        for active_gain in (0.02, 0.05, 0.10):
            for active_sd in (0.05, 0.10, 0.20):
                mean_all = active_rate * active_gain
                variance_all = (
                    active_rate * active_sd**2
                    + active_rate * (1.0 - active_rate) * active_gain**2
                )
                sd_all = math.sqrt(variance_all)
                noncentral = math.sqrt(locked) * mean_all / sd_all
                power = float(norm.cdf(noncentral - z_alpha))
                value_rows.append({
                    "locked_families": locked,
                    "active_rate": active_rate,
                    "mean_gain_among_active": active_gain,
                    "sd_gain_among_active": active_sd,
                    "implied_mean_gain_all_families": mean_all,
                    "implied_sd_all_families": sd_all,
                    "one_sided_alpha": value_alpha,
                    "normal_approximation_power": power,
                    "planning_only_no_ctrp_outcomes_used": True,
                })
    mde_rows = []
    for sd_all in (0.025, 0.05, 0.10, 0.15, 0.20):
        for target_power in (0.80, 0.90, 0.95):
            mde = (
                z_alpha + float(norm.ppf(target_power))
            ) * sd_all / math.sqrt(locked)
            mde_rows.append({
                "locked_families": locked,
                "paired_sd_assumption": sd_all,
                "target_power": target_power,
                "one_sided_alpha": value_alpha,
                "minimum_detectable_mean_gain": mde,
                "planning_only_no_ctrp_outcomes_used": True,
            })
    return {
        "null_prevalence": prevalence_rows,
        "risk_oc": risk_rows,
        "value_power": value_rows,
        "value_mde": mde_rows,
    }


def build(config_path: Path = CONFIG, report_root: Path = REPORT) -> dict:
    cfg = load_config(config_path)
    state = preflight(cfg)
    data = read_design_metadata(cfg, state)
    panel, families = select_panel(cfg, data)
    registry, observables = build_family_observables(cfg, data, families)
    partition_counts = Counter(families["partition"])
    minimum = int(cfg["calibration"]["minimum_null_families"])
    necessary_capacity = (
        partition_counts["CALIBRATION"] >= minimum
        and partition_counts["LOCKED_EVALUATION"] >= minimum
        and partition_counts["DEVELOPMENT"] > 0
    )
    powers = power_tables(cfg, partition_counts)
    cost_rows = [
        {
            "action": action,
            "slots": slots,
            "compound_wells": int(slots) * int(
                cfg["actions"]["compound_wells_per_slot"]
            ),
            "incremental_auc_equivalent_cost_at_lambda_reference": (
                float(cfg["value_contract"]["lambda_reference"])
                * (int(slots) - 1)
            ),
            "monetary_cost_claim": False,
        }
        for action, slots in cfg["actions"].items()
        if action.startswith("K")
    ]
    common = {
        "source_snapshot_sha256": sha256_file(SOURCE_SNAPSHOT),
        "metadata_audit_sha256": sha256_file(AUDIT_SUMMARY),
        "config_sha256": sha256_file(config_path),
        "protocol_sha256": sha256_file(PROTOCOL),
        "design_code_sha256": sha256_file(Path(__file__)),
    }
    summary = {
        "schema": "OPAL_HTE03_CTRP_DESIGN_REPORT_V1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": (
            "HTE03_CTRP_OUTCOME_BLIND_DESIGN_FEASIBLE"
            if necessary_capacity else "HTE03_CTRP_DESIGN_NOT_FEASIBLE"
        ),
        "formal_hte04_evaluation_permitted": False,
        "outcome_values_accessed": False,
        "panel": {
            "n_compounds": len(panel),
            "compound_names": [row["cpd_name"] for row in panel],
            "compound_ids": [row["master_cpd_id"] for row in panel],
            "selection_used_outcome_values": False,
            "joint_snp_matched_family_support": len(families),
        },
        "partitions": dict(sorted(partition_counts.items())),
        "necessary_family_capacity_pass": necessary_capacity,
        "observable_feature_count": len(registry),
        "truth_strata": cfg["truth_strata"],
        "lambda_reference": cfg["value_contract"]["lambda_reference"],
        "threshold_grid": cfg["calibration"]["threshold_grid"],
        "model": {
            "response_ranker": cfg["models"]["response_ranker"],
            "capacity_value_models": cfg["models"]["capacity_value_models"],
            "moe_enabled": False,
            "probe_enabled": False,
        },
        "claims_not_evaluated": [
            "false-activation control",
            "active selection",
            "executed value versus fixed K",
            "positive sensitivity",
            "recovered fraction",
        ],
        "bindings": common,
        "next_authorized_step": (
            "freeze this design, implement and test the HTE03 DEVELOPMENT-only "
            "training pipeline, then open DEVELOPMENT outcomes once"
        ),
    }
    report_root.mkdir(parents=True, exist_ok=True)
    write_json(report_root / "01_design_summary.json", summary)
    write_csv(report_root / "02_compound_panel_registry.csv", panel)
    write_csv(
        report_root / "03_family_partition.csv",
        families.rename(columns={cfg["family"]["key"]: "family_id"}).to_dict(
            orient="records"
        ),
    )
    write_csv(report_root / "04_observable_feature_registry.csv", registry)
    write_csv(report_root / "05_family_observables.csv", observables)
    write_csv(report_root / "06_resource_cost_contract.csv", cost_rows)
    write_csv(
        report_root / "07_null_prevalence_assurance.csv",
        powers["null_prevalence"],
    )
    write_csv(report_root / "08_risk_control_oc.csv", powers["risk_oc"])
    write_csv(report_root / "09_paired_value_power.csv", powers["value_power"])
    write_csv(report_root / "10_paired_value_mde.csv", powers["value_mde"])
    write_json(
        report_root / "11_outcome_blindness_attestation.json",
        {
            "schema": "OPAL_HTE03_CTRP_DESIGN_OUTCOME_BLINDNESS_V1",
            "outcome_values_accessed": False,
            "coverage_columns_loaded": cfg["identifier_projection"]["coverage"],
            "panel_selection_inputs": [
                "compound annotations",
                "binary measured-coverage mask",
                "SNP fingerprint status",
            ],
            "response_values_used": False,
            "locked_evaluation_accessed": False,
        },
    )
    return summary


def report_hashes(report_root: Path = REPORT) -> dict:
    required = [
        "01_design_summary.json",
        "02_compound_panel_registry.csv",
        "03_family_partition.csv",
        "04_observable_feature_registry.csv",
        "05_family_observables.csv",
        "06_resource_cost_contract.csv",
        "07_null_prevalence_assurance.csv",
        "08_risk_control_oc.csv",
        "09_paired_value_power.csv",
        "10_paired_value_mde.csv",
        "11_outcome_blindness_attestation.json",
    ]
    missing = [name for name in required if not (report_root / name).is_file()]
    if missing:
        raise DesignError(f"HTE03 design reports missing: {missing}")
    return {
        name: sha256_file(report_root / name) for name in required
    }


def write_freeze(config_path: Path = CONFIG) -> dict:
    summary_path = REPORT / "01_design_summary.json"
    if not summary_path.is_file():
        raise DesignError("build the HTE03 design before freezing")
    summary = json.loads(summary_path.read_text())
    if summary.get("status") != "HTE03_CTRP_OUTCOME_BLIND_DESIGN_FEASIBLE":
        raise DesignError("HTE03 design is not feasible")
    if summary.get("outcome_values_accessed") is not False:
        raise DesignError("outcome-blind design attestation failed")
    hashes = report_hashes()
    record = {
        "schema": "OPAL_HTE03_CTRP_DESIGN_FREEZE_V1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "FROZEN_BEFORE_CTRP_RESPONSE_VALUE_ACCESS",
        "source_id": "HTE03_CTRP",
        "outcome_values_accessed": False,
        "hte03_development_outcomes_permitted": True,
        "hte03_calibration_outcomes_permitted_before_development_freeze": False,
        "hte04_locked_evaluation_permitted": False,
        "bindings": {
            "protocol_sha256": sha256_file(PROTOCOL),
            "config_sha256": sha256_file(config_path),
            "design_code_sha256": sha256_file(Path(__file__)),
            "runner_sha256": sha256_file(RUNNER),
            "behavior_test_sha256": sha256_file(TEST),
            "source_snapshot_sha256": sha256_file(SOURCE_SNAPSHOT),
            "metadata_audit_sha256": sha256_file(AUDIT_SUMMARY),
            "metadata_protocol_freeze_sha256": sha256_file(METADATA_FREEZE),
            "report_hashes": hashes,
            "report_tree_sha256": sha256_obj(hashes),
        },
        "frozen_panel": summary["panel"],
        "frozen_partitions": summary["partitions"],
        "governance": {
            "development_runs_permitted": 1,
            "calibration_runs_permitted_after_development_freeze": 1,
            "hte04_runs_permitted": 0,
        },
        "next_authorized_step": (
            "implement and validate the HTE03 DEVELOPMENT-only training pipeline; "
            "do not open CALIBRATION or LOCKED_EVALUATION outcomes"
        ),
    }
    write_json(FREEZE, record)
    return record


def freeze_check(config_path: Path = CONFIG) -> dict:
    if not FREEZE.is_file():
        raise DesignError("HTE03 design freeze is missing")
    record = json.loads(FREEZE.read_text())
    expected = {
        "protocol_sha256": sha256_file(PROTOCOL),
        "config_sha256": sha256_file(config_path),
        "design_code_sha256": sha256_file(Path(__file__)),
        "runner_sha256": sha256_file(RUNNER),
        "behavior_test_sha256": sha256_file(TEST),
        "source_snapshot_sha256": sha256_file(SOURCE_SNAPSHOT),
        "metadata_audit_sha256": sha256_file(AUDIT_SUMMARY),
        "metadata_protocol_freeze_sha256": sha256_file(METADATA_FREEZE),
        "report_hashes": report_hashes(),
        "report_tree_sha256": sha256_obj(report_hashes()),
    }
    current = record.get("bindings", {})
    drift = sorted(
        key for key, value in expected.items() if current.get(key) != value
    )
    return {
        "status": (
            "HTE03_CTRP_DESIGN_FREEZE_CURRENT"
            if not drift else "HTE03_CTRP_DESIGN_FREEZE_DRIFT"
        ),
        "freeze_current": not drift,
        "drift": drift,
        "hte04_locked_evaluation_permitted": False,
    }


def write_readiness(config_path: Path = CONFIG) -> dict:
    check = freeze_check(config_path)
    if not check["freeze_current"]:
        raise DesignError("cannot write readiness with design-freeze drift")
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            str(TEST.relative_to(ROOT)),
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0:
        raise DesignError(completed.stdout + completed.stderr)
    match = re.search(r"(\d+) passed", completed.stdout)
    passed = int(match.group(1)) if match else 0
    if passed < 8:
        raise DesignError("unexpected HTE03 design-test count")
    if not protected_history_unchanged():
        raise DesignError("protected D6 or Study 4P history drifted")
    record = {
        "schema": "OPAL_HTE03_CTRP_DESIGN_READINESS_V1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "HTE03_DESIGN_FROZEN_DEVELOPMENT_IMPLEMENTATION_PENDING",
        "outcome_values_accessed": False,
        "hte03_development_permitted_after_implementation_gate": True,
        "hte03_calibration_permitted": False,
        "hte04_locked_evaluation_permitted": False,
        "protected_history_unchanged": True,
        "behavior_tests": {
            "file": str(TEST.relative_to(ROOT)),
            "passed": passed,
            "failed": 0,
        },
        "bindings": {
            "design_freeze_sha256": sha256_file(FREEZE),
            "protocol_sha256": sha256_file(PROTOCOL),
            "config_sha256": sha256_file(config_path),
            "design_code_sha256": sha256_file(Path(__file__)),
            "runner_sha256": sha256_file(RUNNER),
            "behavior_test_sha256": sha256_file(TEST),
            "report_tree_sha256": _tree_hash(REPORT)["tree_sha256"],
            "protected_baseline_sha256": sha256_file(PROTECTED_BASELINE),
        },
        "next_authorized_step": (
            "implement the frozen response-ranker/value-selector DEVELOPMENT "
            "pipeline and pass a synthetic outcome-isolation smoke before the "
            "single DEVELOPMENT outcome opening"
        ),
    }
    write_json(READINESS, record)
    return record


def main() -> int:
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--build", action="store_true")
    modes.add_argument("--write-freeze", action="store_true")
    modes.add_argument("--freeze-check", action="store_true")
    modes.add_argument("--write-readiness", action="store_true")
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output-dir", type=Path, default=REPORT)
    args = parser.parse_args()
    try:
        if args.build:
            result = build(args.config, args.output_dir)
        elif args.write_freeze:
            result = write_freeze(args.config)
        elif args.freeze_check:
            result = freeze_check(args.config)
        else:
            result = write_readiness(args.config)
        print(json.dumps({
            "status": result["status"],
            "outcome_values_accessed": result.get(
                "outcome_values_accessed", False
            ),
            "hte04_locked_evaluation_permitted": result.get(
                "hte04_locked_evaluation_permitted", False
            ),
            "panel": result.get("panel", result.get("frozen_panel")),
            "partitions": result.get(
                "partitions", result.get("frozen_partitions")
            ),
            "freeze_current": result.get("freeze_current"),
            "drift": result.get("drift", []),
            "report_dir": str(args.output_dir),
        }, indent=2))
        return 0
    except (DesignError, FileNotFoundError, ValueError, KeyError) as exc:
        print(json.dumps({
            "status": "HTE03_CTRP_DESIGN_FAIL_CLOSED",
            "outcome_values_accessed": False,
            "hte04_locked_evaluation_permitted": False,
            "error": str(exc),
        }, indent=2))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

