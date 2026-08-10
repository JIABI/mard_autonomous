#!/usr/bin/env python3
"""Post-hoc fixed-assignment cpg0012 plate-block sensitivity analysis.

This script never refits the predictor or changes an assignment. It joins the
sealed final assignments and measured final outcomes to the pre-profile assay
design, then resamples the 80 non-overlapping plate-map blocks. Each block is
the quartet of physical assay plates carrying all four roles for a set of
compounds.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import bootstrap


HERE = Path(__file__).resolve().parent
WORKSPACE = Path(__file__).resolve().parents[4]
OPAL = WORKSPACE / "CODE_AND_RESULTS" / "OPAL_G3"
ROLE_MANIFEST = (
    OPAL
    / "reports"
    / "opal_cpg0012_stage_a_design_v1"
    / "replicate_role_manifest.csv"
)
ASSIGNMENTS = (
    OPAL
    / "governance"
    / "opal_cpg0012_v5_final_test_freeze"
    / "final_preoutcome_assignments.csv"
)
OUTCOMES = (
    OPAL
    / "outputs"
    / "opal_cpg0012_v5_final_test"
    / "final_outcomes.csv"
)
COMPARATORS = (
    OPAL
    / "outputs"
    / "opal_cpg0012_v5_final_test"
    / "final_comparator_battery.csv"
)
CONFIG = OPAL / "config" / "opal_cpg0012_v5_final_test.json"

METHODS = [
    "always_fallback",
    "forced_activation",
    "simple_uncertainty_gate",
    "expected_net_benefit",
    "risk_only_gate",
    "opal_v5_final_test",
]
SEED = 2026082901
N_RESAMPLES = 20_000


def ratio_statistic(numerator, denominator, axis=-1):
    numerator = np.sum(numerator, axis=axis)
    denominator = np.sum(denominator, axis=axis)
    return np.divide(
        numerator,
        denominator,
        out=np.full_like(numerator, np.nan, dtype=float),
        where=denominator != 0,
    )


def bca_bound(
    numerator: np.ndarray,
    denominator: np.ndarray,
    *,
    side: str,
    seed: int,
) -> float:
    numerator = np.asarray(numerator, dtype=float)
    denominator = np.asarray(denominator, dtype=float)
    if denominator.sum() == 0:
        return float("nan")
    point = float(numerator.sum() / denominator.sum())
    if np.allclose(numerator, point * denominator):
        return point
    alternative = "less" if side == "upper" else "greater"
    result = bootstrap(
        (numerator, denominator),
        ratio_statistic,
        paired=True,
        vectorized=True,
        confidence_level=0.95,
        n_resamples=N_RESAMPLES,
        method="BCa",
        alternative=alternative,
        random_state=np.random.default_rng(seed),
        batch=500,
    )
    endpoint = (
        result.confidence_interval.high
        if side == "upper"
        else result.confidence_interval.low
    )
    return float(endpoint)


def bool_column(frame: pd.DataFrame, name: str) -> np.ndarray:
    return frame[name].astype(str).str.lower().eq("true").to_numpy()


def percentile_ratio_draws(
    numerator: np.ndarray,
    denominator: np.ndarray,
    indices: np.ndarray,
) -> np.ndarray:
    numerator_sum = np.asarray(numerator, dtype=float)[indices].sum(axis=1)
    denominator_sum = np.asarray(denominator, dtype=float)[indices].sum(axis=1)
    return np.divide(
        numerator_sum,
        denominator_sum,
        out=np.full(len(indices), np.nan, dtype=float),
        where=denominator_sum != 0,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=(HERE / "source_data" if (HERE / "source_data").is_dir() else None),
        help="Optional bundled compact source-data directory",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=HERE / "build",
        help="Output directory; compact source records are never overwritten",
    )
    parser.add_argument(
        "--include-draws",
        action="store_true",
        help="Also write the 20,000 OPAL bootstrap draws",
    )
    args = parser.parse_args()
    source_dir = args.source_dir.resolve() if args.source_dir else None
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if source_dir:
        assignments = pd.read_csv(
            source_dir / "final_preoutcome_assignments.csv",
            keep_default_na=False,
        )
        outcomes = pd.read_csv(
            source_dir / "final_outcomes.csv", keep_default_na=False
        )
        comparator_reference = pd.read_csv(
            source_dir / "final_comparator_battery.csv"
        )
        config = json.loads(
            (source_dir / "opal_cpg0012_v5_final_test.json").read_text()
        )
        unit_design = pd.read_csv(
            source_dir / "final_unit_plate_block_map.csv", dtype=str
        )
        for column in ["n_role_rows", "n_roles", "n_physical_plates"]:
            unit_design[column] = pd.to_numeric(unit_design[column])
        physical_plate_summary = pd.read_csv(
            source_dir / "physical_plate_structure.csv", dtype=str
        )
        for column in [
            "n_units",
            "n_partitions",
            "n_roles",
            "n_final_units",
        ]:
            physical_plate_summary[column] = pd.to_numeric(
                physical_plate_summary[column]
            )
        block_partition_counts = pd.read_csv(
            source_dir / "plate_block_partition_counts.csv"
        )
        block_plate_counts = (
            unit_design[["plate_map_name", "physical_plates"]]
            .assign(
                n_plates=lambda x: x["physical_plates"].str.split("|").str.len()
            )
            .groupby("plate_map_name")["n_plates"]
            .first()
        )
    else:
        roles = pd.read_csv(ROLE_MANIFEST, dtype=str, keep_default_na=False)
        assignments = pd.read_csv(ASSIGNMENTS, keep_default_na=False)
        outcomes = pd.read_csv(OUTCOMES, keep_default_na=False)
        comparator_reference = pd.read_csv(COMPARATORS)
        config = json.loads(CONFIG.read_text())

        # The pre-profile design is the authoritative mapping from each compound
        # to its four physical plates and common plate-map block.
        final_roles = roles.loc[roles["partition"].eq("FINAL_LOCK")].copy()
        unit_design = (
            final_roles.groupby("unit_id", sort=True)
            .agg(
                plate_map_name=("plate_map_name", "first"),
                n_role_rows=("replicate_role", "size"),
                n_roles=("replicate_role", "nunique"),
                n_physical_plates=("assay_plate_barcode", "nunique"),
                physical_plates=(
                    "assay_plate_barcode",
                    lambda x: "|".join(sorted(set(map(str, x)))),
                ),
            )
            .reset_index()
        )
        block_plate_counts = (
            final_roles[["plate_map_name", "assay_plate_barcode"]]
            .drop_duplicates()
            .groupby("plate_map_name")
            .size()
        )
        physical_plate_summary = (
            roles.groupby("assay_plate_barcode", sort=True)
            .agg(
                plate_map_name=("plate_map_name", "first"),
                n_units=("unit_id", "nunique"),
                n_partitions=("partition", "nunique"),
                n_roles=("replicate_role", "nunique"),
                n_final_units=(
                    "partition", lambda x: int((x == "FINAL_LOCK").sum())
                ),
            )
            .reset_index()
        )
        block_partition_counts = (
            roles.drop_duplicates(["unit_id", "partition", "plate_map_name"])
            .groupby(["plate_map_name", "partition"], sort=True)
            .size()
            .unstack(fill_value=0)
            .reset_index()
        )
    if not (
        unit_design["n_role_rows"].eq(4).all()
        and unit_design["n_roles"].eq(4).all()
        and unit_design["n_physical_plates"].eq(4).all()
    ):
        raise RuntimeError("final units do not map one-to-one to four roles/plates")

    if len(block_plate_counts) != 80 or not block_plate_counts.eq(4).all():
        raise RuntimeError("expected 80 plate-map blocks of four plates")

    joined = assignments.merge(
        outcomes,
        on=["unit_id", "partition", "feature_complete"],
        validate="one_to_one",
    ).merge(
        unit_design[["unit_id", "plate_map_name", "physical_plates"]],
        on="unit_id",
        validate="one_to_one",
    )
    if len(joined) != 11_265 or joined["plate_map_name"].nunique() != 80:
        raise RuntimeError("unexpected final join cardinality")

    truth = joined["truth"].fillna("").astype(str).to_numpy()
    measured = joined["outcome_status"].astype(str).eq("MEASURED").to_numpy()
    gain = pd.to_numeric(joined["gain"], errors="coerce").to_numpy(float)
    null = truth == "NULL"
    positive = truth == "POSITIVE"
    missing = ~measured
    lower_gain = float(config["endpoint"]["gain_bounds"][0])

    metric_rows = []
    percentile_rows = []
    sufficient_rows = []
    point_checks = []
    shared_indices = np.random.default_rng(SEED).integers(
        0, 80, size=(N_RESAMPLES, 80)
    )
    opal_percentile_draws = None
    for method_index, method in enumerate(METHODS):
        active = bool_column(joined, f"{method}_active")
        false = active & (null | missing)
        # Use sums rather than logical ORs to reproduce the frozen evaluator's
        # denominator definitions exactly.
        null_denominator = null.astype(int) + (active & missing).astype(int)
        positive_denominator = positive.astype(int) + (
            (~active) & missing
        ).astype(int)
        executed = np.zeros(len(joined), dtype=float)
        executed[active] = np.where(
            measured[active] & np.isfinite(gain[active]),
            gain[active],
            lower_gain,
        )

        work = pd.DataFrame(
            {
                "plate_map_name": joined["plate_map_name"],
                "false": false.astype(int),
                "active_null": (active & null).astype(int),
                "active_positive": (active & positive).astype(int),
                "active_ambiguous": (
                    active & (truth == "AMBIGUOUS")
                ).astype(int),
                "active_missing": (active & missing).astype(int),
                "null_denominator": null_denominator,
                "positive_active": (active & positive).astype(int),
                "positive_denominator": positive_denominator,
                "active": active.astype(int),
                "executed_sum": executed,
                "n": 1,
                "n_missing": missing.astype(int),
            }
        )
        cluster = (
            work.groupby("plate_map_name", sort=True)
            .sum(numeric_only=True)
            .reset_index()
        )
        cluster.insert(0, "method", method)
        sufficient_rows.append(cluster)

        false_point = float(cluster["false"].sum() / cluster["null_denominator"].sum())
        fdp_point = (
            float(cluster["false"].sum() / cluster["active"].sum())
            if cluster["active"].sum()
            else float("nan")
        )
        sensitivity_point = float(
            cluster["positive_active"].sum()
            / cluster["positive_denominator"].sum()
        )
        value_point = float(cluster["executed_sum"].sum() / cluster["n"].sum())

        seed0 = SEED + 100 * method_index
        false_ucb = bca_bound(
            cluster["false"].to_numpy(),
            cluster["null_denominator"].to_numpy(),
            side="upper",
            seed=seed0 + 1,
        )
        fdp_ucb = bca_bound(
            cluster["false"].to_numpy(),
            cluster["active"].to_numpy(),
            side="upper",
            seed=seed0 + 2,
        )
        sensitivity_lcb = bca_bound(
            cluster["positive_active"].to_numpy(),
            cluster["positive_denominator"].to_numpy(),
            side="lower",
            seed=seed0 + 3,
        )
        value_lcb = bca_bound(
            cluster["executed_sum"].to_numpy(),
            cluster["n"].to_numpy(),
            side="lower",
            seed=seed0 + 4,
        )
        percentile_draws = {
            "false_activation": percentile_ratio_draws(
                cluster["false"].to_numpy(),
                cluster["null_denominator"].to_numpy(),
                shared_indices,
            ),
            "false_discovery": percentile_ratio_draws(
                cluster["false"].to_numpy(),
                cluster["active"].to_numpy(),
                shared_indices,
            ),
            "positive_sensitivity": percentile_ratio_draws(
                cluster["positive_active"].to_numpy(),
                cluster["positive_denominator"].to_numpy(),
                shared_indices,
            ),
            "executed_value": percentile_ratio_draws(
                cluster["executed_sum"].to_numpy(),
                cluster["n"].to_numpy(),
                shared_indices,
            ),
        }
        percentile_rows.append(
            {
                "method": method,
                "n_compounds": len(joined),
                "n_plate_map_blocks": len(cluster),
                "n_active": int(active.sum()),
                "false_activation_point": false_point,
                "false_activation_cluster_percentile_95_ucb": float(
                    np.nanquantile(percentile_draws["false_activation"], 0.95)
                ),
                "false_discovery_point": fdp_point,
                "false_discovery_cluster_percentile_95_ucb": (
                    float(
                        np.nanquantile(
                            percentile_draws["false_discovery"], 0.95
                        )
                    )
                    if np.isfinite(percentile_draws["false_discovery"]).any()
                    else float("nan")
                ),
                "positive_sensitivity_point": sensitivity_point,
                "positive_sensitivity_cluster_percentile_95_lcb": float(
                    np.nanquantile(
                        percentile_draws["positive_sensitivity"], 0.05
                    )
                ),
                "executed_value_point": value_point,
                "executed_value_cluster_percentile_95_lcb": float(
                    np.nanquantile(percentile_draws["executed_value"], 0.05)
                ),
            }
        )
        if method == "opal_v5_final_test":
            opal_percentile_draws = pd.DataFrame(percentile_draws)
        metric_rows.append(
            {
                "method": method,
                "n_compounds": len(joined),
                "n_plate_map_blocks": len(cluster),
                "n_active": int(active.sum()),
                "false_activation_point": false_point,
                "false_activation_cluster_bca_95_ucb": false_ucb,
                "false_discovery_point": fdp_point,
                "false_discovery_cluster_bca_95_ucb": fdp_ucb,
                "positive_sensitivity_point": sensitivity_point,
                "positive_sensitivity_cluster_bca_95_lcb": sensitivity_lcb,
                "executed_value_point": value_point,
                "executed_value_cluster_bca_95_lcb": value_lcb,
            }
        )

        reference = comparator_reference.loc[
            comparator_reference["method"].eq(method)
        ].iloc[0]
        point_checks.extend(
            [
                abs(false_point - float(reference["false_activation_rate"])),
                abs(sensitivity_point - float(reference["positive_sensitivity"])),
                abs(value_point - float(reference["mean_executed_gain_worst_case"])),
            ]
        )
        if np.isfinite(fdp_point):
            point_checks.append(
                abs(
                    fdp_point
                    - float(reference["false_discovery_proportion"])
                )
            )

    metrics = pd.DataFrame(metric_rows)
    percentile_metrics = pd.DataFrame(percentile_rows)
    sufficient = pd.concat(sufficient_rows, ignore_index=True)

    opal = sufficient.loc[sufficient["method"].eq("opal_v5_final_test")]
    leave_one_out_rows = []
    for _, removed in opal.iterrows():
        kept = opal.loc[opal["plate_map_name"].ne(removed["plate_map_name"])]
        leave_one_out_rows.append(
            {
                "removed_plate_map_name": removed["plate_map_name"],
                "false_activation": kept["false"].sum()
                / kept["null_denominator"].sum(),
                "false_discovery": kept["false"].sum()
                / kept["active"].sum(),
                "positive_sensitivity": kept["positive_active"].sum()
                / kept["positive_denominator"].sum(),
                "executed_value": kept["executed_sum"].sum()
                / kept["n"].sum(),
            }
        )

    unit_design.to_csv(output_dir / "final_unit_plate_block_map.csv", index=False)
    physical_plate_summary.to_csv(
        output_dir / "physical_plate_structure.csv", index=False
    )
    block_partition_counts.to_csv(
        output_dir / "plate_block_partition_counts.csv", index=False
    )
    sufficient.to_csv(
        output_dir / "plate_block_sufficient_statistics.csv", index=False
    )
    metrics.to_csv(output_dir / "fixed_assignment_cluster_bca_metrics.csv", index=False)
    percentile_metrics.to_csv(
        output_dir / "fixed_assignment_cluster_percentile_metrics.csv", index=False
    )
    if opal_percentile_draws is None:
        raise RuntimeError("OPAL percentile draws were not produced")
    if args.include_draws:
        opal_percentile_draws.to_csv(
            output_dir / "opal_plate_block_percentile_bootstrap_draws.csv",
            index=False,
        )
    pd.DataFrame(leave_one_out_rows).to_csv(
        output_dir / "opal_leave_one_block_out.csv", index=False
    )

    opal_row = metrics.loc[metrics["method"].eq("opal_v5_final_test")].iloc[0]
    opal_percentile_row = percentile_metrics.loc[
        percentile_metrics["method"].eq("opal_v5_final_test")
    ].iloc[0]
    opal_blocks = sufficient.loc[
        sufficient["method"].eq("opal_v5_final_test")
    ]
    worst_value_block = opal_blocks.sort_values("executed_sum").iloc[0]
    qa = {
        "analysis_type": "post-hoc fixed-assignment plate-block sensitivity",
        "refit_or_reselection": False,
        "bootstrap_unit": "plate_map_name (four physical assay plates)",
        "n_physical_assay_plates": int(len(physical_plate_summary)),
        "n_plate_map_blocks": int(len(block_partition_counts)),
        "n_final_compounds": int(len(joined)),
        "each_compound_has_four_roles_on_four_distinct_plates": True,
        "each_block_has_four_physical_plates": True,
        "all_physical_plates_contain_all_three_partitions": bool(
            physical_plate_summary["n_partitions"].eq(3).all()
        ),
        "all_physical_plates_contain_all_four_roles": bool(
            physical_plate_summary["n_roles"].eq(4).all()
        ),
        "development_and_final_share_all_plate_map_blocks": bool(
            block_partition_counts[
                ["TARGET_TUNING", "TARGET_CERTIFICATION", "FINAL_LOCK"]
            ].gt(0).all(axis=None)
        ),
        "secondary_bca_method": "paired cluster BCa, one-sided nominal 95%",
        "primary_sensitivity_method": (
            "shared-index pointwise one-sided 95% cluster percentile"
        ),
        "percentile_quantile_method": "NumPy linear quantile",
        "bootstrap_resamples": N_RESAMPLES,
        "bootstrap_seed": SEED,
        "max_absolute_point_metric_difference_from_frozen_evaluator": float(
            max(point_checks)
        ),
        "point_metrics_reproduced": bool(max(point_checks) < 1e-12),
        "opal": opal_row.to_dict(),
        "opal_pointwise_cluster_percentile": opal_percentile_row.to_dict(),
        "opal_worst_executed_value_block": {
            "plate_map_name": worst_value_block["plate_map_name"],
            "n_final_compounds": int(worst_value_block["n"]),
            "n_missing_outcomes": int(worst_value_block["n_missing"]),
            "n_active": int(worst_value_block["active"]),
            "n_active_missing": int(worst_value_block["active_missing"]),
            "executed_gain_sum": float(worst_value_block["executed_sum"]),
        },
        "interpretation_boundary": (
            "The calculation conditions on the frozen gate and observed "
            "plate blocks. It is not a plate-held-out evaluation and does "
            "not account for development/final sharing of the same blocks."
        ),
    }
    (output_dir / "plate_cluster_sensitivity_qa.json").write_text(
        json.dumps(qa, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(qa, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
