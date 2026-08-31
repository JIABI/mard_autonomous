#!/usr/bin/env python3
"""Validate the publication-facing counts and estimates used across text and figures."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "figure_source_data"


def close(observed: float, expected: float, *, atol: float = 5e-10) -> None:
    if not np.isclose(float(observed), float(expected), atol=atol, rtol=0):
        raise AssertionError(f"observed {observed!r} != expected {expected!r}")


def validate_cell_painting() -> None:
    assignments = pd.read_csv(SOURCE / "cell_painting_final_preoutcome_assignments.csv")
    outcomes = pd.read_csv(SOURCE / "cell_painting_final_outcomes.csv")
    battery = pd.read_csv(SOURCE / "cell_painting_final_comparator_battery.csv").set_index("method")
    assert len(assignments) == len(outcomes) == 11_265
    assert assignments["unit_id"].is_unique and outcomes["unit_id"].is_unique
    assert set(assignments["unit_id"]) == set(outcomes["unit_id"])
    assert int(assignments["opal_v5_final_test_active"].sum()) == 595
    assert int(assignments["expected_net_benefit_active"].sum()) == 10_815
    assert int(assignments["forced_activation_active"].sum()) == 11_265

    opal = battery.loc["opal_v5_final_test"]
    enb = battery.loc["expected_net_benefit"]
    close(opal["activation_coverage"], 595 / 11_265)
    close(opal["false_activation_95_ucb"], 0.0517761058858491)
    close(opal["false_discovery_95_ucb"], 0.3796601543099299)
    close(opal["positive_sensitivity_95_lcb"], 0.0540536613404364)
    close(opal["executed_value_95_bca_lcb"], 0.0012286264303045)
    assert int(opal["additional_wells_authorized"]) == 1_190
    close(enb["activation_coverage"], 10_815 / 11_265)
    close(enb["false_activation_95_ucb"], 0.9713927232044104)
    assert int(enb["additional_wells_authorized"]) == 21_630


def validate_cell_painting_real_data_supplement() -> None:
    units = pd.read_csv(SOURCE / "supp_fig_s10_cell_painting_units.csv")
    bootstrap = pd.read_csv(SOURCE / "supp_fig_s10_block_bootstrap_executed_value.csv")
    leave_one_out = pd.read_csv(SOURCE / "supp_fig_s10_leave_one_block_out_executed_value.csv")
    cost = pd.read_csv(SOURCE / "supp_fig_s10_fixed_assignment_value_by_cost.csv")

    assert len(units) == 11_265 and units["unit_id"].is_unique
    measured = units.loc[units["measured_outcome"].astype(bool)]
    technical = units.loc[~units["measured_outcome"].astype(bool)]
    assert len(measured) == 11_002 and len(technical) == 263
    assert int(measured["opal_selected"].sum()) == 586
    assert int((~measured["opal_selected"].astype(bool)).sum()) == 10_416
    assert int(technical["feature_complete"].sum()) == 129
    assert int((~technical["feature_complete"].astype(bool)).sum()) == 134
    assert int(technical["opal_selected"].sum()) == 9
    assert int(measured["opal_selected"].sum() + technical["opal_selected"].sum()) == 595
    close(measured["predicted_gain"].corr(measured["realized_gain"]), 0.08964901775500933)
    assert len(bootstrap) == 20_000
    assert len(leave_one_out) == 80
    assert set(cost["assignments_fixed_from_cost"].unique()) == {0.02}
    assert not cost["gate_retrained"].astype(bool).any()
    assert not cost["gate_reselected"].astype(bool).any()


def validate_lincs() -> None:
    calibration = pd.read_csv(SOURCE / "lincs_calibration_candidates_publication.csv")
    aggregate = json.loads((SOURCE / "lincs_partition_aggregates_publication.json").read_text())
    design = aggregate["design"]
    assert len(calibration) == 29
    assert design["complete_episodes"] == 4_049
    assert design["components"] == 105
    assert design["component_split"] == {
        "LEARN": 42,
        "CALIBRATION": 21,
        "CERTIFICATION": 21,
        "FINAL": 21,
    }
    assert design["episode_split"] == {
        "LEARN": 1_649,
        "CALIBRATION": 750,
        "CERTIFICATION": 790,
        "FINAL": 860,
    }
    selected = aggregate["calibration_reconstitution"]["selected"]
    assert selected["threshold_index_zero_based"] == 11
    close(selected["threshold"], -0.06)
    assert selected["acquisitions"] == 706
    close(selected["component_equal_activation_fraction"], 0.9407096171802054)
    close(selected["fdp_point_estimate"], 0.4266581771190066)
    close(selected["aggregate_value"], 0.037037097215745766)

    certification = aggregate["certification"]
    final = aggregate["final"]
    assert certification["selected_primary_episodes"] == 790
    assert final["selected_primary_episodes"] == 860
    close(certification["fdp_point_estimate"], 0.3554799697656841)
    close(final["fdp_point_estimate"], 0.3991737098879956)
    close(certification["value_mean"], 0.04358055513178289)
    close(final["value_mean"], 0.042949006074458625)
    close(certification["value_lcb_95_uncertainty_only"], -1.0247037433142263)
    close(final["value_lcb_95_uncertainty_only"], -1.0253352923715506)


def validate_ctrp() -> None:
    ctrp = pd.read_csv(SOURCE / "extended_data_fig7b_score_headroom.csv")
    dose = pd.read_csv(SOURCE / "main_fig6_ctrp_all_positive_dose_response.csv")
    structures = pd.read_csv(SOURCE / "extended_data_fig7a_frozen_compound_structures.csv")
    assert len(ctrp) == 254
    strata = ctrp["truth_stratum_evaluation_only"].fillna("NULL").value_counts().to_dict()
    assert strata == {"NULL": 244, "POSITIVE": 7, "AMBIGUOUS": 3}
    assert not ctrp["active"].astype(bool).any()
    close(ctrp["score"].max(), 0.3454241963716524)
    close(ctrp["score"].corr(ctrp["oracle_headroom"], method="spearman"), 0.008692925431884145)
    close(ctrp.loc[ctrp["truth_stratum_evaluation_only"].eq("POSITIVE"), "oracle_headroom"].mean(), 0.20541857142857137)
    assert len(dose) == 433
    assert dose["family_id"].nunique() == 7
    assert dose["cpd_name"].nunique() == 4
    assert dose.groupby(["family_id", "cpd_name"]).ngroups == 28
    close(dose["cpd_avg_pv"].max(), 1.6148, atol=5e-4)
    assert len(structures) == 4 and structures["cpd_name"].nunique() == 4


def main() -> None:
    validate_cell_painting()
    validate_cell_painting_real_data_supplement()
    validate_lincs()
    validate_ctrp()
    print("PUBLICATION_VALUE_VALIDATION_PASS")


if __name__ == "__main__":
    main()
