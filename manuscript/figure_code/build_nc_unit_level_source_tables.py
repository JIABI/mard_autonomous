#!/usr/bin/env python3
"""Build compact, unit-level source tables used by the enlarged NC figures.

Only deterministic reductions of frozen result ledgers are performed here.
No model is fitted, no threshold is changed and no inferential endpoint is
recomputed.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parents[1]
SOURCE = ROOT / "figure_source_data"
RESULTS = WORKSPACE / "CODE_AND_RESULTS" / "OPAL_G3" / "outputs"


def build_finite_campaign_table() -> None:
    path = (
        RESULTS
        / "opal_s2_d4_internal_validation"
        / "raw"
        / "exact_decision_ledger.csv"
    )
    columns = [
        "campaign_id",
        "fixture_id",
        "q",
        "G_M_D_true",
        "G_A_D_true",
        "delta_lcb",
        "delta_ucb",
        "C_info_total",
    ]
    frame = pd.read_csv(path, usecols=columns).sort_values(
        ["fixture_id", "campaign_id", "q"], kind="mergesort"
    )
    if len(frame) != 52_094 or frame["campaign_id"].nunique() != 7_442:
        raise RuntimeError("Unexpected finite-campaign ledger dimensions")
    if frame["q"].nunique() != 7 or bool((frame["delta_lcb"] >= 0).any()):
        raise RuntimeError("Finite-campaign ledger no longer matches the frozen result")
    frame.to_csv(SOURCE / "main_fig3_unit_level_campaigns.csv.gz", index=False)

    value_path = (
        RESULTS
        / "opal_s2_d4_internal_validation"
        / "raw"
        / "campaign_value_ledger.csv"
    )
    value_columns = [
        "campaign_id",
        "fixture_id",
        "q",
        "gross_gain_selected_realized",
        "gross_gain_oracle_realized",
        "C_info_total",
        "delta_campaign_realized",
    ]
    values = pd.read_csv(value_path, usecols=value_columns).sort_values(
        ["fixture_id", "campaign_id", "q"], kind="mergesort"
    )
    if len(values) != 52_094 or values["campaign_id"].nunique() != 7_442:
        raise RuntimeError("Unexpected finite-campaign value-ledger dimensions")
    if bool((values["delta_campaign_realized"] >= 0).any()):
        raise RuntimeError("Finite-campaign fallback result no longer matches the frozen ledger")
    values.to_csv(SOURCE / "main_fig3_campaign_values.csv.gz", index=False)

    observation_path = (
        WORKSPACE
        / "CODE_AND_RESULTS"
        / "OPAL_G3"
        / "reports"
        / "s2_d4_full_three_class_certificate_v1"
        / "full_observation_ledger.csv"
    )
    observations = pd.read_csv(
        observation_path,
        usecols=[
            "q",
            "channel_identity_mixture_p",
            "S",
            "selected_action",
            "deployed_action",
            "state",
            "active",
            "n_pairs",
            "n_complements",
            "delta_lcb",
            "delta_ucb",
        ],
    ).sort_values(["q", "channel_identity_mixture_p", "S"], kind="mergesort")
    expected_q = {2, 4, 6, 8, 10, 12, 14}
    expected_p = {0.70, 0.80, 0.92}
    if len(observations) != 1_113:
        raise RuntimeError("Unexpected exact-observation ledger dimensions")
    if set(observations["q"].unique()) != expected_q:
        raise RuntimeError("Unexpected registered-look support in exact-observation ledger")
    if set(observations["channel_identity_mixture_p"].unique()) != expected_p:
        raise RuntimeError("Unexpected identity-mixture support in exact-observation ledger")
    if bool(observations["active"].any()) or set(observations["state"].unique()) != {"INDETERMINATE"}:
        raise RuntimeError("Exact-observation states no longer match the frozen certificate")
    if set(observations["deployed_action"].unique()) != {2}:
        raise RuntimeError("The exact certificate no longer deploys fallback throughout")
    if observations["selected_action"].value_counts().sort_index().to_dict() != {0: 214, 1: 1, 2: 898}:
        raise RuntimeError("Nominal-action counts no longer match the frozen exact ledger")
    if int(observations["n_pairs"].min()) != 31 or int(observations["n_pairs"].max()) != 1_649:
        raise RuntimeError("Exact-state pair-count range no longer matches the frozen ledger")
    if bool((observations["delta_lcb"] >= 0).any()):
        raise RuntimeError("The exact-state lower bound unexpectedly crosses zero")
    if abs(float(observations["delta_lcb"].max()) + 0.06875) > 1e-12:
        raise RuntimeError("The best exact-state lower bound no longer matches the frozen ledger")
    observations.to_csv(SOURCE / "main_fig3_exact_observation_states.csv", index=False)


def build_simulator_fixture_value_table() -> None:
    base = RESULTS / "opal_frontier_g3_d6_independent_validation_v1" / "raw"
    outcomes = pd.read_csv(
        base / "potential_outcome_ledger.csv",
        usecols=["partition", "campaign_id", "greedy_delta"],
    )
    scores = pd.read_csv(
        base / "campaign_diagnostic_score_ledger.csv",
        usecols=["partition", "fixture_id", "campaign_id", "diagnostic_score"],
    )
    values = (
        outcomes.loc[outcomes["partition"].eq("POSITIVE_VALIDATION")]
        .groupby("campaign_id", as_index=False)["greedy_delta"]
        .mean()
        .merge(
            scores.loc[scores["partition"].eq("POSITIVE_VALIDATION")],
            on="campaign_id",
            how="inner",
            validate="one_to_one",
        )
    )
    tau = 0.01808060981095313
    values["active"] = values["diagnostic_score"].gt(tau)
    values["gated_delta"] = values["greedy_delta"].where(values["active"], 0.0)
    values = values.sort_values("fixture_id", kind="mergesort")
    if len(values) != 500 or int(values["active"].sum()) != 342:
        raise RuntimeError("Unexpected positive-fixture ledger dimensions")
    if abs(values["gated_delta"].mean() - 0.03527521363682372) > 1e-12:
        raise RuntimeError("Gated value no longer matches the frozen summary")
    if abs(values["greedy_delta"].mean() - 0.03518918804469404) > 1e-12:
        raise RuntimeError("Forced-activation value no longer matches the frozen summary")
    values.to_csv(SOURCE / "main_fig5_positive_fixture_values.csv", index=False)


def main() -> None:
    SOURCE.mkdir(parents=True, exist_ok=True)
    build_finite_campaign_table()
    build_simulator_fixture_value_table()


if __name__ == "__main__":
    main()
