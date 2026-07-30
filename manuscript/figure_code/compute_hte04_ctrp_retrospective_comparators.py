#!/usr/bin/env python3
"""Post-lock static CTRP comparator reanalysis for Supplementary Table 17.

This script writes results to stdout only. It uses the already-opened HTE04
archive and therefore cannot create or replace prospective evidence.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta, t


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "CODE_AND_RESULTS" / "OPAL_G3" / "outputs"
CAL = OUT / "opal_hte03_ctrp_calibration_v1"
ASSIGN = OUT / "opal_hte04_ctrp_assignment_v1"
LOCK = OUT / "opal_hte04_ctrp_independent_evaluation_v1"

ACTIONS = ("K1", "K2", "K4")
SLOTS = {"K1": 1, "K2": 2, "K4": 4}
LAMBDA = 0.01
RISK_ALPHA = 0.005
RISK_TARGET = 0.05
VALUE_ALPHA = 0.025


def cp_upper(k: int, n: int, alpha: float = RISK_ALPHA) -> float:
    if k == n:
        return 1.0
    return float(beta.ppf(1.0 - alpha, k + 1, n - k))


def cp_interval(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return lo, hi


def t_lcb(values: np.ndarray, alpha: float = VALUE_ALPHA) -> float:
    values = np.asarray(values, dtype=float)
    mean = float(values.mean())
    sd = float(values.std(ddof=1))
    if sd == 0:
        return mean
    return mean - float(t.ppf(1 - alpha, len(values) - 1)) * sd / math.sqrt(
        len(values)
    )


def reconstruct_locked() -> pd.DataFrame:
    assignments = pd.read_csv(
        ASSIGN / "raw" / "locked_policy_assignment_preoutcome.csv",
        dtype={"family_id": str},
    )
    outcomes = pd.read_csv(
        LOCK / "raw" / "locked_response_outcomes.csv",
        dtype={"family_id": str, "master_cpd_id": str},
    )
    efficacy = outcomes.set_index(["family_id", "master_cpd_id"])["efficacy"]

    rows = []
    for assignment in assignments.to_dict("records"):
        values = {}
        for action in ACTIONS:
            compound_ids = str(assignment[f"{action}_compound_ids"]).split("|")
            values[action] = (
                max(
                    float(efficacy.loc[(str(assignment["family_id"]), compound_id)])
                    for compound_id in compound_ids
                )
                - LAMBDA * (SLOTS[action] - 1)
            )
        oracle = max(ACTIONS, key=lambda action: (values[action], -SLOTS[action]))
        headroom = values[oracle] - values["K2"]
        truth = (
            "NULL"
            if headroom <= 0.01 + 1e-12
            else "POSITIVE"
            if headroom >= 0.05 - 1e-12
            else "AMBIGUOUS"
        )
        rows.append(
            {
                **assignment,
                **{f"value_{action}": value for action, value in values.items()},
                "oracle_headroom": headroom,
                "truth": truth,
            }
        )

    frame = pd.DataFrame(rows)
    official = pd.read_csv(
        LOCK / "raw" / "locked_family_primary_evaluation.csv",
        dtype={"family_id": str},
        keep_default_na=False,
    ).set_index("family_id")
    check = frame.set_index("family_id")
    assert np.allclose(check["value_K2"], official["fixed_measured_value"])
    assert np.allclose(check["oracle_headroom"], official["oracle_headroom"])
    assert (check["truth"] == official["truth_stratum_evaluation_only"]).all()
    return frame


def select_calibration_rules() -> dict:
    thresholds = pd.read_csv(CAL / "raw" / "tau_calibration_ledger.csv")
    units = pd.read_csv(CAL / "raw" / "tau_unit_evaluation.csv")

    risk_eligible = thresholds.loc[
        thresholds["false_activation_cp_upper"] <= RISK_TARGET
    ]
    ltt_tau = float(risk_eligible.iloc[0]["tau"]) if len(risk_eligible) else None

    strict = []
    family_size = thresholds["tau"].nunique()
    for threshold, group in units.groupby("tau", sort=True):
        row = thresholds.loc[thresholds["tau"] == threshold].iloc[0]
        lower = t_lcb(
            group["paired_gain_vs_fixed"].to_numpy(),
            alpha=VALUE_ALPHA / family_size,
        )
        if (
            row["false_activation_cp_upper"] <= RISK_TARGET
            and int(row["total_activations"]) > 0
            and lower > 0
        ):
            strict.append(float(threshold))

    enb_calibration = units.loc[
        units["tau"] == 0.0, "paired_gain_vs_fixed"
    ].to_numpy()
    return {
        "ltt_crc_tau": ltt_tau,
        "cspi_mt_tau": strict[0] if strict else None,
        "hcpi_enb_calibration_mean": float(enb_calibration.mean()),
        "hcpi_enb_calibration_lcb": t_lcb(enb_calibration),
    }


def evaluate(frame: pd.DataFrame, name: str, actions: pd.Series) -> dict:
    actions = actions.astype(str)
    executed = np.array(
        [frame.loc[index, f"value_{action}"] for index, action in actions.items()]
    )
    gain = executed - frame["value_K2"].to_numpy()
    active = actions.to_numpy() != "K2"
    null = frame["truth"].to_numpy() == "NULL"
    positive = frame["truth"].to_numpy() == "POSITIVE"
    false = int(np.sum(active & null))
    true_positive = int(np.sum(active & positive))
    positive_n = int(positive.sum())
    sensitivity_interval = cp_interval(true_positive, positive_n)

    return {
        "method": name,
        "false_activation": f"{false}/{int(null.sum())}",
        "false_activation_cp_ucb_99_5": cp_upper(false, int(null.sum())),
        "activation": f"{int(active.sum())}/{len(frame)}",
        "coverage": float(active.mean()),
        "positive_sensitivity": f"{true_positive}/{positive_n}",
        "positive_sensitivity_ci95": sensitivity_interval,
        "mean_executed_gain": float(gain.mean()),
        "paired_t_lcb_97_5": t_lcb(gain),
        "total_executed_gain": float(gain.sum()),
        "mean_action_cost": float(
            np.mean([LAMBDA * (SLOTS[action] - 1) for action in actions])
        ),
        "fallback_frequency": float(1.0 - active.mean()),
        "selected_action_counts": actions.value_counts().sort_index().to_dict(),
    }


def main() -> None:
    frame = reconstruct_locked()
    selected = select_calibration_rules()
    enb = frame["candidate_action"]
    default = pd.Series("K2", index=frame.index)

    uncertainty = pd.Series(
        np.where(frame["score"] > 1.96, enb, "K2"), index=frame.index
    )
    ltt = pd.Series(
        np.where(frame["score"] > selected["ltt_crc_tau"], enb, "K2"),
        index=frame.index,
    )
    opal = pd.Series(
        np.where(frame["score"] > 0.5, enb, "K2"), index=frame.index
    )
    hcpi = enb if selected["hcpi_enb_calibration_lcb"] > 0 else default
    cspi = (
        pd.Series(
            np.where(frame["score"] > selected["cspi_mt_tau"], enb, "K2"),
            index=frame.index,
        )
        if selected["cspi_mt_tau"] is not None
        else default
    )

    policies = [
        ("always-K2", default),
        ("always-K4 forced activation", pd.Series("K4", index=frame.index)),
        ("ENB / forced learned candidate", enb),
        ("simple 1.96-SE uncertainty gate", uncertainty),
        ("HCPI-style global LCB gate", hcpi),
        ("LTT/CRC-like exact-risk threshold", ltt),
        ("CSPI-MT-style multiplicity gate", cspi),
        ("OPAL current frozen tau=0.5", opal),
    ]
    result = {
        "status": "RETROSPECTIVE_POST_LOCK_ONLY",
        "locked_truth_counts": frame["truth"].value_counts().sort_index().to_dict(),
        "calibration_selections": selected,
        "policy_metrics": [
            evaluate(frame, method, actions) for method, actions in policies
        ],
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
