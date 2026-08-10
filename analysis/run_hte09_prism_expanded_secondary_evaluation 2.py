#!/usr/bin/env python3
"""Evaluate the sealed HTE09 assignments on PRISM 19Q4 secondary AUC."""
from __future__ import annotations

import hashlib
import json
import math
import platform
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn

import run_hte09_prism_expanded_primary_development as h9


ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "config/opal_hte09_prism_expanded_panel_v1.json"
POLICY = ROOT / "config/opal_hte09_prism_expanded_policy_v1.json"
PROTOCOL = (
    ROOT / "protocol/OPAL_HTE09_PRISM_EXPANDED_ENDPOINT_LOCK_PROTOCOL_V1.md"
)
REGISTRY = ROOT / "governance/OPAL_HTE09_PRISM_SECONDARY_CELL_REGISTRY_V1.csv"
ASSIGNMENT_DIR = (
    ROOT / "outputs/opal_hte09_prism_expanded_secondary_assignment_v1"
)
ASSIGNMENTS = ASSIGNMENT_DIR / "secondary_preoutcome_assignments.csv"
ASSIGNMENT_SEAL = ASSIGNMENT_DIR / "assignment_seal.json"
OUTCOME = (
    ROOT
    / "external_data/hte/PRISM19Q4_secondary/raw/"
    "secondary-screen-dose-response-curve-parameters.csv"
)
OUTPUT = ROOT / "outputs/opal_hte09_prism_expanded_secondary_endpoint_lock_v1"
REPORT = ROOT / "reports/opal_hte09_prism_expanded_secondary_endpoint_lock_v1"
OFFICIAL_MD5 = "e629b9d505ad3d6bf65fde96f1c54bee"
SCREEN_PRIORITY = ("MTS010", "MTS006", "MTS005", "HTS002")


class HTE09EvaluationError(RuntimeError):
    """Fail-closed HTE09 endpoint evaluation error."""


def digest_file(path: Path, algorithm: str) -> str:
    digest = hashlib.new(algorithm)
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_file(path: Path) -> str:
    return digest_file(path, "sha256")


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, default=h9.h5.json_default)
        + "\n"
    )


def load_chain() -> tuple[dict[str, Any], dict[str, Any], pd.DataFrame]:
    panel = json.loads(PANEL.read_text())
    policy = json.loads(POLICY.read_text())
    seal = json.loads(ASSIGNMENT_SEAL.read_text())
    assignments = pd.read_csv(
        ASSIGNMENTS, dtype={"depmap_id": str}, keep_default_na=False
    )
    if (
        digest_file(OUTCOME, "md5") != OFFICIAL_MD5
        or seal["assignments_sha256"] != sha256_file(ASSIGNMENTS)
        or seal["secondary_outcome_file_present_at_seal"]
        or seal["secondary_outcome_body_rows_read"] != 0
        or seal["panel_sha256"] != sha256_file(PANEL)
        or seal["policy_sha256"] != sha256_file(POLICY)
        or seal["protocol_sha256"] != sha256_file(PROTOCOL)
        or len(assignments) != 568
        or assignments["depmap_id"].duplicated().any()
        or assignments["outcome_values_used"].astype(str).str.lower().ne(
            "false"
        ).any()
    ):
        raise HTE09EvaluationError("assignment/outcome governance chain failed")
    return panel, policy, assignments


def read_selected_outcomes(
    panel: dict[str, Any], registry: pd.DataFrame
) -> tuple[pd.DataFrame, dict[str, Any], pd.DataFrame]:
    pert_to_name = {
        str(item["pert_id"]): str(item["compound_key"])
        for item in panel["compounds"]
    }
    selected_pert_ids = set(pert_to_name)
    registry_ids = set(registry["depmap_id"].astype(str))
    chunks = []
    total_rows = 0
    selected_rows = 0
    columns = [
        "broad_id",
        "depmap_id",
        "ccle_name",
        "screen_id",
        "r2",
        "auc",
        "name",
        "passed_str_profiling",
        "row_name",
    ]
    for chunk in pd.read_csv(
        OUTCOME, usecols=columns, chunksize=200_000, low_memory=False
    ):
        total_rows += len(chunk)
        chunk["pert_id"] = chunk["broad_id"].astype(str).str.extract(
            r"(BRD-[A-Z]\d{8})", expand=False
        )
        keep = (
            chunk["pert_id"].isin(selected_pert_ids)
            & chunk["depmap_id"].astype(str).isin(registry_ids)
            & chunk["passed_str_profiling"].astype(str).str.lower().eq("true")
        )
        selected = chunk.loc[keep].copy()
        selected_rows += len(selected)
        if not selected.empty:
            chunks.append(selected)
    if not chunks:
        raise HTE09EvaluationError("no selected secondary outcome rows")
    data = pd.concat(chunks, ignore_index=True)
    data["auc"] = pd.to_numeric(data["auc"], errors="coerce")
    data["r2"] = pd.to_numeric(data["r2"], errors="coerce")
    data = data.loc[np.isfinite(data["auc"])].copy()
    priority = {screen: index for index, screen in enumerate(SCREEN_PRIORITY)}
    data["screen_priority_rank"] = data["screen_id"].map(priority).fillna(99)
    data = data.sort_values(
        [
            "depmap_id",
            "pert_id",
            "screen_priority_rank",
            "broad_id",
            "row_name",
        ],
        kind="mergesort",
    )
    duplicate_candidates = int(
        data.duplicated(["depmap_id", "pert_id"], keep=False).sum()
    )
    resolved = data.drop_duplicates(
        ["depmap_id", "pert_id"], keep="first"
    ).copy()
    resolved["compound_key"] = resolved["pert_id"].map(pert_to_name)
    matrix = resolved.pivot(
        index="depmap_id", columns="compound_key", values="auc"
    ).reindex(
        index=registry["depmap_id"].astype(str),
        columns=[str(item["compound_key"]) for item in panel["compounds"]],
    )
    matrix.index.name = "depmap_id"
    audit = {
        "outcome_total_rows_read": total_rows,
        "selected_rows_before_resolution": selected_rows,
        "selected_finite_auc_rows": int(len(data)),
        "duplicate_candidate_rows": duplicate_candidates,
        "resolved_cell_drug_rows": int(len(resolved)),
        "n_registered_cell_lines": len(registry),
        "n_panel_drugs": len(panel["compounds"]),
        "finite_outcomes_per_cell_quantiles": {
            str(key): float(value)
            for key, value in matrix.notna()
            .sum(axis=1)
            .quantile([0, 0.1, 0.25, 0.5, 0.75, 0.9, 1])
            .items()
        },
        "resolved_screen_counts": resolved["screen_id"]
        .value_counts()
        .to_dict(),
        "convergence_column_present": False,
        "schema_deviation": (
            "OFFICIAL_README_LISTS_CONVERGENCE_BUT_RELEASED_FILE_HAS_NO_"
            "CONVERGENCE_COLUMN; NO_POST_OUTCOME_R2_FILTER_WAS_SUBSTITUTED"
        ),
    }
    return matrix, audit, resolved


def policy_rows_from_assignment(
    actual: pd.DataFrame,
    selected_actions: pd.Series,
    policy_name: str,
    panel: dict[str, Any],
) -> pd.DataFrame:
    selected_actions = selected_actions.reindex(actual["depmap_id"].astype(str))
    if selected_actions.isna().any():
        raise HTE09EvaluationError(f"{policy_name} assignment alignment failed")
    rows = []
    slots = panel["actions"]["slots"]
    lam = float(panel["outcome_contract"]["lambda_after_scaling"])
    for record, action in zip(
        actual.to_dict("records"), selected_actions.astype(str)
    ):
        if action not in ("K2", "K4"):
            raise HTE09EvaluationError(f"invalid action for {policy_name}")
        active = action != "K2"
        gain = float(record[f"measured_value_{action}"]) - float(
            record["measured_value_K2"]
        )
        rows.append(
            {
                **record,
                "policy": policy_name,
                "threshold": "",
                "selected_action": action,
                "active": active,
                "fallback": not active,
                "paired_gain_vs_K2": gain,
                "beneficial_activation": bool(active and gain > 0),
                "harmful_activation": bool(active and gain < 0),
                "selected_slots": int(slots[action]),
                "incremental_action_cost_vs_K2": lam
                * (int(slots[action]) - int(slots["K2"])),
            }
        )
    return pd.DataFrame(rows)


def main() -> int:
    if OUTPUT.exists() or REPORT.exists():
        print("refusing to overwrite versioned HTE09 evaluation", file=sys.stderr)
        return 1
    panel, policy, assignments = load_chain()
    registry = pd.read_csv(
        REGISTRY, dtype=str, keep_default_na=False
    ).sort_values("registry_order")
    outcomes, outcome_audit, resolved = read_selected_outcomes(panel, registry)

    ranking_columns = [
        "depmap_id",
        *[
            item
            for rank in range(1, 5)
            for item in (
                f"rank_{rank}_index",
                f"rank_{rank}_compound",
                f"rank_{rank}_predicted_efficacy",
            )
        ],
    ]
    candidate_columns = [
        "depmap_id",
        "candidate_action",
        "raw_predicted_gain_vs_K2",
        "candidate_benefit_probability",
        "candidate_harm_probability",
        "harm_screen_pass",
        "score",
    ]
    actual = h9.actual_frame(
        outcomes,
        assignments[ranking_columns],
        assignments[candidate_columns],
        panel,
        40,
    )
    assignment_index = assignments.set_index("depmap_id")
    certified = policy_rows_from_assignment(
        actual,
        assignment_index["selected_action"],
        "opal-hte09-certified",
        panel,
    )
    frozen_candidate_action = assignment_index["candidate_action"].where(
        assignment_index["candidate_action"].eq("K4"), "K2"
    )
    candidate_gate = policy_rows_from_assignment(
        actual,
        frozen_candidate_action,
        "preoutcome-candidate-gate-noncertified",
        panel,
    )
    always_k2 = h9.policy_rows(actual, "always-K2", None, panel)
    always_k4 = h9.policy_rows(actual, "always-K4", None, panel)
    always_k1 = h9.policy_rows(actual, "always-K1", None, panel)

    summaries = {
        "schema": "OPAL_HTE09_PRISM_SECONDARY_ENDPOINT_RESULTS_V1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "evidence_status": (
            "ONE_SHOT_ASSAY_ENDPOINT_HELD_OUT_PUBLIC_ARCHIVE; "
            "SAME_CELL_LINE_REGISTRY; NOT_TEMPORALLY_FORWARD_OR_NEWLY_"
            "GENERATED_EXTERNAL_DATA"
        ),
        "certified_policy": h9.summarize(certified, policy),
        "preoutcome_candidate_gate_noncertified": h9.summarize(
            candidate_gate, policy
        ),
        "always_K2": h9.summarize(always_k2, policy),
        "always_K4": h9.summarize(always_k4, policy),
        "always_K1": h9.summarize(always_k1, policy),
        "outcome_audit": outcome_audit,
        "protocol_deviation": {
            "present": True,
            "reason": (
                "The official README describes a convergence field, but the "
                "released curve-parameter CSV has no convergence column."
            ),
            "fail_closed_response": (
                "No r2 threshold or other outcome-dependent replacement was "
                "introduced; all finite AUC values were retained."
            ),
            "effect_on_claim": (
                "Results require explicit schema-deviation disclosure and "
                "cannot be represented as perfectly protocol-conformant."
            ),
        },
    }

    OUTPUT.mkdir(parents=True)
    REPORT.mkdir(parents=True)
    outcomes.reset_index().to_csv(
        OUTPUT / "resolved_secondary_auc_matrix.csv", index=False
    )
    resolved.to_csv(OUTPUT / "resolved_secondary_long_rows.csv", index=False)
    actual.to_csv(OUTPUT / "secondary_actual_values.csv", index=False)
    certified.to_csv(OUTPUT / "certified_policy_rows.csv", index=False)
    candidate_gate.to_csv(
        OUTPUT / "preoutcome_candidate_gate_rows.csv", index=False
    )
    always_k2.to_csv(OUTPUT / "always_K2_rows.csv", index=False)
    always_k4.to_csv(OUTPUT / "always_K4_rows.csv", index=False)
    always_k1.to_csv(OUTPUT / "always_K1_rows.csv", index=False)
    write_json(OUTPUT / "results_summary.json", summaries)

    manifest = {
        "schema": "OPAL_HTE09_PRISM_SECONDARY_EVALUATION_MANIFEST_V1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source": {
            "doi": "10.6084/m9.figshare.9393293.v4",
            "figshare_file_id": 20237739,
            "official_md5": OFFICIAL_MD5,
            "observed_md5": digest_file(OUTCOME, "md5"),
            "observed_sha256": sha256_file(OUTCOME),
        },
        "input_hashes": {
            "panel": sha256_file(PANEL),
            "policy": sha256_file(POLICY),
            "protocol": sha256_file(PROTOCOL),
            "registry": sha256_file(REGISTRY),
            "assignments": sha256_file(ASSIGNMENTS),
            "assignment_seal": sha256_file(ASSIGNMENT_SEAL),
        },
        "output_hashes": {
            path.name: sha256_file(path)
            for path in sorted(OUTPUT.iterdir())
            if path.is_file()
        },
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "sklearn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
        "implementation_sha256": sha256_file(Path(__file__).resolve()),
    }
    write_json(OUTPUT / "evaluation_manifest.json", manifest)

    interpretation = f"""# HTE09 expanded PRISM endpoint-lock interpretation

## Bottom line

The 48-drug expansion produced **{summaries['certified_policy']['truth_counts']['POSITIVE']} POSITIVE**, **{summaries['certified_policy']['truth_counts']['AMBIGUOUS']} AMBIGUOUS**, and **{summaries['certified_policy']['truth_counts']['NULL']} NULL** evaluable secondary cell lines. This directly tests whether the four-drug panel was opportunity-poor.

The certified HTE09 policy remained the preregistered fallback because no primary-development threshold jointly passed risk, sensitivity, coverage and positive-LCB requirements. Its secondary result is therefore {summaries['certified_policy']['positive_sensitivity']} POSITIVE sensitivity, {summaries['certified_policy']['false_activation']} false activation and a mean executed gain of {summaries['certified_policy']['mean_executed_gain']:.6g}.

The outcome-blind candidate gate was frozen before the AUC file was downloaded but was **not certified** on primary development. On the secondary endpoint it activated {summaries['preoutcome_candidate_gate_noncertified']['activation']}, reached {summaries['preoutcome_candidate_gate_noncertified']['positive_sensitivity']} POSITIVE sensitivity, had {summaries['preoutcome_candidate_gate_noncertified']['false_activation']} false activations, and achieved mean gain {summaries['preoutcome_candidate_gate_noncertified']['mean_executed_gain']:.6g} with one-sided 97.5% LCB {summaries['preoutcome_candidate_gate_noncertified']['paired_t_lcb_97_5']:.6g}. These numbers are diagnostic and may not be substituted for the certified fallback result.

## Evidence boundary

This is a one-shot held-out assay endpoint from a public archive, not a new prospective experiment. All 568 registered secondary cell lines occur in the 23Q2 registry, so the lock is endpoint-held-out rather than independent-unit validation. The released curve file also omits the convergence column described by its README. No post-outcome r2 filter was introduced; all finite AUC values were retained, and the schema deviation must be disclosed.
"""
    (REPORT / "RESULTS_INTERPRETATION.md").write_text(interpretation)
    print(json.dumps(summaries, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
