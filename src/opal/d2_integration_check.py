"""OPAL-G3 D2 PRODUCTION integration guard (fails closed on disconnection).

Verifies that the production D2 generator genuinely consumes the corrected method: imports
mechbelief + exercise, uses the vector coordinate posterior + reserve/exercise executor, and
does NOT use the old scalar-marginal / forced-use path for full OPAL. Combines static source
inspection with an output check when a smoke output directory is provided.
"""
from __future__ import annotations

import inspect
from pathlib import Path

from . import generate_d2
from .governance import load_config

REQUIRED_IMPORTS = ["mechbelief", "evaluate_capacity_policy", "cost_contract"]
REQUIRED_CALLS = ["prior_from_survey", "probe_evoi_decision", "crossfit_coordinate_value",
                  "evaluate_capacity_policy(", "predict_belief", ".update(", "episode_ledger", "_order(",
                  "crossfit_perk", "MechAware", "mech_of[", "_require_phase_frozen"]
FORBIDDEN_IN_PRODUCTION = ["belief_pk_from_marginal", "true_marginal", "acquire_probes_for", "probe_menu"]
REQUIRED_CONFIG_CONSUMED = {"d2_commitment_modes": "d2_commitment_modes", "d2_probe_contract": "registered_probes",
                            "d2_mechanism_grid": "make_d2_banks", "d2_inference": "d2_inference",
                            "observable_information_contract": "observable_information_contract", "evoi": '["evoi"]'}
DESCRIPTIVE_ONLY_FIELDS = {"d2_development_design"}
REQUIRED_RAW_TABLES = [
    "bank_manifest", "mechanism_parameters", "survey_observation_events", "coordinate_prior_events",
    "probe_observation_events", "coordinate_posterior_events", "underwriter_fold_assignments",
    "underwriter_crossfit_predictions", "counterfactual_episode_outcomes", "reservation_decision_events",
    "exercise_decision_events", "spot_purchase_events", "policy_assignment_ledger", "resource_cost_ledger",
    "action_propensity_log", "fleet_label_acquisition_events", "crn_seed_manifest", "model_artifact_manifest",
    "commitment_contract", "probe_contract", "model_training_cost_ledger", "resource_cost_ledger", "oracle_selection_events", "oracle_evaluation_episode_ledger",
]


def check_config(config_path, smoke_output=None) -> dict:
    cfg = load_config(config_path)
    src = inspect.getsource(generate_d2)
    problems = []
    for imp in REQUIRED_IMPORTS:
        if imp not in src:
            problems.append(f"production does not reference {imp}")
    missing_calls = [c for c in REQUIRED_CALLS if c not in src]
    forbidden = [f for f in FORBIDDEN_IN_PRODUCTION if f in src]
    disconnected = []
    for field, token in REQUIRED_CONFIG_CONSUMED.items():
        if field in cfg and token not in src:
            disconnected.append({"field": field, "expected_token": token})
    for field in cfg:
        if field.startswith("d2_") and field not in REQUIRED_CONFIG_CONSUMED and field not in DESCRIPTIVE_ONLY_FIELDS:
            disconnected.append({"field": field, "expected_token": "UNCLASSIFIED_D2_FIELD"})

    out_problems = []
    if smoke_output is not None:
        raw = Path(smoke_output) / "raw"
        for t in REQUIRED_RAW_TABLES:
            if not (raw / f"{t}.csv").is_file():
                out_problems.append(f"missing raw table {t}.csv")
        # full-OPAL outcomes must come from evaluate_capacity_policy: exercise events must exist
        if (raw / "exercise_decision_events.csv").is_file():
            import csv
            has = any(True for _ in csv.DictReader(open(raw / "exercise_decision_events.csv")))
            if not has:
                out_problems.append("no exercise decision events emitted")
        # three distinct probe coordinates must appear
        if (raw / "probe_observation_events.csv").is_file():
            import csv
            coords = set(r["coord"] for r in csv.DictReader(open(raw / "probe_observation_events.csv")) if r["charged"] == "1")
            if not {"r", "d", "s"} <= coords:
                out_problems.append(f"production probes do not cover all 3 coordinates (saw {sorted(coords)})")

    ok = not (problems or missing_calls or forbidden or disconnected or out_problems)
    return {"status": "PASS" if ok else "FAIL", "import_problems": problems, "missing_production_calls": missing_calls,
            "forbidden_scalar_or_forceduse_tokens": forbidden, "disconnected_fields": disconnected,
            "output_problems": out_problems}


if __name__ == "__main__":
    import argparse, json
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--smoke-output", type=Path, default=None)
    a = ap.parse_args()
    res = check_config(a.config, a.smoke_output)
    print(json.dumps(res, indent=2))
    raise SystemExit(0 if res["status"] == "PASS" else 1)
