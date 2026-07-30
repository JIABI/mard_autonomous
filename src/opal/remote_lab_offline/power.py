"""Pre-access quota scenarios; no final sample size is selected."""
from __future__ import annotations

import math

from scipy.stats import norm

from opal.remote_lab_offline import common as C


def zero_event_n(alpha: float, risk_target: float) -> int:
    return int(math.ceil(math.log(alpha) / math.log(1.0 - risk_target)))


def randomized_n_per_arm(
    standardized_effect: float, alpha: float, power: float
) -> int:
    z_alpha = float(norm.ppf(1.0 - alpha / 2.0))
    z_power = float(norm.ppf(power))
    return int(math.ceil(2.0 * (z_alpha + z_power) ** 2 / standardized_effect**2))


def build_power_scenarios(cfg: dict | None = None) -> dict:
    cfg = cfg or C.load_config()
    spec = cfg["power_scenarios"]
    target = float(spec["false_activation_target"])
    family_rows = []
    for alpha in spec["risk_alpha_grid"]:
        family_rows.append({
            "risk_alpha": alpha,
            "risk_target": target,
            "minimum_null_families_zero_events": zero_event_n(alpha, target),
            "role": "PLANNING_ONLY_NOT_FROZEN",
        })
    effect_rows = []
    for effect in spec["standardized_executed_value_effect_grid"]:
        per_arm = randomized_n_per_arm(
            float(effect), float(spec["two_sided_alpha"]),
            float(spec["target_power"]),
        )
        effect_rows.append({
            "standardized_effect": effect,
            "two_sided_alpha": spec["two_sided_alpha"],
            "target_power": spec["target_power"],
            "approximate_families_per_arm": per_arm,
            "approximate_randomized_validation_total": 2 * per_arm,
            "role": "PLANNING_ONLY_REQUIRES_REAL_VARIANCE",
        })
    quota_rows = []
    null_primary = family_rows[0]["minimum_null_families_zero_events"]
    for total in spec["candidate_total_family_quotas"]:
        # Deliberately conservative placeholder allocation; no optimum is chosen.
        calibration = int(math.floor(0.30 * total))
        validation = int(math.floor(0.50 * total))
        development = total - calibration - validation
        quota_rows.append({
            "total_family_quota": total,
            "candidate_development": development,
            "candidate_calibration": calibration,
            "candidate_locked_validation": validation,
            "primary_null_risk_count_possible_if_all_calibration_null":
                calibration >= null_primary,
            "primary_null_validation_count_possible_if_all_validation_null":
                validation >= null_primary,
            "formal_feasibility": "NOT_EVALUATED_WITHOUT_STRATUM_YIELD_AND_REAL_QUOTA",
        })
    return {
        "schema": "OPAL_REMOTE_LAB_PRE_ACCESS_POWER_SCENARIOS_V1",
        "status": "SCENARIOS_COMPLETE_FINAL_POWER_PENDING_ACCESS",
        "formal_physical_evaluation_permitted": False,
        "final_sample_size_frozen": False,
        "family_level_risk_scenarios": family_rows,
        "randomized_value_scenarios": effect_rows,
        "quota_scenarios": quota_rows,
        "required_before_final_power": [
            "authenticated session and queue quota",
            "chamber reset and per-protocol wall time",
            "calibration estimate of family-level outcome variance",
            "registered expected NULL and POSITIVE family fractions",
            "final action, pilot and characterization costs",
        ],
    }

