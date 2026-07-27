#!/usr/bin/env python3
"""Design-only power, assurance, compute and storage calculation for OPAL-S2/D4."""
from __future__ import annotations

import argparse
import json
import math
import platform
from pathlib import Path

from scipy.stats import binom, norm


ALPHA_OC = 0.015 / (3 * 7)
ALPHA_NET = 0.015 / 7
POWER = 0.90
MDE = 0.005
SD_GRID = (0.020, 0.035, 0.070)
N_CAMPAIGN = 16
EPISODES = 64
K_PATHS = 3
STORAGE_GIB_PER_ROW = 2.384e-7
STORAGE_OVERHEAD = 0.10
DEVELOPMENT_CAMPAIGNS_PER_ITERATION = 400
DEVELOPMENT_ITERATIONS = 2


def exact_binomial_design(p0: float, p1: float, alpha: float, target_power: float) -> dict:
    for n in range(1, 20001):
        critical = None
        for c in range(n + 1):
            if float(binom.sf(c - 1, n, p0)) <= alpha:
                critical = c
                break
        if critical is None:
            continue
        achieved = float(binom.sf(critical - 1, n, p1))
        if achieved >= target_power:
            return {
                "n": n,
                "critical_successes": critical,
                "critical_rate": critical / n,
                "null_tail_probability": float(binom.sf(critical - 1, n, p0)),
                "power_at_design_alternative": achieved,
                "p0": p0,
                "p1": p1,
                "alpha_one_sided": alpha,
                "target_power": target_power,
            }
    raise RuntimeError("binomial search exceeded registered upper bound")


def normal_mean_n(sd: float, mde: float, alpha: float, power: float) -> int:
    z = norm.ppf(1.0 - alpha) + norm.ppf(power)
    return math.ceil((z * sd / mde) ** 2)


def resource_block(campaigns: int) -> dict:
    bank_episodes = campaigns * N_CAMPAIGN * EPISODES
    counterfactual_rows = bank_episodes * K_PATHS
    raw_storage = counterfactual_rows * STORAGE_GIB_PER_ROW
    return {
        "campaigns": campaigns,
        "bank_episodes": bank_episodes,
        "potential_outcome_rows": counterfactual_rows,
        "storage_gib_before_overhead": raw_storage,
        "storage_gib_with_10pct_overhead": raw_storage * (1 + STORAGE_OVERHEAD),
    }


def run() -> dict:
    h1 = exact_binomial_design(0.90, 0.95, ALPHA_OC, POWER)
    h2 = exact_binomial_design(0.95, 0.99, ALPHA_OC, POWER)
    net = [
        {
            "sd": sd,
            "mde": MDE,
            "n": normal_mean_n(sd, MDE, ALPHA_NET, POWER),
            "alpha_one_sided": ALPHA_NET,
            "target_power": POWER,
        }
        for sd in SD_GRID
    ]

    allocation = {
        "LATENT_POSITIVE_ACTIONABLE": 3356,
        "LATENT_NULL": 1678,
        "LATENT_POSITIVE_NONACTIONABLE": 1678,
        "LATENT_POSITIVE_TRANSITION": 365,
        "LATENT_WEAK": 365,
    }
    total_evaluation = sum(allocation.values())
    equal_weights = {k: 0.2 for k in allocation}
    effective_n_equal_weight = 1.0 / sum(
        equal_weights[k] ** 2 / allocation[k] for k in allocation
    )

    evaluation = resource_block(total_evaluation)
    development_one = resource_block(DEVELOPMENT_CAMPAIGNS_PER_ITERATION)
    full_program_bank_episodes = (
        2 * evaluation["bank_episodes"]
        + DEVELOPMENT_ITERATIONS * development_one["bank_episodes"]
    )
    full_program_rows = (
        2 * evaluation["potential_outcome_rows"]
        + DEVELOPMENT_ITERATIONS * development_one["potential_outcome_rows"]
    )
    full_program_storage = full_program_rows * STORAGE_GIB_PER_ROW * (1 + STORAGE_OVERHEAD)

    pass_checks = {
        "H1_allocation_at_least_exact_requirement":
            allocation["LATENT_POSITIVE_ACTIONABLE"] >= h1["n"],
        "H2_allocation_at_least_exact_requirement":
            allocation["LATENT_NULL"] >= h2["n"],
        "H3_allocation_at_least_exact_requirement":
            allocation["LATENT_POSITIVE_NONACTIONABLE"] >= h2["n"],
        "equal_weight_effective_n_at_least_worst_case_net_requirement":
            effective_n_equal_weight >= max(x["n"] for x in net),
        "full_program_bank_episodes_at_most_20m": full_program_bank_episodes <= 20_000_000,
        "full_program_storage_at_most_64GiB": full_program_storage <= 64.0,
    }

    return {
        "schema": "OPAL_S2_D4_POWER_COMPUTE_REPORT_V1",
        "study_id": "OPAL_S2_D4_FINITE_CAMPAIGN",
        "role": "DESIGN_ONLY_NOT_EXPERIMENTAL_EVIDENCE",
        "scientific_run_executed": False,
        "risk_inputs": {
            "alpha_OC_per_endpoint_q": ALPHA_OC,
            "alpha_net_per_q": ALPHA_NET,
            "power": POWER,
            "MDE_net_value": MDE,
            "SD_sensitivity_grid": list(SD_GRID),
        },
        "exact_binomial_designs": {
            "H1_sensitivity_p0_0.90_p1_0.95": h1,
            "H2_H3_p0_0.95_p1_0.99": h2,
        },
        "net_value_designs": net,
        "primary_target_population": {
            "type": "five_truth_strata_equal_weight_mechanism_population",
            "weights": equal_weights,
            "external_prevalence_claim": False,
            "external_reweighting": "secondary_only",
        },
        "frozen_evaluation_allocation_per_evidentiary_phase": allocation,
        "evaluation_campaigns_per_evidentiary_phase": total_evaluation,
        "equal_weight_effective_n": effective_n_equal_weight,
        "compute_contract": {
            "campaign_size": N_CAMPAIGN,
            "episodes_per_bank": EPISODES,
            "stored_potential_outcome_paths": [
                "K0_potential_outcome",
                "K1_potential_outcome",
                "K2_potential_outcome"
            ],
            "n_stored_potential_outcome_paths": K_PATHS,
            "q_specific_policy_values": "derived from the three CRN-coupled potential outcomes; no q-by-arm episode duplication",
            "storage_gib_per_counterfactual_row": STORAGE_GIB_PER_ROW,
            "storage_overhead_fraction": STORAGE_OVERHEAD,
            "development_iterations": DEVELOPMENT_ITERATIONS,
            "development_campaigns_per_iteration": DEVELOPMENT_CAMPAIGNS_PER_ITERATION,
            "internal_validation_phases": 1,
            "confirmatory_phases": 1,
            "bank_episode_cap_full_program": 20_000_000,
            "storage_cap_full_program_gib": 64.0,
        },
        "resources": {
            "one_development_iteration": development_one,
            "one_evidentiary_phase": evaluation,
            "full_program_bank_episodes": full_program_bank_episodes,
            "full_program_potential_outcome_rows": full_program_rows,
            "full_program_storage_gib_with_10pct_overhead": full_program_storage,
        },
        "checks": pass_checks,
        "all_checks_pass": all(pass_checks.values()),
        "software": {
            "python": platform.python_version(),
        },
    }


def to_markdown(result: dict) -> str:
    h1 = result["exact_binomial_designs"]["H1_sensitivity_p0_0.90_p1_0.95"]
    h23 = result["exact_binomial_designs"]["H2_H3_p0_0.95_p1_0.99"]
    rows = result["net_value_designs"]
    alloc = result["frozen_evaluation_allocation_per_evidentiary_phase"]
    res = result["resources"]
    return f"""# OPAL-S2/D4 power and compute report V1

**Role:** design-only calculation; no experiment was run.

## Operating-characteristic power

At one-sided `alpha={ALPHA_OC:.12f}` and 90% power:

- H1, testing 0.90 against 0.95: `n={h1['n']}`, critical successes
  `{h1['critical_successes']}`, achieved power `{h1['power_at_design_alternative']:.6f}`.
- H2/H3, testing 0.95 against 0.99: `n={h23['n']}`, critical successes
  `{h23['critical_successes']}`, achieved power `{h23['power_at_design_alternative']:.6f}`.

## Net-value power

One-sided `alpha={ALPHA_NET:.12f}`, MDE 0.005 and 90% power require:

| SD | n |
|---:|---:|
{chr(10).join(f"| {r['sd']:.3f} | {r['n']} |" for r in rows)}

The frozen allocation per internal-validation or confirmatory phase is:

| Stratum | Campaigns |
|---|---:|
{chr(10).join(f"| {k} | {v} |" for k, v in alloc.items())}

Total campaigns per evidentiary phase: `{result['evaluation_campaigns_per_evidentiary_phase']}`.
The equal-weight five-stratum effective n is `{result['equal_weight_effective_n']:.2f}`, exceeding
the worst registered net-value requirement. Equal weighting defines a mechanism population, not a
claim about real facility prevalence.

## Compute and storage

Each campaign contains 16 banks × 64 episodes. A single CRN uniform per bank-episode produces the
three K-specific potential outcomes; q-specific policies are evaluated from those three paths, so
episode rows are not duplicated by q.

- one development iteration (400 campaigns):
  `{res['one_development_iteration']['bank_episodes']}` bank-episodes,
  `{res['one_development_iteration']['storage_gib_with_10pct_overhead']:.3f}` GiB;
- one evidentiary phase:
  `{res['one_evidentiary_phase']['bank_episodes']}` bank-episodes,
  `{res['one_evidentiary_phase']['storage_gib_with_10pct_overhead']:.3f}` GiB;
- full registered program (two development iterations, one internal validation, one confirmatory):
  `{res['full_program_bank_episodes']}` bank-episodes,
  `{res['full_program_storage_gib_with_10pct_overhead']:.3f}` GiB.

All registered checks pass: `{result['all_checks_pass']}`.
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json-output", type=Path, required=True)
    ap.add_argument("--md-output", type=Path, required=True)
    args = ap.parse_args()
    result = run()
    args.json_output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    args.md_output.write_text(to_markdown(result))
    print(json.dumps({
        "status": "PASS" if result["all_checks_pass"] else "FAIL",
        "evaluation_campaigns": result["evaluation_campaigns_per_evidentiary_phase"],
        "full_program_bank_episodes": result["resources"]["full_program_bank_episodes"],
        "full_program_storage_gib": result["resources"]["full_program_storage_gib_with_10pct_overhead"],
    }, indent=2))
    return 0 if result["all_checks_pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
