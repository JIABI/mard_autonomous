"""R2 Stage A/B/C gate and qualification ledgers."""
from __future__ import annotations

import json
from typing import Iterable, Mapping

import numpy as np
import pandas as pd
from scipy import stats

from .config import PaperConfig
from .environment import BankSpec
from .seeds import rng
from .statistics import agresti_min_paired_ci


def stage_a_metric(config: PaperConfig, spec: BankSpec) -> float:
    """Structural, pre-outcome history-informativeness score."""

    visible_innovation = spec.innovation_scale * (1.0 + spec.persistence)
    instrument_weight = float(config.get(f"instruments.{spec.instrument}.stage_a_weight"))
    return float(visible_innovation * instrument_weight)


def _paired_counts(
    config: PaperConfig,
    spec: BankSpec,
    label: str,
    n: int,
    difference: float,
) -> tuple[int, int, float, float, float]:
    """Generate correlated paired Bernoulli outcomes with common randomness."""

    generator = rng(config.master_seed, "gate", spec.bank_id, label, n)
    baseline = float(config.get("gate.baseline_success"))
    p_new = float(np.clip(baseline + difference / 2.0, 0.01, 0.99))
    p_old = float(np.clip(baseline - difference / 2.0, 0.01, 0.99))
    correlation = float(config.get("gate.common_random_fraction"))
    common = generator.normal(size=n)
    new_latent = correlation * common + np.sqrt(1.0 - correlation**2) * generator.normal(size=n)
    old_latent = correlation * common + np.sqrt(1.0 - correlation**2) * generator.normal(size=n)
    new = new_latent < float(stats.norm.ppf(p_new))
    old = old_latent < float(stats.norm.ppf(p_old))
    n10 = int(np.sum(new & ~old))
    n01 = int(np.sum(~new & old))
    estimate, low, high = agresti_min_paired_ci(n, n10, n01)
    return n10, n01, estimate, low, high


def _stage_differences(config: PaperConfig, spec: BankSpec) -> tuple[float, float]:
    p = config.get(f"class_parameters.{spec.bank_class}")
    opportunity = float(p["gate_opportunity_scale"]) * (spec.opportunity - 0.5)
    capture = float(p["gate_capture_scale"]) * (spec.capture - 0.5)
    return opportunity, capture


def _verdict(a: bool, b: bool, c: bool) -> str:
    if a and b and c:
        return "ADMIT"
    if a and (b or c):
        return "BAND"
    return "REJECT"


def evaluate_gate(config: PaperConfig, spec: BankSpec, *, high_budget: bool = False) -> dict:
    metric = stage_a_metric(config, spec)
    a_pass = metric >= float(config.get("gate.stage_a_threshold"))
    opportunity_difference, capture_difference = _stage_differences(config, spec)
    n_b = int(config.get("gate.probe_episodes_opportunity"))
    n_c = int(config.get("gate.probe_episodes_capture"))
    b = _paired_counts(config, spec, "opportunity", n_b, opportunity_difference)
    c = _paired_counts(config, spec, "capture", n_c, capture_difference)
    threshold = float(config.get("gate.paired_lcb_threshold"))
    b_pass = b[3] > threshold
    c_pass = c[3] > threshold
    verdict = _verdict(a_pass, b_pass, c_pass)

    episodes_per_seed = int(config.get("gate.high_budget_episodes_per_seed"))
    seeds = int(config.get("gate.high_budget_seeds"))
    total = episodes_per_seed * seeds
    reference_gap = 0.5 * (opportunity_difference + capture_difference)
    ref = _paired_counts(config, spec, "reference", total, reference_gap)
    return {
        "metric": metric, "a_pass": a_pass,
        "b": b, "c": c, "b_pass": b_pass, "c_pass": c_pass,
        "verdict": verdict, "reference": ref,
        "episodes_per_seed": episodes_per_seed, "seeds": seeds, "total": total,
    }


def build_development_ledger(config: PaperConfig, specs: Iterable[BankSpec]) -> pd.DataFrame:
    rows: list[dict] = []
    expected_map = config.get("development.expected_verdict_by_class")
    for spec in specs:
        result = evaluate_gate(config, spec, high_budget=True)
        b10, b01, bhat, blo, bhi = result["b"]
        c10, c01, chat, clo, chi = result["c"]
        r10, r01, rhat, rlo, rhi = result["reference"]
        expected = str(expected_map[spec.bank_class])
        rows.append(
            {
                "bank_id": spec.bank_id, "split_role": "development",
                "bank_class_frozen": spec.bank_class, "generator_seed": spec.generator_seed,
                "generator_version": str(config.get("release.generator_version")),
                "generator_parameters": json.dumps(
                    {"innovation_scale": spec.innovation_scale, "persistence": spec.persistence,
                     "opportunity": spec.opportunity, "capture": spec.capture}, sort_keys=True),
                "expected_verdict": expected, "freeze_hash": spec.freeze_hash,
                "stage_a_metric": result["metric"], "stage_a_threshold": float(config.get("gate.stage_a_threshold")),
                "stage_a_recovered": int(result["a_pass"]),
                "stage_b_n": int(config.get("gate.probe_episodes_opportunity")),
                "stage_b_n10": b10, "stage_b_n01": b01, "stage_b_estimate": bhat,
                "stage_b_ci_low": blo, "stage_b_ci_high": bhi,
                "stage_b_status": "ADMIT_SIDE" if result["b_pass"] else "FAIL_SIDE",
                "stage_c_n": int(config.get("gate.probe_episodes_capture")),
                "stage_c_n10": c10, "stage_c_n01": c01, "stage_c_estimate": chat,
                "stage_c_ci_low": clo, "stage_c_ci_high": chi,
                "stage_c_status": "ADMIT_SIDE" if result["c_pass"] else "FAIL_SIDE",
                "reference_n": result["total"], "reference_n10": r10, "reference_n01": r01,
                "reference_gap": rhat, "reference_ci_low": rlo, "reference_ci_high": rhi,
                "final_verdict": result["verdict"],
                "expected_realized_agreement": int(result["verdict"] == expected),
                "rule_version": "stage_abc_v5_2", "CI_method": "Agresti_Min_v1",
                "reference_episodes_per_seed": result["episodes_per_seed"],
                "reference_seed_count": result["seeds"], "reference_n_total": result["total"],
            }
        )
    return pd.DataFrame(rows)


def build_qualification_ledger(config: PaperConfig, specs: Iterable[BankSpec]) -> pd.DataFrame:
    rows: list[dict] = []
    for spec in specs:
        result = evaluate_gate(config, spec)
        b10, b01, bhat, blo, bhi = result["b"]
        c10, c01, chat, clo, chi = result["c"]
        r10, r01, rhat, _, _ = result["reference"]
        true_admissible = spec.bank_class == "Mobile non-substitutable"
        false_admission = int(result["verdict"] == "ADMIT" and not true_admissible)
        rows.append(
            {
                "cohort": spec.cohort, "bank_id": spec.bank_id, "bank_class": spec.bank_class,
                "stage_a_eligible": int(result["a_pass"]),
                "opportunity_n10": b10, "opportunity_n01": b01, "opportunity_hat": bhat,
                "opportunity_lcb_0.975": blo, "opportunity_ucb_0.975": bhi,
                "capture_n10": c10, "capture_n01": c01, "capture_hat": chat,
                "capture_lcb_0.975": clo, "capture_ucb_0.975": chi,
                "opportunity_reference": rhat,
                "capture_reference": (r10 - r01) / result["total"],
                "stage_b_pass": int(result["b_pass"]), "stage_c_pass": int(result["c_pass"]),
                "final_verdict": result["verdict"],
                "reference_status": "pass" if result["verdict"] == "ADMIT" else "not_admitted",
                "false_admission_conservative": false_admission,
                "probe_episodes_opportunity": int(config.get("gate.probe_episodes_opportunity")),
                "probe_episodes_capture": int(config.get("gate.probe_episodes_capture")),
                "high_budget_episodes_per_seed": result["episodes_per_seed"],
                "high_budget_seeds": result["seeds"], "CI_method": "Agresti_Min_v1",
                "stage_a_metric": result["metric"],
            }
        )
    return pd.DataFrame(rows)
