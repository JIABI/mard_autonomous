"""Registered banks, twin allocation and immutable split roles."""
from __future__ import annotations

from collections import OrderedDict
from typing import Iterable, Mapping

import pandas as pd

from .config import PaperConfig
from .environment import BankSpec, CLASS_ORDER, make_bank_spec
from .seeds import derive_seed, short_hash


COHORT_PREFIX = {
    "earlier_validation": "P",
    "challenge": "CH",
    "confirmatory": "Q",
    "future": "PROS_",
}


def cohort_specs(config: PaperConfig, cohort: str) -> list[BankSpec]:
    counts: Mapping[str, int] = config.get(f"cohorts.{cohort}")
    instrument = "Inst_B" if cohort == "future" else "Inst_A"
    drift = str(config.get("prospective.drift_scenario")) if cohort == "future" else "None"
    specs: list[BankSpec] = []
    index = 0
    for bank_class in CLASS_ORDER:
        for _ in range(int(counts.get(bank_class, 0))):
            prefix = COHORT_PREFIX[cohort]
            bank_id = f"{prefix}{index:03d}" if cohort == "future" else f"{prefix}{index + 1:03d}"
            specs.append(make_bank_spec(config, bank_id, cohort, bank_class, instrument, drift))
            index += 1
    if len({s.bank_id for s in specs}) != len(specs):
        raise AssertionError(f"duplicate bank id in {cohort}")
    return specs


def all_registered_specs(config: PaperConfig) -> OrderedDict[str, BankSpec]:
    result: OrderedDict[str, BankSpec] = OrderedDict()
    for cohort in ("earlier_validation", "challenge", "confirmatory", "future"):
        for spec in cohort_specs(config, cohort):
            if spec.bank_id in result:
                raise AssertionError(f"bank id reused across cohorts: {spec.bank_id}")
            result[spec.bank_id] = spec
    return result


def development_specs(config: PaperConfig) -> list[BankSpec]:
    counts: Mapping[str, int] = config.get("development.class_counts")
    specs: list[BankSpec] = []
    index = 0
    for bank_class in CLASS_ORDER:
        for _ in range(int(counts.get(bank_class, 0))):
            bank_id = f"DEV_{index:03d}"
            specs.append(make_bank_spec(config, bank_id, "development", bank_class))
            index += 1
    if len(specs) != int(config.get("development.total_banks")):
        raise ValueError("development.class_counts does not sum to development.total_banks")
    return specs


def build_twin_registry(config: PaperConfig, specs: Mapping[str, BankSpec]) -> pd.DataFrame:
    """Build the declared 568-twin registry without outcome-dependent assignment.

    Earlier-validation/challenge twins are allocated prospectively to 52
    training, 68 nuisance-fit and 48 calibration slots.  Confirmatory twins are
    evaluation records; future twins are drift records.  Assignment uses only
    the immutable sorted bank/twin id, never a realized outcome.
    """

    preconfirmatory = [s for s in specs.values() if s.cohort in {"earlier_validation", "challenge"}]
    early_twins = [(s, suffix) for s in preconfirmatory for suffix in ("T1", "T2")]
    if len(early_twins) != 168:
        raise ValueError("registered earlier/challenge cohorts must provide 168 twins")

    # One training twin from each of 52 distinct banks prevents bank leakage
    # between training and held-out roles.  Remaining slots are filled in a
    # fixed lexicographic order.
    training_keys = {(s.bank_id, "T1") for s in preconfirmatory[:52]}
    remaining = [(s, suffix) for s, suffix in early_twins if (s.bank_id, suffix) not in training_keys]
    nuisance_keys = {(s.bank_id, suffix) for s, suffix in remaining[:68]}
    calibration_keys = {(s.bank_id, suffix) for s, suffix in remaining[68:]}
    if len(calibration_keys) != 48:
        raise AssertionError("calibration split must contain 48 twins")

    rows: list[dict] = []
    for spec in specs.values():
        for suffix in ("T1", "T2"):
            key = (spec.bank_id, suffix)
            if spec.cohort == "confirmatory":
                role = "evaluation"
            elif spec.cohort == "future":
                role = "drift"
            elif key in training_keys:
                role = "training"
            elif key in nuisance_keys:
                role = "nuisance-fit"
            elif key in calibration_keys:
                role = "calibration"
            else:
                raise AssertionError(f"unassigned twin {key}")
            twin_id = f"{spec.bank_id}_{suffix}"
            twin_seed = derive_seed(config.master_seed, "twin", twin_id, role)
            rows.append(
                {
                    "bank_id": spec.bank_id,
                    "twin_id": twin_id,
                    "bank_class_frozen": spec.bank_class,
                    "split_role": role,
                    "instrument_id": spec.instrument,
                    "drift_scenario_id": spec.drift_scenario,
                    "generator_seed": twin_seed,
                    "freeze_hash": short_hash(spec.freeze_hash, twin_id, role, twin_seed),
                }
            )
    registry = pd.DataFrame(rows)
    expected = {"training": 52, "nuisance-fit": 68, "calibration": 48, "evaluation": 200, "drift": 200}
    actual = registry.split_role.value_counts().to_dict()
    if actual != expected:
        raise AssertionError(f"twin split mismatch: {actual} != {expected}")
    return registry


def accepted_evaluation_twin(bank_id: str) -> str:
    """The paper ledgers use the pre-registered T1 twin for each bank."""

    return f"{bank_id}_T1"


def projection_training_banks(registry: pd.DataFrame) -> tuple[list[str], list[str]]:
    banks = sorted(registry.loc[registry.split_role.eq("training"), "bank_id"].unique())
    if len(banks) != 52:
        raise ValueError("projection training requires 52 distinct banks")
    return banks[:26], banks[26:]
