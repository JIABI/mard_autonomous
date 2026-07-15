"""Dependency-clean reductions for numbered summary files 13--19."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd
from scipy import stats

from .config import PaperConfig
from .ledger_io import LedgerStore
from .statistics import clopper_pearson_upper, roc_auc_rank, student_t_ci


def _load_q(frame: pd.DataFrame) -> dict[tuple, np.ndarray]:
    matrices: dict[tuple, np.ndarray] = {}
    for key, group in frame.groupby(["bank_id", "twin_id", "episode", "time"]):
        matrix = group.pivot(index="i", columns="j", values="Q_ij").sort_index().sort_index(axis=1).to_numpy(float)
        matrices[key] = 0.5 * (matrix + matrix.T)
    return matrices


def build_13(trajectory: pd.DataFrame, curvature: pd.DataFrame) -> pd.DataFrame:
    matrices = _load_q(curvature)
    rows: list[dict] = []
    for bank_id, bank in trajectory.groupby("bank_id"):
        naive_ep: dict[int, float] = {}
        cross_ep: dict[int, float] = {}
        risk_ep: dict[int, float] = {}
        for (twin_id, episode, time), group in bank.groupby(["twin_id", "episode", "time"]):
            Q = matrices[(bank_id, twin_id, episode, time)]
            lam = float(group.lambda_t.iloc[0])
            pivot = group.pivot(index="coordinate", columns="fit_rep", values=["a_A", "a_L", "r_t"]).sort_index()
            d1 = (pivot[("a_A", 1)] - pivot[("a_L", 1)]).to_numpy(float)
            d2 = (pivot[("a_A", 2)] - pivot[("a_L", 2)]).to_numpy(float)
            r_l = (pivot[("r_t", 1)] - pivot[("a_L", 1)]).to_numpy(float)
            r_a = (pivot[("r_t", 1)] - pivot[("a_A", 1)]).to_numpy(float)
            naive_ep[episode] = naive_ep.get(episode, 0.0) + lam * float(d1 @ Q @ d1)
            cross_ep[episode] = cross_ep.get(episode, 0.0) + lam * float(d1 @ Q @ d2)
            risk_ep[episode] = risk_ep.get(episode, 0.0) + lam * float(r_l @ Q @ r_l - r_a @ Q @ r_a)
        ordered_cross = [cross_ep[e] for e in sorted(cross_ep)]
        mean, low, high = student_t_ci(ordered_cross)
        rows.append(
            dict(bank_id=bank_id,
                 naive_plug_in_I_rec=round(float(np.mean(list(naive_ep.values()))), 5),
                 debiased_cross_fit_I_rec=round(mean, 5),
                 held_out_R_L_minus_R_A=round(float(np.mean(list(risk_ep.values()))), 5),
                 CI_low=round(low, 5), CI_high=round(high, 5))
        )
    return pd.DataFrame(rows)


def build_14(trajectory: pd.DataFrame, certificate: pd.DataFrame) -> pd.DataFrame:
    key = ["bank_id", "twin_id", "episode", "time"]
    lam = trajectory[key + ["lambda_t"]].drop_duplicates()
    merged = certificate.merge(lam, on=key, validate="many_to_one")
    rows: list[dict] = []
    for alpha, group in merged.groupby("alpha"):
        bank_i = (
            group.assign(term=group.lambda_t * group.psi_t)
            .groupby(["bank_id", "episode"]).term.sum()
            .groupby("bank_id").mean()
        )
        rows.append(
            dict(alpha=float(alpha), nominal_coverage=1.0 - float(alpha),
                 mean_I_cert=float(bank_i.mean()),
                 non_empty_fraction=float(group.psi_t.gt(0).mean()),
                 mean_w=float(group.w_t.mean()))
        )
    return pd.DataFrame(rows).sort_values("alpha")


def build_15(refinement: pd.DataFrame, coverage: pd.DataFrame) -> pd.DataFrame:
    key = ["bank_id", "episode", "time", "path_id"]
    if coverage.duplicated(key).any() or refinement.duplicated(key).any():
        raise ValueError("canonical audit keys are not unique")
    merged = refinement.merge(coverage[key + ["covered"]], on=key, validate="one_to_one")
    delta = merged.J_refined - merged.J_base
    violations = int(((delta < -1e-12) | (delta + 1e-12 < merged.S_margin)).sum())
    replaced = merged.replacement_flag.eq(1)
    slack = delta[replaced] - merged.loc[replaced, "S_margin"]
    return pd.DataFrame([
        dict(total_paths=len(merged), covered_paths=int(merged.covered.sum()),
             replacements=int(merged.replacement_flag.sum()),
             observed_delta_V=float(delta.mean()), violations=violations,
             min_replacement_slack=float(slack.min()) if len(slack) else 0.0)
    ])


def build_16(
    config: PaperConfig,
    outcomes: pd.DataFrame,
    mode: str = "paper_v5_2_complete",
) -> pd.DataFrame:
    pivot = outcomes.pivot(
        index=["bank_id", "episode", "common_seed"],
        columns=["policy", "mode"], values=["J", "V"],
    )
    d_j = pivot[("J", "MRAD", "clock_only")] - pivot[("J", "flexible_one_look", "clock_only")]
    rho_plus = float(d_j.clip(lower=0).mean())
    rho_minus = float((-d_j).clip(lower=0).mean())
    residuals: dict[str, float] = {}
    for policy, tag in (("MRAD", "M"), ("flexible_one_look", "C")):
        residuals[f"nr_{tag}"] = abs(float(
            pivot[("V", policy, "full")].mean() - pivot[("V", policy, "ridge_frozen")].mean()
        ))
        residuals[f"clock_{tag}"] = abs(float(
            pivot[("V", policy, "ridge_frozen")].mean() - pivot[("V", policy, "clock_only")].mean()
        ))
    lower = float(config.get("transport.g_prime_lower"))
    upper = float(config.get("transport.g_prime_upper"))
    bound = (
        lower * rho_plus - upper * rho_minus - residuals["nr_M"] - residuals["nr_C"]
        - residuals["clock_M"] - residuals["clock_C"]
    )
    observed = float(
        pivot[("V", "MRAD", "full")].mean() - pivot[("V", "flexible_one_look", "full")].mean()
    )
    return pd.DataFrame([
        dict(cohort="confirmatory", instrument="Inst_A", scope="all", comparator="one_look",
             policy="MRAD", mode="full",
             calibration_version=("v1" if mode == "frozen_v5_compat"
                                  else str(config.get("transport.calibration_version"))),
             rho_plus_clock=round(rho_plus, 5), rho_minus_clock=round(rho_minus, 5),
             eps_nr_M=round(residuals["nr_M"], 6), eps_nr_C=round(residuals["nr_C"], 6),
             eps_clock_M=round(residuals["clock_M"], 6), eps_clock_C=round(residuals["clock_C"], 6),
             g_prime_lower=lower, g_prime_upper=upper, LB=round(bound, 6),
             Delta_V_empirical_full_mode=round(observed, 6),
             Transport_Validation="PASS" if 0.0 < bound <= observed else "CHECK")
    ])


def build_17(decisions: pd.DataFrame, outcomes: pd.DataFrame) -> pd.DataFrame:
    pivot = outcomes.pivot(
        index=["bank_id", "episode", "common_seed"], columns=["policy", "mode"], values="V"
    )
    improvement = (
        pivot[("MRAD", "full")] - pivot[("flexible_one_look", "full")]
    ).groupby("bank_id").mean()
    margin = decisions.groupby("bank_id").raw_G_t.mean().reindex(improvement.index)
    rho, p_value = stats.spearmanr(margin.to_numpy(), improvement.to_numpy())
    if not np.isfinite(rho):
        rho, p_value = 0.0, 1.0
    return pd.DataFrame([
        dict(held_out_banks=len(improvement), spearman_corr_bank_level=round(float(rho), 3),
             spearman_p_value=round(float(p_value), 6),
             association_strength="weak_predictive" if abs(rho) < 0.3 else "predictive",
             aggregation_rule="mean raw_G_t and full-mode paired V difference within bank")
    ])


def _bank_policy(policy: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    bank = policy.groupby(["bank_id", "policy"]).identification_rate.mean().unstack()
    verdict = policy.drop_duplicates("bank_id").set_index("bank_id").final_verdict.reindex(bank.index)
    return bank, verdict


def build_18(policy: pd.DataFrame, future: pd.DataFrame) -> pd.DataFrame:
    bank, verdict = _bank_policy(policy)
    delta = bank.MRAD_gated - bank.flexible_one_look
    admitted = verdict.eq("ADMIT")
    c = float(admitted.mean())
    d_cond = float(delta[admitted].mean())
    d_route = float(delta[~admitted].mean())
    prediction = c * d_cond + (1.0 - c) * d_route
    future = future.assign(rate=future.success_count / future.evaluation_episodes)
    wide = future.pivot(index="bank_id", columns="policy", values="rate")
    future_delta = wide.MRAD_gated - wide.flexible_one_look
    mean, low, high = student_t_ci(future_delta)
    if prediction > high:
        validation = "OVERPREDICT_UNDER_DRIFT"
    elif prediction < low:
        validation = "UNDERPREDICT_UNDER_DRIFT"
    else:
        validation = "WITHIN_INTERVAL"
    return pd.DataFrame([
        dict(empirical_c=round(c, 5), empirical_D_cond=round(d_cond, 5), empirical_D_route=round(d_route, 5),
             derived_prediction=round(prediction, 5), actual_future_delta_V=round(mean, 5),
             actual_future_delta_V_95_CI_lower=round(low, 5),
             actual_future_delta_V_95_CI_upper=round(high, 5),
             positive_banks=int(future_delta.gt(0).sum()), prediction_validation=validation)
    ])


def build_19(qualification: pd.DataFrame, irec: pd.DataFrame) -> pd.DataFrame:
    confirmatory = qualification.query("cohort == 'confirmatory'")
    merged = confirmatory[["bank_id", "final_verdict"]].merge(irec, on="bank_id", validate="one_to_one")
    y = merged.final_verdict.eq("ADMIT").astype(int)
    auc = roc_auc_rank(y, merged.debiased_cross_fit_I_rec)
    false_admissions = int(confirmatory.false_admission_conservative.sum())
    upper = clopper_pearson_upper(false_admissions, len(confirmatory))
    return pd.DataFrame([
        dict(eval_target="Admit_from_I_rec_score", AUC=round(auc, 4),
             false_admission_count_from_ledger=false_admissions,
             CP_95_upper_bound_joint=round(upper, 4))
    ])


def build_available_summaries(
    config: PaperConfig,
    store: LedgerStore,
    coverage_path: str | Path,
    through: str,
) -> list[int]:
    built: list[int] = []
    if store.path(5).exists() and store.path(6).exists():
        store.write(13, build_13(store.read(5), store.read(6)))
        built.append(13)
    if through in {"r2", "r3", "r4"}:
        store.write(14, build_14(store.read(5), store.read(7)))
        store.write(15, build_15(store.read(8), pd.read_csv(coverage_path)))
        store.write(19, build_19(store.read(2), store.read(13)))
        built.extend([14, 15, 19])
    if through in {"r3", "r4"}:
        store.write(16, build_16(config, store.read(10), store.mode))
        store.write(17, build_17(store.read(9), store.read(10)))
        built.extend([16, 17])
    if through == "r4":
        store.write(18, build_18(store.read(3), store.read(11)))
        built.append(18)
    return built
