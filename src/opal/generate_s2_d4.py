"""Generate OPAL-S2/D4 finite-campaign data under the frozen design."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

from . import d3_cost as COST
from . import d3_crn as CRN
from . import s2_d4_exact as EXACT
from .governance import load_config, stable_hash, stable_seed, utc_now


ROOT = Path(__file__).resolve().parents[2]
FIXTURE_PATH = ROOT / "governance/OPAL_S2_D4_FIXTURE_REGISTRY_V1.json"
DESIGN_MANIFEST = ROOT / "governance/OPAL_S2_D4_DESIGN_FREEZE_MANIFEST_V1.json"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _writer(path: Path, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("w", newline="")
    writer = csv.DictWriter(handle, fieldnames=fields)
    writer.writeheader()
    return handle, writer


def _survey(master: int, campaign_id: str, bank_id: str, kstar: int, p: float):
    u = stable_seed(master, "s2_d4_survey", campaign_id, bank_id) % 1_000_000_000 / 1_000_000_000
    probs = [(1.0 - p) / 3.0] * 3
    probs[kstar] += p
    cumulative = 0.0
    for s, prob in enumerate(probs):
        cumulative += prob
        if u < cumulative:
            return s, u
    return 2, u


def _config_mode_ok(runtime: dict, mode: str) -> bool:
    role = runtime["run_role"]
    if mode == "smoke":
        return runtime.get("smoke") is True and role == "NON_EVIDENTIARY_SMOKE"
    if mode == "development":
        return runtime.get("smoke") is False and role.startswith("DEVELOPMENT_ITERATION_")
    if mode == "internal_validation":
        return runtime.get("smoke") is False and role == "INTERNAL_VALIDATION_EVIDENTIARY_NOT_CONFIRMATORY"
    return False


def run(config_path: Path, output: Path, mode: str) -> dict:
    cfg = load_config(config_path)
    runtime = cfg.get("runtime", {})
    if not _config_mode_ok(runtime, mode):
        raise SystemExit("S2_D4_CONFIG_MODE_MISMATCH")
    if output.exists() and any(output.iterdir()):
        raise SystemExit(f"S2_D4_REFUSED_NONEMPTY_OUTPUT:{output}")

    fixture_registry = json.loads(FIXTURE_PATH.read_text())
    fixture_by_id = {f["fixture_id"]: f for f in fixture_registry["fixtures"]}
    prior_support = tuple(tuple(row) for row in fixture_registry["policy"]["prior_support_M"])
    requested = runtime["campaigns_by_fixture"]
    if set(requested) != set(fixture_by_id):
        raise SystemExit("S2_D4_FIXTURE_ALLOCATION_MISMATCH")

    raw = output / "raw"
    reports = output / "reports"
    raw.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    master = int(runtime["master_seed"])
    episodes = int(runtime["episodes_per_bank"])

    campaign_fields = [
        "campaign_id", "fixture_id", "design_stratum", "channel_p", "M0", "M1", "M2",
        "K0", "master_seed", "pilot_order_digest", "latent_assignment_digest", "run_role"
    ]
    bank_fields = [
        "campaign_id", "bank_id", "kstar", "pilot_rank", "survey", "survey_uniform",
        "crn_base_seed", "fixture_id", "channel_p"
    ]
    pilot_fields = ["campaign_id", "bank_id", "pilot_rank", "survey", "channel_p"]
    decision_fields = [
        "campaign_id", "fixture_id", "q", "channel_p", "S0", "S1", "S2",
        "H0", "H1", "H2", "R0", "R1", "R2", "selected_action", "deployed_action",
        "active", "state", "n_pairs", "n_complements", "gain_lcb", "gain_ucb",
        "G_A_lcb", "G_A_ucb", "G_M_lcb", "G_M_ucb", "eta_lcb", "eta_ucb",
        "C_info_total", "delta_lcb", "delta_ucb", "true_pair_covered",
        "G_M_D_true", "G_A_D_true", "signed_policy_gain_true", "eta_D_true",
        "truth_stratum_q"
    ]
    value_fields = [
        "campaign_id", "fixture_id", "q", "selected_action", "deployed_action", "active",
        "gross_gain_selected_realized", "gross_gain_deployed_realized",
        "gross_gain_oracle_realized", "C_info_total", "delta_campaign_realized",
        "delta_selected_realized", "delta_oracle_realized", "deployment_banks", "episodes_per_bank"
    ]
    stop_fields = [
        "campaign_id", "fixture_id", "stopped_q", "decision", "deployed_action",
        "delta_campaign_realized", "reason"
    ]
    fixture_fields = [
        "fixture_id", "design_stratum", "q", "channel_p", "G_M_D_expected",
        "G_A_D_expected", "eta_expected", "expected_stratum"
    ]

    handles = []
    camp_h, camp_w = _writer(raw / "campaign_registry.csv", campaign_fields); handles.append(camp_h)
    bank_h, bank_w = _writer(raw / "bank_registry.csv", bank_fields); handles.append(bank_h)
    pilot_h, pilot_w = _writer(raw / "pilot_observation_ledger.csv", pilot_fields); handles.append(pilot_h)
    dec_h, dec_w = _writer(raw / "exact_decision_ledger.csv", decision_fields); handles.append(dec_h)
    val_h, val_w = _writer(raw / "campaign_value_ledger.csv", value_fields); handles.append(val_h)
    stop_h, stop_w = _writer(raw / "sequential_stop_ledger.csv", stop_fields); handles.append(stop_h)
    fix_h, fix_w = _writer(raw / "fixture_expectation_registry.csv", fixture_fields); handles.append(fix_h)

    for fixture in fixture_registry["fixtures"]:
        M = tuple(fixture["M"])
        for q in EXACT.Q_GRID:
            row = EXACT.expected_fixture_truth(M, float(fixture["channel_p"]), q, prior_support)
            fix_w.writerow({
                "fixture_id": fixture["fixture_id"],
                "design_stratum": fixture["design_stratum"],
                "q": q,
                "channel_p": fixture["channel_p"],
                **row,
            })

    potential_dir = raw / "potential_outcome_ledger"
    potential_dir.mkdir(parents=True, exist_ok=True)
    potential_fields = [
        "campaign_id", "bank_id", "episode", "K", "kstar", "common_uniform",
        "success_probability", "success", "operational_cost", "utility", "crn_base_seed"
    ]
    shard_index = 0
    pot_h = None
    pot_w = None
    row_count_potential = 0
    row_count_campaigns = 0
    row_count_decisions = 0

    for fixture in fixture_registry["fixtures"]:
        fixture_id = fixture["fixture_id"]
        p = float(fixture["channel_p"])
        M = tuple(int(x) for x in fixture["M"])
        latent_multiset = [k for k, count in enumerate(M) for _ in range(count)]
        for local_index in range(int(requested[fixture_id])):
            campaign_id = f"S2D4_{runtime['config_id']}_{fixture_id}_{local_index:05d}"
            if row_count_campaigns % 25 == 0:
                if pot_h is not None:
                    pot_h.close()
                pot_h, pot_w = _writer(
                    potential_dir / f"part-{shard_index:05d}.csv", potential_fields
                )
                shard_index += 1

            bank_ids = [f"{campaign_id}_B{i:02d}" for i in range(EXACT.N)]
            latent_order = sorted(
                bank_ids, key=lambda bank: stable_seed(master, campaign_id, bank, "latent_assignment")
            )
            kstar_by_bank = {bank: latent_multiset[i] for i, bank in enumerate(latent_order)}
            pilot_order = sorted(
                bank_ids, key=lambda bank: stable_seed(master, campaign_id, bank, "pilot_order")
            )
            pilot_rank = {bank: i + 1 for i, bank in enumerate(pilot_order)}
            survey_by_bank = {}
            bank_action_means = {}

            camp_w.writerow({
                "campaign_id": campaign_id,
                "fixture_id": fixture_id,
                "design_stratum": fixture["design_stratum"],
                "channel_p": p,
                "M0": M[0], "M1": M[1], "M2": M[2],
                "K0": EXACT.K0,
                "master_seed": master,
                "pilot_order_digest": stable_hash(pilot_order),
                "latent_assignment_digest": stable_hash([(b, kstar_by_bank[b]) for b in sorted(bank_ids)]),
                "run_role": runtime["run_role"],
            })

            for bank in bank_ids:
                kstar = kstar_by_bank[bank]
                survey, survey_u = _survey(master, campaign_id, bank, kstar, p)
                survey_by_bank[bank] = survey
                base_seed = CRN.episode_seed(master, bank)
                bank_w.writerow({
                    "campaign_id": campaign_id, "bank_id": bank, "kstar": kstar,
                    "pilot_rank": pilot_rank[bank], "survey": survey, "survey_uniform": survey_u,
                    "crn_base_seed": base_seed, "fixture_id": fixture_id, "channel_p": p,
                })
                pilot_w.writerow({
                    "campaign_id": campaign_id, "bank_id": bank,
                    "pilot_rank": pilot_rank[bank], "survey": survey, "channel_p": p,
                })
                sums = {k: 0.0 for k in EXACT.LEVELS}
                for episode in range(episodes):
                    u = CRN.uniform(base_seed, episode)
                    for action in EXACT.LEVELS:
                        success_p = COST.success_prob(action, kstar)
                        success = CRN.success(u, success_p)
                        op_cost = COST.op_cost(action, EXACT.VC)
                        utility = success - op_cost
                        sums[action] += utility
                        pot_w.writerow({
                            "campaign_id": campaign_id, "bank_id": bank, "episode": episode,
                            "K": action, "kstar": kstar, "common_uniform": u,
                            "success_probability": success_p, "success": success,
                            "operational_cost": op_cost, "utility": utility,
                            "crn_base_seed": base_seed,
                        })
                        row_count_potential += 1
                for action in EXACT.LEVELS:
                    bank_action_means[(bank, action)] = sums[action] / episodes

            q_values = {}
            first_active = None
            for q in EXACT.Q_GRID:
                pilot = pilot_order[:q]
                H = tuple(sum(kstar_by_bank[b] == j for b in pilot) for j in EXACT.LEVELS)
                S = tuple(sum(survey_by_bank[b] == j for b in pilot) for j in EXACT.LEVELS)
                decision = EXACT.exact_decision(q, p, S, prior_support)
                truth = EXACT.true_quantities(M, H, decision["selected_action"])
                covered = (M, H) in EXACT.confidence_pairs(q, p, S)
                dec_w.writerow({
                    "campaign_id": campaign_id, "fixture_id": fixture_id, "q": q,
                    "channel_p": p, "S0": S[0], "S1": S[1], "S2": S[2],
                    "H0": H[0], "H1": H[1], "H2": H[2],
                    "R0": truth["R"][0], "R1": truth["R"][1], "R2": truth["R"][2],
                    **decision,
                    "true_pair_covered": covered,
                    "G_M_D_true": truth["G_M_D_true"],
                    "G_A_D_true": truth["G_A_D_true"],
                    "signed_policy_gain_true": truth["signed_policy_gain_true"],
                    "eta_D_true": "" if truth["eta_D_true"] is None else truth["eta_D_true"],
                    "truth_stratum_q": truth["truth_stratum_q"],
                })
                row_count_decisions += 1

                deployment = pilot_order[q:]
                selected = decision["selected_action"]
                deployed = decision["deployed_action"]
                gross_selected = sum(
                    bank_action_means[(b, selected)] - bank_action_means[(b, EXACT.K0)]
                    for b in deployment
                ) / len(deployment)
                gross_deployed = sum(
                    bank_action_means[(b, deployed)] - bank_action_means[(b, EXACT.K0)]
                    for b in deployment
                ) / len(deployment)
                gross_oracle = sum(
                    bank_action_means[(b, COST.oracle_k(kstar_by_bank[b], EXACT.VC, EXACT.LEVELS))]
                    - bank_action_means[(b, EXACT.K0)]
                    for b in deployment
                ) / len(deployment)
                c_info = decision["C_info_total"]
                delta = ((EXACT.N - q) / EXACT.N) * gross_deployed - c_info / EXACT.N
                delta_selected = ((EXACT.N - q) / EXACT.N) * gross_selected - c_info / EXACT.N
                delta_oracle = ((EXACT.N - q) / EXACT.N) * gross_oracle - c_info / EXACT.N
                value_row = {
                    "campaign_id": campaign_id, "fixture_id": fixture_id, "q": q,
                    "selected_action": selected, "deployed_action": deployed,
                    "active": decision["active"],
                    "gross_gain_selected_realized": gross_selected,
                    "gross_gain_deployed_realized": gross_deployed,
                    "gross_gain_oracle_realized": gross_oracle,
                    "C_info_total": c_info,
                    "delta_campaign_realized": delta,
                    "delta_selected_realized": delta_selected,
                    "delta_oracle_realized": delta_oracle,
                    "deployment_banks": len(deployment),
                    "episodes_per_bank": episodes,
                }
                val_w.writerow(value_row)
                q_values[q] = value_row
                if decision["active"] and first_active is None:
                    first_active = (q, deployed, delta)

            if first_active is None:
                q_stop = EXACT.Q_GRID[-1]
                stop_w.writerow({
                    "campaign_id": campaign_id, "fixture_id": fixture_id, "stopped_q": q_stop,
                    "decision": "K0", "deployed_action": EXACT.K0,
                    "delta_campaign_realized": q_values[q_stop]["delta_campaign_realized"],
                    "reason": "NO_POSITIVE_EXACT_NET_LCB_BY_FINAL_LOOK",
                })
            else:
                stop_w.writerow({
                    "campaign_id": campaign_id, "fixture_id": fixture_id,
                    "stopped_q": first_active[0], "decision": "ACTIVE",
                    "deployed_action": first_active[1],
                    "delta_campaign_realized": first_active[2],
                    "reason": "FIRST_REGISTERED_POSITIVE_EXACT_NET_LCB",
                })
            row_count_campaigns += 1

    if pot_h is not None:
        pot_h.close()
    for handle in handles:
        handle.close()

    manifest = {
        "schema": "OPAL_S2_D4_GENERATION_MANIFEST_V1",
        "study_id": cfg["study_id"],
        "config_id": runtime["config_id"],
        "run_role": runtime["run_role"],
        "mode": mode,
        "smoke": bool(runtime["smoke"]),
        "scientific_claims_evaluated": bool(runtime["scientific_claims_evaluated"]),
        "generated_utc": utc_now(),
        "master_seed": master,
        "episodes_per_bank": episodes,
        "campaigns_by_fixture": requested,
        "n_campaigns": row_count_campaigns,
        "n_decision_rows": row_count_decisions,
        "n_potential_outcome_rows": row_count_potential,
        "n_potential_outcome_shards": shard_index,
        "config_path": str(config_path.resolve()),
        "config_file_sha256": _sha(config_path),
        "resolved_config_sha256": stable_hash(cfg),
        "fixture_registry_path": str(FIXTURE_PATH.relative_to(ROOT)),
        "fixture_registry_sha256": _sha(FIXTURE_PATH),
        "design_freeze_manifest_sha256": _sha(DESIGN_MANIFEST),
        "q_grid": list(EXACT.Q_GRID),
        "channel_p_grid": list(EXACT.CHANNEL_P),
        "K_paths": list(EXACT.LEVELS),
        "deployment_population": "D_q_remaining_complement",
        "campaign_denominator": EXACT.N,
    }
    (reports / "generation_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    modes = ap.add_mutually_exclusive_group(required=True)
    modes.add_argument("--smoke", action="store_true")
    modes.add_argument("--development", action="store_true")
    modes.add_argument("--internal-validation", action="store_true")
    args = ap.parse_args()
    mode = "smoke" if args.smoke else ("development" if args.development else "internal_validation")
    manifest = run(args.config.resolve(), args.output.resolve(), mode)
    print(json.dumps({
        "status": "GENERATED_S2_D4",
        "mode": mode,
        "n_campaigns": manifest["n_campaigns"],
        "n_decision_rows": manifest["n_decision_rows"],
        "n_potential_outcome_rows": manifest["n_potential_outcome_rows"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
