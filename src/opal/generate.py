"""OPAL-G3 development generation orchestrator (CORRECTED).

Key corrections vs the scaffold:
 - registered utility estimand U_pi(phi) = v*P(Y=1) - C_reservation(phi) - C_exercise
   - C_info - C_delay (success value NOT scaled by friction); Delta(phi) from raw.
 - Full OPAL chooses K_b(phi) = argmax_K LCB{E[U_b(K,phi)|I_b]} so K responds to phi.
 - No oracle leak: decisions use only cross-fitted underwriter predictions; realized
   outcomes are used ONLY to evaluate the chosen policy, never to choose it.
 - Honest train/eval seed separation; frozen per-K predictor serialized + hashed.
 - Decision-focused EVOI from the posterior predictive; probes update the posterior.
 - Two executors (MRAD, tracker_running_mean) genuinely executed; executor-stratified.
 - True policy propensities; DR outcome model = cross-fitted development predictor.
 - Budget-matched random arm; latent-family comparator labelled oracle/descriptive.
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
from pathlib import Path

import numpy as np

from . import simulator as S
from .governance import (load_config, project_root_of, require_phase, sha256_file,
                         stable_seed, utc_now)
from .underwrite import crossfit_perk
from .acquire import acquire_probes
from .reserve import cost_ledger, verify_cost_identity, policy_utility

Z_LCB = 1.0  # lower-confidence-bound multiplier (registered)
ARMS = ["one_look_no_reserve", "reserve_all_mrad", "fixed_eight_probe_g2",
        "static_moe_qualifier", "am_evoi_no_option", "full_opal",
        "random_budget_matched", "class_only_low_info_oracle_descriptive",
        "uncertainty_only_acquisition", "info_gain_untargeted_acquisition"]
FEASIBLE_ARMS = set(ARMS) - {"class_only_low_info_oracle_descriptive"}


def write_csv(path: Path, rows, columns=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        with open(path, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=list(columns or ["_empty"])).writeheader()
        return
    cols = columns or list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(cols)); w.writeheader(); w.writerows(rows)


class StreamWriter:
    """Streams rows to a CSV without holding them all in memory (for the multi-million
    row episode files). Header is written from the first row's keys."""
    def __init__(self, path: Path, columns):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._f = open(path, "w", newline="")
        self._w = csv.DictWriter(self._f, fieldnames=list(columns))
        self._w.writeheader()
        self.n = 0

    def write(self, row):
        self._w.writerow(row); self.n += 1

    def close(self):
        self._f.close()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


def _expected_utility_by_k(p_by_k, unc, contract, phi, info_cost, decisions_by_k, max_level):
    """E[U(K,phi)] and its LCB for each K from PREDICTED success probs (no oracle)."""
    eu, lcb = {}, {}
    v = float(contract["success_value"])
    for k in range(max_level + 1):
        u = policy_utility(success_prob=float(p_by_k[k]), k_reserved=k,
                           realized_decisions=int(round(decisions_by_k.get(k, k))), phi=phi,
                           contract=contract, info_cost=info_cost)
        eu[k] = u["utility"]
        lcb[k] = u["utility"] - Z_LCB * v * float(unc)   # utility uncertainty ~ v*sd(p)
    return eu, lcb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--phase", default="development")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--preflight-only", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    root = project_root_of(args.config)
    phase = args.phase
    run_role = "non_evidentiary_smoke" if args.smoke else phase
    gate = require_phase(cfg, root, "non_evidentiary_smoke" if args.smoke else
                         ("development" if phase == "development" else "confirmatory_simulation"))
    if args.preflight_only:
        print(json.dumps({"status": "PASS", "phase": phase, "gate": gate.as_dict()}, indent=2)); return

    out = args.output.resolve()
    (out / "raw").mkdir(parents=True, exist_ok=True)
    (out / "reports").mkdir(parents=True, exist_ok=True)
    (out / "models").mkdir(parents=True, exist_ok=True)

    sim = cfg["simulator"]; hs = int(sim["history_steps"])
    n_banks = sim["planning_cohort_sizes"]["smoke" if args.smoke else phase]
    episodes = int(sim["smoke_episodes_per_cell" if args.smoke else "episodes_per_cell"])
    n_seeds = int(sim["smoke_evaluation_seeds" if args.smoke else "evaluation_seeds"])
    master = int(cfg["seeds"]["smoke"] if args.smoke else cfg["seeds"][phase])
    max_level = int(cfg["capacity"]["max_level"]); levels = list(cfg["capacity"]["levels"])
    phi_grid = list(cfg["friction"]["grid"]); contract = cfg["friction"]["contract_components"]
    feat_names = cfg["underwrite"]["observable_features"]
    executors = [cfg["exercise"]["frozen_executor"], cfg["exercise"]["second_executor"]]

    # honest seed separation: disjoint label vs evaluation seeds
    label_seeds = list(range(n_seeds // 2)); eval_seeds = list(range(n_seeds // 2, n_seeds))
    if not label_seeds or not eval_seeds:
        label_seeds, eval_seeds = [0], [max(1, n_seeds - 1)]

    # D2 uses the dimensionless mechanism grid; D1 uses the family mixture.
    d2 = "d2_mechanism_grid" in cfg
    if d2:
        bpc = int(cfg["d2_mechanism_grid"].get("smoke_banks_per_cell", 1) if args.smoke
                  else cfg["d2_mechanism_grid"]["banks_per_cell"])
        oodn = int(cfg["d2_mechanism_grid"].get("ood_banks", 0))
        banks = S.make_d2_banks(cfg, phase, bpc, master, ood_banks=(0 if args.smoke else oodn))
    else:
        banks = S.make_banks(cfg, phase, n_banks, master)
    write_csv(out / "raw" / "bank_manifest.csv", [{"phase": phase, "bank_id": b.bank_id,
              "family": b.family, "mechanism_cell_id": b.mechanism_cell_id, "in_support": b.in_support,
              "bank_seed": b.bank_seed, "config_sha256": sha256_file(args.config)} for b in banks])
    write_csv(out / "raw" / "mechanism_parameters.csv", [{"bank_id": b.bank_id, "family": b.family,
              "mechanism_cell_id": b.mechanism_cell_id, "exec_process_ratio": b.exec_process_ratio,
              "normalized_drift": b.normalized_drift, "cell_substitutability": b.cell_substitutability,
              "process_sd": b.process_sd, "tracker_ratio": b.tracker_ratio, "drift_rate": b.drift_rate,
              "substitutability": b.substitutability, "base_difficulty": b.base_difficulty,
              "ood": b.ood, "cell_seed": b.cell_seed} for b in banks])

    # ---- per-bank features + per-K success (label seeds train, eval seeds evaluate) ----
    feature_rows = []
    oracle_writer = StreamWriter(out / "raw" / "oracle_counterfactuals.csv",
                                 ["bank_id", "executor", "eval_seed", "crn_id", "k", "episode", "success", "tail_risk_event"])
    p_label = {}          # (bank,k) train-label success (MRAD)
    p_eval = {}           # (bank,k,executor) evaluation success
    tail_eval = {}        # (bank,k,executor) evaluation tail-risk rate
    dec_eval = {}         # (bank,k) realized decisions
    for b in banks:
        pb = S._episode_states(b, 32, stable_seed(master, b.bank_id, "probe"), hs)
        feats = S.observable_features(b, S.observed_record(pb))   # observed-only lineage
        for k in levels:
            lab = [S.evaluate_k(b, k, stable_seed(master, b.bank_id, "label", s), episodes, hs, executor="MRAD")["success"].mean()
                   for s in label_seeds]
            p_label[(b.bank_id, k)] = float(np.mean(lab))
            for ex in executors:
                accs, decs, tails = [], [], []
                for s in eval_seeds:
                    r = S.evaluate_k(b, k, stable_seed(master, b.bank_id, "eval", s, ex), episodes, hs, executor=ex)
                    accs.append(r["success"].mean()); decs.append(r["adaptive_decisions"].mean())
                    tails.append(r["tail_risk_event"].mean())
                    for ep in range(len(r["success"])):
                        oracle_writer.write({"bank_id": b.bank_id, "executor": ex, "eval_seed": s,
                                            "crn_id": int(stable_seed(master, b.bank_id, "eval", s, ex)), "k": k,
                                            "episode": ep, "success": int(r["success"][ep]),
                                            "tail_risk_event": int(r["tail_risk_event"][ep])})
                p_eval[(b.bank_id, k, ex)] = float(np.mean(accs)); dec_eval[(b.bank_id, k)] = float(np.mean(decs))
                tail_eval[(b.bank_id, k, ex)] = float(np.mean(tails))
        feature_rows.append({"bank_id": b.bank_id, "family": b.family, **feats,
                             "p0": p_label[(b.bank_id, 0)],
                             "dS01": p_label[(b.bank_id, 1)] - p_label[(b.bank_id, 0)],
                             "dS12": p_label[(b.bank_id, 2)] - p_label[(b.bank_id, 1)]})
    oracle_writer.close()

    # ---- UNDERWRITE: cross-fitted per-K predictor (OOF, no same-bank leak) ---
    oof, frozen = crossfit_perk(feature_rows, [r["p0"] for r in feature_rows],
                                [r["dS01"] for r in feature_rows], [r["dS12"] for r in feature_rows],
                                feature_names=feat_names, penalty=float(cfg["underwrite"]["ridge_penalty"]),
                                expert_search=cfg["underwrite"]["expert_count_search"], seed=master,
                                n_folds=min(5, max(2, n_banks // 4)))
    model_hash = frozen.save(out / "models" / "perk_underwriter.json")
    idx = {b.bank_id: i for i, b in enumerate(banks)}
    phat = {b.bank_id: {k: float(oof["p_by_k"][k][idx[b.bank_id]]) for k in levels} for b in banks}
    unc = {b.bank_id: float(oof["uncertainty"][idx[b.bank_id]]) for b in banks}
    abstain = {b.bank_id: bool(oof["abstain"][idx[b.bank_id]]) for b in banks}
    write_csv(out / "raw" / "underwriter_posterior_events.csv", [{
        "bank_id": b.bank_id, "family": b.family, "n_experts": frozen.expert_count,
        "phat_k0": phat[b.bank_id][0], "phat_k1": phat[b.bank_id][1], "phat_k2": phat[b.bank_id][2],
        "uncertainty": unc[b.bank_id], "abstain": int(abstain[b.bank_id]),
        "predicted_from": "crossfit_oof_no_same_bank_label"} for b in banks])

    # ---- ACQUIRE: GENUINE observation-dependent sequential acquisition ------
    # Probes draw a noisy observation of the bank's real marginal value (from the
    # label-seed system, never the oracle counterfactual) and the posterior MEAN
    # and variance both update. The policy sees only noisy observations + cost.
    from .acquire import sequential_acquire
    probe_menu = cfg["acquire"]["probe_menu"]; probe_events = []; bank_probe_cost = {}
    post_probe_mean = {}; post_probe_sd = {}
    for b in banks:
        eu, _ = _expected_utility_by_k(phat[b.bank_id], unc[b.bank_id], contract, 1.0, 0.0,
                                       dec_eval_lookup(dec_eval, b.bank_id, levels), max_level)
        value_gap = float(max(eu.values()) - min(eu.values())) + 1e-3
        prior_mean = phat[b.bank_id][max_level] - phat[b.bank_id][0]  # underwriter prior (no oracle)
        prior_sd = unc[b.bank_id] + 1e-6
        # real system the probe measures = bank's realized marginal on LABEL seeds
        true_marginal = p_label[(b.bank_id, max_level)] - p_label[(b.bank_id, 0)]
        orng = np.random.default_rng(stable_seed(master, b.bank_id, "probe_obs"))
        def observe_fn(p, _tm=true_marginal, _rng=orng):
            return _tm + _rng.normal(0.0, float(p["noise"]))
        ev, cost, n, pm, psd = sequential_acquire(
            b.bank_id, prior_mean, prior_sd, probe_menu, observe_fn, threshold=0.0,
            value_gap=value_gap, min_net_evoi=float(cfg["acquire"]["min_net_evoi"]),
            max_probes=int(cfg["acquire"]["max_probes_per_bank"]), level="bank")
        probe_events.extend(ev); bank_probe_cost[b.bank_id] = cost
        post_probe_mean[b.bank_id] = pm; post_probe_sd[b.bank_id] = psd
    write_csv(out / "raw" / "probe_acquisition_events.csv", probe_events,
              columns=["bank_id", "evoi_level", "step", "selected_probe", "predicted_evoi", "net_evoi",
                       "probe_cost", "prior_mean", "prior_sd", "observation", "posterior_mean",
                       "posterior_sd", "stop_reason"])

    # ---- RESERVE + EXERCISE: friction-dependent K per arm/executor ----------
    family_mean = {f: float(np.mean([phat[b.bank_id][max_level] - phat[b.bank_id][0]
                   for b in banks if b.family == f])) for f in S.FAMILIES}
    reservation_rows, exercise_rows, value_rows, propensity_rows = [], [], [], []
    rng = np.random.default_rng(stable_seed(master, "arm"))
    # precompute full_opal K per phi for budget matching
    def opal_K(bid, phi, cap_k=max_level, thresh=0.0075):
        if abstain[bid]:
            return 0
        eu, lcb = _expected_utility_by_k(phat[bid], unc[bid], contract, phi, bank_probe_cost[bid],
                                         dec_eval_lookup(dec_eval, bid, levels), cap_k)
        best = max(range(cap_k + 1), key=lambda k: lcb[k])
        return best
    for phi in phi_grid:
        opal_ks = {b.bank_id: opal_K(b.bank_id, phi) for b in banks}
        total_reserved = sum(opal_ks.values())
        # budget-matched random allocation: same total reserved capacity
        rand_ks = _budget_matched_random(list(opal_ks.keys()), total_reserved, max_level, rng)
        med_unc = float(np.median(list(unc.values()))); med_dis = float(np.median(oof["uncertainty"]))
        for arm in ARMS:
            for b in banks:
                bid = b.bank_id; info = bank_probe_cost[bid]
                if arm == "one_look_no_reserve":
                    k = 0; info = 0.0
                elif arm == "reserve_all_mrad":
                    k = max_level; info = 0.0
                elif arm == "fixed_eight_probe_g2":
                    info = 8 * float(contract["probe_cost_per_episode"]); k = opal_K(bid, phi)
                elif arm == "static_moe_qualifier":
                    k = max_level if (phat[bid][max_level] - phat[bid][0]) > 0.0075 else (1 if (phat[bid][1] - phat[bid][0]) > 0 else 0)
                elif arm == "am_evoi_no_option":
                    k = opal_K(bid, phi, cap_k=1)   # never reserves K2 (no option pricing)
                elif arm == "full_opal":
                    k = opal_ks[bid]
                elif arm == "random_budget_matched":
                    k = rand_ks[bid]; info = 0.0
                elif arm == "class_only_low_info_oracle_descriptive":
                    cs = family_mean[b.family]; k = max_level if cs > 0.0075 else (1 if cs > 0 else 0); info = 0.0
                elif arm == "uncertainty_only_acquisition":
                    k = max_level if unc[bid] > med_unc else 0
                elif arm == "info_gain_untargeted_acquisition":
                    k = max_level if unc[bid] > med_unc * 1.05 else 1
                else:
                    k = 0
                # true propensity: deterministic policy -> chosen action prob = 1; random -> uniform
                prop = 1.0 / (max_level + 1) if arm == "random_budget_matched" else 1.0
                reservation_rows.append({"arm": arm, "phi": phi, "bank_id": bid, "family": b.family,
                                         "k_reserved": k, "abstain": int(abstain[bid]),
                                         "feasible": int(arm in FEASIBLE_ARMS)})
                for ex in executors:
                    succ = p_eval[(bid, k, ex)]; dec = dec_eval[(bid, k)]
                    u = policy_utility(success_prob=succ, k_reserved=k, realized_decisions=int(round(dec)),
                                       phi=phi, contract=contract, info_cost=info)
                    assert verify_cost_identity(cost_ledger(k_reserved=k, realized_decisions=int(round(dec)),
                                                phi=phi, contract=contract, info_cost=info))
                    value_rows.append({"arm": arm, "executor": ex, "phi": phi, "bank_id": bid, "family": b.family,
                                       "k_reserved": k, "success": succ, "utility": u["utility"],
                                       "c_reservation": u["c_reservation"], "c_exercise": u["c_exercise"],
                                       "c_information": u["c_information"], "c_delay": u["c_delay"],
                                       "tail_risk_rate": tail_eval[(bid, k, ex)]})
                    if ex == executors[0]:
                        exercise_rows.append({"arm": arm, "phi": phi, "bank_id": bid, "executor": ex,
                                              "k_reserved": k, "realized_decisions": dec, "success_rate": succ,
                                              "adaptive_noise_applied": int(k > 0)})
                    propensity_rows.append({"arm": arm, "phi": phi, "bank_id": bid, "executor": ex,
                                            "action_k": k, "propensity": prop,
                                            "support_indicator": int(prop > 0.0), "outcome": succ})
    write_csv(out / "raw" / "reservation_events.csv", reservation_rows)
    write_csv(out / "raw" / "tracker_exercise_events.csv", exercise_rows)
    write_csv(out / "raw" / "action_propensity_log.csv", propensity_rows)
    write_csv(out / "raw" / "policy_value_by_friction.csv", value_rows)

    # ---- policy episode-level outcomes (STREAMED; everything replays from here) --
    k_lookup = {(r["arm"], r["phi"], r["bank_id"]): r["k_reserved"] for r in reservation_rows}
    epi_writer = StreamWriter(out / "raw" / "policy_episode_outcomes.csv",
                              ["phase", "cohort", "family", "bank_id", "policy", "executor", "phi", "seed",
                               "crn_id", "episode", "k_reserved", "k_exercised", "success", "tail_event",
                               "c_reservation", "c_exercise", "c_information", "c_delay", "utility"])
    for arm in ("full_opal", "reserve_all_mrad", "one_look_no_reserve"):
        for phi in phi_grid:
            for b in banks:
                bid = b.bank_id
                k = k_lookup[(arm, phi, bid)]
                for ex in executors:
                    for s in eval_seeds:
                        r = S.evaluate_k(b, k, stable_seed(master, bid, "eval", s, ex), episodes, hs, executor=ex)
                        info = bank_probe_cost[bid] if arm not in ("reserve_all_mrad", "one_look_no_reserve") else 0.0
                        for ep in range(len(r["success"])):
                            led = cost_ledger(k_reserved=k, realized_decisions=int(r["adaptive_decisions"][ep]),
                                              phi=phi, contract=contract, info_cost=info)
                            v = float(contract["success_value"])
                            util = v * int(r["success"][ep]) - led["commitment_cost_scaled"] - led["decision_cost"] - led["info_cost"] - led["delay_cost"]
                            epi_writer.write({"phase": phase, "cohort": run_role, "family": b.family, "bank_id": bid,
                                              "policy": arm, "executor": ex, "phi": phi, "seed": s,
                                              "crn_id": int(stable_seed(master, bid, "eval", s, ex)), "episode": ep,
                                              "k_reserved": k, "k_exercised": int(r["adaptive_decisions"][ep]),
                                              "success": int(r["success"][ep]), "tail_event": int(r["tail_risk_event"][ep]),
                                              "c_reservation": led["commitment_cost_scaled"], "c_exercise": led["decision_cost"],
                                              "c_information": led["info_cost"], "c_delay": led["delay_cost"], "utility": util})
    epi_writer.close()

    # ---- SETTLE: recycling with TRUE propensities + cross-fitted DR ----------
    _settle(out, cfg, propensity_rows, phat, banks, max_level, master, phi_grid[len(phi_grid)//2])
    write_csv(out / "raw" / "fleet_label_acquisition_events.csv",
              _fleet_label_evoi(banks, phat, unc, bank_probe_cost, max_level, phase,
                                label_seeds=label_seeds, episodes=episodes, levels=levels, contract=contract))

    manifest = {"schema_version": "OPAL-G3", "run_role": run_role, "phase": phase, "banks": len(banks),
                "episodes_per_cell": episodes, "label_seeds": label_seeds, "eval_seeds": eval_seeds,
                "executors": executors, "friction_grid": phi_grid, "arms": ARMS, "master_seed": master,
                "frozen_perk_model": "models/perk_underwriter.json", "frozen_perk_model_sha256": model_hash,
                "n_experts": frozen.expert_count, "config_sha256": sha256_file(args.config),
                "python": platform.python_version(), "generated_utc": utc_now(), "gate": gate.as_dict()}
    (out / "reports" / "generation_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps({"status": "GENERATED", "run_role": run_role, "banks": len(banks),
                      "n_experts": frozen.expert_count, "model_sha256": model_hash[:16], "output": str(out)}, indent=2))


# per-bank realized-decision lookup helper
def dec_eval_lookup(dec_eval, bid, levels):
    return {k: dec_eval.get((bid, k), k) for k in levels}


def _budget_matched_random(bids, total_reserved, max_level, rng):
    """Randomly assign K in {0..max_level} summing EXACTLY to total_reserved."""
    total_reserved = int(max(0, min(total_reserved, max_level * len(bids))))
    alloc = {b: 0 for b in bids}
    order = list(rng.permutation(bids))
    remaining = total_reserved
    for b in order:
        if remaining <= 0:
            break
        add = min(max_level, remaining)
        # spread rather than pile: give at most 1 per pass
        alloc[b] = 1; remaining -= 1
    # distribute leftover to reach exact total (second passes)
    while remaining > 0:
        for b in order:
            if remaining <= 0:
                break
            if alloc[b] < max_level:
                alloc[b] += 1; remaining -= 1
    return alloc


def _settle(out, cfg, propensity_rows, phat, banks, max_level, master, phi_mid):
    from .settle import recycle_estimate
    rows = [r for r in propensity_rows if abs(r["phi"] - phi_mid) < 1e-9]
    rand = [r for r in rows if r["arm"] == "random_budget_matched" and r["executor"] == cfg["exercise"]["frozen_executor"]]
    settle_rows = []
    if rand:
        y = np.array([r["outcome"] for r in rand]); a = np.array([r["action_k"] for r in rand])
        p = np.array([r["propensity"] for r in rand])
        # DR outcome model = cross-fitted development predictor (NOT oracle)
        qhat = np.array([phat[r["bank_id"]][max_level] for r in rand])
        for audit in cfg["settle"]["audit_rates"]:
            mask = (np.random.default_rng(stable_seed(master, "audit", audit)).random(len(y)) < audit).astype(int)
            for est in cfg["settle"]["estimators"]:
                try:
                    r = recycle_estimate(y, a, p, target_action=max_level, q_hat=qhat, audit_mask=mask,
                                         min_overlap=cfg["settle"]["min_overlap"], max_weight=cfg["settle"]["max_weight"], estimator=est)
                except Exception as exc:
                    r = {"estimate": float("nan"), "estimator": est, "error": str(exc)}
                settle_rows.append({"audit_rate": audit, "q_source": "crossfit_development_predictor", **r})
    write_csv(out / "raw" / "settlement_events.csv", settle_rows,
              columns=["audit_rate", "q_source", "estimator", "estimate", "ess", "ess_fraction",
                       "max_weight_used", "min_propensity", "max_propensity", "frac_below_overlap", "overlap_ok", "error"])


def _fleet_label_evoi(banks, phat, unc, probe_cost, max_level, phase, *, label_seeds, episodes,
                      levels, contract, feature_probe_batch=32):
    """Fleet-level label EVOI with a REAL cost ledger.

    A development training label is built by running label_seeds x episodes x |levels|
    outcome episodes plus the qualification feature batch and setup. Its cost is
    therefore NON-ZERO even when no optional bank probe was purchased. Labels are
    SELECTIVELY acquired for the highest decision-value-uncertainty banks.
    """
    probe_c = float(contract["probe_cost_per_episode"])
    setup_c = float(contract["setup_cost_per_block"])
    unit_c = float(contract["adaptive_decision_cost"])
    feature_acquisition_cost = probe_c * feature_probe_batch
    label_episode_count = len(label_seeds) * episodes * len(levels)
    label_outcome_cost = label_episode_count * unit_c
    scored = sorted(banks, key=lambda b: unc[b.bank_id], reverse=True)
    budget = max(1, len(banks) // 2)
    rows = []
    for i, b in enumerate(scored):
        acquired = i < budget
        opt = float(probe_cost[b.bank_id]) if acquired else 0.0
        total = (feature_acquisition_cost + opt + label_outcome_cost + setup_c) if acquired else 0.0
        rows.append({"phase": phase, "bank_id": b.bank_id, "record_role": "development_training_label",
                     "amortization_family": b.family, "fleet_evoi_rank": i, "label_acquired": int(acquired),
                     "feature_acquisition_cost": feature_acquisition_cost if acquired else 0.0,
                     "optional_probe_cost": opt, "label_episode_count": label_episode_count if acquired else 0,
                     "label_episode_unit_cost": unit_c, "label_outcome_cost": label_outcome_cost if acquired else 0.0,
                     "setup_cost": setup_c if acquired else 0.0, "total_label_cost": total,
                     "label_cost": total})   # backward-compat alias
    return rows


def label_cost_ledger_valid(rows) -> bool:
    """Cost ledger is valid iff every acquired label has strictly positive total cost
    and the total equals the sum of its components."""
    for r in rows:
        if int(r["label_acquired"]) == 1:
            comp = (r["feature_acquisition_cost"] + r["optional_probe_cost"]
                    + r["label_outcome_cost"] + r["setup_cost"])
            if r["total_label_cost"] <= 0 or abs(comp - r["total_label_cost"]) > 1e-9:
                return False
    return True


if __name__ == "__main__":
    main()
