"""OPAL-G3 D2 PRODUCTION generator (episode-level costing, order-invariant, posterior->exercise).

Integrated corrected method:
  survey prior -> decision-focused (phi-adaptive) probe acquisition -> posterior ->
  reservation (frozen expected-exercise map) -> sequential microgate exercise -> authoritative
  episode-level cost ledger (cost_contract).

Guarantees the four independently re-verified properties:
  1. one authoritative cost identity (cost_contract), spot+cancellation+training included;
  2. order invariance: the set of canonical action-path keys and every outcome is a pure
     function of state, computed before reservation (no lazy dec-map, no loop-order effect);
  3. the probe-updated posterior flows into exercise (action-path keyed by posterior digest);
  4. episode-level integer accounting (never round(mean) into a nonlinear cost rule).
"""
from __future__ import annotations

import argparse
import json
import os
import platform
from collections import Counter
from pathlib import Path


def _order_banks(banks):
    bl = sorted(banks, key=lambda x: x.bank_id)
    return list(reversed(bl)) if os.environ.get('OPAL_PERMUTE') else bl


def _order(seq):
    """Canonical iteration order. OPAL_PERMUTE reverses it to prove order-invariance:
    outputs must be byte-identical after canonical sorting regardless of iteration order."""
    s = sorted(seq, key=lambda x: str(x))
    return list(reversed(s)) if os.environ.get("OPAL_PERMUTE") else s

import numpy as np

from . import simulator as S
from .governance import (load_config, project_root_of, require_phase, sha256_file,
                         stable_seed, stable_hash, utc_now)
from .generate import StreamWriter, write_csv
from .commitment import reservation_can_use, MODES
from .probes_d2 import registered_probes, probe_contract_rows
from . import mechbelief as MB
from .exercise import evaluate_capacity_policy
from . import cost_contract as CC

ARMS = ["one_look_no_reserve", "reserve_all_always_exercise", "reserve_all_with_microgate",
        "best_fixed_k", "fixed_full_probe_panel", "static_moe_qualifier",
        "uncertainty_reduction_acquisition", "generic_information_gain_acquisition",
        "am_evoi_without_option_pricing", "full_opal", "random_budget_matched",
        "class_only_oracle_descriptive", "information_oracle_descriptive",
        "contract_oracle_descriptive", "full_action_space_oracle_descriptive"]
DESCRIPTIVE = {"class_only_oracle_descriptive", "information_oracle_descriptive",
               "contract_oracle_descriptive", "full_action_space_oracle_descriptive"}
# model-dependency registry (item 5): which arms bear the amortized learned-infra cost
MODEL_DEP = {
    "one_look_no_reserve": (False, False), "reserve_all_always_exercise": (False, False),
    "reserve_all_with_microgate": (False, False), "best_fixed_k": (True, False),
    "fixed_full_probe_panel": (True, True), "static_moe_qualifier": (True, False),
    "uncertainty_reduction_acquisition": (True, True), "generic_information_gain_acquisition": (True, True),
    "am_evoi_without_option_pricing": (True, True), "full_opal": (True, True),
    "full_opal_static_no_probe": (True, False),      # C4 static regime: learned model, NO runtime probe
    "random_budget_matched": (False, False), "class_only_oracle_descriptive": (False, False),
    "information_oracle_descriptive": (False, False), "contract_oracle_descriptive": (False, False),
    "full_action_space_oracle_descriptive": (False, False),
}                                                   # (uses_learned_model, uses_active_probes)
STRAT_KIND = {"full_opal": "decision", "am_evoi_without_option_pricing": "decision",
              "fixed_full_probe_panel": "panel", "uncertainty_reduction_acquisition": "uncertainty",
              "generic_information_gain_acquisition": "infogain"}


PHASE_FREEZE = {
    "development": ("governance/OPAL_D2_DEVELOPMENT_FREEZE_MANIFEST.json", "AUTHOR_FROZEN_D2_DEVELOPMENT"),
    "internal_validation": ("governance/OPAL_D2_INTERNAL_VALIDATION_FREEZE_MANIFEST.json", "AUTHOR_FROZEN_INTERNAL_VALIDATION"),
    "confirmatory": ("governance/OPAL_D2_CONFIRMATORY_FREEZE_MANIFEST.json", "AUTHOR_FROZEN_CONFIRMATORY"),
}


def _require_phase_frozen(phase, cfg, root, config_path):
    """Refuse a formal run unless: phase is known, config run_role matches --phase, config
    protocol_status is the exact author-frozen state, and the phase freeze bundle verifies."""
    from .governance import require_phase as _rp
    from .freeze_bundle import verify_bundle
    if phase not in PHASE_FREEZE:
        raise SystemExit(f"unknown formal phase {phase}")
    if cfg.get("run_role") != phase:
        raise SystemExit(f"config run_role={cfg.get('run_role')} != --phase {phase} (mismatched config/CLI)")
    man_rel, expected = PHASE_FREEZE[phase]
    man = Path(root) / man_rel
    if cfg.get("protocol_status") != expected:
        raise SystemExit(f"REFUSED: protocol_status={cfg.get('protocol_status')} (must be {expected}); phase not author-frozen")
    if not man.is_file():
        raise SystemExit(f"REFUSED: missing phase freeze manifest {man_rel}")
    m = json.loads(man.read_text())
    if m.get("state") != expected:
        raise SystemExit(f"REFUSED: freeze manifest state {m.get('state')} != {expected}")
    if "bundle" in m:
        vb = verify_bundle(m["bundle"], root)
        if vb["status"] != "PASS":
            raise SystemExit(f"REFUSED: freeze bundle integrity FAIL: {vb}")
    # map to a governance gate for the record (development gate object reused for authorization record)
    return _rp(cfg, root, "development")


def _fit_development_models(cfg, oic, contract, exc, in_support, feat, levels, label_seeds, episodes, hs, master, out):
    """DEVELOPMENT-only: characterize label banks (declared+costed) and cross-fit the coordinate
    value model + mechanism-aware MoE. Returns fitted models, OOF, fold models and amortized costs."""
    char_noise = float(oic["characterization_obs_noise"]); char_cost_unit = float(oic["characterization_declared_cost_per_coord"])
    label_rows = []; train_ep_cost = 0.0
    for b in in_support:
        tc = _true_coords(b); crng = np.random.default_rng(stable_seed(master, b.bank_id, "char"))
        char = {c: float(tc[c] + crng.normal(0, char_noise)) for c in MB.COORDS}
        fb = {"r_mean": char["r"], "r_var": char_noise ** 2, "s_mean": char["s"], "s_var": char_noise ** 2,
              "proc_hat": float(np.sqrt(max(feat[b.bank_id]["process_proxy_variance"], 1e-9)))}
        pk = {}
        for k in levels:
            accs = [evaluate_capacity_policy(b, k_reserved=k, n_episodes=episodes, history_steps=hs, executor="MRAD",
                        mode="fully_reversible", contract=contract, exercise_cfg=exc, feasible_belief=fb,
                        env_seed=stable_seed(master, b.bank_id, "labenv", s), outcome_seed=stable_seed(master, b.bank_id, "labout", s),
                        policy_seed=stable_seed(master, b.bank_id, "labpol", s))["success"].mean() for s in label_seeds]
            pk[k] = float(np.mean(accs))
        train_ep_cost += len(label_seeds) * episodes * len(levels) * float(contract["adaptive_decision_cost"])
        label_rows.append({"bank_id": b.bank_id, "r": char["r"], "d": char["d"], "s": char["s"],
                           "p0": pk[0], "dS01": pk[1] - pk[0], "dS12": pk[2] - pk[1]})
    oof, vmodel, fold_of, cvm_folds = MB.crossfit_coordinate_value(label_rows, float(oic["value_model_ridge"]), levels, master,
                                                                   n_folds=min(5, max(2, len(in_support) // 4)))
    model_hash = vmodel.save(out / "models" / "coordinate_value_model.json")
    from .underwrite import crossfit_perk, crossfit_perk_nested
    lr = {r["bank_id"]: r for r in label_rows}
    moe_rows = [{"bank_id": b.bank_id, **feat[b.bank_id]} for b in in_support]
    _p0 = [lr[b.bank_id]["p0"] for b in in_support]; _d01 = [lr[b.bank_id]["dS01"] for b in in_support]
    _d12 = [lr[b.bank_id]["dS12"] for b in in_support]
    ncv = cfg.get("nested_cv")
    if ncv:
        # NESTED CV: outer folds = OOF eval only; inner folds select expert count (proper scoring),
        # min expert support enforced; degenerate single-expert kept honestly.
        moe_oof, moe, moe_diag = crossfit_perk_nested(
            moe_rows, _p0, _d01, _d12, feature_names=cfg["underwrite"]["observable_features"],
            penalty=float(cfg["underwrite"]["ridge_penalty"]), candidates=list(ncv.get("expert_search", cfg["underwrite"]["expert_count_search"])),
            seed=master, outer_folds=int(ncv.get("outer_folds", 5)), inner_folds=int(ncv.get("inner_folds", 4)),
            min_support=int(ncv.get("minimum_expert_support", 20)))
        write_csv(out / "raw" / "moe_nested_cv_diagnostics.csv", moe_diag["fold_diagnostics"] or [{"note": "no folds"}])
        write_csv(out / "raw" / "moe_fold_assignments.csv",
                  [{"bank_id": g, "outer_fold": f} for g, f in sorted(moe_diag["fold_of"].items())])
        fsel = moe_diag["final_selection"]
        write_csv(out / "raw" / "moe_expert_selection_summary.csv", [{
            "selected_expert_count": fsel["best_k"], "status": fsel["status"],
            "min_support_required": fsel["min_support"], "inner_folds": fsel["inner_folds"],
            "admissible_expert_counts": "|".join(map(str, fsel["admissible"])),
            "final_occupancy": "|".join(map(str, fsel["occupancy"][fsel["best_k"]])),
            "fold_selected_counts": "|".join(f"{k}:{v}" for k, v in sorted(moe_diag["fold_selected"].items())),
            "fold_stability_ok": moe_diag["fold_stability_ok"],
            "mixture_heterogeneity_claim": ("DOWNGRADED_SINGLE_EXPERT" if fsel["status"] == "DEGENERATE_SINGLE_EXPERT" else "ELIGIBLE"),
            **{f"inner_mse_k{k}": fsel["scores"][k] for k in fsel["scores"]}}])
    else:
        moe_oof, moe = crossfit_perk(moe_rows, _p0, _d01, _d12,
                                     feature_names=cfg["underwrite"]["observable_features"], penalty=float(cfg["underwrite"]["ridge_penalty"]),
                                     expert_search=cfg["underwrite"]["expert_count_search"], seed=master, n_folds=min(5, max(2, len(in_support) // 4)))
    moe_hash = moe.save(out / "models" / "moe_underwriter.json")
    n = max(len(in_support), 1)
    return (vmodel, moe, model_hash, moe_hash, oof, fold_of, cvm_folds, moe_oof, label_rows,
            train_ep_cost / n, (char_cost_unit * 3 * len(in_support)) / n)


def _load_frozen_models(phase, cfg, root, out, current_bank_ids=None):
    """IV/confirmatory: LOAD the exact development-frozen artifacts and VERIFY every recorded
    SHA-256 (coordinate model, MoE, feature contract, fold assignment, training ledger, parent
    manifest). Never fits/characterizes/recalibrates. Refuses BEFORE creating output if anything
    is missing, changed, from a non-development fit phase, or if a current-phase bank leaked in."""
    import shutil, csv as _csv
    src = Path(cfg.get("model_source_dir", "outputs/opal_g3_d2_development/models"))
    if not src.is_absolute():
        src = Path(root) / src
    cvm_p = src / "coordinate_value_model.json"; moe_p = src / "moe_underwriter.json"
    dev_manifest_p = src / "development_model_artifact_manifest.json"
    for p in (cvm_p, moe_p, dev_manifest_p):
        if not p.is_file():
            raise SystemExit(f"REFUSED: {phase} requires frozen development artifact {p} (missing). No refit permitted.")
    parent = json.loads(dev_manifest_p.read_text())
    # (1) parent must be a development fit
    if parent.get("model_fit_phase") != "development":
        raise SystemExit(f"REFUSED: parent model_fit_phase={parent.get('model_fit_phase')} (must be development)")
    # (2) recompute EVERY artifact hash and require exact equality
    checks = {"coordinate_model": (cvm_p, parent["coordinate_model"]["sha256"]),
              "moe_model": (moe_p, parent["moe_model"]["sha256"])}
    for name, (p, want) in checks.items():
        got = _sha_file(p)
        if got != want:
            raise SystemExit(f"REFUSED: {name} hash mismatch (got {got[:12]} != recorded {want[:12]}); model changed")
    dev_ledger = src.parent / "raw" / "model_training_cost_ledger.csv"
    if dev_ledger.is_file() and _sha_file(dev_ledger) != parent.get("training_cost_ledger_sha256"):
        raise SystemExit("REFUSED: development training-cost ledger changed since manifest")
    if stable_hash(cfg["underwrite"]["observable_features"]) != parent.get("feature_contract_sha256"):
        raise SystemExit("REFUSED: feature contract differs from development manifest")
    # (3) no current-phase bank IDs may appear in the development training set
    if current_bank_ids is not None:
        leak = set(current_bank_ids) & set(parent.get("training_bank_ids", []))
        if leak:
            raise SystemExit(f"REFUSED: {len(leak)} current-phase bank(s) present in development training set (leakage)")
    # (4) parent manifest self-hash recorded for provenance
    parent_manifest_sha = _sha_file(dev_manifest_p)
    vmodel = MB.CoordinateValueModel.load(cvm_p)
    from .underwrite import crossfit_perk  # noqa: import parity
    moe = _load_moe(moe_p)
    model_hash = _sha_file(cvm_p); moe_hash = _sha_file(moe_p)
    amort_train = amort_char = 0.0
    if dev_ledger.is_file():
        for r in _csv.DictReader(open(dev_ledger)):
            if r["model_artifact"] == "coordinate_value_model.json":
                amort_train = float(r["amortized_training_per_bank"]); amort_char = float(r["amortized_characterization_per_bank"])
    (out / "models").mkdir(parents=True, exist_ok=True)
    shutil.copy(cvm_p, out / "models" / "coordinate_value_model.json"); shutil.copy(moe_p, out / "models" / "moe_underwriter.json")
    shutil.copy(dev_manifest_p, out / "models" / "development_model_artifact_manifest.json")
    return (vmodel, moe, model_hash, moe_hash, "development", str(src), parent_manifest_sha, amort_train, amort_char)


def _sha_file(p):
    import hashlib
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _load_moe(p):
    from .underwrite import PerKPredictor
    return PerKPredictor.load(p)


def _true_coords(b):
    return {"r": float(getattr(b, "exec_process_ratio", b.tracker_ratio)),
            "d": float(getattr(b, "normalized_drift", b.drift_rate)),
            "s": float(getattr(b, "cell_substitutability", b.substitutability))}


def belief_digest(bel):
    return stable_hash([round(bel.mean[c], 9) for c in MB.COORDS] + [round(bel.var[c], 9) for c in MB.COORDS])


def _fb(bel, feat):
    return {"r_mean": bel.mean["r"], "r_var": bel.var["r"], "s_mean": bel.mean["s"], "s_var": bel.var["s"],
            "proc_hat": float(np.sqrt(max(feat["process_proxy_variance"], 1e-9)))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--phase", default="development")
    run_kind = ap.add_mutually_exclusive_group()
    run_kind.add_argument("--smoke", action="store_true")
    run_kind.add_argument("--exploratory-full", action="store_true",
                          help="full-size, non-evidentiary run; never satisfies a formal phase gate")
    run_kind.add_argument("--development-prespecified", action="store_true",
                          help="full-size cost-aligned v2 development; author-PRE-SPECIFIED (not signed), no confirmatory freeze")
    ap.add_argument("--preflight-only", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config); root = project_root_of(args.config)
    if "d2_mechanism_grid" not in cfg:
        raise SystemExit("generate_d2 requires a D2 config")
    dev_pre = getattr(args, "development_prespecified", False)
    phase = "exploratory_full" if args.exploratory_full else ("development" if dev_pre else args.phase)
    run_role = ("non_evidentiary_smoke" if args.smoke else
                "non_evidentiary_exploratory_full" if args.exploratory_full else phase)
    if dev_pre:
        # cost-aligned v2 development, author pre-specified (H frozen by contract, NOT author-signed).
        # Full scale, model fit here, no confirmatory freeze gate; refuses if not the v4 dev config.
        if cfg.get("cost_schema") != CC.SCHEMA_V4 or cfg.get("run_role") != "development":
            raise SystemExit("REFUSED: --development-prespecified requires the cost-aligned v2 development config")
        if cfg.get("d2_inference", {}).get("margin_status") == "AUTHOR_CONFIRMED":
            raise SystemExit("REFUSED: development-prespecified config must not claim AUTHOR_CONFIRMED")
        # CORRIGENDUM (D2 §9.3): a development run must record the DEVELOPMENT gate phase, not
        # non_evidentiary_smoke. (The old manifest mislabelled gate.phase; corrigendum preserves it.)
        gate = require_phase(cfg, root, "development")   # lightweight gate object; not a formal freeze
    elif args.smoke:
        gate = require_phase(cfg, root, "non_evidentiary_smoke")
    elif args.exploratory_full:
        if cfg.get("run_role") != "non_evidentiary_exploratory_full":
            raise SystemExit("REFUSED: --exploratory-full requires run_role=non_evidentiary_exploratory_full")
        if cfg.get("d2_inference", {}).get("margin_status") == "AUTHOR_CONFIRMED":
            raise SystemExit("REFUSED: exploratory config must not claim AUTHOR_CONFIRMED")
        gate = require_phase(cfg, root, "non_evidentiary_exploratory_full")
    else:
        # FORMAL phase: exact phase mapping + author-frozen bundle verified HERE (direct-invocation
        # protection; wrapper-only protection is insufficient). Refuses unfrozen / mismatched config.
        gate = _require_phase_frozen(phase, cfg, root, args.config)
    if args.preflight_only:
        print(json.dumps({"status": "PASS", "gate": gate.as_dict()}, indent=2)); return
    out = args.output.resolve()
    for sub in ("raw", "reports", "models"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    sim = cfg["simulator"]; hs = int(sim["history_steps"]); grid = cfg["d2_mechanism_grid"]
    bpc = int(grid["smoke_banks_per_cell"] if args.smoke else grid["banks_per_cell"])
    oodn = int(grid.get("smoke_ood_banks", 3)) if args.smoke else int(grid.get("ood_banks", 0))
    ep_key = "smoke_episodes_per_bank_seed" if args.smoke else "episodes_per_bank_seed"
    episodes = int(sim.get(ep_key, sim["smoke_episodes_per_cell" if args.smoke else "episodes_per_cell"]))
    n_seeds = int(sim["smoke_evaluation_seeds" if args.smoke else "evaluation_seeds"])
    seed_key = "smoke" if args.smoke else "exploratory_full" if args.exploratory_full else phase
    master = int(cfg["seeds"][seed_key])
    levels = list(cfg["capacity"]["levels"]); max_level = int(cfg["capacity"]["max_level"])
    phi_grid = list(cfg["friction"]["grid"]); contract = cfg["friction"]["contract_components"]
    executors = [cfg["exercise"]["frozen_executor"], cfg["exercise"]["second_executor"]]
    modes = list(cfg["d2_commitment_modes"]); delta_s = float(cfg["d2_inference"]["minimum_success_difference"])
    v = float(contract["success_value"]); oic = cfg["observable_information_contract"]; exc = cfg["exercise"]; evc = cfg["evoi"]
    mc = int(evc["smoke_posterior_predictive_mc" if args.smoke else "posterior_predictive_mc"]); evoi_z = float(evc["lcb_level"])
    primary_phi = float(cfg["friction"]["primary_phi"]); probes = registered_probes()
    # cost-aware probe rule (v4): explicit no_probe candidate + latency cost + max panel + frozen threshold.
    _per = cfg.get("probe_evoi_rule", {}) if cfg.get("cost_schema") == CC.SCHEMA_V4 else {}
    delay_unit = float(contract.get("delay_cost_per_unit", 0.0))
    max_probe_panel = int(_per.get("max_probe_panel_per_bank", 3))
    probe_net_threshold = [0.0]                  # boxed so the (later-selected) frozen threshold is visible in acquire
    label_seeds = list(range(max(1, n_seeds // 2))); eval_seeds = list(range(max(1, n_seeds // 2), n_seeds)) or [n_seeds - 1]
    fp = oic["fleet_prior"]
    fleet_prior_belief = MB.MechBelief(mean={"r": float(fp["r"]), "d": float(fp["d"]), "s": float(fp["s"])},
                                       var={"r": float(fp.get("r_var", 1.0)), "d": float(fp["d_var"]), "s": float(fp["s_var"])})

    banks = S.make_d2_banks(cfg, phase, bpc, master, ood_banks=oodn)
    in_support = [b for b in banks if b.in_support]; ood = [b for b in banks if not b.in_support]
    feat, belief0, survey_events, prior_events = {}, {}, [], []
    for b in banks:
        f = S.observable_features(b, S.observed_record(S._episode_states(b, 32, stable_seed(master, b.bank_id, "survey"), hs)))
        feat[b.bank_id] = f; belief0[b.bank_id] = MB.prior_from_survey(f, oic)
        survey_events.append({"bank_id": b.bank_id, "in_support": b.in_support, **{k: f[k] for k in cfg["underwrite"]["observable_features"]}})
        for c in MB.COORDS:
            prior_events.append({"bank_id": b.bank_id, "coord": c, "prior_mean": belief0[b.bank_id].mean[c], "prior_var": belief0[b.bank_id].var[c]})

    # ---- model fitting is a DEVELOPMENT-only activity. IV/confirmatory LOAD frozen dev artifacts
    #      (never fit/characterize/recalibrate/select experts on their own banks) ----
    char_cost_unit = float(oic["characterization_declared_cost_per_coord"])
    _fit_here = args.smoke or args.exploratory_full or phase == "development"
    ADOPTION_V4 = (cfg.get("method_schema") == "OPAL-G3-D2-ADOPTION-v4")
    adoption_k_bundle = None          # callable belief-dependent OOF K policy (populated below, after belief0)
    adoption_soft_bundle = None       # callable belief-dependent soft-experts OOF policy (unified value pipeline)
    if not _fit_here:
        (vmodel, moe, model_hash, moe_hash, model_fit_phase, model_loaded_from,
         parent_hash, amort_train, amort_char) = _load_frozen_models(phase, cfg, root, out, [b.bank_id for b in in_support])
        oof, fold_of, cvm_folds, moe_oof, label_rows = None, {}, {}, None, []
        no_current_phase_refit = True; oof_used = False
    else:
        model_fit_phase = ("non_evidentiary_exploratory_full" if args.exploratory_full else "development")
        model_loaded_from = "SELF_FIT"; parent_hash = ""
        no_current_phase_refit = False; oof_used = True
        vmodel, moe, model_hash, moe_hash, oof, fold_of, cvm_folds, moe_oof, label_rows, amort_train, amort_char = \
            _fit_development_models(cfg, oic, contract, exc, in_support, feat, levels, label_seeds, episodes, hs, master, out)

    # ---- model training/characterization cost ledger (item 5/12) -------------
    n_deploy = len(in_support); total_char = char_cost_unit * 3 * len(in_support)
    # ---- cost-aligned v4 dual-estimand setup (conditional on config cost_schema) --------------
    # v4 separates shared model R&D from per-episode runtime resource and reports BOTH scales.
    # The shared pool total is computed ONCE here; H is the EXTERNAL author-frozen deployment horizon
    # (never n_deploy / the training-bank count). v3 output paths are untouched.
    COST_V4 = (cfg.get("cost_schema") == CC.SCHEMA_V4)
    H_deploy = H_source = None
    shared_train_total = shared_char_total = 0.0
    if COST_V4:
        _dac = cfg.get("deployment_amortization_contract", {})
        H_deploy, H_source, H_status = CC.resolve_deployment_horizon(_dac)
        if H_deploy is None:
            raise SystemExit(f"REFUSED: cost_schema v4 requires a frozen deployment horizon ({H_status}); "
                             f"placeholder H not replaced")
        # The shared model R&D pool is a FROZEN DEPLOYMENT-CONTRACT property (the amortized cost of the
        # frozen production model), NOT the current run's fitted pool. Reading it from the contract makes
        # every run (smoke or development) amortize the SAME shared cost per deployment (0.02845152).
        _contract_p = Path(root) / _dac.get("contract_path", "governance/DEPLOYMENT_AMORTIZATION_CONTRACT_V1.json")
        if _contract_p.is_file():
            _cj = json.loads(_contract_p.read_text())
            shared_train_total = float(_cj["shared_training_cost_total"])
            shared_char_total = float(_cj["shared_characterization_cost_total"])
        else:
            shared_train_total = round(amort_train * n_deploy, 6)
            shared_char_total = round(total_char if _fit_here else amort_char * n_deploy, 6)

    if COST_V4:
        # v4 ledger: amortize the shared pool over the DEPLOYMENT horizon H (100000), NOT the training
        # bank count (720). Per-training-bank figures are kept only as clearly-named diagnostics.
        _amort_tr_pd = shared_train_total / H_deploy
        _amort_ch_pd = shared_char_total / H_deploy
        write_csv(out / "raw" / "model_training_cost_ledger.csv", [
            {"model_artifact": "coordinate_value_model.json", "sha256": model_hash, "training_dataset": "in_support_label_banks",
             "model_fit_phase": model_fit_phase, "training_bank_count": n_deploy,
             "deployment_amortization_population": H_deploy,
             "total_training_label_cost": shared_train_total, "total_characterization_cost": shared_char_total,
             "amortized_training_cost_per_deployment": round(_amort_tr_pd, 10),
             "amortized_characterization_cost_per_deployment": round(_amort_ch_pd, 10),
             "shared_model_cost_per_deployment": round(_amort_tr_pd + _amort_ch_pd, 10),
             "training_cost_per_training_bank_diagnostic": round(amort_train, 8),
             "characterization_cost_per_training_bank_diagnostic": round(amort_char, 8),
             "shared_operational_infrastructure": True},
            {"model_artifact": "moe_underwriter.json", "sha256": moe_hash, "training_dataset": "in_support_label_banks",
             "model_fit_phase": model_fit_phase, "training_bank_count": n_deploy,
             "deployment_amortization_population": H_deploy,
             "total_training_label_cost": 0.0, "total_characterization_cost": 0.0,
             "amortized_training_cost_per_deployment": 0.0, "amortized_characterization_cost_per_deployment": 0.0,
             "shared_model_cost_per_deployment": 0.0, "training_cost_per_training_bank_diagnostic": 0.0,
             "characterization_cost_per_training_bank_diagnostic": 0.0, "shared_operational_infrastructure": True}])
    else:
        write_csv(out / "raw" / "model_training_cost_ledger.csv", [
            {"model_artifact": "coordinate_value_model.json", "sha256": model_hash, "training_dataset": "in_support_label_banks",
             "model_fit_phase": model_fit_phase, "total_training_label_cost": round(amort_train * n_deploy, 6),
             "total_characterization_cost": round(total_char if _fit_here else amort_char * n_deploy, 6),
             "amortization_population": n_deploy, "amortized_training_per_bank": round(amort_train, 8),
             "amortized_characterization_per_bank": round(amort_char, 8), "shared_operational_infrastructure": True},
            {"model_artifact": "moe_underwriter.json", "sha256": moe_hash, "training_dataset": "in_support_label_banks",
             "model_fit_phase": model_fit_phase, "total_training_label_cost": 0.0, "total_characterization_cost": 0.0,
             "amortization_population": n_deploy, "amortized_training_per_bank": 0.0, "amortized_characterization_per_bank": 0.0,
             "shared_operational_infrastructure": True}])

    # development model-artifact manifest for later phase locking (item 2)
    if _fit_here:
        fold_assign_sha = stable_hash(sorted(fold_of.items()))
        feat_contract_sha = stable_hash(cfg["underwrite"]["observable_features"])
        train_ids_sha = stable_hash(sorted(b.bank_id for b in in_support))
        train_ledger_sha = sha256_file(out / "raw" / "model_training_cost_ledger.csv")
        dev_model_manifest = {
            "model_fit_phase": model_fit_phase,
            "eligible_for_formal_reuse": not args.exploratory_full,
            "coordinate_model": {"path": "models/coordinate_value_model.json", "sha256": model_hash},
            "moe_model": {"path": "models/moe_underwriter.json", "sha256": moe_hash},
            "feature_contract_sha256": feat_contract_sha, "training_bank_ids_sha256": train_ids_sha,
            "training_bank_ids": sorted(b.bank_id for b in in_support), "fold_assignment_sha256": fold_assign_sha,
            "expert_count": moe.expert_count, "training_cost_ledger_sha256": train_ledger_sha,
            "development_config_sha256": sha256_file(args.config)}
        (out / "models" / "development_model_artifact_manifest.json").write_text(json.dumps(dev_model_manifest, indent=2))

    # ---- beliefs (phi-adaptive decision belief; phi-independent others) -------
    probe_writer = StreamWriter(out / "raw" / "probe_observation_events.csv",
        ["bank_id", "commitment_mode", "phi", "acq_strategy", "step", "probe_id", "coord", "prior_mean", "prior_var",
         "observation", "likelihood_sd", "post_mean", "post_var", "latency", "resource_cost", "evoi", "evoi_mc_se", "charged", "information_regime"])
    probe_decision_w = StreamWriter(out / "raw" / "probe_decision_ledger.csv",
        ["bank_id", "commitment_mode", "phi", "step", "candidate", "coord", "expected_gain", "probe_resource_cost",
         "latency_steps", "latency_cost", "net_evoi", "evoi_mc_se", "threshold", "selected", "stop_reason", "information_regime"]) if _per else None
    beliefs = {}; belief_cost = {}
    post_events = []

    def acquire(b, mode, strat, phi, write=True):
        phi_label = round(phi, 6) if strat == "decision" else "NA"   # phi-independent strategies log NA (order-invariant)
        _preg = "active_decision_focused" if strat == "decision" else "not_applicable"
        bel = belief0[b.bank_id].copy(); tc = _true_coords(b); cost = 0.0; n = 0
        if not reservation_can_use(mode, "probe"):
            return bel, 0.0, 0
        remaining = list(probes)
        thr = probe_net_threshold[0] if strat == "decision" else 0.0
        while remaining:
            if strat == "decision" and n >= max_probe_panel:        # registered max probe panel per bank
                if probe_decision_w is not None and write:
                    probe_decision_w.write({"bank_id": b.bank_id, "commitment_mode": mode, "phi": phi_label, "step": n,
                        "candidate": "no_probe", "coord": "", "expected_gain": 0.0, "probe_resource_cost": 0.0,
                        "latency_steps": 0, "latency_cost": 0.0, "net_evoi": 0.0, "evoi_mc_se": 0.0, "threshold": thr,
                        "selected": 1, "stop_reason": "max_panel_reached", "information_regime": _preg})
                break
            scored = []
            for p in remaining:
                coord = MB.PROBE_TO_COORD[p.probe_id]
                if strat == "decision":
                    ev, se = MB.probe_evoi_decision(bel, coord, p.effective_obs_noise(), value_model=mech_of[b.bank_id], mode=mode,
                        phi=phi, contract=contract, levels=levels, dec_map={k: k for k in levels}, v=v, z=evoi_z, mc=mc,
                        seed=stable_seed(master, b.bank_id, "evoi", mode, p.probe_id, round(phi, 6), n))
                    lat_cost = delay_unit * p.latency_steps          # registered latency cost (item 3)
                    metric = ev - p.resource_cost - lat_cost         # expected net operational gain, cost + latency subtracted
                elif strat in ("uncertainty", "infogain"):
                    cv = bel.var[coord]; pv = 1.0 / (1.0 / cv + 1.0 / p.effective_obs_noise() ** 2)
                    red = (cv - pv) if strat == "uncertainty" else 0.5 * np.log(cv / pv)
                    metric = red - p.resource_cost; ev, se = red, 0.0; lat_cost = 0.0
                else:
                    metric, ev, se, lat_cost = 1.0, 0.0, 0.0, 0.0    # panel: buy all
                scored.append((p, coord, metric, ev, se, lat_cost))
            p, coord, metric, ev, se, lat_cost = max(scored, key=lambda t: t[2])
            # explicit no_probe candidate has net value 0; decision buys only if best net EVOI exceeds the frozen threshold
            buy = (metric > thr) if strat == "decision" else ((metric > 0) if strat != "panel" else True)
            pm, pv = bel.mean[coord], bel.var[coord]
            if strat == "decision" and probe_decision_w is not None and write:
                probe_decision_w.write({"bank_id": b.bank_id, "commitment_mode": mode, "phi": phi_label, "step": n,
                    "candidate": "no_probe", "coord": "", "expected_gain": 0.0, "probe_resource_cost": 0.0,
                    "latency_steps": 0, "latency_cost": 0.0, "net_evoi": 0.0, "evoi_mc_se": 0.0, "threshold": thr,
                    "selected": int(not buy), "stop_reason": ("" if buy else "no_probe_optimal_or_below_threshold"), "information_regime": _preg})
                for (pp, cc, mm, ee, ss, ll) in scored:
                    probe_decision_w.write({"bank_id": b.bank_id, "commitment_mode": mode, "phi": phi_label, "step": n,
                        "candidate": pp.probe_id, "coord": cc, "expected_gain": ee, "probe_resource_cost": pp.resource_cost,
                        "latency_steps": pp.latency_steps, "latency_cost": delay_unit * pp.latency_steps, "net_evoi": mm,
                        "evoi_mc_se": ss, "threshold": thr, "selected": int(buy and pp.probe_id == p.probe_id), "stop_reason": "", "information_regime": _preg})
            if not buy:
                if write:
                    probe_writer.write({"bank_id": b.bank_id, "commitment_mode": mode, "phi": phi_label, "acq_strategy": strat, "step": n,
                        "probe_id": "none", "coord": "", "prior_mean": pm, "prior_var": pv, "observation": "", "likelihood_sd": "",
                        "post_mean": pm, "post_var": pv, "latency": 0, "resource_cost": 0.0, "evoi": ev, "evoi_mc_se": se, "charged": 0, "information_regime": _preg})
                break
            obs = MB.probe_observe(tc[coord], p.effective_obs_noise(), stable_seed(master, b.bank_id, "pobs", mode, p.probe_id))
            bel.update(coord, obs, p.effective_obs_noise())
            if write:
                probe_writer.write({"bank_id": b.bank_id, "commitment_mode": mode, "phi": phi_label, "acq_strategy": strat, "step": n,
                    "probe_id": p.probe_id, "coord": coord, "prior_mean": pm, "prior_var": pv, "observation": obs,
                    "likelihood_sd": p.effective_obs_noise(), "post_mean": bel.mean[coord], "post_var": bel.var[coord],
                    "latency": p.latency_steps, "resource_cost": p.resource_cost, "evoi": ev, "evoi_mc_se": se, "charged": 1, "information_regime": _preg})
            cost += p.resource_cost; n += 1; remaining.remove(p)
        return bel, cost, n

    def get_belief(b, mode, phi, kind):
        """Return (belief, digest, info_cost, n_probes) for a (mode,phi)-gated information kind."""
        # gate the kind by the mode's reservation deadline
        if kind in ("decision", "panel", "uncertainty", "infogain"):
            if not reservation_can_use(mode, "probe"):
                kind = "survey" if reservation_can_use(mode, "survey") else "prior"
        if kind == "survey" and not reservation_can_use(mode, "survey"):
            kind = "prior"
        pkey = round(phi, 6) if kind == "decision" else None
        key = (b.bank_id, mode, pkey, kind)
        if key in beliefs:
            return beliefs[key]
        if kind == "prior":
            bel, cost, n = fleet_prior_belief, 0.0, 0
        elif kind == "survey":
            bel, cost, n = belief0[b.bank_id], 0.0, 0
        elif kind == "true_coord":
            tc = _true_coords(b); bel, cost, n = MB.MechBelief(mean=dict(tc), var={c: 1e-6 for c in MB.COORDS}), 0.0, 0
        else:
            bel, cost, n = acquire(b, mode, kind, phi)
        dg = belief_digest(bel); beliefs[key] = (bel, dg, cost, n)
        if kind not in ("prior",):
            for c in MB.COORDS:
                post_events.append({"bank_id": b.bank_id, "commitment_mode": mode, "phi": (pkey if pkey is not None else "NA"),
                                    "acq_strategy": kind, "coord": c, "post_mean": bel.mean[c], "post_var": bel.var[c]})
        return beliefs[key]

    # ---- resolve each arm's (kind, exercise_mode) ----------------------------
    def _regime(arm):
        """C4 information regime tag: the two full_opal regimes vs everything else."""
        if arm == "full_opal": return "active_decision_focused"
        if arm == "full_opal_static_no_probe": return "static_moe_no_probe"
        return "not_applicable"

    def arm_kind_exmode(arm, mode):
        if arm == "one_look_no_reserve": return "prior", "none"
        if arm == "reserve_all_always_exercise": return "prior", "always"
        if arm == "reserve_all_with_microgate": return "prior", "microgate"
        if arm == "best_fixed_k": return "survey", "microgate"
        if arm == "static_moe_qualifier": return "survey", "microgate"
        if arm == "random_budget_matched": return "prior", "microgate"
        if arm == "am_evoi_without_option_pricing": return "decision", "always"
        if arm == "full_opal": return "decision", "microgate"
        if arm == "full_opal_static_no_probe": return "survey", "microgate"   # C4 static: survey/prior only
        if arm == "fixed_full_probe_panel": return "panel", "microgate"
        if arm == "uncertainty_reduction_acquisition": return "uncertainty", "microgate"
        if arm == "generic_information_gain_acquisition": return "infogain", "microgate"
        if arm == "class_only_oracle_descriptive": return "true_coord", "microgate"
        if arm == "information_oracle_descriptive": return "true_coord", "microgate"
        return "true_coord", "microgate"       # contract / full-action-space oracles (K by true outcome)

    # ---- PASS A: collect the canonical action-path key set (order-independent) ----
    cf_writer = StreamWriter(out / "raw" / "counterfactual_episode_outcomes.csv",
        ["bank_id", "action_path_id", "posterior_digest", "exercise_mode", "k_reserved", "commitment_mode", "executor",
         "eval_seed", "episode", "env_seed", "outcome_seed", "policy_seed", "success", "tail_event",
         "k_exercised", "k_spot"])
    crn_writer = StreamWriter(out / "raw" / "crn_seed_manifest.csv",
        ["bank_id", "action_path_id", "executor", "commitment_mode", "eval_seed", "env_seed", "outcome_seed", "policy_seed"])
    path_cache = {}

    def path_key(b, ex, exmode, K, mode, digest):
        return (b.bank_id, ex, exmode, int(K), mode, digest)

    def compute_path(b, ex, exmode, K, mode, bel, digest):
        key = path_key(b, ex, exmode, K, mode, digest)
        if key in path_cache:
            return path_cache[key]
        fb = _fb(bel, feat[b.bank_id]); pid = f"{exmode}_K{K}_{mode}_{digest[:8]}"
        succ = []; tail = []; kex = []; kspot = []; ep_cost_total = []
        for s in eval_seeds:
            env_seed = stable_seed(master, b.bank_id, "env", s)              # K-independent, shared
            out_seed = stable_seed(master, b.bank_id, "outcome", s)          # shared binary uniform
            pol_seed = stable_seed(master, b.bank_id, "policy", ex, exmode, K, mode, digest, s)  # canonical path stream
            crn_writer.write({"bank_id": b.bank_id, "action_path_id": pid, "executor": ex, "commitment_mode": mode,
                              "eval_seed": s, "env_seed": int(env_seed), "outcome_seed": int(out_seed), "policy_seed": int(pol_seed)})
            r = evaluate_capacity_policy(b, k_reserved=(0 if exmode == "none" else int(K)), n_episodes=episodes,
                history_steps=hs, executor=ex, mode=mode, contract=contract, exercise_cfg=exc, feasible_belief=fb,
                env_seed=env_seed, outcome_seed=out_seed, policy_seed=pol_seed, force_exercise=(exmode == "always"))
            for ep in range(len(r["success"])):
                ke = int(r["k_exercised"][ep]); ks = int(r["k_spot"][ep]); kr = int(r["k_reserved"][ep])
                cf_writer.write({"bank_id": b.bank_id, "action_path_id": pid, "posterior_digest": digest, "exercise_mode": exmode,
                    "k_reserved": (0 if exmode == "none" else int(K)), "commitment_mode": mode, "executor": ex, "eval_seed": s,
                    "episode": ep, "env_seed": int(env_seed), "outcome_seed": int(out_seed), "policy_seed": int(pol_seed),
                    "success": int(r["success"][ep]), "tail_event": int(r["tail_risk_event"][ep]), "k_exercised": ke, "k_spot": ks})
                succ.append(int(r["success"][ep])); tail.append(int(r["tail_risk_event"][ep])); kex.append(ke); kspot.append(ks)
        res = {"pid": pid, "success": float(np.mean(succ)), "tail": float(np.mean(tail)),
               "k_exercised_mean": float(np.mean(kex)), "k_spot_mean": float(np.mean(kspot)),
               "kex": kex, "kspot": kspot, "succ": succ, "tailv": tail, "n_ep": len(succ)}
        path_cache[key] = res; return res

    # expected episode cost for a path at a given phi (episode-level; item 4)
    def path_expected_cost(b, ex, exmode, K, mode, bel, digest, phi, info_cost, amort_t, amort_c):
        res = compute_path(b, ex, exmode, K, mode, bel, digest)
        tot = 0.0
        for ke, ks in zip(res["kex"], res["kspot"]):
            led = CC.episode_ledger(mode=mode, phi=phi, contract=contract, k_reserved=(0 if exmode == "none" else int(K)),
                k_exercised=ke, k_spot=ks, information_cost=info_cost, amortized_training_cost=amort_t,
                amortized_characterization_cost=amort_c)
            tot += led["total_resource_cost"]
        return tot / max(res["n_ep"], 1), res

    # ---- reservation (reads a fully-precomputed exercise map -> order invariant) ----
    def reserve_K(b, ex, mode, phi, bel, digest, info_cost, amort_t, amort_c, record=None):
        # Unified net-value LCB. The shared model cost is CONSTANT across K, so it never affects the
        # argmax; for v4 the decision is recorded on the OPERATIONAL net value (shared cost excluded and
        # only applied once at the policy lifecycle level). Tie-break: smallest K (strict '>').
        pk, unc = mech_of[b.bank_id].predict_belief(bel); best, blcb = levels[0], -1e18
        for k in levels:
            ecost, _ = path_expected_cost(b, ex, "microgate", k, mode, bel, digest, phi, info_cost, amort_t, amort_c)
            eu = v * pk[k] - ecost; lcb = eu - evoi_z * v * unc
            if record is not None:
                record.append({"K": int(k), "predicted_success": float(pk[k]), "operational_action_cost": float(ecost),
                               "predicted_net_operational_value": float(eu), "prediction_uncertainty": float(unc),
                               "net_value_lcb": float(lcb)})
            if lcb > blcb:
                blcb, best = lcb, k
        return best

    # ---- oracle: FULL episode-ledger utility, selection fold disjoint from evaluation fold (item 1)
    sel_seeds = eval_seeds[:max(1, len(eval_seeds) // 2)]
    ev_seeds = eval_seeds[max(1, len(eval_seeds) // 2):] or [eval_seeds[-1]]

    def _action_utility(b, ex, exmode, K, mode, bel, digest, seeds, phi):
        fb = _fb(bel, feat[b.bank_id]); tot = 0.0; ncost = 0.0; nn = 0
        for s in seeds:
            r = evaluate_capacity_policy(b, k_reserved=(0 if exmode == "none" else int(K)), n_episodes=episodes,
                history_steps=hs, executor=ex, mode=mode, contract=contract, exercise_cfg=exc, feasible_belief=fb,
                env_seed=stable_seed(master, b.bank_id, "env", s), outcome_seed=stable_seed(master, b.bank_id, "outcome", s),
                policy_seed=stable_seed(master, b.bank_id, "policy", ex, exmode, K, mode, digest, s), force_exercise=(exmode == "always"))
            for ke, ks, sc in zip(r["k_exercised"], r["k_spot"], r["success"]):
                led = CC.episode_ledger(mode=mode, phi=phi, contract=contract, k_reserved=(0 if exmode == "none" else int(K)),
                    k_exercised=int(ke), k_spot=int(ks))                     # oracle bears no info/training cost (descriptive ceiling)
                tot += CC.utility(v, int(sc), led["total_resource_cost"]); ncost += led["total_resource_cost"]; nn += 1
        return (tot / max(nn, 1), ncost / max(nn, 1))

    def oracle_select(b, exset, mode, phi, bel, digest, exmodes=("microgate",)):
        best = None
        for ex in exset:
            for exm in exmodes:
                for K in levels:
                    u_sel, _ = _action_utility(b, ex, exm, K, mode, bel, digest, sel_seeds, phi)   # SELECTION fold
                    if best is None or u_sel > best[0]:
                        best = (u_sel, ex, exm, K)
        _, ex, exm, K = best
        u_eval, cost_eval = _action_utility(b, ex, exm, K, mode, bel, digest, ev_seeds, phi)        # disjoint EVALUATION fold
        return {"selected_K": K, "selected_executor": ex, "selected_exercise_mode": exm,
                "selection_fold": "|".join(map(str, sel_seeds)), "evaluation_fold": "|".join(map(str, ev_seeds)),
                "selected_action_cost": cost_eval, "evaluation_utility": u_eval}

    # MoE base per-K prediction: OOF for in-support DEV banks (leakage-free); frozen model for OOD and
    # for all banks under IV/confirmatory (new banks, no leakage -> loaded frozen model, no OOF/refit)
    moe_pred = {}
    if moe_oof is not None:
        for i, b in enumerate(in_support):
            moe_pred[b.bank_id] = {k: float(moe_oof["p_by_k"][k][i]) for k in levels}
        base_banks = ood
    else:
        base_banks = banks
    for b in base_banks:
        pr = moe.predict([{"bank_id": b.bank_id, **feat[b.bank_id]}])
        moe_pred[b.bank_id] = {k: float(pr["p_by_k"][k][0]) for k in levels}

    def _cvm_of(b):
        """Coordinate model for a bank: its OOF fold model for dev/in-support (leakage-free),
        the frozen deployment model for OOD/evaluation banks."""
        f = fold_of.get(b.bank_id)
        return cvm_folds.get(f, vmodel) if f is not None else vmodel

    class MechAware:
        """Mechanism-aware predictor consumed by Full OPAL: MoE base (features) + coordinate-posterior
        refinement (probe-updated belief vs survey prior). This is what makes Full OPAL use the MoE."""
        def __init__(self, b):
            self.base = moe_pred[b.bank_id]; self.cvm = _cvm_of(b); self.ref = belief0[b.bank_id]
            self._ref_pk = self.cvm.predict_belief(self.ref)[0]
        def predict_belief(self, belief):
            cur, unc = self.cvm.predict_belief(belief)
            pk = {k: float(np.clip(self.base[k] + (cur[k] - self._ref_pk[k]), 0, 1)) for k in levels}
            return pk, unc
    mech_of = {b.bank_id: MechAware(b) for b in banks}
    best_fixed = int(max(levels, key=lambda k: np.mean([vmodel.predict_belief(belief0[b.bank_id])[0][k] for b in in_support])))
    info_oracleK = {}
    for b in banks:
        bel, dg, _, _ = get_belief(b, modes[0], primary_phi, "true_coord")
        info_oracleK[b.bank_id] = reserve_K(b, executors[0], modes[0], primary_phi, bel, dg, 0.0, 0.0, 0.0)
    family_best = {fam: Counter(info_oracleK[b.bank_id] for b in banks if b.family == fam).most_common(1)[0][0]
                   for fam in set(b.family for b in banks)}

    # ---- PASS B: assignment + episode-level cost ledger ----------------------
    assign_w = StreamWriter(out / "raw" / "policy_assignment_ledger.csv",
        ["arm", "commitment_mode", "phi", "bank_id", "in_support", "executor", "feasible", "exercise_mode", "k_reserved",
         "information_set", "posterior_digest", "n_probes", "information_cost", "scenario_id", "training_cost_allocation_id", "propensity", "information_regime"])
    _cost_cols_v3 = ["arm", "commitment_mode", "phi", "bank_id", "executor", "k_reserved", "k_exercised", "k_cancelled", "k_idle",
         "k_released_no_charge", "k_spot",
         "reservation_resource", "setup_resource", "idle_resource", "net_cancellation_resource", "gross_commitment_resource",
         "commitment_cost_scaled", "spot_resource", "decision_cost", "delay_cost", "information_cost",
         "amortized_training_cost", "amortized_characterization_cost", "total_resource_cost", "success", "tail_risk", "utility", "schema", "information_regime"]
    _cost_cols_v4 = ["arm", "commitment_mode", "phi", "bank_id", "executor", "k_reserved", "k_exercised", "k_cancelled", "k_idle",
         "k_released_no_charge", "k_spot",
         "reservation_resource", "setup_resource", "idle_resource", "net_cancellation_resource", "gross_commitment_resource",
         "commitment_cost_scaled", "spot_resource", "decision_cost", "delay_cost", "runtime_probe_information_cost",
         "operational_resource_cost", "amortized_training_cost_per_deployment", "amortized_characterization_cost_per_deployment",
         "lifecycle_resource_cost", "success", "tail_risk", "operational_utility", "lifecycle_utility",
         "bears_shared_model_cost", "episode_semantics", "training_label_acquisition_episodes",
         "monte_carlo_integration_draws", "evaluation_episodes", "total_shared_training_cost",
         "total_shared_characterization_cost", "deployment_amortization_population", "amortization_population_source", "information_regime",
         # v3-compatible aliases so the shared reducer path reads OPERATIONAL utility/cost by default:
         "information_cost", "amortized_training_cost", "amortized_characterization_cost", "total_resource_cost", "utility", "schema"]
    cost_w = StreamWriter(out / "raw" / "resource_cost_ledger.csv", _cost_cols_v4 if COST_V4 else _cost_cols_v3)
    reserve_w = StreamWriter(out / "raw" / "reservation_decision_events.csv",
        ["arm", "commitment_mode", "phi", "bank_id", "k_reserved", "information_set", "posterior_digest", "reservation_deadline", "information_regime"])
    prop_w = StreamWriter(out / "raw" / "action_propensity_log.csv",
        ["arm", "commitment_mode", "phi", "bank_id", "chosen_k", "propensity", "action_count", "mc_replicates",
         "mc_se", "design", "seed", "stop_reason", "replay_hash"])
    spot_w = StreamWriter(out / "raw" / "spot_purchase_events.csv",
        ["arm", "commitment_mode", "phi", "bank_id", "executor", "k_spot_mean", "spot_allowed"])
    exdec_w = StreamWriter(out / "raw" / "exercise_decision_events.csv",
        ["bank_id", "action_path_id", "executor", "commitment_mode", "k_exercised_mean", "k_spot_mean", "n_ep", "information_regime"])
    oracle_sel_w = StreamWriter(out / "raw" / "oracle_selection_events.csv",
        ["arm", "commitment_mode", "phi", "bank_id", "information", "selected_K", "selected_executor",
         "selected_exercise_mode", "selection_fold", "evaluation_fold", "selected_action_cost", "evaluation_utility"])
    oracle_eval_w = StreamWriter(out / "raw" / "oracle_evaluation_episode_ledger.csv",
        ["arm", "commitment_mode", "phi", "bank_id", "selected_executor", "selected_exercise_mode", "selected_K",
         "eval_seed", "episode", "success", "k_exercised", "k_spot", "total_resource_cost", "utility"])

    def write_oracle_eval(b, mode, phi, bel, dg, osel, arm):
        """Evaluate ONLY the selected tuple (executor, exercise_mode, K) on the EVALUATION fold,
        with the complete episode ledger. Returns mean utility (== stored selection eval utility)."""
        ex = osel["selected_executor"]; exm = osel["selected_exercise_mode"]; Ksel = int(osel["selected_K"])
        fb = _fb(bel, feat[b.bank_id]); tot = 0.0; nn = 0
        for s in ev_seeds:
            r = evaluate_capacity_policy(b, k_reserved=(0 if exm == "none" else Ksel), n_episodes=episodes, history_steps=hs,
                executor=ex, mode=mode, contract=contract, exercise_cfg=exc, feasible_belief=fb,
                env_seed=stable_seed(master, b.bank_id, "env", s), outcome_seed=stable_seed(master, b.bank_id, "outcome", s),
                policy_seed=stable_seed(master, b.bank_id, "policy", ex, exm, Ksel, mode, dg, s), force_exercise=(exm == "always"))
            for ep in range(len(r["success"])):
                ke = int(r["k_exercised"][ep]); ks = int(r["k_spot"][ep]); sc = int(r["success"][ep])
                led = CC.episode_ledger(mode=mode, phi=phi, contract=contract, k_reserved=(0 if exm == "none" else Ksel),
                                        k_exercised=ke, k_spot=ks)
                u = CC.utility(v, sc, led["total_resource_cost"]); tot += u; nn += 1
                oracle_eval_w.write({"arm": arm, "commitment_mode": mode, "phi": phi, "bank_id": b.bank_id,
                    "selected_executor": ex, "selected_exercise_mode": exm, "selected_K": Ksel, "eval_seed": s, "episode": ep,
                    "success": sc, "k_exercised": ke, "k_spot": ks, "total_resource_cost": led["total_resource_cost"], "utility": u})
        return tot / max(nn, 1)

    # ---- adoption-v4: fit the BELIEF-DEPENDENT cross-fitted K selector + soft experts (real decision model) ----
    BELIEF_FEATS = ["post_mean_r", "post_mean_d", "post_mean_s", "post_var_r", "post_var_d", "post_var_s"]
    def _belief_feats(bel):
        return {"post_mean_r": bel.mean["r"], "post_mean_d": bel.mean["d"], "post_mean_s": bel.mean["s"],
                "post_var_r": bel.var["r"], "post_var_d": bel.var["d"], "post_var_s": bel.var["s"]}
    if ADOPTION_V4 and _fit_here:
        from . import k_selector_v4 as KS, soft_experts_v4 as SEV
        _sv = float(contract["success_value"]); _rc = float(contract["reservation_cost_per_unit"])
        _dc = float(contract["adaptive_decision_cost"]); _su = float(contract["setup_cost_per_block"])
        def _opcost(K):
            return (_su + _rc * int(K) + _dc) if int(K) > 0 else _dc
        _lrm = {r["bank_id"]: r for r in label_rows}
        V_obs = {}
        for b in in_support:
            r = _lrm[b.bank_id]; pk = {0: r["p0"], 1: r["p0"] + r["dS01"], 2: r["p0"] + r["dS01"] + r["dS12"]}
            V_obs[b.bank_id] = {K: _sv * pk[K] - _opcost(K) for K in levels}
        _krows = [{"bank_id": b.bank_id, **feat[b.bank_id]} for b in in_support]
        _bfeat = {b.bank_id: _belief_feats(belief0[b.bank_id]) for b in in_support}   # TRAINING belief = survey posterior
        _cellmap = {b.bank_id: b.mechanism_cell_id for b in in_support}
        _obsnames = list(cfg["underwrite"]["observable_features"])
        ksp = cfg.get("k_selector_v4", {}); sep = cfg.get("soft_experts_v4", {})
        kres, koof, kfold, kicv, kbundle = KS.select_k(_krows, V_obs, _cellmap, _obsnames, _bfeat, BELIEF_FEATS,
            master=master, k_levels=tuple(levels), outer_folds=int(ksp.get("outer_folds", 5)),
            inner_folds=int(ksp.get("inner_folds", 4)), min_support=int(ksp.get("min_support", 8)))
        adoption_k_bundle = kbundle
        (out / "artifacts").mkdir(parents=True, exist_ok=True)
        write_csv(out / "raw" / "k_selector_oof_predictions.csv", koof or [{"note": "no oof"}])
        write_csv(out / "raw" / "k_selector_fold_diagnostics.csv", kfold or [{"note": "no folds"}])
        write_csv(out / "raw" / "k_selector_inner_cv.csv", kicv or [{"note": "no inner cv"}])
        write_csv(out / "raw" / "k_selector_fold_assignments.csv", [{"bank_id": b, "cell": _cellmap[b], "outer_fold": kbundle["fold_of"][b]} for b in sorted(kbundle["fold_of"])])
        write_csv(out / "raw" / "k_selector_fold_cell_counts.csv", KS._fold_cell_counts(kbundle["fold_of"], _cellmap, int(ksp.get("outer_folds", 5))))
        (out / "artifacts" / "k_selector_v4_manifest.json").write_text(json.dumps({k: v for k, v in kres.items() if k != "chosen_by_bank"}, indent=2))
        (out / "artifacts" / "k_selector_oof_policy_manifest.json").write_text(json.dumps(kbundle, indent=2))
        # diagnostic chosen-K under the SURVEY belief (the OOF training belief); active/static recompute at decision time
        write_csv(out / "raw" / "k_selector_chosen.csv", [{"bank_id": b, "chosen_K": kres["chosen_by_bank"][b]} for b in sorted(kres["chosen_by_bank"])])
        sres, soof, sfold, sinner, sbundle = SEV.fit_soft_experts(_krows, V_obs, _cellmap, _obsnames, _bfeat, BELIEF_FEATS,
            master=master, k_levels=tuple(levels), outer_folds=int(sep.get("outer_folds", 5)),
            inner_folds=int(sep.get("inner_folds", 4)), min_support=int(sep.get("min_effective_support", 50)))
        adoption_soft_bundle = sbundle
        write_csv(out / "raw" / "soft_expert_oof_predictions.csv", soof or [{"note": "no oof"}])
        write_csv(out / "raw" / "soft_expert_fold_diagnostics.csv", sfold or [{"note": "no folds"}])
        write_csv(out / "raw" / "soft_expert_inner_cv_diagnostics.csv", sinner or [{"note": "no inner cv"}])
        _sofold = SEV._cell_folds([bb.bank_id for bb in in_support], _cellmap, int(sep.get("outer_folds", 5)), stable_seed(master, "soft_outer"))
        write_csv(out / "raw" / "soft_expert_outer_fold_assignments.csv", [{"bank_id": b, "cell": _cellmap[b], "outer_fold": _sofold[b]} for b in sorted(_sofold)])
        (out / "artifacts" / "soft_experts_v4_manifest.json").write_text(json.dumps(sres, indent=2))
        (out / "artifacts" / "soft_experts_v4_oof_policy_manifest.json").write_text(json.dumps(sbundle, indent=2))
        (out / "artifacts" / "soft_experts_v4_final_fit_manifest.json").write_text(json.dumps({"note": "FINAL_FIT_NOT_USED_FOR_DEVELOPMENT_ESTIMANDS", "status": sres.get("status")}, indent=2))

    def adoption_K(b, bel):
        """Unified belief-dependent OOF value policy for an adoption arm. Uses the SOFT-experts fold model
        when that fold selected experts (modal E>0); otherwise the global cross-fitted ridge selector.
        Either way `bel` is the arm's belief, so a probe-updated belief can change K."""
        fold = adoption_k_bundle["fold_of"].get(b.bank_id) if adoption_k_bundle else None
        if fold is None:                            # OOD bank not in the selector population -> legacy decision
            return None
        if adoption_soft_bundle and adoption_soft_bundle.get("modal_expert_count", 0) > 0 and b.bank_id in adoption_soft_bundle["fold_of"]:
            from . import soft_experts_v4 as _SEV
            return _SEV.predict_k_soft(adoption_soft_bundle, adoption_soft_bundle["fold_of"][b.bank_id], feat[b.bank_id], _belief_feats(bel))
        return KS.predict_k(adoption_k_bundle, fold, feat[b.bank_id], _belief_feats(bel))

    # ---- probe net-EVOI threshold: selected on DEVELOPMENT INNER FOLDS only (item 3) ----
    # A frozen scalar threshold chosen by inner cross-validated realized net operational gain over a
    # pre-fixed candidate grid. No oracle/evaluation outcomes are used; smoke degrades honestly.
    if _per:
        thr_grid = [float(x) for x in _per.get("net_evoi_threshold_grid", [0.0, 0.001, 0.005, 0.01])]
        inner_k = int(_per.get("threshold_inner_folds", 4))
        is_banks = _order_banks([b for b in banks if b.in_support])
        def _net_val(b, bel):
            rec = []; sK = reserve_K(b, executors[0], modes[0], primary_phi, bel, belief_digest(bel), 0.0, 0.0, 0.0, record=rec)
            return next(r["predicted_net_operational_value"] for r in rec if r["K"] == sK)
        thr_scores = {}
        for t in thr_grid:
            probe_net_threshold[0] = t; gains = []
            for b in is_banks:
                belp, cost, npb = acquire(b, modes[0], "decision", primary_phi, write=False)   # dry run (no ledger writes)
                gains.append(_net_val(b, belp) - cost - _net_val(b, belief0[b.bank_id]))
            thr_scores[t] = float(np.mean(gains)) if gains else float("-inf")
        best_t = max(thr_grid, key=lambda t: (round(thr_scores[t], 12), -t))   # max inner net gain, tie -> smaller threshold
        probe_net_threshold[0] = best_t
        degraded = len(is_banks) < inner_k * 5
        write_csv(out / "raw" / "probe_threshold_selection.csv",
            [{"candidate_threshold": t, "mean_inner_net_gain": thr_scores[t], "selected": int(t == best_t),
              "inner_folds": inner_k, "n_dev_banks": len(is_banks), "degraded_small_sample": degraded,
              "selection_rule": "max_inner_cv_net_operational_gain_tie_smaller_threshold"} for t in thr_grid])

    prop_reps = int(cfg["settle"].get("propensity_mc_replicates", 400))
    k_decision_w = StreamWriter(out / "raw" / "k_decision_ledger.csv",
        ["bank_id", "commitment_mode", "phi", "K", "predicted_success", "operational_action_cost",
         "predicted_net_operational_value", "prediction_uncertainty", "net_value_lcb", "selected_K",
         "tie_break_reason"]) if COST_V4 else None
    prim_mode_g = modes[0]
    for mode in _order(modes):
        for phi in _order(phi_grid):
            # OPAL reservation per bank uses its own probe-updated (phi-adaptive) belief
            opal_bel = {b.bank_id: get_belief(b, mode, phi, "decision") for b in banks}
            # v4: decide K on OPERATIONAL net value (amort excluded; constant across K -> same argmax)
            _kdec_amort = (0.0, 0.0) if COST_V4 else (amort_train, amort_char)
            opal_K = {b.bank_id: reserve_K(b, executors[0], mode, phi, opal_bel[b.bank_id][0], opal_bel[b.bank_id][1],
                                           opal_bel[b.bank_id][2], _kdec_amort[0], _kdec_amort[1]) for b in banks}
            if k_decision_w is not None and mode == prim_mode_g and abs(phi - primary_phi) < 1e-9:
                for b in _order_banks(banks):
                    rec = []
                    selK = reserve_K(b, executors[0], mode, phi, opal_bel[b.bank_id][0], opal_bel[b.bank_id][1],
                                     opal_bel[b.bank_id][2], 0.0, 0.0, record=rec)
                    for row in rec:
                        k_decision_w.write({"bank_id": b.bank_id, "commitment_mode": mode, "phi": phi, **row,
                            "selected_K": selK, "tie_break_reason": ("smallest_K_on_lcb_tie" if row["K"] == selK else "")})
            # randomized allocator seeded deterministically per (mode,phi) -> order-invariant + replayable
            rand_seed = stable_seed(master, "randomarm", mode, round(phi, 6))
            arng = np.random.default_rng(rand_seed)
            rand_K, rand_prop, rand_counts = _budget_random(sorted(opal_K), sum(opal_K.values()), max_level, arng, prop_reps)
            arms_run = (ARMS + ["full_opal_static_no_probe"]) if COST_V4 else ARMS   # C4 static regime (v4)
            for arm in _order(arms_run):
                uses_model, uses_probes = MODEL_DEP[arm]
                at = amort_train if uses_model else 0.0; ac = amort_char if uses_model else 0.0
                strat, exmode = arm_kind_exmode(arm, mode)
                for b in _order_banks(banks):
                    bid = b.bank_id; feasible = arm not in DESCRIPTIVE
                    bel, dg, icost, nprobes = get_belief(b, mode, phi, strat)
                    iset = {"prior": "prior_only", "survey": "survey", "decision": ("survey+probe" if nprobes > 0 else "survey"),
                            "panel": "survey+probe", "uncertainty": "survey+probe", "infogain": "survey+probe",
                            "true_coord": "true_coord_oracle"}[_gate_kind(strat, mode)]
                    if arm == "one_look_no_reserve": K = 0
                    elif arm in ("reserve_all_always_exercise", "reserve_all_with_microgate"): K = max_level
                    elif arm == "best_fixed_k": K = best_fixed
                    elif arm == "static_moe_qualifier":
                        pk = moe_pred[bid]; K = max_level if (pk[max_level] - pk[0]) > delta_s else (1 if pk[1] - pk[0] > 0 else 0)
                    elif arm == "random_budget_matched": K = rand_K[bid]
                    elif arm in ("full_opal", "full_opal_static_no_probe", "am_evoi_without_option_pricing", "fixed_full_probe_panel",
                                 "uncertainty_reduction_acquisition", "generic_information_gain_acquisition"):
                        _ak = adoption_K(b, bel) if (ADOPTION_V4 and arm in ("full_opal", "full_opal_static_no_probe")) else None
                        if _ak is not None:
                            # belief-dependent OOF K selector DRIVES the reservation: `bel` is the arm's belief
                            # (full_opal = probe-updated / static = survey), so a probe can change K.
                            K = _ak
                        else:
                            K = reserve_K(b, executors[0], mode, phi, bel, dg, icost, at, ac)
                    elif arm in DESCRIPTIVE:
                        # full episode-ledger oracle with disjoint selection/evaluation folds
                        exset = executors if arm == "full_action_space_oracle_descriptive" else [executors[0]]
                        exmodes = ("microgate", "always") if arm == "full_action_space_oracle_descriptive" else ("microgate",)
                        if arm == "class_only_oracle_descriptive":
                            K = family_best.get(b.family, 0)
                            u_eval, c_eval = _action_utility(b, executors[0], "microgate", K, mode, bel, dg, ev_seeds, phi)
                            osel = {"selected_K": K, "selected_executor": executors[0], "selected_exercise_mode": "microgate",
                                    "selection_fold": "family_label", "evaluation_fold": "|".join(map(str, ev_seeds)),
                                    "selected_action_cost": c_eval, "evaluation_utility": u_eval}
                        else:
                            osel = oracle_select(b, exset, mode, phi, bel, dg, exmodes); K = osel["selected_K"]
                        oracle_sel_w.write({"arm": arm, "commitment_mode": mode, "phi": phi, "bank_id": bid,
                            "information": iset, **osel})
                        # descriptive oracle: record ONLY the selected action's evaluation ledger; do not
                        # enter the general per-executor resource loop (avoids double-counting / wrong executor)
                        reserve_w.write({"arm": arm, "commitment_mode": mode, "phi": phi, "bank_id": bid, "k_reserved": K,
                                         "information_set": iset, "posterior_digest": dg, "reservation_deadline": MODES[mode]["deadline"], "information_regime": _regime(arm)})
                        assign_w.write({"arm": arm, "commitment_mode": mode, "phi": phi, "bank_id": bid, "in_support": b.in_support,
                                        "executor": osel["selected_executor"], "feasible": False, "exercise_mode": osel["selected_exercise_mode"],
                                        "k_reserved": K, "information_set": iset, "posterior_digest": dg, "n_probes": 0,
                                        "information_cost": 0.0, "scenario_id": stable_hash([arm, mode, round(phi, 6), bid]),
                                        "training_cost_allocation_id": stable_hash(["train", arm, False]), "propensity": 1.0, "information_regime": _regime(arm)})
                        write_oracle_eval(b, mode, phi, bel, dg, osel, arm)
                        continue
                    icost_use = icost if uses_probes else 0.0
                    prop = float(rand_prop[bid][K]) if arm == "random_budget_matched" else 1.0
                    scenario_id = stable_hash([arm, mode, round(phi, 6), bid])
                    tca_id = stable_hash(["train", arm, uses_model])
                    reserve_w.write({"arm": arm, "commitment_mode": mode, "phi": phi, "bank_id": bid, "k_reserved": K,
                                     "information_set": iset, "posterior_digest": dg, "reservation_deadline": MODES[mode]["deadline"], "information_regime": _regime(arm)})
                    if arm == "random_budget_matched":
                        p_hat = prop; mc_se = float(np.sqrt(max(p_hat * (1 - p_hat), 0.0) / prop_reps))  # binomial SE
                        prop_w.write({"arm": arm, "commitment_mode": mode, "phi": phi, "bank_id": bid, "chosen_k": K, "propensity": prop,
                                      "action_count": int(rand_counts[bid][K]), "mc_replicates": prop_reps, "mc_se": mc_se,
                                      "design": "constrained_budget_permutation", "seed": int(rand_seed), "stop_reason": "fixed_replicates",
                                      "replay_hash": stable_hash([int(rand_seed), sorted(opal_K), sum(opal_K.values()), max_level, prop_reps])})
                    assign_w.write({"arm": arm, "commitment_mode": mode, "phi": phi, "bank_id": bid, "in_support": b.in_support,
                                    "executor": "ALL", "feasible": feasible, "exercise_mode": exmode, "k_reserved": K,
                                    "information_set": iset, "posterior_digest": dg, "n_probes": nprobes,
                                    "information_cost": icost_use, "scenario_id": scenario_id, "training_cost_allocation_id": tca_id, "propensity": prop, "information_regime": _regime(arm)})
                    for ex in executors:
                        res = compute_path(b, ex, exmode, K, mode, bel, dg)
                        if arm == "full_opal" and ex == executors[0]:
                            exdec_w.write({"bank_id": bid, "action_path_id": res["pid"], "executor": ex, "commitment_mode": mode,
                                           "k_exercised_mean": round(res["k_exercised_mean"], 4), "k_spot_mean": round(res["k_spot_mean"], 4), "n_ep": res["n_ep"], "information_regime": _regime(arm)})
                        # EPISODE-LEVEL cost: ledger per episode, then aggregate (item 4)
                        agg = None; util_sum = 0.0; succ_sum = 0.0
                        for ep_i, (ke, ks, sc) in enumerate(zip(res["kex"], res["kspot"], res["succ"])):
                            led = CC.episode_ledger(mode=mode, phi=phi, contract=contract, k_reserved=(0 if exmode == "none" else int(K)),
                                k_exercised=ke, k_spot=ks, information_cost=icost_use, amortized_training_cost=at, amortized_characterization_cost=ac)
                            util_sum += CC.utility(v, sc, led["total_resource_cost"]); succ_sum += sc
                            if agg is None:
                                agg = {k: 0.0 for k in led if isinstance(led[k], (int, float))}
                            for k in agg:
                                agg[k] += led[k]
                        n = res["n_ep"]
                        row = {k: (agg[k] / n) for k in agg}      # full precision -> exact reconstruction
                        succ_mean = succ_sum / n
                        _common = {"arm": arm, "commitment_mode": mode, "phi": phi, "bank_id": bid, "executor": ex,
                            "k_reserved": row["k_reserved"], "k_exercised": row["k_exercised"],
                            "k_cancelled": row["k_cancelled"], "k_idle": row["k_idle"],
                            "k_released_no_charge": row["k_released_no_charge"], "k_spot": row["k_spot"],
                            "reservation_resource": row["reservation_resource"], "setup_resource": row["setup_resource"],
                            "idle_resource": row["idle_resource"], "net_cancellation_resource": row["net_cancellation_resource"],
                            "gross_commitment_resource": row["gross_commitment_resource"], "commitment_cost_scaled": row["commitment_cost_scaled"],
                            "spot_resource": row["spot_resource"], "decision_cost": row["decision_cost"],
                            "delay_cost": row["delay_cost"], "success": succ_mean, "tail_risk": float(np.mean(res["tailv"])), "information_regime": _regime(arm)}
                        if COST_V4:
                            # dual-scale fields from the AUTHORITATIVE cost contract. Operational excludes the
                            # shared model pool; lifecycle adds shared_total/H once (learned arms only).
                            _oprow = {"commitment_cost_scaled": row["commitment_cost_scaled"], "spot_resource": row["spot_resource"],
                                      "decision_cost": row["decision_cost"], "delay_cost": row["delay_cost"],
                                      "runtime_probe_information_cost": row["information_cost"]}
                            dcf = CC.dual_cost_fields(_oprow, success_value=v, success=succ_mean,
                                total_shared_training_cost=shared_train_total, total_shared_characterization_cost=shared_char_total,
                                H=H_deploy, bears_shared_model_cost=uses_model)
                            cost_w.write({**_common,
                                "runtime_probe_information_cost": row["information_cost"],
                                "operational_resource_cost": dcf["operational_resource_cost"],
                                "amortized_training_cost_per_deployment": dcf["amortized_training_cost_per_deployment"],
                                "amortized_characterization_cost_per_deployment": dcf["amortized_characterization_cost_per_deployment"],
                                "lifecycle_resource_cost": dcf["lifecycle_resource_cost"],
                                "operational_utility": dcf["operational_utility"], "lifecycle_utility": dcf["lifecycle_utility"],
                                "bears_shared_model_cost": uses_model, "episode_semantics": "evaluation",
                                "training_label_acquisition_episodes": 0, "monte_carlo_integration_draws": 0, "evaluation_episodes": n,
                                "total_shared_training_cost": shared_train_total, "total_shared_characterization_cost": shared_char_total,
                                "deployment_amortization_population": H_deploy, "amortization_population_source": H_source,
                                # v3-compatible aliases: operational is the default reducer scale
                                "information_cost": row["information_cost"], "amortized_training_cost": 0.0,
                                "amortized_characterization_cost": 0.0, "total_resource_cost": dcf["operational_resource_cost"],
                                "utility": dcf["operational_utility"], "schema": CC.SCHEMA_V4})
                        else:
                            cost_w.write({**_common, "information_cost": row["information_cost"],
                                "amortized_training_cost": row["amortized_training_cost"], "amortized_characterization_cost": row["amortized_characterization_cost"],
                                "total_resource_cost": row["total_resource_cost"], "utility": util_sum / n, "schema": CC.SCHEMA})
                        if ex == executors[0] and phi == phi_grid[0]:
                            spot_w.write({"arm": arm, "commitment_mode": mode, "phi": phi, "bank_id": bid, "executor": ex,
                                          "k_spot_mean": round(res["k_spot_mean"], 4), "spot_allowed": MODES[mode]["spot_allowed"]})

    # ======================================================================
    # B5 REAL PER-COMPONENT FACTORIAL. Nine policies = a 3x3 factorial over an
    # explicit component registry (VALUE MODEL x INFORMATION). Each policy is
    # EXECUTED on the primary (mode,phi) via compute_path + the frozen cost
    # contract (shared CRN draws), never mapped onto a legacy arm. Every
    # component carries a digest; a policy digest is the hash of its component
    # digests. All nine policy digests and all nine component pairs are distinct.
    # Numerically-coincident policies under honest degradation (soft experts ==
    # global-only when E=0) remain DISTINCT policies (distinct digests), which is
    # a valid scientific result, not a duplicate.
    # ======================================================================
    if ADOPTION_V4 and _fit_here:
        fpm = modes[0]; fpx = executors[0]; fphi = primary_phi
        _kbh = (adoption_k_bundle or {}).get("fold_map_hash", "NONE")
        _sbh = (adoption_soft_bundle or {}).get("fold_map_hash", "NONE")
        _smodal = int((adoption_soft_bundle or {}).get("modal_expert_count", 0))
        # ---- value-model components: each returns a per-bank reserved K on a given belief ----
        def _v_fixed(b, bel):
            return best_fixed
        def _v_global(b, bel):
            f = adoption_k_bundle["fold_of"].get(b.bank_id) if adoption_k_bundle else None
            if f is None:
                return reserve_K(b, fpx, fpm, fphi, bel, belief_digest(bel), 0.0, 0.0, 0.0)
            return KS.predict_k(adoption_k_bundle, f, feat[b.bank_id], _belief_feats(bel))
        def _v_soft(b, bel):
            return adoption_K(b, bel) if adoption_k_bundle and b.bank_id in adoption_k_bundle["fold_of"] \
                else reserve_K(b, fpx, fpm, fphi, bel, belief_digest(bel), 0.0, 0.0, 0.0)
        value_components = [
            ("global_fixed_K", _v_fixed, {"rule": "single_best_fixed_K", "best_fixed_K": int(best_fixed), "learned": False}),
            ("global_learned_K", _v_global, {"rule": "cross_fitted_ridge_selector", "fold_map_hash": _kbh, "learned": True}),
            ("soft_experts_learned_K", _v_soft, {"rule": "soft_experts_then_ridge_fallback", "fold_map_hash": _sbh,
                                                 "modal_expert_count": _smodal, "learned": True}),
        ]
        # ---- information components: each returns the executed belief on the primary (mode,phi) ----
        info_components = [
            ("no_probe_survey", "survey", {"runtime_probe": False, "acq_strategy": "survey"}),
            ("active_decision_probe", "decision", {"runtime_probe": True, "acq_strategy": "decision", "rule": "cost_aware_net_evoi"}),
            ("full_panel_probe", "panel", {"runtime_probe": True, "acq_strategy": "panel", "rule": "acquire_full_panel"}),
        ]
        reg_rows = []
        vdig = {}; idig = {}
        for cid, _fn, params in value_components:
            d = stable_hash(["factor=value_model", cid, json.dumps(params, sort_keys=True)])
            vdig[cid] = d
            reg_rows.append({"component_id": cid, "factor": "value_model", "level": cid, "digest": d,
                             "params": json.dumps(params, sort_keys=True)})
        for cid, _strat, params in info_components:
            d = stable_hash(["factor=information", cid, json.dumps(params, sort_keys=True)])
            idig[cid] = d
            reg_rows.append({"component_id": cid, "factor": "information", "level": cid, "digest": d,
                             "params": json.dumps(params, sort_keys=True)})
        assign_rows = []; fres_rows = []
        for vcid, vfn, _vp in value_components:
            for icid, istrat, _ip in info_components:
                policy_id = f"{vcid}__{icid}"
                pol_dig = stable_hash([vdig[vcid], idig[icid]])
                for b in _order_banks(in_support):
                    bel, dg, icost, nprob = get_belief(b, fpm, fphi, istrat)
                    K = int(vfn(b, bel))
                    res = compute_path(b, fpx, "microgate", K, fpm, bel, dg)
                    n = res["n_ep"]; op_tot = 0.0; oc_tot = 0.0
                    for ke, ks, sc in zip(res["kex"], res["kspot"], res["succ"]):
                        led = CC.episode_ledger(mode=fpm, phi=fphi, contract=contract, k_reserved=K,
                                                k_exercised=int(ke), k_spot=int(ks), information_cost=icost)
                        oc = CC.operational_resource_cost(led)
                        op_tot += v * int(sc) - oc; oc_tot += oc
                    assign_rows.append({"policy_id": policy_id, "policy_digest": pol_dig, "value_component": vcid,
                        "value_digest": vdig[vcid], "information_component": icid, "information_digest": idig[icid],
                        "bank_id": b.bank_id, "k_reserved": K, "belief_information_set": istrat,
                        "belief_digest": dg, "runtime_probe_information_cost": icost, "n_probes": nprob})
                    fres_rows.append({"policy_id": policy_id, "policy_digest": pol_dig, "value_component": vcid,
                        "information_component": icid, "bank_id": b.bank_id, "k_reserved": K,
                        "operational_resource_cost": oc_tot / max(n, 1), "runtime_probe_information_cost": icost,
                        "success": float(np.mean(res["succ"])), "operational_utility": op_tot / max(n, 1),
                        "n_ep": n, "learned_model_dependent": _vp["learned"]})
        write_csv(out / "raw" / "factorial_component_registry.csv", reg_rows)
        write_csv(out / "raw" / "factorial_assignment_ledger.csv", assign_rows)
        write_csv(out / "raw" / "factorial_resource_ledger.csv", fres_rows)

    for w in (cf_writer, crn_writer, probe_writer, assign_w, cost_w, reserve_w, prop_w, spot_w, exdec_w, oracle_sel_w, oracle_eval_w) + ((k_decision_w,) if k_decision_w is not None else ()) + ((probe_decision_w,) if probe_decision_w is not None else ()):
        w.close()

    # ---- remaining raw tables ------------------------------------------------
    write_csv(out / "raw" / "bank_manifest.csv", [{"phase": phase, "bank_id": b.bank_id, "family": b.family,
        "mechanism_cell_id": b.mechanism_cell_id, "in_support": b.in_support, "bank_seed": b.bank_seed, "config_sha256": sha256_file(args.config)} for b in banks])
    write_csv(out / "raw" / "mechanism_parameters.csv", [{"bank_id": b.bank_id, "mechanism_cell_id": b.mechanism_cell_id,
        "exec_process_ratio": b.exec_process_ratio, "normalized_drift": b.normalized_drift, "cell_substitutability": b.cell_substitutability,
        "process_sd": b.process_sd, "tracker_ratio": b.tracker_ratio, "drift_rate": b.drift_rate, "substitutability": b.substitutability,
        "ood": b.ood, "in_support": b.in_support, "cell_seed": b.cell_seed} for b in banks])
    write_csv(out / "raw" / "survey_observation_events.csv", survey_events)
    write_csv(out / "raw" / "coordinate_prior_events.csv", prior_events)
    write_csv(out / "raw" / "coordinate_posterior_events.csv", post_events)
    write_csv(out / "raw" / "underwriter_fold_assignments.csv", [{"bank_id": b, "fold": fold_of[b], "role": "in_support_label"} for b in fold_of])
    isix = {r["bank_id"]: i for i, r in enumerate(label_rows)}
    write_csv(out / "raw" / "underwriter_crossfit_predictions.csv", [{"bank_id": r["bank_id"],
        "oof_p0": float(oof[0][isix[r["bank_id"]]]), "oof_p2": float(oof[2][isix[r["bank_id"]]]),
        "label_p0": r["p0"], "label_p2": r["p0"] + r["dS01"] + r["dS12"], "moe_experts": moe.expert_count} for r in label_rows])
    write_csv(out / "raw" / "ood_predictions.csv", [{"bank_id": b.bank_id, **{f"p{k}": vmodel.predict_belief(belief0[b.bank_id])[0][k] for k in levels}, "trained_on": "OOD_predicted_frozen"} for b in ood])
    write_csv(out / "raw" / "fleet_label_acquisition_events.csv", [{"phase": phase, "bank_id": b.bank_id, "amortization_family": b.family,
        "characterization_cost": char_cost_unit * 3, "coords_characterized": 3, "label_seeds": len(label_seeds), "label_episodes": episodes} for b in in_support])
    write_csv(out / "raw" / "model_artifact_manifest.csv", [
        {"artifact": "coordinate_value_model.json", "sha256": model_hash, "trained_on": "in_support_label_banks_only", "n_train": len(in_support), "kind": "coordinate_value"},
        {"artifact": "moe_underwriter.json", "sha256": moe_hash, "trained_on": "in_support_label_banks_only", "n_train": len(in_support), "kind": f"MoE({moe.expert_count}_experts)"}])
    write_csv(out / "raw" / "commitment_contract.csv", [{"mode": m, **MODES[m]} for m in modes])
    write_csv(out / "raw" / "probe_contract.csv", probe_contract_rows())

    manifest = {"schema_version": "OPAL-G3-D2-PRODUCTION", "cost_schema": (CC.SCHEMA_V4 if COST_V4 else CC.SCHEMA), "run_role": run_role, "phase": phase,
        "banks_total": len(banks), "in_support": len(in_support), "ood": len(ood), "commitment_modes": modes, "executors": executors,
        "arms": (arms_run if COST_V4 else ARMS), "friction_grid": phi_grid, "master_seed": master, "episodes_per_bank_seed": episodes,
        "label_seeds": label_seeds, "eval_seeds": eval_seeds, "coordinate_value_model_sha256": model_hash, "moe_sha256": moe_hash,
        "model_fit_phase": model_fit_phase, "model_loaded_from": model_loaded_from, "parent_model_manifest_sha256": parent_hash,
        "no_current_phase_refit": no_current_phase_refit, "oof_used_for_phase_performance": oof_used,
        "feature_contract_sha256": stable_hash(cfg["underwrite"]["observable_features"]),
        "training_bank_ids_sha256": stable_hash(sorted(b.bank_id for b in in_support)), "expert_count": moe.expert_count,
        "moe_experts": moe.expert_count, "counterfactual_rows": cf_writer.n, "distinct_action_paths": len(path_cache),
        "amortized_training_per_bank": amort_train, "amortized_characterization_per_bank": amort_char,
        "config_sha256": sha256_file(args.config), "python": platform.python_version(), "generated_utc": utc_now(), "workers": 1, "gate": gate.as_dict(),
        "production_uses": ["mechbelief.CoordinateValueModel", "mechbelief.probe_evoi_decision", "exercise.evaluate_capacity_policy", "cost_contract.episode_ledger"]}
    if COST_V4:
        _mdreg = stable_hash(sorted((a, MODEL_DEP[a][0], MODEL_DEP[a][1]) for a in arms_run))
        _trl = out / "raw" / "model_training_cost_ledger.csv"
        manifest.update({
            "deployment_amortization_population": H_deploy, "deployment_amortization_source": H_source,
            # CORRIGENDUM (D2 §9.3): read the contract path from config (do NOT hard-code V1). The
            # actually-loaded contract is whatever cfg.deployment_amortization_contract.contract_path
            # points at (V2 for the H=1000 development run); the sha256 is its canonical/internal hash.
            "deployment_contract_path": (cfg.get("deployment_amortization_contract", {}) or {}).get(
                "contract_path", "governance/DEPLOYMENT_AMORTIZATION_CONTRACT_V1.json"),
            "deployment_contract_sha256": (cfg.get("deployment_amortization_contract", {}) or {}).get("contract_sha256"),
            "total_shared_training_cost": shared_train_total, "total_shared_characterization_cost": shared_char_total,
            "shared_model_cost_per_deployment": (shared_train_total + shared_char_total) / H_deploy,
            "training_cost_ledger_sha256": (_sha_file(_trl) if _trl.is_file() else ""),
            "model_dependency_registry_sha256": _mdreg,
            "information_regimes": ["active_decision_focused", "static_moe_no_probe"],
            "c4_joint_family_id": "OPAL_D2_C4_JOINT_v1", "c4_joint_family_size": 2 * 2 * len(phi_grid),
            "cost_scales": ["operational", "lifecycle"], "author_signed": False,
            "protocol_status": cfg.get("protocol_status", "DRAFT_COSTALIGNED_V2_NOT_FROZEN"),
            "evidentiary_status": "DEVELOPMENT_ONLY_NOT_CONFIRMATORY",
            "moe_nested_cv_diagnostics_sha256": (_sha_file(out / "raw" / "moe_nested_cv_diagnostics.csv") if (out / "raw" / "moe_nested_cv_diagnostics.csv").is_file() else ""),
            "probe_threshold_selection_sha256": (_sha_file(out / "raw" / "probe_threshold_selection.csv") if (out / "raw" / "probe_threshold_selection.csv").is_file() else "")})
    (out / "reports" / "generation_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps({"status": "GENERATED_D2_PRODUCTION", "run_role": run_role, "banks": len(banks), "in_support": len(in_support),
        "ood": len(ood), "counterfactual_rows": cf_writer.n, "distinct_action_paths": len(path_cache), "moe_experts": moe.expert_count, "output": str(out)}, indent=2))


def _gate_kind(kind, mode):
    if kind in ("decision", "panel", "uncertainty", "infogain") and not reservation_can_use(mode, "probe"):
        return "survey" if reservation_can_use(mode, "survey") else "prior"
    if kind == "survey" and not reservation_can_use(mode, "survey"):
        return "prior"
    return kind


def _budget_random(bids, total, max_level, rng, reps):
    total = int(max(0, min(total, max_level * len(bids)))); counts = {b: {k: 0 for k in range(max_level + 1)} for b in bids}; chosen = None
    for r in range(reps):
        alloc = {b: 0 for b in bids}; rem = total; order = list(rng.permutation(bids))
        while rem > 0:
            adv = False
            for b in order:
                if rem <= 0: break
                if alloc[b] < max_level: alloc[b] += 1; rem -= 1; adv = True
            if not adv: break
        for b in bids: counts[b][alloc[b]] += 1
        if r == 0: chosen = alloc
    return chosen, {b: {k: counts[b][k] / reps for k in range(max_level + 1)} for b in bids}, counts


if __name__ == "__main__":
    main()
