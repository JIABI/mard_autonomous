"""Phase C0.1 — the fixed pilot.

Differences from C0 (all mandated by the go-decision):
  * graded regret (F3) with alpha calibrated on the oracle eval bank;
  * action grid from config (lever F);
  * eval on the V1-curated PRIMARY bank AND the FULL bank (dual report);
  * F1: >=2000 training episodes (parallel gen), early-stopping to val plateau;
  * D4-D6 diagnostics reported;
  * validity gates V1 (from probe) and V2 (population predictively good; regret
    non-constant) reported alongside the verdict.

Reuses evaluate helpers from scripts.phase_c0.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from idcoh import (actions as A, analysis, calibration, config as C,
                   controller as Ctrl, data as D, diagnostics as DIAG,
                   dynamics as Dy, episode as Ep, forward, latent, metrics,
                   oracle as ORC)
from idcoh.model_belief import ModelBelief
from idcoh.models import DeepEnsembleGaussian, NPEGaussian, base as mb
from idcoh.training import train_model
from scripts.phase_c0 import (BACKBONES, CAPACITIES, SEEDS, ENSEMBLE_MEMBERS,
                              build_model, one_step_obs_error,
                              _run_episode_with_belief, _ens_var_on_val,
                              _promote_dtype)

N_TRAIN_EPISODES = 2000
N_VAL_EPISODES = 60
TRAIN_STEPS_MAX = 8000
EARLY_STOP_PATIENCE = 4
EVAL_EVERY = 500
BATCH = 32
DATA_GEN_N_PER_CLASS = 1000     # behavior-policy belief pool (cheaper than eval)


def _cfg_paths(cfg):
    return dict(horizon=int(cfg.get_path("dynamics.horizon", 36)),
                min_dwell=int(cfg.get_path("dynamics.min_dwell", 5)),
                budget=float(cfg.get_path("dynamics.budget", 8000.0)),
                resolution=float(cfg.get_path("forward.resolution", 0.05)),
                rel_floor=float(cfg.get_path("noise.rel_floor", 0.02)),
                noise_model=cfg.get_path("noise.model", "poisson_gaussian"),
                n_per_class=int(cfg.get_path("belief.n_per_class", 2500)),
                tau_n_sigma=float(cfg.get_path("oracle.tau_n_sigma", 3.0)),
                min_consistent=int(cfg.get_path("oracle.min_consistent", 40)),
                belief_decay=float(cfg.get_path("belief.decay", 0.7)))


def _oracle_bank(seeds, action_grid, cfg_paths, device, dtype):
    describe = Ep.oracle_descriptor(action_grid, tau_n_sigma=cfg_paths["tau_n_sigma"],
                                    min_consistent=cfg_paths["min_consistent"])
    eps = {}
    for seed in seeds:
        traj = Dy.generate_trajectory(seed=seed, horizon=cfg_paths["horizon"],
                                      min_dwell=cfg_paths["min_dwell"],
                                      device=device, dtype=dtype)
        gen = torch.Generator("cpu").manual_seed(9000 + seed)
        ctrl = Ctrl.KappaGreedyController(action_grid, cfg_paths["budget"],
                                          rho_stop=0.0, device=device, dtype=dtype)
        eps[seed] = Ep.run_episode(traj, ctrl, describe, action_grid,
                                   n_per_class=cfg_paths["n_per_class"], generator=gen,
                                   device=device, dtype=dtype,
                                   resolution=cfg_paths["resolution"],
                                   rel_floor=cfg_paths["rel_floor"],
                                   noise_model=cfg_paths["noise_model"],
                                   belief_decay=cfg_paths["belief_decay"])
    return eps


def _model_episode(model64, seed, action_grid, cfg_paths, device, dtype, y_dim):
    traj = Dy.generate_trajectory(seed=seed, horizon=cfg_paths["horizon"],
                                  min_dwell=cfg_paths["min_dwell"],
                                  device=device, dtype=dtype)
    gen = torch.Generator("cpu").manual_seed(9000 + seed)
    ctrl = Ctrl.KappaGreedyController(action_grid, cfg_paths["budget"],
                                      rho_stop=0.0, device=device, dtype=dtype)
    bel = ModelBelief.from_prior_with_model(cfg_paths["n_per_class"], gen,
                                            device, dtype, model64, y_dim)
    def describe(b_):
        return ORC.compute_interface(b_, action_grid,
                                     tau_n_sigma=cfg_paths["tau_n_sigma"],
                                     min_consistent=cfg_paths["min_consistent"]).descriptor()
    return _run_episode_with_belief(bel, traj, ctrl, describe, action_grid, gen,
                                    device, dtype, cfg_paths, y_dim)


def run_phase_c01(config_path="configs/stage1.yaml", out_dir="results/phaseC0.1",
                  n_train=N_TRAIN_EPISODES, n_jobs=8):
    cfg = C.load(config_path)
    dev = torch.device("cpu"); dt = torch.float32; dt64 = torch.float64
    forward.set_backend(cfg.get_path("forward.backend", "analytic"))
    y_dim = int(cfg.get_path("action.n_q", 64))
    action_grid = A.grid_from_config(cfg, y_dim)
    cfg_paths = _cfg_paths(cfg)
    outp = Path(out_dir); outp.mkdir(parents=True, exist_ok=True)

    # V1 banks from the probe
    probe = json.loads((outp / "v1_probe.json").read_text())
    primary_bank = probe["primary_bank"]
    full_bank = probe["full_bank"]
    # eval seeds are disjoint from training seeds (train uses 0..n_train-1 with
    # a large offset); the probe used 0..29 -> shift eval seeds up.
    EVAL_OFFSET = 100000
    primary_seeds = [s + EVAL_OFFSET for s in primary_bank]
    full_seeds = [s + EVAL_OFFSET for s in full_bank]
    print(f"[C0.1] primary bank {len(primary_seeds)} eps, full bank {len(full_seeds)} eps")

    # ---- F1 training data (parallel, cached — deterministic given config) ----
    import pickle
    cache = outp / f"data_cache_n{n_train}_H{cfg_paths['horizon']}_B{int(cfg_paths['budget'])}.pkl"
    gen_kw = dict(horizon=cfg_paths["horizon"], min_dwell=cfg_paths["min_dwell"],
                  budget=cfg_paths["budget"], n_per_class=DATA_GEN_N_PER_CLASS,
                  device=dev, dtype=dt64, tau_n_sigma=cfg_paths["tau_n_sigma"],
                  min_consistent=cfg_paths["min_consistent"],
                  resolution=cfg_paths["resolution"], rel_floor=cfg_paths["rel_floor"],
                  noise_model=cfg_paths["noise_model"], belief_decay=cfg_paths["belief_decay"])
    if cache.exists():
        print(f"[C0.1] loading cached training data from {cache.name}")
        with open(cache, "rb") as fh:
            train_records, val_records = pickle.load(fh)
    else:
        print(f"[C0.1] generating {n_train} train + {N_VAL_EPISODES} val episodes "
              f"(n_jobs={n_jobs}, n_per_class={DATA_GEN_N_PER_CLASS})...")
        t0 = time.perf_counter()
        train_records = D.generate_dataset(n_train, action_grid,
                                           mixture={"random": 0.5, "oracle": 0.5},
                                           n_jobs=n_jobs, seed_offset=0, **gen_kw)
        val_records = D.generate_dataset(N_VAL_EPISODES, action_grid,
                                         mixture={"random": 0.5, "oracle": 0.5},
                                         n_jobs=n_jobs, seed_offset=500000, **gen_kw)
        with open(cache, "wb") as fh:
            pickle.dump((train_records, val_records), fh)
        print(f"[C0.1] data gen wall={time.perf_counter()-t0:.0f}s (cached)")

    # ---- train models with early stopping ----
    print("[C0.1] training 24-model grid with early stopping...")
    trained = {}; train_log = {}
    for backbone in BACKBONES:
        for cap in CAPACITIES:
            for seed in SEEDS:
                key = (backbone, cap, seed)
                t0 = time.perf_counter()
                model = build_model(backbone, cap, seed, y_dim, dev, dt)
                info = train_model(model, train_records, y_dim=y_dim, device=dev,
                                   dtype=dt, h_max=cfg_paths["horizon"],
                                   batch_size=BATCH, n_steps=TRAIN_STEPS_MAX,
                                   lr=1e-3, seed=seed, val_records=val_records,
                                   early_stop_patience=EARLY_STOP_PATIENCE,
                                   eval_every=EVAL_EVERY)
                trained[key] = model
                ckpt_dir = outp / "checkpoints"; ckpt_dir.mkdir(exist_ok=True)
                torch.save(model.state_dict(),
                           ckpt_dir / f"{backbone}_{cap}_s{seed}.pt")
                train_log[str(key)] = {"final_loss": info["final_loss"],
                                       "best_val_nll": info["best_val_nll"],
                                       "stop_step": info["stop_step"],
                                       "wall_s": time.perf_counter() - t0}
                print(f"  {backbone:>8s}/{cap:>5s}/s{seed}  val_nll={info['best_val_nll']:.3f}"
                      f"  stop@{info['stop_step']}  wall={time.perf_counter()-t0:.0f}s")

    # ---- recalibration temperatures ----
    print("[C0.1] fitting temperatures...")
    recal_temps = {}
    for key, model in trained.items():
        model.temperature.data.fill_(1.0)
        recal_temps[key] = calibration.fit_temperature(
            model, val_records, y_dim=y_dim, device=dev, dtype=dt,
            h_max=cfg_paths["horizon"])

    # ---- cached oracle rollouts for both banks ----
    print("[C0.1] cached oracle rollouts...")
    all_eval_seeds = sorted(set(primary_seeds) | set(full_seeds))
    oracle_eps = _oracle_bank(all_eval_seeds, action_grid, cfg_paths, dev, dt64)

    # ---- calibrate alpha for graded regret on the oracle bank ----
    alpha = metrics.calibrate_alpha(list(oracle_eps.values()),
                                    b_max=cfg_paths["horizon"], rho_cap=50.0)
    print(f"[C0.1] graded-regret alpha={alpha:.3f}")

    # ---- evaluate all 24 models (raw + recal) on both banks ----
    print("[C0.1] evaluating models...")
    population = []
    d4_payload = {}
    for key, model in trained.items():
        backbone, cap, seed = key
        for calib, temp in [("raw", 1.0), ("recal", recal_temps[key])]:
            model.temperature.data.fill_(temp)
            ece = calibration.expected_calibration_error(
                model, val_records, y_dim=y_dim, device=dev, dtype=dt,
                h_max=cfg_paths["horizon"])
            l_obs = one_step_obs_error(model, val_records, y_dim=y_dim, device=dev,
                                       dtype=dt, h_max=cfg_paths["horizon"])
            ens_var = _ens_var_on_val(model, val_records, y_dim, dev, dt,
                                      cfg_paths["horizon"]) if backbone == "ensemble" else 0.0
            cov = DIAG.posterior_coverage(model, val_records, y_dim=y_dim,
                                          device=dev, dtype=dt,
                                          h_max=cfg_paths["horizon"])
            model64 = _promote_dtype(model, dt64)
            rec = _eval_on_banks(model64, oracle_eps, primary_seeds, full_seeds,
                                 action_grid, cfg_paths, dev, dt64, y_dim, alpha)
            population.append(dict(
                backbone=backbone, capacity=cap, seed=seed, calib=calib,
                temperature=temp, l_obs=l_obs, ece=ece, ensemble_var=ens_var,
                rank_center_dev=cov["rank_center_dev"],
                on_manifold_frac=cov["on_manifold_frac"],
                **rec))
            model.temperature.data.fill_(1.0)
            print(f"  {backbone:>8s}/{cap:>5s}/s{seed}/{calib:5s}  "
                  f"L={l_obs:.1f} cov_dev={cov['rank_center_dev']:.2f} "
                  f"G_prim={rec['G_primary']:.1f} regret_prim={rec['regret_primary']:.2f} "
                  f"id_prim={rec['id_primary']:.2f}")

    # D4 on the 3 highest-G models (primary bank)
    top3 = sorted(population, key=lambda r: -r["G_primary"])[:3]
    for r in top3:
        key = (r["backbone"], r["capacity"], r["seed"])
        model = trained[key]; model.temperature.data.fill_(r["temperature"])
        model64 = _promote_dtype(model, dt64)
        seed0 = primary_seeds[0] if primary_seeds else full_seeds[0]
        m_ep = _model_episode(model64, seed0, action_grid, cfg_paths, dev, dt64, y_dim)
        ctrl = Ctrl.KappaGreedyController(action_grid, cfg_paths["budget"],
                                          rho_stop=0.0, device=dev, dtype=dt64)
        d4 = DIAG.e_over_gamma_on_episode(m_ep, oracle_eps[seed0], ctrl)
        d4_payload[f"{r['backbone']}_{r['capacity']}_s{r['seed']}_{r['calib']}"] = {
            "decision_changed_frac": d4["decision_changed_frac"],
            "first_divergence": d4["first_divergence"],
            "ratio_median": float(np.median([x for x in d4["ratio"]
                                             if np.isfinite(x)]) if d4["ratio"] else 0.0),
            "ratio": [x if np.isfinite(x) else None for x in d4["ratio"]],
        }
        model.temperature.data.fill_(1.0)

    (outp / "population_c01.json").write_text(json.dumps(
        dict(population=population, train_log=train_log, alpha=alpha,
             recal_temps={str(k): v for k, v in recal_temps.items()},
             D4=d4_payload, config=cfg_paths,
             banks=dict(primary=primary_seeds, full=full_seeds)),
        indent=2, default=str))

    verdict = _analyze(population, d4_payload, probe, outp, cfg_paths, alpha)
    print(f"[C0.1] verdict={verdict['verdict']}")
    return verdict


def _eval_on_banks(model64, oracle_eps, primary_seeds, full_seeds, action_grid,
                   cfg_paths, dev, dt64, y_dim, alpha):
    """Compute per-seed (G, regret, id) ONCE for each unique seed, then
    aggregate into primary/full banks (primary is a subset of full — no reason
    to recompute the overlap)."""
    from idcoh import gap as GAP
    unique = sorted(set(primary_seeds) | set(full_seeds))
    per_seed = {}
    EG_CAP = 5.0
    for seed in unique:
        ep = _model_episode(model64, seed, action_grid, cfg_paths, dev, dt64, y_dim)
        ctrl_proto = Ctrl.KappaGreedyController(action_grid, cfg_paths["budget"],
                                                rho_stop=0.0, device=dev, dtype=dt64)
        g = GAP.coherence_gap(ep, oracle_eps[seed], ctrl_proto)
        # BOUNDED COMPANIONS (resolution when G saturates): decision-changed
        # fraction (scale-free) and mean capped e/gamma. Both routed through
        # ||.||_pi / gamma — no new primitive.
        d = DIAG.e_over_gamma_on_episode(ep, oracle_eps[seed], ctrl_proto)
        capped = [min(x, EG_CAP) for x in d["ratio"] if np.isfinite(x)]
        eg_capped = float(np.mean(capped)) if capped else EG_CAP
        per_seed[seed] = dict(
            G=g.G,
            regret=metrics.graded_regret(ep, alpha=alpha,
                    b_max=cfg_paths["horizon"], rho_cap=50.0),
            id=float(metrics.identification_correct(ep)),
            dec_frac=d["decision_changed_frac"],
            eg_capped=eg_capped,
            first_div=d["first_divergence"] if d["first_divergence"] is not None
                      else cfg_paths["horizon"])

    def _agg(seeds):
        v = [per_seed[s] for s in seeds]
        m = lambda k: float(np.mean([x[k] for x in v]))
        return {k: m(k) for k in ("G", "regret", "id", "dec_frac",
                                  "eg_capped", "first_div")}
    p = _agg(primary_seeds); f = _agg(full_seeds)
    return dict(G_primary=p["G"], regret_primary=p["regret"], id_primary=p["id"],
                dec_frac_primary=p["dec_frac"], eg_capped_primary=p["eg_capped"],
                first_div_primary=p["first_div"],
                G_full=f["G"], regret_full=f["regret"], id_full=f["id"],
                dec_frac_full=f["dec_frac"], eg_capped_full=f["eg_capped"],
                first_div_full=f["first_div"])


def _analyze(pop, d4, probe, outp, cfg_paths, alpha):
    def arr(k): return np.array([r[k] for r in pop])
    verdicts = {}
    for bank in ("primary", "full"):
        G = arr(f"G_{bank}"); regret = arr(f"regret_{bank}")
        dec_frac = arr(f"dec_frac_{bank}"); eg_capped = arr(f"eg_capped_{bank}")
        l_obs = arr("l_obs"); ece = arr("ece"); ens = arr("ensemble_var")
        q_ratio, ql, qh = analysis.bootstrap_ci(
            lambda x, y: analysis.matched_band_quartile_ratio(x, y),
            [l_obs, G], n_boot=300)
        pS_G, pl, ph = analysis.bootstrap_ci(
            lambda y, g, a, b, c: analysis.partial_spearman(y, g, [a, b, c]),
            [regret, G, l_obs, ece, ens], n_boot=300)
        # BOUNDED-COMPANION headline (pre-registered fallback for G saturation):
        # decision-changed fraction as the coherence measure instead of raw G.
        pS_dec, pdl, pdh = analysis.bootstrap_ci(
            lambda y, g, a, b, c: analysis.partial_spearman(y, g, [a, b, c]),
            [regret, dec_frac, l_obs, ece, ens], n_boot=300)
        q_ratio_dec = analysis.matched_band_quartile_ratio(l_obs, dec_frac)
        S_L = analysis.spearman(l_obs, regret)
        S_E = analysis.spearman(ece, regret)
        S_V = analysis.spearman(ens, regret)
        best_pred = max(abs(S_L), abs(S_E), abs(S_V))
        # A3 recal pairs
        pairs = []
        for r in pop:
            if r["calib"] != "raw":
                continue
            for r2 in pop:
                if (r2["calib"] == "recal" and r2["backbone"] == r["backbone"]
                        and r2["capacity"] == r["capacity"] and r2["seed"] == r["seed"]):
                    pairs.append({"raw_G": r[f"G_{bank}"], "recal_G": r2[f"G_{bank}"],
                                  "raw_regret": r[f"regret_{bank}"],
                                  "recal_regret": r2[f"regret_{bank}"]})
                    break
        A3 = analysis.paired_recalibration_effect(pairs) if pairs else {}
        # regret variance for V2
        regret_cv = float(np.std(regret) / (abs(np.mean(regret)) + 1e-9))
        verdicts[bank] = dict(
            q_ratio=(q_ratio, ql, qh), partial_G=(pS_G, pl, ph),
            partial_dec=(pS_dec, pdl, pdh), q_ratio_dec=q_ratio_dec,
            spearman={"L_obs": S_L, "ECE": S_E, "ens_var": S_V},
            best_pred=best_pred, A3=A3, regret_cv=regret_cv,
            spreads=q_ratio > 2.5, dominates=abs(pS_G) > best_pred,
            # bounded-companion trap test: dec_frac spreads AND dominates preds
            spreads_dec=q_ratio_dec > 2.5,
            dominates_dec=abs(pS_dec) > best_pred,
            recal_ok=(A3.get("frac_G_reduced", 0.0) < 0.5) if A3 else True)

    # V2: population predictively good (best-quartile coverage near nominal) + regret varies
    cov_devs = arr("rank_center_dev")
    best_q_cov = float(np.quantile(cov_devs, 0.25))     # smaller = better calibrated
    l_obs_all = arr("l_obs")
    V2_pred_good = best_q_cov < 0.2                       # best quartile within 0.2 of nominal
    V2_regret_varies = verdicts["primary"]["regret_cv"] > 0.05
    V2 = V2_pred_good and V2_regret_varies

    V1 = probe.get("all_pass", False)
    prim = verdicts["primary"]
    g_saturated = not prim["spreads"]      # raw G has no resolution
    trap_raw = prim["spreads"] and prim["dominates"] and prim["recal_ok"]
    trap_bounded = prim["spreads_dec"] and prim["dominates_dec"] and prim["recal_ok"]
    trap_present = trap_raw or trap_bounded
    if not (V1 and V2):
        verdict = "INVALID"
        rationale = (f"validity gates not both satisfied (V1={V1}, V2={V2}); "
                     f"verdict on the trap is not yet meaningful.")
    elif trap_present:
        which = "raw G" if trap_raw else "bounded companion (decision-changed frac)"
        verdict = "PASS"
        rationale = (f"V1+V2 hold; the coherence measure ({which}) spreads within "
                     "L_obs bands, its partial correlation with graded regret "
                     "dominates prediction metrics, and recalibration does not "
                     "collapse it.")
    else:
        verdict = "FAIL"
        sat = ("raw G is SATURATED (e/gamma>>1, quartile ratio ~1) so its "
               "failure is uninformative; the bounded companion "
               "(decision-changed fraction) was tested as the pre-registered "
               "fallback and ALSO did not predict regret beyond prediction "
               "metrics. " if g_saturated else "")
        verdict_prefix = sat
        rationale = ("V1+V2 hold. " + verdict_prefix +
                     "Neither raw G nor the bounded companion beat prediction "
                     "metrics (best predictor: "
                     f"|Spearman|={prim['best_pred']:.2f}). This is a real "
                     "negative for the pilot's headline claim.")

    res = dict(verdict=verdict, rationale=rationale, V1=V1, V2=dict(
        pass_=V2, pred_good=V2_pred_good, best_quartile_cov_dev=best_q_cov,
        regret_varies=V2_regret_varies), verdicts=verdicts)
    (outp / "metrics_c01.json").write_text(json.dumps(res, indent=2, default=str))
    _figs(pop, outp)
    _report(pop, res, probe, d4, outp, cfg_paths, alpha)
    return res


def _figs(pop, outp):
    for bank in ("primary", "full"):
        G = np.array([r[f"G_{bank}"] for r in pop])
        regret = np.array([r[f"regret_{bank}"] for r in pop])
        l_obs = np.array([r["l_obs"] for r in pop])
        bb = np.array([r["backbone"] for r in pop])
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
        for name, mk in [("npe", "o"), ("ensemble", "s")]:
            m = bb == name
            a1.scatter(G[m], regret[m], marker=mk, label=name, alpha=0.7)
            a2.scatter(l_obs[m], regret[m], marker=mk, label=name, alpha=0.7)
        a1.set_xlabel("G"); a1.set_ylabel("graded regret"); a1.set_title(f"regret vs G ({bank})")
        a2.set_xlabel("L_obs"); a2.set_title(f"regret vs L_obs ({bank})")
        a1.legend(); a1.grid(alpha=0.3); a2.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(outp / f"fig_c01_{bank}.png", dpi=140); plt.close(fig)


def _report(pop, res, probe, d4, outp, cfg_paths, alpha):
    L = ["# Phase C0.1 — report", "",
         "24 models (2 backbones x 2 caps x raw/recal x 3 seeds), fixed protocol.", "",
         "## Verdict", "", f"**{res['verdict']}** — {res['rationale']}", "",
         "## Validity gates", "",
         f"- **V1** (task validity, from probe): {'PASS' if res['V1'] else 'FAIL'}  "
         f"(V1a oracle {probe['V1a']['oracle_rate']:.2f}, "
         f"V1b sep {probe['V1b']['separation']:+.2f}, "
         f"V1c frac-peaked {probe['V1c']['frac_episodes_peaked']:.2f})",
         f"- **V2** (population validity): {'PASS' if res['V2']['pass_'] else 'FAIL'}  "
         f"(best-quartile posterior rank-center-dev {res['V2']['best_quartile_cov_dev']:.3f} "
         f"[<0.2 good]; regret varies={res['V2']['regret_varies']})",
         ""]
    for bank in ("primary", "full"):
        v = res["verdicts"][bank]
        L += [f"## Analyses — {bank} bank", "",
              f"- A1 within-band G quartile ratio: {v['q_ratio'][0]:.2f}x "
              f"[{v['q_ratio'][1]:.2f}, {v['q_ratio'][2]:.2f}] (>=~3x)",
              f"- A2 partial Spearman(regret, **raw G** | L_obs,ECE,ens): "
              f"{v['partial_G'][0]:+.2f} [{v['partial_G'][1]:+.2f}, {v['partial_G'][2]:+.2f}]",
              f"- A2 partial Spearman(regret, **bounded companion "
              f"dec-frac** | L_obs,ECE,ens): {v['partial_dec'][0]:+.2f} "
              f"[{v['partial_dec'][1]:+.2f}, {v['partial_dec'][2]:+.2f}]  "
              f"(dec-frac within-band quartile ratio {v['q_ratio_dec']:.2f}x)",
              f"    - plain Spearman regret~L_obs={v['spearman']['L_obs']:+.2f}, "
              f"~ECE={v['spearman']['ECE']:+.2f}, ~ens_var={v['spearman']['ens_var']:+.2f} "
              f"(best |pred| = {v['best_pred']:.2f})",
              f"- A3 recal: median dG={v['A3'].get('median_delta_G', float('nan')):+.1f}, "
              f"frac G reduced={v['A3'].get('frac_G_reduced', float('nan')):.2f}",
              f"- regret CV: {v['regret_cv']:.2f}", ""]
    L += ["## D4 — e_t/gamma_t on top-G models (bounded companions)", ""]
    for k, d in d4.items():
        L.append(f"- {k}: decision-changed frac={d['decision_changed_frac']:.2f}, "
                 f"first divergence@{d['first_divergence']}, "
                 f"median e/gamma={d['ratio_median']:.2f}")
    L += ["", "## Notes", "",
          f"- graded-regret alpha={alpha:.3f} (calibrated on oracle bank; F3).",
          "- PRIMARY bank is action-discriminating by construction (V1 curation); "
          "FULL bank is the unfiltered secondary. Both reported above — this is "
          "disclosed scoping, not cherry-picking.",
          "- If PRIMARY and FULL disagree, trust the FULL bank for the "
          "existence claim and PRIMARY for the mechanism claim.", ""]
    (outp / "REPORT_c01.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/stage1.yaml")
    ap.add_argument("--out-dir", default="results/phaseC0.1")
    ap.add_argument("--n-train", type=int, default=N_TRAIN_EPISODES)
    ap.add_argument("--n-jobs", type=int, default=8)
    args = ap.parse_args()
    run_phase_c01(args.config, args.out_dir, args.n_train, args.n_jobs)
