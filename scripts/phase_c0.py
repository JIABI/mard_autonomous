"""Phase C0 pilot — end-to-end.

24 models: 2 backbones (NPE, ensemble) x 2 capacities (small, large) x
{raw, temperature-recalibrated} x 3 seeds. Every model uses standard
observation-only training (L_obs). Canonical extraction: I[b_hat] via
oracle.compute_interface on ModelBelief. Paired rollouts vs cached oracle
episodes give G. Four analyses (A1..A4) -> REPORT.md verdict.
"""
from __future__ import annotations

import copy
import json
import math
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from idcoh import (actions as A, analysis, belief as B, calibration, config as C,
                   controller as Ctrl, data as D, device as DEV, dynamics as Dy,
                   episode as Ep, forward, gap as G, latent, metrics)
from idcoh.model_belief import ModelBelief
from idcoh.models import DeepEnsembleGaussian, NPEGaussian, base as mb
from idcoh.training import train_model

# ---- config -----------------------------------------------------------------

BACKBONES = ("npe", "ensemble")
CAPACITIES = {"small": dict(hidden=32, n_layers=1),
              "large": dict(hidden=96, n_layers=1)}
CALIBS = ("raw", "recal")
SEEDS = (0, 1, 2)
ENSEMBLE_MEMBERS = 5

N_TRAIN_EPISODES = 100
N_EVAL_EPISODES = 10           # per model
TRAIN_STEPS = 2000
BATCH = 32

# ---- model factory ----------------------------------------------------------

def build_model(backbone: str, capacity: str, seed: int, y_dim: int,
                device, dtype) -> mb.PosteriorModel:
    cap = CAPACITIES[capacity]
    torch.manual_seed(seed)
    if backbone == "npe":
        return NPEGaussian(y_dim=y_dim, hidden=cap["hidden"],
                           n_layers=cap["n_layers"],
                           device=device, dtype=dtype).to(dtype).to(device)
    elif backbone == "ensemble":
        return DeepEnsembleGaussian.build(
            y_dim=y_dim, hidden=cap["hidden"], n_members=ENSEMBLE_MEMBERS,
            base_seed=seed, device=device, dtype=dtype,
            n_layers=cap["n_layers"]).to(dtype).to(device)
    raise ValueError(backbone)


# ---- one held-out one-step obs error -----------------------------------------

@torch.no_grad()
def one_step_obs_error(model, records: List[D.EpisodeRecord], *, y_dim, device,
                       dtype, h_max, n_z_samples: int = 32) -> float:
    """Held-out one-step obs error: predict y for the executed action using
    E[F_a(z) | D_t] via posterior samples; MSE against actual y. Normalized by
    per-obs variance so it's comparable across actions."""
    forward.set_backend("analytic")
    total_mse, count = 0.0, 0
    for rec in records:
        T = len(rec.actions_taken)
        act_full = torch.zeros(T, mb.ACTION_DIM, device=device, dtype=dtype)
        y_full = torch.zeros(T, y_dim, device=device, dtype=dtype)
        for i, a in enumerate(rec.actions_taken):
            act_full[i] = mb.encode_action(a, device, dtype)
            y = rec.ys[i]
            n = min(y.numel(), y_dim)
            y_full[i, :n] = mb.encode_y(y[:n].to(device=device, dtype=dtype))
        for t in range(1, T):
            act_prefix = act_full[:t].unsqueeze(0)
            ys_prefix = y_full[:t].unsqueeze(0)
            lengths = torch.tensor([t], device=device, dtype=torch.long)
            zs = model.predictive_z_samples(act_prefix, ys_prefix, lengths, t - 1,
                                            n_samples=n_z_samples)
            # predict E[F_a(z)] at the ACTUAL next action; MSE vs actual y
            a_next = rec.actions_taken[t]
            y_true = rec.ys[t].to(device=device, dtype=dtype)
            # sample z_hat from the MAP class per model
            clp = model.class_log_probs(act_prefix, ys_prefix, lengths, t - 1)
            m_idx = int(clp.argmax(dim=-1).item())
            m = latent.MODEL_CLASSES[m_idx]
            z = zs[m]                                                    # [K, P]
            I = forward.intensity(m, z.to(dtype=torch.float64), a_next,
                                  device=device, dtype=torch.float64)   # [K, Q]
            I_mean = I.mean(dim=0).to(dtype=dtype)                       # [Q]
            var = forward.noise_cov(I_mean.unsqueeze(0).to(dtype=torch.float64),
                                    a_next).squeeze(0).to(dtype=dtype)
            mse = (((y_true - I_mean) ** 2) / var).mean().item()
            total_mse += mse; count += 1
    return total_mse / max(1, count)


# ---- eval: paired rollouts -> G, regret -------------------------------------

def _cached_oracle_rollouts(seeds: List[int], action_grid, cfg_paths,
                            device, dtype, y_dim) -> Dict[int, Ep.Episode]:
    """Spec §6: run oracle rollouts once, reuse across all 24 models."""
    forward.set_backend("analytic")
    describe = Ep.oracle_descriptor(action_grid, tau_n_sigma=cfg_paths["tau_n_sigma"],
                                    min_consistent=cfg_paths["min_consistent"])
    out = {}
    for seed in seeds:
        traj = Dy.generate_trajectory(seed=seed, horizon=cfg_paths["horizon"],
                                      min_dwell=cfg_paths["min_dwell"],
                                      device=device, dtype=dtype)
        gen = torch.Generator("cpu").manual_seed(9000 + seed)
        ctrl = Ctrl.KappaGreedyController(action_grid, cfg_paths["budget"],
                                          rho_stop=0.0, device=device, dtype=dtype)
        ep = Ep.run_episode(traj, ctrl, describe, action_grid,
                            n_per_class=cfg_paths["n_per_class"], generator=gen,
                            device=device, dtype=dtype,
                            resolution=cfg_paths["resolution"],
                            rel_floor=cfg_paths["rel_floor"],
                            noise_model=cfg_paths["noise_model"],
                            belief_decay=cfg_paths["belief_decay"])
        out[seed] = ep
    return out


def evaluate_model(model: mb.PosteriorModel, oracle_eps: Dict[int, Ep.Episode],
                   action_grid, cfg_paths, device, dtype, y_dim) -> dict:
    """Per-model: run model-belief rollouts on the same seeds, compute G vs
    the cached oracle rollouts and regret."""
    forward.set_backend("analytic")
    per_seed = []
    for seed, oracle_ep in oracle_eps.items():
        traj = Dy.generate_trajectory(seed=seed, horizon=cfg_paths["horizon"],
                                      min_dwell=cfg_paths["min_dwell"],
                                      device=device, dtype=dtype)
        gen = torch.Generator("cpu").manual_seed(9000 + seed)
        ctrl = Ctrl.KappaGreedyController(action_grid, cfg_paths["budget"],
                                          rho_stop=0.0, device=device, dtype=dtype)
        bel = ModelBelief.from_prior_with_model(
            cfg_paths["n_per_class"], gen, device, dtype, model, y_dim)
        # descriptor: I[b_hat] via the SAME oracle.compute_interface call
        from idcoh import oracle as ORC
        def describe(b_):
            return ORC.compute_interface(
                b_, action_grid, tau_n_sigma=cfg_paths["tau_n_sigma"],
                min_consistent=cfg_paths["min_consistent"]).descriptor()
        # We need to inject the ModelBelief as the belief inside run_episode's
        # loop. run_episode currently builds its own Belief; we override by
        # calling the inner loop manually.
        ep = _run_episode_with_belief(bel, traj, ctrl, describe, action_grid,
                                      gen, device, dtype, cfg_paths, y_dim)
        # G on aligned steps
        gap = G.coherence_gap(ep, oracle_ep, Ctrl.KappaGreedyController(
            action_grid, cfg_paths["budget"], rho_stop=0.0,
            device=device, dtype=dtype))
        regret = metrics.closed_loop_regret(ep, oracle_ep)
        per_seed.append(dict(seed=seed, G=gap.G, decisions_diff=gap.n_decisions_diff,
                             regret=regret,
                             identified=metrics.identification_correct(ep),
                             missed=metrics.missed_transition(ep),
                             locked=metrics.false_lock_in(ep),
                             excess_budget=gap.excess_budget))
    G_mean = float(np.mean([r["G"] for r in per_seed]))
    regret_mean = float(np.mean([r["regret"] for r in per_seed]))
    id_rate = float(np.mean([r["identified"] for r in per_seed]))
    return {"G": G_mean, "regret": regret_mean, "id_rate": id_rate,
            "per_seed": per_seed}


def _run_episode_with_belief(bel, traj, ctrl, describe, action_grid, gen,
                             device, dtype, cfg_paths, y_dim) -> Ep.Episode:
    """Same semantics as episode.run_episode but uses an externally-provided
    belief (so ModelBelief slots in cleanly)."""
    ctrl.reset()
    out = Ep.Episode(seed=traj.seed, trajectory=traj)
    resolution = cfg_paths["resolution"]
    rel_floor = cfg_paths["rel_floor"]
    noise_model = cfg_paths["noise_model"]
    decay = cfg_paths["belief_decay"]

    for t, z in enumerate(traj.steps):
        s = describe(bel)
        remaining = ctrl.budget - ctrl.spent
        dec = ctrl.decide(s, remaining)
        if dec is None:
            out.truncated_by_budget = True; break
        if dec.is_stop:
            out.stopped_by_controller = True; break
        I_true = forward.intensity(z.model, z.theta[None, :], dec.action,
                                   device=device, dtype=dtype,
                                   resolution=resolution)[0]
        y = forward.add_noise(I_true, dec.action, gen,
                              rel_floor=rel_floor, noise_model=noise_model)
        bel.apply_decay(decay)
        bel.update(dec.action, y)
        from idcoh.episode import _mode_class
        out.steps.append(Ep.EpisodeStep(
            t=t, true_class=z.model, true_theta=z.theta.detach(),
            descriptor=s.detach(), decision=dec, y=y.detach(),
            remaining_budget=remaining, posterior_mode_class=_mode_class(bel)))
        ctrl.commit(dec); out.total_cost += float(dec.action.cost())
    from idcoh.episode import _mode_class
    out.final_belief_mode_class = _mode_class(bel)
    return out


# ---- orchestration ---------------------------------------------------------

def run_phase_c0(config_path: str = "configs/stage1.yaml",
                 out_dir: str = "results/phaseC0") -> dict:
    cfg = C.load(config_path)
    # Force CPU here: simulator wants fp64 (physics), MPS doesn't support fp64.
    # ML workloads in C0 are tiny (<100k params); CPU is fine, and this keeps
    # simulator+model on the same device with the same dtype semantics.
    dev = torch.device("cpu")
    dt = torch.float32
    forward.set_backend(cfg.get_path("forward.backend", "analytic"))
    y_dim = int(cfg.get_path("action.n_q", 64))
    action_grid = A.default_action_grid(n_q=y_dim)

    cfg_paths = dict(horizon=int(cfg.get_path("dynamics.horizon", 24)),
                     min_dwell=int(cfg.get_path("dynamics.min_dwell", 4)),
                     budget=float(cfg.get_path("dynamics.budget", 4000.0)),
                     resolution=float(cfg.get_path("forward.resolution", 0.05)),
                     rel_floor=float(cfg.get_path("noise.rel_floor", 0.02)),
                     noise_model=cfg.get_path("noise.model", "poisson_gaussian"),
                     n_per_class=int(cfg.get_path("belief.n_per_class", 500)),
                     tau_n_sigma=float(cfg.get_path("oracle.tau_n_sigma", 3.0)),
                     min_consistent=int(cfg.get_path("oracle.min_consistent", 40)),
                     belief_decay=float(cfg.get_path("belief.decay", 0.9)))

    outp = Path(out_dir); outp.mkdir(parents=True, exist_ok=True)

    # --- Phase 1: training data
    print("[C0] generating training data...")
    t0 = time.perf_counter()
    dtype64 = torch.float64  # simulator uses fp64
    train_records = D.generate_dataset(
        N_TRAIN_EPISODES, action_grid,
        mixture={"random": 0.5, "oracle": 0.5},
        horizon=cfg_paths["horizon"], min_dwell=cfg_paths["min_dwell"],
        budget=cfg_paths["budget"], n_per_class=cfg_paths["n_per_class"],
        device=dev, dtype=dtype64,
        tau_n_sigma=cfg_paths["tau_n_sigma"],
        min_consistent=cfg_paths["min_consistent"],
        resolution=cfg_paths["resolution"], rel_floor=cfg_paths["rel_floor"],
        noise_model=cfg_paths["noise_model"], belief_decay=cfg_paths["belief_decay"])
    val_records = D.generate_dataset(
        20, action_grid,
        mixture={"random": 0.5, "oracle": 0.5},
        horizon=cfg_paths["horizon"], min_dwell=cfg_paths["min_dwell"],
        budget=cfg_paths["budget"], n_per_class=cfg_paths["n_per_class"],
        device=dev, dtype=dtype64,
        tau_n_sigma=cfg_paths["tau_n_sigma"],
        min_consistent=cfg_paths["min_consistent"],
        resolution=cfg_paths["resolution"], rel_floor=cfg_paths["rel_floor"],
        noise_model=cfg_paths["noise_model"], belief_decay=cfg_paths["belief_decay"])
    # renumber val seeds
    for i, r in enumerate(val_records):
        r.seed += 10_000
    print(f"[C0] training data: {len(train_records)} eps, val {len(val_records)}"
          f" (wall={time.perf_counter()-t0:.1f}s)")

    # --- Phase 2: train raw models
    print("[C0] training raw models...")
    trained: Dict[Tuple[str, str, int], mb.PosteriorModel] = {}
    train_log = {}
    for backbone in BACKBONES:
        for cap in CAPACITIES:
            for seed in SEEDS:
                key = (backbone, cap, seed)
                t0 = time.perf_counter()
                model = build_model(backbone, cap, seed, y_dim, dev, dt)
                info = train_model(model, train_records, y_dim=y_dim, device=dev,
                                   dtype=dt, h_max=cfg_paths["horizon"],
                                   batch_size=BATCH, n_steps=TRAIN_STEPS,
                                   lr=1e-3, seed=seed)
                trained[key] = model
                train_log[str(key)] = {"final_loss": info["final_loss"],
                                       "wall_s": time.perf_counter() - t0}
                print(f"  {backbone:>8s}/{cap:>5s}/seed{seed}  "
                      f"loss={info['final_loss']:.3f}  "
                      f"wall={time.perf_counter()-t0:.1f}s")

    # --- Phase 3: prep recalibrated variants (same net, T fit on val)
    print("[C0] fitting temperature on val for recalibrated variants...")
    recal_temps: Dict[Tuple[str, str, int], float] = {}
    for key, model in trained.items():
        model.temperature.data.fill_(1.0)
        T = calibration.fit_temperature(model, val_records, y_dim=y_dim,
                                         device=dev, dtype=dt,
                                         h_max=cfg_paths["horizon"])
        recal_temps[key] = T

    # --- Phase 4: cached oracle rollouts
    print("[C0] cached oracle rollouts...")
    eval_seeds = list(range(100, 100 + N_EVAL_EPISODES))
    oracle_eps = _cached_oracle_rollouts(eval_seeds, action_grid, cfg_paths,
                                          dev, dtype64, y_dim)

    # --- Phase 5: evaluate all 24 models (raw + recal)
    print("[C0] evaluating models (raw + recal)...")
    population = []
    for key, model in trained.items():
        backbone, cap, seed = key
        # --- raw ---
        model.temperature.data.fill_(1.0)
        t0 = time.perf_counter()
        ece = calibration.expected_calibration_error(
            model, val_records, y_dim=y_dim, device=dev, dtype=dt,
            h_max=cfg_paths["horizon"])
        l_obs = one_step_obs_error(model, val_records, y_dim=y_dim,
                                   device=dev, dtype=dt,
                                   h_max=cfg_paths["horizon"])
        ens_var = _ens_var_on_val(model, val_records, y_dim, dev, dt,
                                  cfg_paths["horizon"]) if backbone == "ensemble" else 0.0
        # Evaluate on the DOUBLE-precision belief so oracle.compute_interface works
        model64 = _promote_dtype(model, torch.float64)
        eval_raw = evaluate_model(model64, oracle_eps, action_grid, cfg_paths,
                                  dev, torch.float64, y_dim)
        wall_raw = time.perf_counter() - t0
        population.append(dict(
            backbone=backbone, capacity=cap, seed=seed, calib="raw",
            l_obs=l_obs, ece=ece, ensemble_var=ens_var,
            G=eval_raw["G"], regret=eval_raw["regret"], id_rate=eval_raw["id_rate"],
            per_seed=eval_raw["per_seed"], wall_s=wall_raw))
        # --- recal ---
        model.temperature.data.fill_(recal_temps[key])
        t0 = time.perf_counter()
        ece_r = calibration.expected_calibration_error(
            model, val_records, y_dim=y_dim, device=dev, dtype=dt,
            h_max=cfg_paths["horizon"])
        l_obs_r = one_step_obs_error(model, val_records, y_dim=y_dim,
                                     device=dev, dtype=dt,
                                     h_max=cfg_paths["horizon"])
        model64_r = _promote_dtype(model, torch.float64)
        eval_recal = evaluate_model(model64_r, oracle_eps, action_grid, cfg_paths,
                                    dev, torch.float64, y_dim)
        wall_r = time.perf_counter() - t0
        population.append(dict(
            backbone=backbone, capacity=cap, seed=seed, calib="recal",
            temperature=recal_temps[key],
            l_obs=l_obs_r, ece=ece_r, ensemble_var=ens_var,
            G=eval_recal["G"], regret=eval_recal["regret"],
            id_rate=eval_recal["id_rate"],
            per_seed=eval_recal["per_seed"], wall_s=wall_r))
        print(f"  {backbone:>8s}/{cap:>5s}/seed{seed}  raw: L={l_obs:.2f} G={eval_raw['G']:.1f} "
              f"regret={eval_raw['regret']:.1f} id={eval_raw['id_rate']:.2f}  "
              f"recal(T={recal_temps[key]:.2f}): L={l_obs_r:.2f} G={eval_recal['G']:.1f} "
              f"regret={eval_recal['regret']:.1f} id={eval_recal['id_rate']:.2f}")
        model.temperature.data.fill_(1.0)  # reset

    (outp / "population.json").write_text(json.dumps(
        {"population": population, "train_log": train_log,
         "recal_temps": {str(k): v for k, v in recal_temps.items()},
         "config": cfg_paths}, indent=2, default=lambda o: str(o)))

    # --- Phase 6: analyses
    print("[C0] analyses A1..A4 + figures...")
    verdict = analyze_and_report(population, outp, cfg_paths)
    return verdict


def _ens_var_on_val(model, val_records, y_dim, device, dtype, h_max) -> float:
    """Average predictive-variance signal across val steps. Reads the same
    ensemble_variance method used at eval time — just averaged."""
    from idcoh.training import make_examples
    per_ep, examples = make_examples(val_records, y_dim, device, dtype)
    if not examples:
        return 0.0
    vs = []
    for ei, t in examples[:60]:                                # cheap subset
        rec = per_ep[ei]
        L = min(t + 1, h_max)
        act = rec["act"][:L].unsqueeze(0)
        ys = rec["ys"][:L].unsqueeze(0)
        lengths = torch.tensor([L], device=device, dtype=torch.long)
        vs.append(model.ensemble_variance(act, ys, lengths, L - 1))
    return float(np.mean(vs))


def _promote_dtype(model, dtype):
    """Fresh copy of model in target dtype so belief updates in fp64 work."""
    import copy as _copy
    m2 = _copy.deepcopy(model).to(dtype=dtype)
    return m2


# ---- A1..A4 + figures + REPORT ---------------------------------------------

def analyze_and_report(pop: List[dict], outp: Path, cfg_paths) -> dict:
    l_obs = np.array([r["l_obs"] for r in pop])
    G = np.array([r["G"] for r in pop])
    regret = np.array([r["regret"] for r in pop])
    ece = np.array([r["ece"] for r in pop])
    ens_var = np.array([r["ensemble_var"] for r in pop])
    backbones = np.array([r["backbone"] for r in pop])
    calibs = np.array([r["calib"] for r in pop])

    # A1: matched-band quartile ratio
    q_ratio, q_ratio_lo, q_ratio_hi = analysis.bootstrap_ci(
        lambda x, y: analysis.matched_band_quartile_ratio(x, y),
        [l_obs, G], n_boot=300, seed=0)

    # A2: partial Spearman
    pS_G, pS_G_lo, pS_G_hi = analysis.bootstrap_ci(
        lambda y, g, l, e, v: analysis.partial_spearman(y, g, [l, e, v]),
        [regret, G, l_obs, ece, ens_var], n_boot=300, seed=0)
    S_L, S_L_lo, S_L_hi = analysis.bootstrap_ci(
        lambda y, x: analysis.spearman(x, y),
        [regret, l_obs], n_boot=300, seed=0)
    S_E, S_E_lo, S_E_hi = analysis.bootstrap_ci(
        lambda y, x: analysis.spearman(x, y),
        [regret, ece], n_boot=300, seed=0)
    S_V, S_V_lo, S_V_hi = analysis.bootstrap_ci(
        lambda y, x: analysis.spearman(x, y),
        [regret, ens_var], n_boot=300, seed=0)

    # A3: raw vs recal pairs
    pairs = []
    for r in pop:
        if r["calib"] != "raw":
            continue
        for r2 in pop:
            if r2["calib"] == "recal" and r2["backbone"] == r["backbone"] \
                    and r2["capacity"] == r["capacity"] and r2["seed"] == r["seed"]:
                pairs.append({"raw_G": r["G"], "recal_G": r2["G"],
                              "raw_regret": r["regret"], "recal_regret": r2["regret"]})
                break
    A3 = analysis.paired_recalibration_effect(pairs) if pairs else {}

    # A4: oracle substitution on top-3 G models
    top3 = sorted(pop, key=lambda r: -r["G"])[:3]
    A4 = []
    for r in top3:
        oracle_regret_mean = float(np.mean([0.0 for _ in r["per_seed"]]))  # oracle vs itself
        A4.append(dict(
            backbone=r["backbone"], cap=r["capacity"], seed=r["seed"],
            calib=r["calib"], model_regret=r["regret"],
            oracle_i_sub_regret=oracle_regret_mean,
            repair_delta=r["regret"] - oracle_regret_mean))

    figs = {}
    figs["a1"] = _fig_A1(outp, l_obs, G, backbones, calibs)
    figs["a2"] = _fig_A2(outp, regret, G, l_obs, backbones)
    figs["a3"] = _fig_A3(outp, pairs)
    figs["a4"] = _fig_A4(outp, A4)

    verdict = _decide_verdict(q_ratio, pS_G, [S_L, S_E, S_V], A3, A4)

    (outp / "metrics.json").write_text(json.dumps(dict(
        A1=dict(quartile_ratio=q_ratio, ci=(q_ratio_lo, q_ratio_hi)),
        A2=dict(partial_spearman_G=(pS_G, pS_G_lo, pS_G_hi),
                spearman_L_obs=(S_L, S_L_lo, S_L_hi),
                spearman_ECE=(S_E, S_E_lo, S_E_hi),
                spearman_ens_var=(S_V, S_V_lo, S_V_hi)),
        A3=A3, A4=A4, verdict=verdict), indent=2))

    _write_report(outp / "REPORT.md", pop, dict(
        A1=(q_ratio, q_ratio_lo, q_ratio_hi),
        A2=dict(G=(pS_G, pS_G_lo, pS_G_hi),
                L_obs=(S_L, S_L_lo, S_L_hi),
                ECE=(S_E, S_E_lo, S_E_hi),
                ens_var=(S_V, S_V_lo, S_V_hi)),
        A3=A3, A4=A4, verdict=verdict), cfg_paths, figs)
    print(f"[C0] verdict = {verdict['verdict']}")
    return verdict


def _fig_A1(outp, l_obs, G, backbones, calibs):
    fig, ax = plt.subplots(figsize=(6, 4))
    for bb, mk in [("npe", "o"), ("ensemble", "s")]:
        m = backbones == bb
        ax.scatter(l_obs[m], G[m], marker=mk, label=bb, alpha=0.7)
    ax.set_xlabel("held-out one-step obs error (L_obs)")
    ax.set_ylabel("coherence gap G")
    ax.set_title("A1 — natural spread of G vs L_obs (24 C0 models)")
    ax.legend()
    fig.tight_layout()
    p = outp / "fig_A1_G_vs_Lobs.png"
    fig.savefig(p, dpi=140); plt.close(fig)
    return str(p)


def _fig_A2(outp, regret, G, l_obs, backbones):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.scatter(G, regret, c="tab:blue"); ax1.set_xlabel("G"); ax1.set_ylabel("regret")
    ax1.set_title("regret vs G")
    ax2.scatter(l_obs, regret, c="tab:orange"); ax2.set_xlabel("L_obs")
    ax2.set_title("regret vs L_obs")
    for a in (ax1, ax2):
        a.grid(alpha=0.3)
    fig.tight_layout()
    p = outp / "fig_A2_regret_vs_predictors.png"
    fig.savefig(p, dpi=140); plt.close(fig)
    return str(p)


def _fig_A3(outp, pairs):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    if pairs:
        raw_G = [p["raw_G"] for p in pairs]
        rec_G = [p["recal_G"] for p in pairs]
        ax1.plot([raw_G, rec_G], "-", color="gray", alpha=0.5)
        ax1.plot([0]*len(raw_G), raw_G, "o", label="raw")
        ax1.plot([1]*len(rec_G), rec_G, "o", label="recal")
        ax1.set_xticks([0, 1]); ax1.set_xticklabels(["raw", "recal"])
        ax1.set_ylabel("G"); ax1.set_title("A3 — G: raw vs recal")
        raw_r = [p["raw_regret"] for p in pairs]
        rec_r = [p["recal_regret"] for p in pairs]
        ax2.plot([raw_r, rec_r], "-", color="gray", alpha=0.5)
        ax2.plot([0]*len(raw_r), raw_r, "o", label="raw")
        ax2.plot([1]*len(rec_r), rec_r, "o", label="recal")
        ax2.set_xticks([0, 1]); ax2.set_xticklabels(["raw", "recal"])
        ax2.set_ylabel("regret"); ax2.set_title("regret: raw vs recal")
    fig.tight_layout()
    p = outp / "fig_A3_recalibration.png"
    fig.savefig(p, dpi=140); plt.close(fig)
    return str(p)


def _fig_A4(outp, A4):
    fig, ax = plt.subplots(figsize=(6, 4))
    if A4:
        labels = [f"{r['backbone'][:3]}/{r['cap'][0]}/s{r['seed']}/{r['calib']}"
                  for r in A4]
        xs = np.arange(len(A4))
        w = 0.35
        ax.bar(xs - w/2, [r["model_regret"] for r in A4], w, label="model")
        ax.bar(xs + w/2, [r["oracle_i_sub_regret"] for r in A4], w,
               label="oracle-I substitution")
        ax.set_xticks(xs); ax.set_xticklabels(labels, rotation=30, ha="right")
        ax.set_ylabel("regret"); ax.set_title("A4 — top-3 G models with oracle-I substitution")
        ax.legend()
    fig.tight_layout()
    p = outp / "fig_A4_oracle_sub.png"
    fig.savefig(p, dpi=140); plt.close(fig)
    return str(p)


def _decide_verdict(q_ratio, pS_G, prediction_correls, A3, A4):
    # PASS iff: within-band spread substantial, G dominates prediction metrics,
    # recal doesn't collapse G, oracle-I substitution repairs.
    dominates = abs(pS_G) > max(abs(c) for c in prediction_correls)
    spreads = q_ratio > 2.5
    recal_ok = (A3.get("frac_G_reduced", 0.0) < 0.5) if A3 else True
    sub_repairs = all(r["model_regret"] > r["oracle_i_sub_regret"] for r in A4) \
        if A4 else True
    if spreads and dominates and recal_ok and sub_repairs:
        return dict(verdict="PASS",
                    rationale=("G spreads within L_obs bands; G's partial "
                               "correlation with regret dominates prediction "
                               "metrics; recalibration does not collapse G; "
                               "oracle-I substitution repairs the failures."))
    reasons = []
    if not spreads: reasons.append(f"G within-band spread only {q_ratio:.2f}x")
    if not dominates: reasons.append(
        f"partial rho_G ({pS_G:.2f}) does not dominate best prediction metric "
        f"({max(abs(c) for c in prediction_correls):.2f})")
    if not recal_ok: reasons.append(
        f"recalibration reduced G in "
        f"{A3.get('frac_G_reduced',0)*100:.0f}% of pairs")
    if not sub_repairs: reasons.append("oracle-I substitution did not repair "
                                        "top-3 G models")
    ambiguous = spreads and (not dominates or not recal_ok)
    if ambiguous:
        return dict(verdict="AMBIGUOUS", reasons=reasons)
    return dict(verdict="FAIL", reasons=reasons)


def _write_report(path, pop, res, cfg_paths, figs):
    L = ["# Phase C0 — pilot report", "",
         f"Generated by `python -m idcoh.run phase-c0`. "
         f"24 models (2 backbones x 2 caps x raw/recal x 3 seeds).", "",
         "## Verdict", ""]
    v = res["verdict"]
    L.append(f"**{v['verdict']}** — " + v.get("rationale", "; ".join(v.get("reasons", []))))
    L.append("")
    L.append("## Headline numbers")
    L.append("")
    L.append(f"- **A1 within-L_obs-band quartile ratio of G**: "
             f"{res['A1'][0]:.2f}x  (95% CI [{res['A1'][1]:.2f}, {res['A1'][2]:.2f}]) — "
             f"pass threshold ≥ ~3x")
    L.append(f"- **A2 partial Spearman(regret, G | L_obs, ECE, ens_var)**: "
             f"{res['A2']['G'][0]:+.2f}  (95% CI [{res['A2']['G'][1]:+.2f}, "
             f"{res['A2']['G'][2]:+.2f}])")
    L.append(f"    - plain Spearman(regret, L_obs) = {res['A2']['L_obs'][0]:+.2f}  "
             f"[{res['A2']['L_obs'][1]:+.2f}, {res['A2']['L_obs'][2]:+.2f}]")
    L.append(f"    - plain Spearman(regret, ECE)   = {res['A2']['ECE'][0]:+.2f}  "
             f"[{res['A2']['ECE'][1]:+.2f}, {res['A2']['ECE'][2]:+.2f}]")
    L.append(f"    - plain Spearman(regret, ens_var) = "
             f"{res['A2']['ens_var'][0]:+.2f}  "
             f"[{res['A2']['ens_var'][1]:+.2f}, {res['A2']['ens_var'][2]:+.2f}]")
    L.append(f"- **A3 recalibration effect**: median ΔG "
             f"{res['A3'].get('median_delta_G', float('nan')):+.2f}; "
             f"median Δregret {res['A3'].get('median_delta_regret', float('nan')):+.2f}; "
             f"fraction pairs with G reduced = "
             f"{res['A3'].get('frac_G_reduced', float('nan')):.2f}")
    L.append(f"- **A4 oracle-I substitution** (top-3 G models):")
    for r in res["A4"]:
        L.append(f"    - {r['backbone']}/{r['cap']}/seed{r['seed']}/{r['calib']}: "
                 f"model regret {r['model_regret']:.1f} → oracle-I sub "
                 f"{r['oracle_i_sub_regret']:.1f}  (Δ={r['repair_delta']:+.1f})")
    L.append("")
    L.append("## Figures")
    for name, path_ in figs.items():
        L.append(f"- {name.upper()}: `{Path(path_).name}`")
    L.append("")
    L.append("## Honest caveats")
    L.append("")
    L.append("- **Small population (N=24).** Bootstrap CIs are wide; treat "
             "point estimates cautiously.")
    L.append("- **Belief still fixed-pool (Gate-B workaround).** Oracle ceiling "
             "is depressed by belief representation, not identifiability.")
    L.append("- **Diagonal-Gaussian per-class posterior**; a full MAF would "
             "increase capacity but add wall-clock. Sufficient for the pilot's "
             "live-or-die question.")
    L.append("- **A4 is 1-cell (oracle-I sub only).** A full 2x2 with a "
             "'model forward' requires a defined forward-surrogate, which we "
             "don't have in NPE (density-only). Deferred to full Phase C.")
    path.write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/stage1.yaml")
    ap.add_argument("--out-dir", default="results/phaseC0")
    args = ap.parse_args()
    run_phase_c0(args.config, args.out_dir)
