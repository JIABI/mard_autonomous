"""V1 validity probe (C0.1 redefinition).

  V1a: oracle id-rate >= 0.8       (multi-noise probe)
  V1b: oracle - random  >= 0.3     (same probe)
  V1c: action-sensitivity is real: kappa_max / kappa_median at oracle witnesses
       >= 5 in a MAJORITY of episodes.

Also curates the eval bank:
  * candidate pool of `n_candidates` trajectories, stratified by t*;
  * PRIMARY bank = episodes where measurement choice matters (oracle succeeds,
    random mostly fails) — action-discriminating by construction (disclosed);
  * FULL bank = all candidates (secondary, for dual reporting).

Writes results/phaseC0.1/v1_probe.{json,md} and the two bank seed-lists.
Exit 0 iff V1a AND V1b AND V1c all pass.
"""
from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from idcoh import (actions as A, config as C, controller as Ctrl, dynamics as Dy,
                   episode as Ep, forward, latent, metrics, oracle as ORC)
from idcoh.data import _random_action_controller

NOISE_SEEDS = [1000, 2000, 3000]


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


def run_one(kind, seed, noise_seed, action_grid, cfg_paths, device, dtype,
            collect_kappa=False):
    describe = Ep.oracle_descriptor(action_grid, tau_n_sigma=cfg_paths["tau_n_sigma"],
                                    min_consistent=cfg_paths["min_consistent"])
    traj = Dy.generate_trajectory(seed=seed, horizon=cfg_paths["horizon"],
                                  min_dwell=cfg_paths["min_dwell"],
                                  device=device, dtype=dtype)
    gen = torch.Generator("cpu").manual_seed(noise_seed + seed)
    if kind == "oracle":
        ctrl = Ctrl.KappaGreedyController(action_grid, cfg_paths["budget"],
                                          rho_stop=0.0, device=device, dtype=dtype)
    else:
        ctrl = _random_action_controller(action_grid, cfg_paths["budget"],
                                         random.Random(noise_seed + seed))
    ep = Ep.run_episode(traj, ctrl, describe, action_grid,
                        n_per_class=cfg_paths["n_per_class"], generator=gen,
                        device=device, dtype=dtype,
                        resolution=cfg_paths["resolution"],
                        rel_floor=cfg_paths["rel_floor"],
                        noise_model=cfg_paths["noise_model"],
                        belief_decay=cfg_paths["belief_decay"])
    identified = metrics.identification_correct(ep)
    kappa_ratios = None
    if collect_kappa:
        # recompute kappa spectrum at each executed step's descriptor
        kappa_ratios = []
        for st in ep.steps:
            kappa = st.descriptor[1:]                       # drop rho
            kv = kappa[torch.isfinite(kappa)]
            if kv.numel() >= 3 and float(kv.median()) > 1e-9:
                kappa_ratios.append(float(kv.max() / kv.median()))
    return ep, identified, traj.t_transition, kappa_ratios


def main():
    cfg = C.load("configs/stage1.yaml")
    dev = torch.device("cpu"); dt = torch.float64
    forward.set_backend("analytic")
    y_dim = int(cfg.get_path("action.n_q", 64))
    action_grid = A.grid_from_config(cfg, y_dim)
    cfg_paths = _cfg_paths(cfg)
    print(f"[v1] action grid size = {len(action_grid)}; "
          f"contrasts present = {sorted(set(a.contrast_sld for a in action_grid))}")

    n_candidates = 30
    seeds = list(range(n_candidates))

    t0 = time.perf_counter()
    per_seed = []
    all_kappa_ratios = []
    for seed in seeds:
        o_hits = 0; r_hits = 0
        seed_kappa = []
        for ns in NOISE_SEEDS:
            _, o_id, tstar, kr = run_one("oracle", seed, ns, action_grid,
                                         cfg_paths, dev, dt, collect_kappa=True)
            _, r_id, _, _ = run_one("random", seed, ns, action_grid,
                                    cfg_paths, dev, dt)
            o_hits += int(o_id); r_hits += int(r_id)
            if kr:
                seed_kappa.extend(kr)
        per_seed.append(dict(seed=seed, t_transition=tstar,
                             oracle_hits=o_hits, random_hits=r_hits,
                             oracle_rate=o_hits/len(NOISE_SEEDS),
                             random_rate=r_hits/len(NOISE_SEEDS),
                             kappa_ratio_median=float(np.median(seed_kappa))
                             if seed_kappa else 0.0))
        all_kappa_ratios.extend(seed_kappa)
        print(f"  seed={seed:2d} t*={tstar:2d}  oracle={o_hits}/3 random={r_hits}/3 "
              f"kappa_max/med={per_seed[-1]['kappa_ratio_median']:.1f}")
    wall = time.perf_counter() - t0

    N = len(seeds) * len(NOISE_SEEDS)
    oracle_rate = sum(p["oracle_hits"] for p in per_seed) / N
    random_rate = sum(p["random_hits"] for p in per_seed) / N
    sep = oracle_rate - random_rate
    kappa_median_overall = float(np.median(all_kappa_ratios)) if all_kappa_ratios else 0.0
    frac_epi_peaked = float(np.mean([p["kappa_ratio_median"] >= 5.0 for p in per_seed]))

    V1a = oracle_rate >= 0.8
    V1b = sep >= 0.3
    V1c = frac_epi_peaked > 0.5
    all_pass = V1a and V1b and V1c

    # curate primary bank: oracle succeeds (>=2/3), random mostly fails (<=1/3)
    primary = [p["seed"] for p in per_seed
               if p["oracle_hits"] >= 2 and p["random_hits"] <= 1]
    full = seeds

    out_dir = Path("results/phaseC0.1")
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = dict(V1a=dict(oracle_rate=oracle_rate, pass_=V1a, threshold=0.8),
                   V1b=dict(separation=sep, pass_=V1b, threshold=0.3),
                   V1c=dict(kappa_median_overall=kappa_median_overall,
                            frac_episodes_peaked=frac_epi_peaked, pass_=V1c,
                            threshold_ratio=5.0, threshold_frac=0.5),
                   all_pass=all_pass, N=N, wall_s=wall,
                   primary_bank=primary, full_bank=full, per_seed=per_seed)
    (out_dir / "v1_probe.json").write_text(json.dumps(payload, indent=2))

    lines = ["# C0.1 — V1 validity probe", "",
             f"N = {N} trials ({len(seeds)} seeds x {len(NOISE_SEEDS)} noise "
             f"realizations). Wall {wall:.0f}s.", "",
             "## V1 gates (all three must pass)", "",
             f"- **V1a oracle id-rate** = {oracle_rate:.2f}  "
             f"(>= 0.80) -> {'PASS' if V1a else 'FAIL'}",
             f"- **V1b oracle-random separation** = {sep:+.2f}  "
             f"(oracle {oracle_rate:.2f} - random {random_rate:.2f}; >= 0.30) "
             f"-> {'PASS' if V1b else 'FAIL'}",
             f"- **V1c action-sensitivity peaked** = "
             f"{frac_epi_peaked:.2f} of episodes have median "
             f"kappa_max/kappa_median >= 5  (overall median ratio "
             f"{kappa_median_overall:.1f}; need majority) -> "
             f"{'PASS' if V1c else 'FAIL'}",
             "",
             f"### Overall: {'ALL PASS — proceeding to D4-D6' if all_pass else 'NOT ALL PASS'}",
             "",
             "## Eval-bank curation", "",
             f"- **primary bank** ({len(primary)} episodes, oracle>=2/3 AND "
             f"random<=1/3): {primary}",
             f"- **full bank** ({len(full)} episodes): all candidates 0..{len(seeds)-1}",
             "- Primary bank is action-discriminating by construction "
             "(DISCLOSED scoping; headline analyses reported on BOTH banks).",
             "",
             "## Per-seed detail", "",
             "| seed | t* | oracle/3 | random/3 | kappa_max/med |",
             "|------|----|---------:|---------:|--------------:|"]
    for p in per_seed:
        lines.append(f"| {p['seed']} | {p['t_transition']} | {p['oracle_hits']} | "
                     f"{p['random_hits']} | {p['kappa_ratio_median']:.1f} |")
    lines.append("")
    (out_dir / "v1_probe.md").write_text("\n".join(lines) + "\n")

    print("\n" + "=" * 60)
    print(f"V1a oracle_rate = {oracle_rate:.2f}  [{'PASS' if V1a else 'FAIL'}]")
    print(f"V1b separation  = {sep:+.2f}  [{'PASS' if V1b else 'FAIL'}]")
    print(f"V1c frac_peaked = {frac_epi_peaked:.2f} (median ratio "
          f"{kappa_median_overall:.1f})  [{'PASS' if V1c else 'FAIL'}]")
    print(f"ALL_PASS = {all_pass}   primary_bank={len(primary)} episodes")
    print("=" * 60)
    return 0 if all_pass else 3


if __name__ == "__main__":
    sys.exit(main())
