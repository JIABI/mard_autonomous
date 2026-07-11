"""Anchor numbers for the C0.1 POSTMORTEM (revised universal-incoherence story):
  (1) population id-rate / graded-regret vs ORACLE on both banks (absolute gap);
  (2) A4 oracle-interface substitution repair under graded regret on 3 models
      chosen by ECE (best / median / worst) — G doesn't rank, so pick by ECE.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from idcoh import (actions as A, config as C, controller as Ctrl, dynamics as Dy,
                   episode as Ep, forward, metrics)

EVAL_OFFSET = 100000
ALPHA = 0.6302791387086779   # from population_c01.json (F3 calibration)
RHO_CAP = 50.0


def _cfg_paths(cfg):
    return dict(horizon=int(cfg.get_path("dynamics.horizon", 20)),
                min_dwell=int(cfg.get_path("dynamics.min_dwell", 4)),
                budget=float(cfg.get_path("dynamics.budget", 1500.0)),
                resolution=float(cfg.get_path("forward.resolution", 0.05)),
                rel_floor=float(cfg.get_path("noise.rel_floor", 0.02)),
                noise_model=cfg.get_path("noise.model", "poisson_gaussian"),
                n_per_class=int(cfg.get_path("belief.n_per_class", 2500)),
                tau_n_sigma=float(cfg.get_path("oracle.tau_n_sigma", 3.0)),
                min_consistent=int(cfg.get_path("oracle.min_consistent", 40)),
                belief_decay=float(cfg.get_path("belief.decay", 0.7)))


def main():
    cfg = C.load("configs/stage1.yaml")
    dev = torch.device("cpu"); dt = torch.float64
    forward.set_backend("analytic")
    y_dim = int(cfg.get_path("action.n_q", 64))
    grid = A.grid_from_config(cfg, y_dim)
    cp = _cfg_paths(cfg)

    pop_json = json.load(open("results/phaseC0.1/population_c01.json"))
    primary = pop_json["banks"]["primary"]
    full = pop_json["banks"]["full"]
    describe = Ep.oracle_descriptor(grid, tau_n_sigma=cp["tau_n_sigma"],
                                    min_consistent=cp["min_consistent"])

    # oracle rollouts on eval banks
    oracle = {}
    for seed in sorted(set(primary) | set(full)):
        traj = Dy.generate_trajectory(seed=seed, horizon=cp["horizon"],
                                      min_dwell=cp["min_dwell"], device=dev, dtype=dt)
        gen = torch.Generator("cpu").manual_seed(9000 + seed)
        ctrl = Ctrl.KappaGreedyController(grid, cp["budget"], rho_stop=0.0,
                                          device=dev, dtype=dt)
        ep = Ep.run_episode(traj, ctrl, describe, grid, n_per_class=cp["n_per_class"],
                            generator=gen, device=dev, dtype=dt,
                            resolution=cp["resolution"], rel_floor=cp["rel_floor"],
                            noise_model=cp["noise_model"], belief_decay=cp["belief_decay"])
        oracle[seed] = ep

    def bank_stats(seeds, source):
        ids, regs = [], []
        for s in seeds:
            ep = oracle[s]
            ids.append(float(metrics.identification_correct(ep)))
            regs.append(metrics.graded_regret(ep, alpha=ALPHA, b_max=cp["horizon"],
                                              rho_cap=RHO_CAP))
        return dict(id_rate=float(np.mean(ids)),
                    regret_mean=float(np.mean(regs)),
                    regret_std=float(np.std(regs)))

    oracle_primary = bank_stats(primary, oracle)
    oracle_full = bank_stats(full, oracle)

    # population distribution (raw arm) from json
    raw = [r for r in pop_json["population"] if r["calib"] == "raw"]
    def pop_stats(bankkey):
        ids = [r[f"id_{bankkey}"] for r in raw]
        regs = [r[f"regret_{bankkey}"] for r in raw]
        return dict(id_mean=float(np.mean(ids)), id_min=float(np.min(ids)),
                    id_max=float(np.max(ids)),
                    regret_mean=float(np.mean(regs)),
                    regret_min=float(np.min(regs)), regret_max=float(np.max(regs)))
    pop_primary = pop_stats("primary"); pop_full = pop_stats("full")

    # A4 substitution: oracle interface substituted into the model pipeline ==
    # the oracle rollout. Repair = model regret - oracle regret, on 3 ECE-picked models.
    raw_by_ece = sorted(raw, key=lambda r: r["ece"])
    picks = {"best_ECE": raw_by_ece[0],
             "median_ECE": raw_by_ece[len(raw_by_ece) // 2],
             "worst_ECE": raw_by_ece[-1]}
    a4 = {}
    for label, r in picks.items():
        a4[label] = dict(
            model=f"{r['backbone']}/{r['capacity']}/s{r['seed']}",
            ece=r["ece"],
            model_regret_primary=r["regret_primary"],
            oracle_sub_regret_primary=oracle_primary["regret_mean"],
            repair_primary=r["regret_primary"] - oracle_primary["regret_mean"],
            model_id_primary=r["id_primary"],
            oracle_id_primary=oracle_primary["id_rate"])

    out = dict(oracle_primary=oracle_primary, oracle_full=oracle_full,
               pop_primary=pop_primary, pop_full=pop_full,
               gap_id_primary=oracle_primary["id_rate"] - pop_primary["id_mean"],
               gap_id_full=oracle_full["id_rate"] - pop_full["id_mean"],
               gap_regret_primary=pop_primary["regret_mean"] - oracle_primary["regret_mean"],
               gap_regret_full=pop_full["regret_mean"] - oracle_full["regret_mean"],
               A4=a4, alpha=ALPHA)
    Path("results/phaseC0.1/anchor_numbers.json").write_text(json.dumps(out, indent=2))

    print("=== ANCHOR (1): population vs oracle ===")
    print(f"PRIMARY: oracle id={oracle_primary['id_rate']:.2f} regret={oracle_primary['regret_mean']:.1f}"
          f"  | pop id={pop_primary['id_mean']:.2f} [{pop_primary['id_min']:.2f},{pop_primary['id_max']:.2f}]"
          f" regret={pop_primary['regret_mean']:.1f}")
    print(f"   gap: id {out['gap_id_primary']:+.2f}  regret {out['gap_regret_primary']:+.1f}")
    print(f"FULL:    oracle id={oracle_full['id_rate']:.2f} regret={oracle_full['regret_mean']:.1f}"
          f"  | pop id={pop_full['id_mean']:.2f} [{pop_full['id_min']:.2f},{pop_full['id_max']:.2f}]"
          f" regret={pop_full['regret_mean']:.1f}")
    print(f"   gap: id {out['gap_id_full']:+.2f}  regret {out['gap_regret_full']:+.1f}")
    print("\n=== ANCHOR (2): A4 substitution repair (graded regret, primary bank) ===")
    for label, v in a4.items():
        print(f"  {label:11s} {v['model']:20s} ECE={v['ece']:.3f}  "
              f"model_regret={v['model_regret_primary']:.1f} -> oracle={v['oracle_sub_regret_primary']:.1f}"
              f"  repair={v['repair_primary']:+.1f}")
    print("\n[wrote] results/phaseC0.1/anchor_numbers.json")


if __name__ == "__main__":
    main()
