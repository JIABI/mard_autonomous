"""C0.1 Step-1 diagnostics D1..D3 — fast, no models needed.

  D1. Oracle-ceiling id-rate + regret distribution on the C0 eval seeds.
  D2. Random-policy floor id-rate + regret distribution on the same seeds.
  D3. Autopsy of the regret metric (find the cap, tabulate scenarios).

Write results/phaseC0.1/diagnostics_a.md. If D1 shows the oracle itself is
broken (id-rate ~ 0) OR D2 shows oracle and random are indistinguishable,
the task or the metric is fundamentally broken — the report says so and the
outer script must stop before touching training.
"""
from __future__ import annotations

import json
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from idcoh import (actions as A, config as C, controller as Ctrl, dynamics as Dy,
                   episode as Ep, forward, metrics)
from idcoh.data import _random_action_controller


EVAL_SEEDS = list(range(100, 110))     # same as C0


def _make_ctrl(kind: str, action_grid, budget, rng, device, dtype):
    if kind == "oracle":
        return Ctrl.KappaGreedyController(action_grid, budget, rho_stop=0.0,
                                          device=device, dtype=dtype)
    if kind == "random":
        return _random_action_controller(action_grid, budget, rng)
    raise ValueError(kind)


def run_bank(kind: str, action_grid, cfg_paths, device, dtype):
    """Run len(EVAL_SEEDS) episodes with `kind` controller and return list of
    (Episode, EpisodeSummary)."""
    describe = Ep.oracle_descriptor(action_grid, tau_n_sigma=cfg_paths["tau_n_sigma"],
                                    min_consistent=cfg_paths["min_consistent"])
    out = []
    for seed in EVAL_SEEDS:
        traj = Dy.generate_trajectory(seed=seed, horizon=cfg_paths["horizon"],
                                      min_dwell=cfg_paths["min_dwell"],
                                      device=device, dtype=dtype)
        gen = torch.Generator("cpu").manual_seed(9000 + seed)
        rng = random.Random(9000 + seed)
        ctrl = _make_ctrl(kind, action_grid, cfg_paths["budget"], rng, device, dtype)
        ep = Ep.run_episode(traj, ctrl, describe, action_grid,
                            n_per_class=cfg_paths["n_per_class"], generator=gen,
                            device=device, dtype=dtype,
                            resolution=cfg_paths["resolution"],
                            rel_floor=cfg_paths["rel_floor"],
                            noise_model=cfg_paths["noise_model"],
                            belief_decay=cfg_paths["belief_decay"])
        out.append(ep)
    return out


def regret_autopsy(ep_bad: Ep.Episode, ep_ref: Ep.Episode):
    """Return a dict of regret-formula components for a (bad, ref) pair,
    exposing where the number comes from."""
    from idcoh.metrics import (budget_to_identifiability, false_lock_in,
                               closed_loop_regret)
    bt_bad = budget_to_identifiability(ep_bad)
    bt_ref = budget_to_identifiability(ep_ref)
    lock_bad = false_lock_in(ep_bad)
    lock_ref = false_lock_in(ep_ref)
    theta_dim0 = int(ep_bad.trajectory.steps[0].theta.numel())
    lock_penalty = theta_dim0 * 100.0 if (lock_bad and not lock_ref) else 0.0
    if bt_ref is None or bt_bad is None:
        if bt_ref is not None and bt_bad is None:
            base = theta_dim0 * 100.0
        else:
            base = 0.0
    else:
        base = max(0.0, float(bt_bad - bt_ref))
    regret_val = closed_loop_regret(ep_bad, ep_ref)
    return dict(
        theta_numel_at_start=theta_dim0,
        initial_class=ep_bad.trajectory.initial_class,
        final_class=ep_bad.trajectory.final_class,
        t_transition=ep_bad.trajectory.t_transition,
        bt_bad=bt_bad, bt_ref=bt_ref,
        lock_bad=lock_bad, lock_ref=lock_ref,
        lock_penalty=lock_penalty,
        base_component=base,
        total=regret_val,
    )


def main():
    cfg = C.load("configs/stage1.yaml")
    dev = torch.device("cpu"); dt = torch.float64
    forward.set_backend("analytic")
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

    print("[D1/D2] running oracle + random banks on eval seeds 100..109...")
    t0 = time.perf_counter()
    oracle_eps = run_bank("oracle", action_grid, cfg_paths, dev, dt)
    print(f"  oracle bank: {time.perf_counter()-t0:.1f}s")
    t0 = time.perf_counter()
    random_eps = run_bank("random", action_grid, cfg_paths, dev, dt)
    print(f"  random bank: {time.perf_counter()-t0:.1f}s")

    oracle_summ = [metrics.summarize(e) for e in oracle_eps]
    random_summ = [metrics.summarize(e) for e in random_eps]
    oracle_id_rate = sum(1 for s in oracle_summ if s.identified) / len(oracle_summ)
    random_id_rate = sum(1 for s in random_summ if s.identified) / len(random_summ)

    # D1: oracle regret is 0 vs itself; report bt-to-id distribution instead
    oracle_btid = [s.budget_to_id for s in oracle_summ]
    random_btid = [s.budget_to_id for s in random_summ]
    # Random vs oracle regret gives a sense of scale
    random_regrets = [metrics.closed_loop_regret(re, oe)
                      for re, oe in zip(random_eps, oracle_eps)]

    # D3 autopsy: for each random-vs-oracle pair, decompose the regret
    autopsy = [regret_autopsy(re, oe) for re, oe in zip(random_eps, oracle_eps)]

    out_dir = Path("results/phaseC0.1")
    out_dir.mkdir(parents=True, exist_ok=True)

    payload = {
        "D1_oracle": {
            "id_rate": oracle_id_rate,
            "budget_to_id": oracle_btid,
            "steps": [s.steps for s in oracle_summ],
            "budget_used": [s.budget_used for s in oracle_summ],
        },
        "D2_random": {
            "id_rate": random_id_rate,
            "budget_to_id": random_btid,
            "steps": [s.steps for s in random_summ],
            "regrets_vs_oracle": random_regrets,
        },
        "D3_autopsy": autopsy,
    }
    (out_dir / "diagnostics_a.json").write_text(json.dumps(payload, indent=2, default=str))

    # markdown report
    lines = ["# C0.1 diagnostics — Step 1 (D1..D3)", "",
             "Fast task-and-metric preconditions. No models involved.", ""]

    lines.append("## D1 — Oracle-interface ceiling on eval seeds 100..109")
    lines.append("")
    lines.append(f"- **identification rate**: {oracle_id_rate:.2f} ({int(oracle_id_rate*10)}/10)")
    lines.append(f"- budget-to-identifiability per seed: {oracle_btid}")
    lines.append(f"- steps executed per seed: {[s.steps for s in oracle_summ]}")
    if oracle_id_rate < 0.5:
        lines.append("- **VERDICT: task is broken.** Oracle-interface controller "
                     "should sit at ≥ 0.8. Below 0.5 = the episode setup or the "
                     "belief/oracle plumbing is not resolving the phenomenon.")
    else:
        lines.append(f"- verdict: oracle ceiling is workable "
                     f"({oracle_id_rate:.2f} ≥ 0.5) — task is not the failure cause.")
    lines.append("")

    lines.append("## D2 — Random-action floor on the same seeds")
    lines.append("")
    lines.append(f"- **identification rate**: {random_id_rate:.2f} "
                 f"({int(random_id_rate*10)}/10)")
    lines.append(f"- regret vs oracle (per seed): "
                 f"{[f'{r:.1f}' for r in random_regrets]}")
    lines.append(f"- unique regret values: {sorted(set(random_regrets))}")
    if abs(oracle_id_rate - random_id_rate) < 0.2:
        lines.append("- **VERDICT: oracle and random are indistinguishable** — "
                     "the task or metric is fundamentally broken. STOP before "
                     "fixing training.")
    else:
        lines.append(f"- verdict: oracle-random separation = "
                     f"{oracle_id_rate - random_id_rate:+.2f}, adequate dynamic range.")
    lines.append("")

    lines.append("## D3 — Regret-metric autopsy")
    lines.append("")
    lines.append("`closed_loop_regret(ep, ref)` components (per random-vs-oracle pair):")
    lines.append("")
    lines.append("| seed | init | t* | θdim0 | bt_ref | bt_ep | lock_ep | lock_penalty | base | total |")
    lines.append("|------|------|----|-------|--------|-------|---------|--------------|------|-------|")
    for seed, a in zip(EVAL_SEEDS, autopsy):
        lines.append(f"| {seed} | {a['initial_class'][:6]} | {a['t_transition']} | "
                     f"{a['theta_numel_at_start']} | {a['bt_ref']} | {a['bt_bad']} | "
                     f"{int(a['lock_bad'])} | {a['lock_penalty']:.0f} | "
                     f"{a['base_component']:.1f} | {a['total']:.1f} |")
    lines.append("")
    caps = [a["total"] for a in autopsy]
    theta_dims = set(a["theta_numel_at_start"] for a in autopsy)
    lines.append(f"- unique totals across pairs: {sorted(set(caps))}")
    lines.append(f"- starting theta.numel() observed: {sorted(theta_dims)}")
    lines.append("")
    lines.append("**Diagnosis of the '300 for all C0 models' saturation** — the "
                 "current formula (`metrics.py::closed_loop_regret`) returns:")
    lines.append("- If ref solved but we didn't: `theta_numel_at_start * 100 + "
                 "lock_penalty(if applicable)`.")
    lines.append("- Since every C0 model failed identification on every seed while "
                 "the oracle mostly succeeded, EVERY model landed in that branch. "
                 "That branch has NO continuous component — regret becomes a "
                 "constant per (start-class) which is why C0's regret was ~identically 300.")
    lines.append("- **Fix (F3)**: add a graded terminal component — final residual "
                 "radius rho_H — so regret has resolution even when identification "
                 "fails. Also change the failure penalty to a fixed cap (not "
                 "theta-numel-dependent) so pre-transition class doesn't confound.")
    lines.append("")

    (out_dir / "diagnostics_a.md").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines[-6:]))

    # decide gate
    task_broken = oracle_id_rate < 0.5 or abs(oracle_id_rate - random_id_rate) < 0.2
    print(f"\n[gate] oracle_id={oracle_id_rate:.2f}  random_id={random_id_rate:.2f}  "
          f"task_broken={task_broken}")
    print(f"[wrote] {out_dir / 'diagnostics_a.md'}")
    return 2 if task_broken else 0


if __name__ == "__main__":
    sys.exit(main())
