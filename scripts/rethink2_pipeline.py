"""Rethink 2 pipeline: distill a decision-aware interface head, DAgger it
on-policy, evaluate against incumbent / oracle / random under gated regret.
"""
from __future__ import annotations

import json, sys, time, random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from idcoh import (actions as A, belief as B, config as C, controller as Ctrl,
                   diagnostics as DIAG, dynamics as Dy, episode as Ep, forward,
                   latent, metrics, oracle as ORC, seminorm)
from idcoh.actions import Action
from idcoh.data import _random_action_controller
from idcoh.interface_head import InterfaceHead, encode_history
from idcoh.models.base import ACTION_DIM, encode_action, encode_y
from scripts.phase_c01 import _cfg_paths

WIT_IDX = {("core_shell_sphere", "core_shell_sphere"): 0,
           ("core_shell_sphere", "polydisperse_sphere"): 1,
           ("polydisperse_sphere", "core_shell_sphere"): 1,
           ("polydisperse_sphere", "polydisperse_sphere"): 2}


@dataclass
class StepRecord:
    actions: List[Action]
    ys: List[torch.Tensor]
    kappa_star: torch.Tensor      # [A]
    rho_star: float
    wit_idx: int
    gamma_star: float


def record_trace(seed, kind, grid, cp, dev, dt, y_dim, ctrl_proto):
    """Run one rollout; record oracle interface per step (teacher = oracle I)."""
    describe = Ep.oracle_descriptor(grid, tau_n_sigma=cp["tau_n_sigma"], min_consistent=cp["min_consistent"])
    traj = Dy.generate_trajectory(seed=seed, horizon=cp["horizon"], min_dwell=cp["min_dwell"], device=dev, dtype=dt)
    gen = torch.Generator("cpu").manual_seed(9000 + seed)
    if kind == "oracle":
        ctrl = Ctrl.KappaGreedyController(grid, cp["budget"], rho_stop=0.0, device=dev, dtype=dt)
    else:
        ctrl = _random_action_controller(grid, cp["budget"], random.Random(9000 + seed))
    bel = B.Belief.from_prior(cp["n_per_class"], gen, dev, dt, resolution=cp["resolution"],
                              rel_floor=cp["rel_floor"], noise_model=cp["noise_model"])
    recs = []
    ctrl.reset()
    hist_a, hist_y = [], []
    for t, z in enumerate(traj.steps):
        iface = ORC.compute_interface(bel, grid, tau_n_sigma=cp["tau_n_sigma"], min_consistent=cp["min_consistent"])
        s = iface.descriptor()
        gamma = seminorm.decision_margin(ctrl_proto, s)
        dec = ctrl.decide(s, ctrl.budget - ctrl.spent)
        if dec is None or dec.is_stop:
            break
        recs.append(StepRecord(actions=list(hist_a), ys=list(hist_y),
                               kappa_star=iface.kappa.detach().clone(), rho_star=float(iface.rho),
                               wit_idx=WIT_IDX[(iface.witness.model_plus, iface.witness.model_minus)],
                               gamma_star=float(gamma)))
        I = forward.intensity(z.model, z.theta[None, :], dec.action, device=dev, dtype=dt, resolution=cp["resolution"])[0]
        y = forward.add_noise(I, dec.action, gen, rel_floor=cp["rel_floor"], noise_model=cp["noise_model"])
        if cp["belief_decay"] != 1.0:
            for m in latent.MODEL_CLASSES:
                bel.chi2[m] = cp["belief_decay"] * bel.chi2[m]
        bel.update(dec.action, y)
        hist_a = hist_a + [dec.action]; hist_y = hist_y + [y]
        ctrl.commit(dec)
    return recs


def relabel_history(actions, ys, grid, cp, dev, dt, ctrl_proto):
    """DAgger: given a visited history, build the belief and read the oracle
    interface (the expert label for that on-policy state)."""
    gen = torch.Generator("cpu").manual_seed(12345)
    bel = B.Belief.from_prior(cp["n_per_class"], gen, dev, dt, resolution=cp["resolution"],
                              rel_floor=cp["rel_floor"], noise_model=cp["noise_model"])
    for a, y in zip(actions, ys):
        if cp["belief_decay"] != 1.0:
            for m in latent.MODEL_CLASSES:
                bel.chi2[m] = cp["belief_decay"] * bel.chi2[m]
        bel.update(a, y)
    iface = ORC.compute_interface(bel, grid, tau_n_sigma=cp["tau_n_sigma"], min_consistent=cp["min_consistent"])
    s = iface.descriptor()
    gamma = seminorm.decision_margin(ctrl_proto, s)
    return StepRecord(actions=list(actions), ys=list(ys), kappa_star=iface.kappa.detach().clone(),
                      rho_star=float(iface.rho), wit_idx=WIT_IDX[(iface.witness.model_plus, iface.witness.model_minus)],
                      gamma_star=float(gamma))


# ---- batched training -------------------------------------------------------

def _encode_batch(records, y_dim, h_max, dev, dt):
    B_ = len(records)
    af = torch.zeros(B_, h_max, ACTION_DIM, device=dev, dtype=dt)
    yf = torch.zeros(B_, h_max, y_dim, device=dev, dtype=dt)
    tidx = torch.zeros(B_, dtype=torch.long, device=dev)
    kap = torch.stack([r.kappa_star.to(dev, dt) for r in records])       # [B,A]
    rho = torch.tensor([r.rho_star for r in records], device=dev, dtype=dt)
    wit = torch.tensor([r.wit_idx for r in records], device=dev, dtype=torch.long)
    gam = torch.tensor([r.gamma_star for r in records], device=dev, dtype=dt)
    for k, r in enumerate(records):
        L = min(len(r.actions), h_max)          # may be 0 at t=0 (no obs yet)
        for i in range(L):
            af[k, i] = encode_action(r.actions[i], dev, dt)
            y = r.ys[i].to(dev, dt); n = min(y.numel(), y_dim); yf[k, i, :n] = encode_y(y[:n])
        tidx[k] = max(0, L - 1)                  # empty history -> read step 0 (zero input)
    return af, yf, tidx, kap, rho, wit, gam


def train_head(head, records, *, y_dim, h_max, dev, dt, n_steps=1500, batch=64, lr=1e-3,
               lam_aux=0.1, lam_margin=1.0, lam_wit=0.3, seed=0):
    """Loss = pushforward seminorm max_a|kap_hat-kap*| (margin-upweighted)
             + lam_aux*(MSE kappa + MSE rho) + lam_wit*CE(witness)."""
    gen = torch.Generator("cpu").manual_seed(seed)
    opt = torch.optim.Adam(head.parameters(), lr=lr)
    n = len(records); hist = []
    for step in range(n_steps):
        idx = torch.randint(0, n, (batch,), generator=gen).tolist()
        recs = [records[i] for i in idx]
        af, yf, tidx, kap, rho, wit, gam = _encode_batch(recs, y_dim, h_max, dev, dt)
        h = head.encode(af, yf, None)
        ht = h.gather(1, tidx.view(-1, 1, 1).expand(-1, 1, h.shape[-1])).squeeze(1)
        kap_hat = torch.nn.functional.softplus(head.kappa_head(ht))
        rho_hat = torch.nn.functional.softplus(head.rho_head(ht)).squeeze(-1)
        wlog = head.witness_head(ht)
        # normalize by kappa scale for conditioning (same rationale as coherence loss)
        scale = kap.abs().amax(dim=1, keepdim=True) + 1e-6
        pushforward = ((kap_hat - kap).abs() / scale).amax(dim=1)              # [B] ||.||_pi (relative)
        margin_w = 1.0 / (gam / (gam.mean() + 1e-6) + 0.5)                     # small-gamma steps upweighted
        push_loss = (margin_w * pushforward).mean()
        aux = ((kap_hat - kap).abs() / scale).mean() + 0.1 * ((rho_hat - rho).abs() / (rho.abs().mean() + 1e-6)).mean()
        wit_loss = torch.nn.functional.cross_entropy(wlog, wit)
        loss = lam_margin * push_loss + lam_aux * aux + lam_wit * wit_loss
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 300 == 0 or step == n_steps - 1:
            hist.append((step, float(push_loss.item()), float(aux.item()), float(wit_loss.item())))
    return hist


# ---- head-driven episode (belief-free) -------------------------------------

def run_head_episode(head, traj, ctrl, grid, cp, dev, dt, y_dim, gen, collect=False):
    """Head DECIDES belief-free (only its kappa_hat/rho_hat). A parallel scoring
    belief accumulates the head's chosen observations and provides the posterior
    mode class for outcome scoring — identical scoring to every other arm, so
    the arms differ only in HOW they pick actions, not how success is judged."""
    from idcoh.episode import _mode_class
    ctrl.reset()
    out = Ep.Episode(seed=traj.seed, trajectory=traj)
    score_bel = B.Belief.from_prior(cp["n_per_class"], gen, dev, dt, resolution=cp["resolution"],
                                    rel_floor=cp["rel_floor"], noise_model=cp["noise_model"])
    hist_a, hist_y = [], []
    visited = []
    for t, z in enumerate(traj.steps):
        af, yf, lengths = encode_history(hist_a, hist_y, y_dim, dev, dt)
        with torch.no_grad():
            s = head.descriptor(af, yf, lengths, max(0, len(hist_a) - 1))
        remaining = ctrl.budget - ctrl.spent
        dec = ctrl.decide(s, remaining)
        if dec is None:
            out.truncated_by_budget = True; break
        if dec.is_stop:
            out.stopped_by_controller = True; break
        if collect:
            visited.append((list(hist_a), list(hist_y)))
        I = forward.intensity(z.model, z.theta[None, :], dec.action, device=dev, dtype=dt, resolution=cp["resolution"])[0]
        y = forward.add_noise(I, dec.action, gen, rel_floor=cp["rel_floor"], noise_model=cp["noise_model"])
        if cp["belief_decay"] != 1.0:
            for m in latent.MODEL_CLASSES:
                score_bel.chi2[m] = cp["belief_decay"] * score_bel.chi2[m]
        score_bel.update(dec.action, y)
        hist_a = hist_a + [dec.action]; hist_y = hist_y + [y]
        out.steps.append(Ep.EpisodeStep(t=t, true_class=z.model, true_theta=z.theta.detach(),
            descriptor=s.detach(), decision=dec, y=y.detach(), remaining_budget=remaining,
            posterior_mode_class=_mode_class(score_bel)))
        ctrl.commit(dec); out.total_cost += float(dec.action.cost())
    out.final_belief_mode_class = _mode_class(score_bel)
    return (out, hist_a, hist_y, visited)


# ---- orchestrator -----------------------------------------------------------

def _oracle_incumbent_eps(seeds, grid, cp, dev, dt, describe_fn, ctrl_factory):
    eps = {}
    for s in seeds:
        traj = Dy.generate_trajectory(seed=s, horizon=cp["horizon"], min_dwell=cp["min_dwell"], device=dev, dtype=dt)
        gen = torch.Generator("cpu").manual_seed(9000 + s)
        ctrl = ctrl_factory()
        eps[s] = Ep.run_episode(traj, ctrl, describe_fn, grid, n_per_class=cp["n_per_class"], generator=gen,
                                device=dev, dtype=dt, resolution=cp["resolution"], rel_floor=cp["rel_floor"],
                                noise_model=cp["noise_model"], belief_decay=cp["belief_decay"])
    return eps


def _score(eps_dict, seeds, cp):
    B_MAX = cp["horizon"]; PEN = cp["horizon"]
    g = [metrics.identification_gated_regret(eps_dict[s], b_max=B_MAX, penalty=PEN) for s in seeds]
    idr = [float(metrics.identification_correct(eps_dict[s])) for s in seeds]
    return float(np.mean(idr)), float(np.mean(g)), g, idr


def _dec_frac(model_ep, oracle_ep, ctrl_proto):
    d = DIAG.e_over_gamma_on_episode(model_ep, oracle_ep, ctrl_proto)
    caps = [min(x, 5.0) for x in d["ratio"] if np.isfinite(x)]
    return d["decision_changed_frac"], (float(np.mean(caps)) if caps else 5.0), d["first_divergence"]


def main():
    cfg = C.load("configs/stage1.yaml")
    dev = torch.device("cpu"); dt = torch.float64
    forward.set_backend("analytic")
    y_dim = int(cfg.get_path("action.n_q", 64)); grid = A.grid_from_config(cfg, y_dim)
    cp = _cfg_paths(cfg); H = cp["horizon"]
    outp = Path("results/rethink2"); outp.mkdir(parents=True, exist_ok=True)
    ctrl_proto = Ctrl.KappaGreedyController(grid, cp["budget"], rho_stop=0.0, device=dev, dtype=dt)
    def ctrl_factory():
        return Ctrl.KappaGreedyController(grid, cp["budget"], rho_stop=0.0, device=dev, dtype=dt)

    # train/eval episode split (held-out): train seeds 200..319, eval = C0.1 banks (shifted)
    pj = json.load(open("results/phaseC0.1/population_c01.json"))
    primary = pj["banks"]["primary"]; full = pj["banks"]["full"]
    TRAIN_SEEDS = list(range(200, 200 + 120))     # disjoint from eval banks (0..29+100000)
    eval_primary = [s + 100000 for s in primary]; eval_full = [s + 100000 for s in full]

    # ---- data gen (behavior mixture) ----
    print("[R2] recording oracle+random traces...")
    t0 = time.perf_counter()
    records = []
    for i, s in enumerate(TRAIN_SEEDS):
        kind = "random" if i % 2 == 0 else "oracle"
        records += record_trace(s, kind, grid, cp, dev, dt, y_dim, ctrl_proto)
    print(f"[R2] {len(records)} step-records from {len(TRAIN_SEEDS)} eps in {time.perf_counter()-t0:.0f}s")

    # ---- train head (BC) ----
    print("[R2] training head (behavior cloning)...")
    head = InterfaceHead(y_dim, len(grid), hidden=96).to(dt)
    hist = train_head(head, records, y_dim=y_dim, h_max=H, dev=dev, dt=dt, n_steps=1500, seed=0)
    print(f"[R2] BC push/aux/wit history: {[(s, round(a,3), round(b,3), round(c,3)) for s,a,b,c in hist]}")

    # ---- eval BC head (pre-DAgger) on held-out primary ----
    def eval_head(hd, seeds, oracle_eps):
        eps = {}
        decs, egs = [], []
        for s in seeds:
            traj = Dy.generate_trajectory(seed=s, horizon=H, min_dwell=cp["min_dwell"], device=dev, dtype=dt)
            gen = torch.Generator("cpu").manual_seed(9000 + s)
            ep, _, _, _ = run_head_episode(hd, traj, ctrl_factory(), grid, cp, dev, dt, y_dim, gen)
            eps[s] = ep
            df, eg, _ = _dec_frac(ep, oracle_eps[s], ctrl_proto)
            decs.append(df); egs.append(eg)
        idr, gr, graw, idraw = _score(eps, seeds, cp)
        return dict(id=idr, gated=gr, dec_frac=float(np.mean(decs)), eg=float(np.mean(egs)),
                    eps=eps, gated_raw=graw, id_raw=idraw)

    oracle_desc = Ep.oracle_descriptor(grid, tau_n_sigma=cp["tau_n_sigma"], min_consistent=cp["min_consistent"])
    print("[R2] caching oracle eval rollouts...")
    oracle_eps_p = _oracle_incumbent_eps(eval_primary, grid, cp, dev, dt, oracle_desc, ctrl_factory)
    oracle_eps_f = _oracle_incumbent_eps(eval_full, grid, cp, dev, dt, oracle_desc, ctrl_factory)

    bc_p = eval_head(head, eval_primary, oracle_eps_p)
    print(f"[R2] BC head (held-out primary): id={bc_p['id']:.2f} gated={bc_p['gated']:.1f} dec={bc_p['dec_frac']:.3f}")

    # ---- DAgger round: roll out head on-policy, relabel visited states ----
    print("[R2] DAgger round: collecting + relabeling on-policy states...")
    t0 = time.perf_counter()
    dagger = []
    for s in TRAIN_SEEDS[::2]:   # half the seeds for DAgger collection
        traj = Dy.generate_trajectory(seed=s, horizon=H, min_dwell=cp["min_dwell"], device=dev, dtype=dt)
        gen = torch.Generator("cpu").manual_seed(4321 + s)
        _, _, _, visited = run_head_episode(head, traj, ctrl_factory(), grid, cp, dev, dt, y_dim, gen, collect=True)
        for (ha, hy) in visited:
            dagger.append(relabel_history(ha, hy, grid, cp, dev, dt, ctrl_proto))
    print(f"[R2] {len(dagger)} DAgger records in {time.perf_counter()-t0:.0f}s; retraining on BC+DAgger...")
    records2 = records + dagger
    head2 = InterfaceHead(y_dim, len(grid), hidden=96).to(dt)
    train_head(head2, records2, y_dim=y_dim, h_max=H, dev=dev, dt=dt, n_steps=2000, seed=0)

    # ---- final eval: head2 vs incumbent vs oracle vs random, both banks ----
    print("[R2] final evaluation on both banks...")
    # incumbent = best C0.1 model's I[b_hat]: reuse its eval from population json (id) — but we
    # need gated regret + dec_frac, so re-run the incumbent (npe/large/s2) here.
    from scripts.phase_c0 import build_model, _promote_dtype
    inc = build_model("npe", "large", 2, y_dim, torch.device("cpu"), torch.float32)
    inc.load_state_dict(torch.load("results/phaseC0.1/checkpoints/npe_large_s2.pt", map_location="cpu", weights_only=True))
    inc.temperature.data.fill_(1.0); inc64 = _promote_dtype(inc, dt)
    from idcoh.model_belief import ModelBelief
    def incumbent_desc(b_):
        return ORC.compute_interface(b_, grid, tau_n_sigma=cp["tau_n_sigma"], min_consistent=cp["min_consistent"]).descriptor()
    def run_incumbent(seeds, oracle_eps):
        eps = {}; decs = []
        for s in seeds:
            traj = Dy.generate_trajectory(seed=s, horizon=H, min_dwell=cp["min_dwell"], device=dev, dtype=dt)
            gen = torch.Generator("cpu").manual_seed(9000 + s)
            bel = ModelBelief.from_prior_with_model(cp["n_per_class"], gen, dev, dt, inc64, y_dim)
            from scripts.phase_c0 import _run_episode_with_belief
            ep = _run_episode_with_belief(bel, traj, ctrl_factory(), incumbent_desc, grid, gen, dev, dt, cp, y_dim)
            eps[s] = ep
            df, eg, _ = _dec_frac(ep, oracle_eps[s], ctrl_proto); decs.append(df)
        idr, gr, graw, idraw = _score(eps, seeds, cp)
        return dict(id=idr, gated=gr, dec_frac=float(np.mean(decs)), gated_raw=graw, id_raw=idraw)

    def run_random(seeds):
        eps = {}
        for s in seeds:
            traj = Dy.generate_trajectory(seed=s, horizon=H, min_dwell=cp["min_dwell"], device=dev, dtype=dt)
            gen = torch.Generator("cpu").manual_seed(9000 + s)
            ctrl = _random_action_controller(grid, cp["budget"], random.Random(9000 + s))
            eps[s] = Ep.run_episode(traj, ctrl, oracle_desc, grid, n_per_class=cp["n_per_class"], generator=gen,
                                    device=dev, dtype=dt, resolution=cp["resolution"], rel_floor=cp["rel_floor"],
                                    noise_model=cp["noise_model"], belief_decay=cp["belief_decay"])
        idr, gr, graw, idraw = _score(eps, seeds, cp)
        return dict(id=idr, gated=gr, gated_raw=graw, id_raw=idraw)

    res = {"banks": {}, "bc_primary": {k: bc_p[k] for k in ("id","gated","dec_frac","eg")}}
    for bank, seeds, oeps in (("primary", eval_primary, oracle_eps_p), ("full", eval_full, oracle_eps_f)):
        head_r = eval_head(head2, seeds, oeps)
        inc_r = run_incumbent(seeds, oeps)
        orc_idr, orc_gr, orc_graw, _ = _score(oeps, seeds, cp)
        rnd_r = run_random(seeds)
        # gap-closed vs (population->oracle). population id ~ mean C0.1 raw; use incumbent-arm's
        # own arm as the model baseline is not "population" -> use incumbent as the incumbent, and
        # population anchor from anchor_numbers.
        anchor = json.load(open("results/phaseC0.1/anchor_numbers.json"))
        pop_id = anchor[f"pop_{bank}"]["id_mean"]
        gap_id = (head_r["id"] - pop_id) / max(1e-9, orc_idr - pop_id)
        # paired gated-regret gap: per-episode head vs oracle vs population(incumbent proxy)
        res["banks"][bank] = dict(
            head=dict(id=head_r["id"], gated=head_r["gated"], dec_frac=head_r["dec_frac"], eg=head_r["eg"]),
            incumbent=dict(id=inc_r["id"], gated=inc_r["gated"], dec_frac=inc_r["dec_frac"]),
            oracle=dict(id=orc_idr, gated=orc_gr), random=dict(id=rnd_r["id"], gated=rnd_r["gated"]),
            pop_id=pop_id, gap_id_closed=gap_id,
            head_gated_raw=head_r["gated_raw"], oracle_gated_raw=orc_graw, inc_gated_raw=inc_r["gated_raw"])
        print(f"[R2] {bank}: head id={head_r['id']:.2f} gated={head_r['gated']:.1f} dec={head_r['dec_frac']:.3f} "
              f"| inc id={inc_r['id']:.2f} gated={inc_r['gated']:.1f} dec={inc_r['dec_frac']:.3f} "
              f"| oracle id={orc_idr:.2f} | rand id={rnd_r['id']:.2f} | gap_id_closed={gap_id:+.2f}")

    (outp / "results.json").write_text(json.dumps(res, indent=2, default=str))
    _verdict_report(res, cp, outp)


def _paired(dh, do, dp):  # head, oracle, pop-proxy per-episode gated regret
    return None


def _verdict_report(res, cp, outp):
    import numpy as np
    def gap_close_regret(bank):
        b = res["banks"][bank]
        head = np.array(b["head_gated_raw"]); orc = np.array(b["oracle_gated_raw"]); inc = np.array(b["inc_gated_raw"])
        # population proxy = incumbent (best C0.1). gap = inc - oracle; closed = (inc-head)/(inc-oracle)
        denom = inc.mean() - orc.mean()
        closed = (inc.mean() - head.mean()) / denom if abs(denom) > 1e-6 else 0.0
        # paired bootstrap CI on per-episode (inc-head)
        d = inc - head; rng = np.random.default_rng(0)
        bs = [rng.choice(d, len(d), replace=True).mean() for _ in range(2000)]
        return closed, float(d.mean()), float(np.quantile(bs, .025)), float(np.quantile(bs, .975))
    lines = ["# Rethink 2 — distilled interface head: REPORT", ""]
    verdict_bank = {}
    for bank in ("primary", "full"):
        b = res["banks"][bank]
        gc_r, dmean, lo, hi = gap_close_regret(bank)
        gc_id = b["gap_id_closed"]
        head_better = b["head"]["dec_frac"] < b["incumbent"]["dec_frac"]
        verdict_bank[bank] = dict(gc_id=gc_id, gc_regret=gc_r, ci_lo=lo, ci_hi=hi,
                                  dec_below_inc=head_better)
        lines += [f"## {bank} bank", "",
                  f"| arm | id | gated regret | dec-frac |",
                  f"|---|---|---|---|",
                  f"| head (Φ_head) | {b['head']['id']:.2f} | {b['head']['gated']:.1f} | {b['head']['dec_frac']:.3f} |",
                  f"| incumbent I[b̂] | {b['incumbent']['id']:.2f} | {b['incumbent']['gated']:.1f} | {b['incumbent']['dec_frac']:.3f} |",
                  f"| oracle (ceiling) | {b['oracle']['id']:.2f} | {b['oracle']['gated']:.1f} | 0.000 |",
                  f"| random (floor) | {b['random']['id']:.2f} | {b['random']['gated']:.1f} | — |",
                  "",
                  f"- id-gap closed (pop→oracle): **{gc_id:+.2f}** (target >= 0.50)",
                  f"- gated-regret gap closed (vs incumbent→oracle): **{gc_r:+.2f}**, "
                  f"paired Δ(inc−head) {dmean:+.1f} [{lo:+.1f}, {hi:+.1f}] (CI excludes 0 = {lo>0})",
                  f"- dec-frac below incumbent: {head_better} "
                  f"({b['head']['dec_frac']:.3f} vs {b['incumbent']['dec_frac']:.3f})", ""]
    both = all(verdict_bank[b]["gc_id"] >= 0.5 and verdict_bank[b]["gc_regret"] >= 0.5
               and verdict_bank[b]["ci_lo"] > 0 and verdict_bank[b]["dec_below_inc"] for b in ("primary","full"))
    one = any(verdict_bank[b]["gc_id"] >= 0.5 and verdict_bank[b]["ci_lo"] > 0 for b in ("primary","full"))
    partial = any(0.2 <= verdict_bank[b]["gc_id"] < 0.5 for b in ("primary","full"))
    verdict = "PASS" if both else ("AMBIGUOUS" if (one or partial) else "FAIL")
    lines = lines[:2] + [f"## Verdict: **{verdict}**", "",
        "PASS requires >=50% of both id and gated-regret gap closed on BOTH banks, "
        "held-out, dec-frac below incumbent.", ""] + lines[2:]
    (outp / "REPORT.md").write_text("\n".join(lines) + "\n")
    print(f"[R2] verdict={verdict}")


if __name__ == "__main__":
    main()
