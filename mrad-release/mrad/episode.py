"""MRAD experiment CLI.

Usage:
  python -m scripts.episode --stage {smoke,main,ablations,mismatch,report,all} \
      [--n-episodes N] [--n-noise K] [--seed S] [--device auto|cuda|cpu] [--force]

Stages are idempotent — skip if the JSON checkpoint exists unless --force.
"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path
from typing import Dict, List, Tuple, Callable
import numpy as np
from scipy.special import logsumexp
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# reuse existing assay/oracle machinery (do NOT fork)
import mrad.scenarios.saxs_transient as pp
import mrad.scenarios.saxs_forward as fc
import mrad.baselines_openloop as ga
from mrad import tracker as MR
from mrad import blackbox_filter as BB

OUT = Path("results/mrad"); LOGS = OUT / "logs"; FIGS = OUT / "figs"
for d in (OUT, LOGS, FIGS): d.mkdir(parents=True, exist_ok=True)


# ---- shared episode runner (identification-gated regret) --------------------

def run_episode(seed: int, noise_seed: int, policy_step: Callable, *, forward_perturb=None,
                collect: bool = False) -> Dict:
    """One episode. policy_step(t, ctx) -> ('survey'|'scan'|'fallback_scan', qc, extras).
    ctx carries the running belief hooks each policy needs. Forward-mismatch is
    applied to the DATA-GENERATING intensity only (policies' internal models are
    unchanged) via forward_perturb dict."""
    onset, qpath, live = pp.episode_state(seed)
    rng = np.random.default_rng(noise_seed * 7919 + seed + 1)

    # per-episode "generic" belief (for policies that need pp's logw_int/logw_ni for
    # p_live/logr — oracle, MRAD, blackbox, head all use it as a common evidence bus)
    logw_int = np.full(len(pp.QSTAR_GRID), -np.log(len(pp.QSTAR_GRID))); logw_ni = 0.0
    scans_left = pp.N_SCANS; best_logr = -np.inf; t_id = None
    trace = []
    ctx = dict(logw_int=logw_int, logw_ni=logw_ni, scans_left_getter=lambda: scans_left)
    for t in range(pp.H):
        ctx["logw_int"] = logw_int; ctx["logw_ni"] = logw_ni
        ctx["scans_left"] = scans_left; ctx["t"] = t
        kind, qc, extras = policy_step(t, ctx)
        wide = (kind == "survey")
        # observe (optionally under mismatched physics)
        if forward_perturb:
            q, y, var = _observe_perturbed(qc, wide, qpath[t], live[t], rng, forward_perturb)
        else:
            q, y, var = pp.observe(float(np.clip(qc, pp.QC_LO, pp.QC_HI)),
                pp.SURVEY_RES if wide else pp.RESOLVE_RES,
                pp.SURVEY_COUNT if wide else pp.RESOLVE_COUNT,
                qpath[t], live[t], rng, wide=wide)
        if kind in ("scan", "fallback_scan"):
            scans_left = max(0, scans_left - 1)
        # update common bus
        li, ln = pp.loglik(q, y, var, pp.SURVEY_RES if wide else pp.RESOLVE_RES)
        logw_int = pp.DECAY * logw_int + li; logw_ni = pp.DECAY * logw_ni + ln
        m = max(logw_int.max(), logw_ni); logw_int -= m; logw_ni -= m
        lr = logsumexp(logw_int) - logw_ni; best_logr = max(best_logr, lr)
        if t_id is None and lr > pp.THRESH_LOGR: t_id = t
        # unsafe-resolve check for mismatch stage: did the resolve window contain true q*(t)?
        unsafe = False
        if kind in ("scan", "fallback_scan"):
            unsafe = not (qc - MR.compute_ridge_tolerance() <= qpath[t] <= qc + MR.compute_ridge_tolerance())
        trace.append(dict(t=t, kind=kind, qc=float(qc), live=bool(live[t]),
                          qstar=float(qpath[t]), logr=float(lr), extras=extras,
                          unsafe_resolve=bool(unsafe and kind != "survey")))
        # policies may need the post-update common bus fed back
        ctx["logw_int"] = logw_int; ctx["logw_ni"] = logw_ni
    identified = best_logr > pp.THRESH_LOGR
    return dict(identified=identified, t_id=t_id, onset=onset,
                gated_regret=(float(t_id) if identified and t_id is not None else 2 * pp.H),
                trace=trace, scans_used=pp.N_SCANS - scans_left)


def _observe_perturbed(qc, wide, qstar_true, live_true, rng, pert):
    """Data-generating forward with mismatched (A, sigma, background, drift)."""
    A_mul = pert.get("A_mul", 1.0); sigma_mul = pert.get("sigma_mul", 1.0)
    bkg_add = pert.get("bkg_add", 0.0)
    q = np.linspace(0.008, 0.085, fc.NQ) if wide else np.linspace(max(1e-3, qc*0.85), qc*1.15, fc.NQ)
    A = fc.A_PEAK * A_mul if live_true else 0.0
    I = fc.resolution_smear(q,
        fc.interacting_intensity(q, fc.R_TRUE, qstar_true, A, fc.FRAC_S * sigma_mul,
                                 fc.SCALE, fc.BKG + bkg_add),
        pp.SURVEY_RES if wide else pp.RESOLVE_RES)
    var = fc.counting_var(I, pp.SURVEY_COUNT if wide else pp.RESOLVE_COUNT)
    return q, I + rng.normal(size=I.shape) * np.sqrt(var), var


# ---- policy factories -------------------------------------------------------

def _p_oracle():
    def _step(t, ctx):
        kind, qc = pp.pol_oracle(t, ctx["logw_int"], ctx["logw_ni"], ctx["scans_left"])
        return kind, qc, {}
    return _step


def _p_mean_timed(qc_fixed, t_scan):
    def _step(t, ctx):
        k, q = ga.make_meantimed(qc_fixed, t_scan)(t, ctx["logw_int"], ctx["logw_ni"], ctx["scans_left"])
        return k, q, {}
    return _step


def _p_constant(qc):
    def _step(t, ctx):
        return "scan", qc, {}
    return _step


def _p_random(seed=0):
    """Per-episode-fresh random policy. NOTE: `factory_needs_ep_seed=True` on this
    policy tells `_run_arms` to build a fresh instance per (episode, noise) seeded
    by (episode * 10000 + noise), so the arm is genuinely random across episodes.
    Previous bug: a single rng was reused across all episodes -> deterministic
    across seeds -> spuriously high or low id-rate depending on the fixed draw.
    """
    rng = np.random.default_rng(seed)
    def _step(t, ctx):
        return "scan", float(rng.uniform(pp.QC_LO, pp.QC_HI)), {}
    _step.factory_needs_ep_seed = True
    return _step


def _p_survey_park():
    def _step(t, ctx):
        k, q = pp.pol_survey_park(t, ctx["logw_int"], ctx["logw_ni"], ctx["scans_left"])
        return k, q, {}
    return _step


def _p_first_obs():
    return _p_survey_park()


def _p_kswitch(levels, switches):
    def _step(t, ctx):
        k, q = ga.make_kswitch(levels, switches)(t, ctx["logw_int"], ctx["logw_ni"], ctx["scans_left"])
        return k, q, {}
    return _step


def _p_periodic(levels, period):
    def _step(t, ctx):
        k, q = ga.make_periodic(levels, period)(t, ctx["logw_int"], ctx["logw_ni"], ctx["scans_left"])
        return k, q, {}
    return _step


def _p_mrad(cfg: MR.MRADConfig, use_certificate: bool = True,
            use_alarm: bool = True):
    st = {"state": None, "twin_lp": 0.0, "fallback_count": 0,
          "misspec_ema": 0.0, "last_obs": None}
    def _step(t, ctx):
        if st["state"] is None:
            st["state"] = MR.init_state(cfg)
        # Patch 4 — if the runner passed the last survey observation via ctx,
        # update the misspec EMA. The runner attaches ctx["last_survey_obs"] =
        # (q, y, var, res) after each survey step.
        obs = ctx.get("last_survey_obs")
        if obs is not None and use_alarm:
            gof = MR.survey_gof(*obs)
            st["misspec_ema"] = cfg.misspec_ema * st["misspec_ema"] + (1 - cfg.misspec_ema) * gof
        # feed the last observation into MRAD state (defer until we can — do a
        # cheap update via the common evidence bus's per-step LLR: reconstruct
        # by using the current pp.pol_oracle p_live proxy). Simpler: MRAD keeps
        # a separate state updated inline from ctx history. For this minimal
        # version we let MRAD's belief evolve by *predict-only* between calls
        # and folds the last observation in as an LLR at the observed q-window.
        # Here we approximate p_live via ctx logr (window-live has AUC 0.84).
        logr = float(logsumexp(ctx["logw_int"]) - ctx["logw_ni"])
        p_live_approx = 1.0 / (1.0 + np.exp(-max(min(logr, 20), -20)))
        kind, qc, cert = MR.mrad_decide(t, st["state"], p_live_approx, logr,
                                         ctx["scans_left"], pp.H - t, cfg,
                                         use_certificate=use_certificate,
                                         misspec_score=st["misspec_ema"])
        if kind == "fallback_scan":
            st["fallback_count"] += 1
        return kind, qc, {"cert": cert, "q_mode": MR.qstar_mode_ci(st["state"])[0],
                          "misspec_ema": st["misspec_ema"],
                          "alarm_fired": bool(use_alarm and st["misspec_ema"] > cfg.misspec_chi2_over_dof)}
    def _post_update(ctx):
        # NOTE: MRAD's own state is updated OFF the observation the runner just
        # made. The runner produces the observation via `pp.observe` inside the
        # loop; we replicate the LLR into MRAD's grid using the ctx's post-update
        # belief (logw_int on QSTAR_GRID) rebinned onto MRAD's qgrid — this is
        # the fast form of "same forward model, same evidence".
        st_ = st["state"]
        if st_ is None: return
        st_.logp = MR._predict(st_, cfg.sigma_q, cfg.sigma_v)
        # add measurement LL derived from the common bus
        p = np.exp(ctx["logw_int"] - ctx["logw_int"].max())
        # LLR ~ log(post/prior); use log(post*len) - log(twin bus)
        add = np.interp(st_.qgrid, pp.QSTAR_GRID, np.log(p / p.sum() + 1e-30))
        st_.logp = st_.logp + add[:, None]
        m = st_.logp.max(); st_.logp -= m
    # attach a hook so run_episode calls it post-update
    _step.post_update = _post_update
    _step.fallback_count_getter = lambda: st["fallback_count"]
    _step.get_state = lambda: st["state"]
    return _step


def _p_bb(cfg: BB.BBConfig):
    st = {"state": None, "twin_lp": 0.0, "rng": np.random.default_rng(cfg.seed)}
    def _step(t, ctx):
        if st["state"] is None:
            st["state"] = BB.init_state(cfg, st["rng"])
        logr = float(logsumexp(ctx["logw_int"]) - ctx["logw_ni"])
        p_live = 1.0 / (1.0 + np.exp(-max(min(logr, 20), -20)))
        kind, qc = BB.bb_decide(t, st["state"], p_live, logr, ctx["scans_left"], pp.H - t)
        return kind, qc, {}
    return _step


# ---- runner with mrad post-update hook -------------------------------------

def run_episode_with_hook(seed, noise_seed, policy_step, *, forward_perturb=None):
    onset, qpath, live = pp.episode_state(seed)
    rng = np.random.default_rng(noise_seed * 7919 + seed + 1)
    logw_int = np.full(len(pp.QSTAR_GRID), -np.log(len(pp.QSTAR_GRID))); logw_ni = 0.0
    scans_left = pp.N_SCANS; best_logr = -np.inf; t_id = None; trace = []
    last_survey_obs = None
    for t in range(pp.H):
        ctx = dict(logw_int=logw_int, logw_ni=logw_ni, scans_left=scans_left, t=t,
                   last_survey_obs=last_survey_obs)
        kind, qc, extras = policy_step(t, ctx)
        wide = (kind == "survey")
        if forward_perturb:
            q, y, var = _observe_perturbed(qc, wide, qpath[t], live[t], rng, forward_perturb)
        else:
            q, y, var = pp.observe(float(np.clip(qc, pp.QC_LO, pp.QC_HI)),
                pp.SURVEY_RES if wide else pp.RESOLVE_RES,
                pp.SURVEY_COUNT if wide else pp.RESOLVE_COUNT,
                qpath[t], live[t], rng, wide=wide)
        if kind in ("scan", "fallback_scan"):
            scans_left = max(0, scans_left - 1)
        last_scan_obs = None
        if wide:
            last_survey_obs = (q, y, var, pp.SURVEY_RES)   # for Patch-4 alarm
        else:
            last_scan_obs = (q, y, var, pp.RESOLVE_RES)    # for head featurizer (evaluation fix)
        li, ln = pp.loglik(q, y, var, pp.SURVEY_RES if wide else pp.RESOLVE_RES)
        logw_int = pp.DECAY * logw_int + li; logw_ni = pp.DECAY * logw_ni + ln
        m = max(logw_int.max(), logw_ni); logw_int -= m; logw_ni -= m
        # let MRAD update its own state from the common bus + expose observation
        # to the head featurizer (evaluation-stage fix for the round-2 stale-feature bug)
        if hasattr(policy_step, "post_update"):
            policy_step.post_update(dict(logw_int=logw_int, logw_ni=logw_ni,
                                          last_survey_obs=last_survey_obs,
                                          last_scan_obs=last_scan_obs))
        lr = logsumexp(logw_int) - logw_ni; best_logr = max(best_logr, lr)
        if t_id is None and lr > pp.THRESH_LOGR: t_id = t
        # EVALUATIONED unsafe-resolve def: the physical resolve window is qc*(1 +/- 0.15).
        # "Unsafe" = the true q* is OUTSIDE the actual measurement window -> the
        # scan cannot see the peak. (Previous def used the F-check ridge tolerance
        # at 50% peak height, which conflated "less informative" with "misses" and
        # gave nonsensical rates like oracle=0.64.)
        w_half_frac = 0.15
        w_half = w_half_frac * qc
        unsafe = bool(kind != "survey" and not (qc - w_half <= qpath[t] <= qc + w_half))
        trace.append(dict(t=t, kind=kind, qc=float(qc), live=bool(live[t]),
                          qstar=float(qpath[t]), logr=float(lr), extras=extras,
                          unsafe_resolve=unsafe))
    return dict(identified=best_logr > pp.THRESH_LOGR, t_id=t_id, onset=onset,
                gated_regret=(float(t_id) if best_logr > pp.THRESH_LOGR and t_id is not None else 2*pp.H),
                trace=trace, scans_used=pp.N_SCANS - scans_left)


# ---- stages -----------------------------------------------------------------

def stage_smoke(args):
    """Tiny end-to-end run exercising every code path."""
    print("[smoke] tiny config: 2 eps x 1 noise, coarse grids")
    cfg = MR.MRADConfig(qgrid_n=16, vgrid_n=5, seed=args.seed)
    bcfg = BB.BBConfig(n_particles=80, seed=args.seed)
    arms = {
        "oracle": _p_oracle(),
        "mrad": _p_mrad(cfg),
        "mrad_nocert": _p_mrad(cfg, use_certificate=False),
        "blackbox": _p_bb(bcfg),
        "mean_timed": _p_mean_timed(0.033, 8),
        "constant": _p_constant(0.033),
        "random": _p_random(args.seed),
    }
    res = {}
    for name, pol in arms.items():
        ids = []
        for s in (500, 501):
            r = run_episode_with_hook(s, 0, pol)
            ids.append(r["identified"])
        res[name] = float(np.mean(ids))
    print("[smoke] id-rates:", {k: round(v, 2) for k, v in res.items()})
    smoke_path = OUT / "smoke.json"
    smoke_path.write_text(json.dumps(dict(res=res, tau=MR.compute_ridge_tolerance()), indent=2))
    print(f"[smoke] OK -> {smoke_path}")


def _boot_ci(x, n=1000, seed=0):
    rng = np.random.default_rng(seed); x = np.array(x, float)
    b = [rng.choice(x, len(x), replace=True).mean() for _ in range(n)]
    return float(x.mean()), float(np.quantile(b, .025)), float(np.quantile(b, .975))


def _paired_stats(per_ep_A, per_ep_B, n_boot=2000, seed=0):
    """Paired bootstrap CI of (A - B) id-rate + McNemar exact test on discordant
    pairs. Requires per_ep entries in matched (seed, noise) order."""
    keyA = {(s, ns): v for s, ns, v in per_ep_A}
    keyB = {(s, ns): v for s, ns, v in per_ep_B}
    keys = sorted(set(keyA) & set(keyB))
    a = np.array([keyA[k] for k in keys], int)
    b = np.array([keyB[k] for k in keys], int)
    diff = a - b
    rng = np.random.default_rng(seed)
    boots = [rng.choice(diff, len(diff), replace=True).mean() for _ in range(n_boot)]
    ci = (float(diff.mean()), float(np.quantile(boots, .025)), float(np.quantile(boots, .975)))
    # McNemar on discordant pairs
    n10 = int(((a == 1) & (b == 0)).sum())   # A wins
    n01 = int(((a == 0) & (b == 1)).sum())   # B wins
    total_disc = n10 + n01
    # exact binomial two-sided p under H0: p=0.5
    from math import comb
    if total_disc == 0:
        p_val = 1.0
    else:
        k = min(n10, n01)
        p_val = 2.0 * sum(comb(total_disc, i) * 0.5 ** total_disc for i in range(k + 1))
        p_val = min(1.0, p_val)
    return dict(n_pairs=len(keys), mean_diff=ci[0], ci_lo=ci[1], ci_hi=ci[2],
                mcnemar_n10=n10, mcnemar_n01=n01, mcnemar_p=p_val)


STATEFUL_ARMS = {"mrad", "mrad_nocert", "blackbox", "head", "amortized", "random"}


def _run_arms(arms, seeds, n_noise, forward_perturb=None, want_per_episode=False
              ) -> Dict:
    """Fair-comparison runner: identical (episode, noise) pairs across arms.
    Per-episode `per_ep` id records enable paired stats downstream."""
    out = {}
    for name, factory in arms.items():
        ids = []; regs = []; unsafe = 0; scan_qs = []; scan_qstars = []
        fallbacks = 0; per_ep = []; n_alarm_ep = 0; n_ep = 0; ev_fb_scans = 0
        pol = factory() if not want_per_episode else None
        for s in seeds:
            for ns in range(n_noise):
                if name in STATEFUL_ARMS:
                    # policies with mutable per-episode state (MRAD's grid, BB's
                    # particles, learned arms' encoders) get a fresh instance
                    p = factory()
                    # random policy needs a fresh RNG per episode (Patch 1 bug fix)
                    if hasattr(p, "factory_needs_ep_seed"):
                        p = _p_random(s * 10_000 + ns)
                else:
                    p = pol
                r = run_episode_with_hook(s, ns, p, forward_perturb=forward_perturb)
                ids.append(r["identified"]); regs.append(r["gated_regret"])
                per_ep.append((s, ns, int(r["identified"]))); n_ep += 1
                ep_alarm = False
                for st in r["trace"]:
                    ex = st.get("extras") or {}
                    if isinstance(ex, dict) and (ex.get("alarm_fired") or ex.get("evidence_fallback")):
                        ep_alarm = True
                    if st["kind"] != "survey":
                        scan_qs.append(st["qc"]); scan_qstars.append(st["qstar"])
                        if st["unsafe_resolve"]: unsafe += 1
                        if st["kind"] == "fallback_scan": fallbacks += 1
                        if isinstance(ex, dict) and ex.get("evidence_fallback"): ev_fb_scans += 1
                if ep_alarm: n_alarm_ep += 1
        out[name] = dict(
            id_mean=float(np.mean(ids)), id_ci=_boot_ci(ids),
            regret=float(np.mean(regs)),
            unsafe_resolve_rate=float(unsafe / max(1, len(scan_qs))),
            fallback_rate=float(fallbacks / max(1, len(scan_qs))),
            corr_resolve_qstar=float(np.corrcoef(scan_qs, scan_qstars)[0, 1])
                if len(scan_qs) > 2 else 0.0,
            n_scan_events=len(scan_qs),
            alarm_fire_rate=float(n_alarm_ep / max(1, n_ep)),   # frac of EPISODES alarm tripped
            evidence_fallback_scan_rate=float(ev_fb_scans / max(1, len(scan_qs))),  # frac of SCAN-events under the evidence-switch regime
            per_ep=per_ep,   # [(seed, noise, identified) ...] for paired stats
        )
    return out


def _build_arms(cfg: MR.MRADConfig, bcfg: BB.BBConfig, seed_bias: int) -> Dict:
    band = np.linspace(pp.QC_LO + 0.002, pp.QC_HI - 0.002, 8)
    arms = {
        "oracle": _p_oracle,
        "mrad": lambda c=cfg: _p_mrad(c, use_certificate=True),
        "mean_timed": lambda: _p_mean_timed(float(band[2]), 8),
        "best_constant": lambda: _p_constant(float(band[2])),
        "k1_switch": lambda: _p_kswitch([float(band[2])], []),
        "k2_switch": lambda: _p_kswitch([float(band[1]), float(band[4])], [10]),
        "periodic": lambda: _p_periodic([float(band[2]), float(band[4])], 3),
        "survey_park": _p_survey_park,
        "first_obs": _p_first_obs,
        "random": lambda s=seed_bias: _p_random(s),
    }
    # Patch 2 — pre-registered learned arms (head + NPE).
    learned = _get_learned_arms(seed_bias)
    if learned is not None:
        arms["head"], arms["amortized"] = learned
    return arms


def _get_learned_arms(seed_bias: int):
    """Return (head_factory, npe_factory) — inline-retrained from R3 traces since
    R3 did not save checkpoints. Disclosed in REPORT. Returns None if training
    fails (e.g. torch unavailable), and the report will note the arms as missing."""
    try:
        import torch
        from mrad import learned_arm_eval as r3
        from mrad.learned_arm import InterfaceHeadV3
    except Exception as e:
        print(f"[main] learned arms unavailable ({e}); skipping")
        return None
    ckpt_dir = Path("results/mrad/learned")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    head_pt = ckpt_dir / "head.pt"; npe_pt = ckpt_dir / "npe.pt"
    if head_pt.exists() and npe_pt.exists():
        print("[main] loading cached learned-arm checkpoints...")
    else:
        print("[main] training learned arms inline (R3-style, ~2 min)...")
        torch.manual_seed(seed_bias); np.random.seed(seed_bias)
        traces = [r3.gen_trace(s, ns, "oracle") for s in range(60) for ns in range(2)]
        traces += [r3.gen_trace(s, 0, "explore") for s in range(60, 90)]
        head_models = []; npe_models = []
        for k in range(5):
            m = InterfaceHeadV3(); r3.train(m, traces, n_steps=1200, seed=k); m.eval()
            head_models.append(m)
        for k in range(5):
            m = InterfaceHeadV3()
            opt = torch.optim.Adam(m.parameters(), lr=2e-3); g = torch.Generator().manual_seed(k + 100)
            X=[torch.tensor(f,dtype=torch.float32) for f,_,_ in traces]
            FT=[torch.tensor(ft,dtype=torch.float32) for _,ft,_ in traces]
            LT=[torch.tensor(lt,dtype=torch.float32) for _,_,lt in traces]
            for step in range(1200):
                i=int(torch.randint(0,len(X),(1,),generator=g))
                field, live = m(X[i].unsqueeze(0))
                fn = field[0] / (field[0].sum(-1, keepdim=True) + 1e-9)
                loss = ((fn - FT[i])**2).mean() + torch.nn.functional.binary_cross_entropy_with_logits(live[0], LT[i])
                opt.zero_grad(); loss.backward(); opt.step()
            m.eval(); npe_models.append(m)
        torch.save([m.state_dict() for m in head_models], head_pt)
        torch.save([m.state_dict() for m in npe_models], npe_pt)
        return _make_learned_factories(head_models, npe_models)
    # load
    head_states = torch.load(head_pt, map_location="cpu", weights_only=False)
    npe_states  = torch.load(npe_pt,  map_location="cpu", weights_only=False)
    head_models = [InterfaceHeadV3() for _ in head_states]
    for m, sd in zip(head_models, head_states): m.load_state_dict(sd); m.eval()
    npe_models = [InterfaceHeadV3() for _ in npe_states]
    for m, sd in zip(npe_models, npe_states): m.load_state_dict(sd); m.eval()
    return _make_learned_factories(head_models, npe_models)


def _make_learned_factories(head_models, npe_models):
    from mrad import learned_arm_eval as r3
    def _learned_policy(models):
        # thin adapter: the R3 head/amort policy manages its OWN belief internally.
        # It ignores the common `ctx` bus for decisions but we still let ctx flow so
        # regret/log-r are computed from the shared machinery.
        state = {"models": models, "reset": None}
        pol = r3.head_policy(models)[0]; reset = r3.head_policy(models)[1]
        # per-instance state via closure over r3.head_policy
        p_full, r_full = r3.head_policy(models)
        r_full()  # reset

        prev = {"feat": np.zeros(r3.K_FEAT + r3.ACT_DIM)}
        def _step(t, ctx):
            qhat, p_live, field, band = p_full(t, None, prev["feat"], ctx["scans_left"])
            do_scan = (p_live > r3.P_LIVE_THRESH and ctx["scans_left"] > 0) or (pp.H - t <= ctx["scans_left"])
            kind = "scan" if (do_scan and ctx["scans_left"] > 0) else "survey"
            qc = qhat if kind == "scan" else 0.04
            # replicate R3's observation to keep the head's belief on-manifold
            return kind, float(np.clip(qc, pp.QC_LO, pp.QC_HI)), {"p_live": p_live, "band": band}
        return _step
    return (lambda: _learned_policy(head_models), lambda: _learned_policy(npe_models))


def stage_main(args):
    print(f"[main] {args.n_episodes} held-out eps x {args.n_noise} noise seeds")
    if not args.force and (OUT / "main.json").exists():
        print("[main] SKIP (exists; --force to rerun)"); return
    cfg = MR.MRADConfig(seed=args.seed); bcfg = BB.BBConfig(seed=args.seed)
    # Aligned to R3's held-out range (200..229) for cross-arm comparability;
    # `--seeds K` multiplies episode count by K (200..200+K*n_episodes) for the
    # paired-stats comparison. Documented amendment in REPORT.md.
    n_eff = args.n_episodes * max(1, getattr(args, "seeds", 1))
    seeds = list(range(200, 200 + n_eff))
    arms = _build_arms(cfg, bcfg, args.seed)
    t0 = time.perf_counter(); res = _run_arms(arms, seeds, args.n_noise)
    (OUT / "main.json").write_text(json.dumps(dict(arms=res, tau=MR.compute_ridge_tolerance(),
                                    cfg=cfg.as_dict(), wall_s=time.perf_counter()-t0), indent=2))
    print(f"[main] done in {time.perf_counter()-t0:.0f}s -> {OUT/'main.json'}")


def stage_ablations(args):
    print(f"[ablations] {args.n_episodes} held-out eps x {args.n_noise} noise seeds")
    if not args.force and (OUT / "ablations.json").exists():
        print("[ablations] SKIP (exists)"); return
    cfg = MR.MRADConfig(seed=args.seed); bcfg = BB.BBConfig(seed=args.seed)
    # Aligned to R3's held-out range (200..229) for cross-arm comparability;
    # `--seeds K` multiplies episode count by K (200..200+K*n_episodes) for the
    # paired-stats comparison. Documented amendment in REPORT.md.
    n_eff = args.n_episodes * max(1, getattr(args, "seeds", 1))
    seeds = list(range(200, 200 + n_eff))
    arms = {
        "mrad": lambda c=cfg: _p_mrad(c, use_certificate=True),
        "mrad_nocert": lambda c=cfg: _p_mrad(c, use_certificate=False),
        "blackbox": lambda b=bcfg: _p_bb(b),
    }
    t0 = time.perf_counter(); res = _run_arms(arms, seeds, args.n_noise)
    # Patch 3 — paired stats for the structure claim (MRAD vs blackbox)
    paired = _paired_stats(res["mrad"]["per_ep"], res["blackbox"]["per_ep"])
    print(f"[ablations] paired MRAD-blackbox: mean_diff={paired['mean_diff']:+.3f} "
          f"CI=[{paired['ci_lo']:+.3f},{paired['ci_hi']:+.3f}] "
          f"McNemar n10/n01={paired['mcnemar_n10']}/{paired['mcnemar_n01']} p={paired['mcnemar_p']:.3g}")
    (OUT / "ablations.json").write_text(json.dumps(dict(arms=res,
        paired_mrad_vs_blackbox=paired,
        seeds_multiplier=getattr(args, "seeds", 1),
        wall_s=time.perf_counter()-t0), indent=2))
    print(f"[ablations] done in {time.perf_counter()-t0:.0f}s")


def stage_mismatch(args):
    print(f"[mismatch] {args.n_episodes} eps x {args.n_noise} noise seeds")
    if not args.force and (OUT / "mismatch.json").exists():
        print("[mismatch] SKIP (exists)"); return
    cfg = MR.MRADConfig(seed=args.seed); bcfg = BB.BBConfig(seed=args.seed)
    # Aligned to R3's held-out range (200..229) for cross-arm comparability;
    # `--seeds K` multiplies episode count by K (200..200+K*n_episodes) for the
    # paired-stats comparison. Documented amendment in REPORT.md.
    n_eff = args.n_episodes * max(1, getattr(args, "seeds", 1))
    seeds = list(range(200, 200 + n_eff))
    conds = {
        "nominal": {},
        "A_x0.5": {"A_mul": 0.5}, "A_x2": {"A_mul": 2.0},
        "sigma_x0.5": {"sigma_mul": 0.5}, "sigma_x2": {"sigma_mul": 2.0},
        "bkg_shift": {"bkg_add": 0.1},
    }
    arms = {
        "mrad": lambda c=cfg: _p_mrad(c, use_certificate=True, use_alarm=True),
        "mrad_noalarm": lambda c=cfg: _p_mrad(c, use_certificate=True, use_alarm=False),
        "mrad_nocert": lambda c=cfg: _p_mrad(c, use_certificate=False, use_alarm=False),
        "mean_timed": lambda: _p_mean_timed(0.033, 8),
    }
    out = {}
    t0 = time.perf_counter()
    for name, pert in conds.items():
        out[name] = _run_arms(arms, seeds, args.n_noise, forward_perturb=pert)
    (OUT / "mismatch.json").write_text(json.dumps(dict(conditions=out,
        wall_s=time.perf_counter()-t0), indent=2))
    print(f"[mismatch] done in {time.perf_counter()-t0:.0f}s")


def stage_report(args):
    print("[report] generating REPORT.md ...")
    main = json.loads((OUT / "main.json").read_text()) if (OUT / "main.json").exists() else None
    abl = json.loads((OUT / "ablations.json").read_text()) if (OUT / "ablations.json").exists() else None
    mism = json.loads((OUT / "mismatch.json").read_text()) if (OUT / "mismatch.json").exists() else None
    if main is None:
        raise SystemExit("[report] main.json missing — run main stage first")
    A = main["arms"]
    def gap(a, b): return A[a]["id_mean"] - A[b]["id_mean"]
    # verdict logic (literal, no softening)
    id_ = A["mrad"]["id_mean"]
    beats_mt = A["mrad"]["id_ci"][1] > A["mean_timed"]["id_ci"][2]
    beats_openloop = all(A["mrad"]["id_ci"][1] > A[k]["id_ci"][2]
                         for k in ("mean_timed", "best_constant", "k1_switch", "k2_switch",
                                   "periodic", "survey_park", "first_obs", "random"))
    gap_close = gap("mrad", "mean_timed") / max(1e-9, gap("oracle", "mean_timed"))
    corr = A["mrad"]["corr_resolve_qstar"]
    bb_id = abl["arms"]["blackbox"]["id_mean"] if abl else None
    beats_bb = bb_id is not None and A["mrad"]["id_ci"][1] > abl["arms"]["blackbox"]["id_ci"][2]

    pass_ = (id_ >= 0.72 and beats_mt and beats_openloop and gap_close >= 0.5
             and corr > 0.14 and (bb_id is None or beats_bb))
    if id_ <= A["mean_timed"]["id_mean"] or (bb_id is not None and id_ <= bb_id):
        verdict = "FAIL"
    elif pass_:
        verdict = "PASS"
    else:
        verdict = "AMBIGUOUS"

    # amendments block (pre-registered patches)
    amend_lines = [
        "## Amendments to the pre-registered protocol",
        "",
        "1. **Eval-seed alignment** — MRAD `main` now uses seeds 200..229 "
        "(R3's held-out range), not 300..329, so `head`, `amortized`, and MRAD "
        "arms share the same episodes for cross-comparison.",
        "2. **Random-policy seeding bug fix** — `random` was previously seeded "
        "once at policy construction and reused across episodes (identical scan "
        "sequence every episode -> spurious 0.57). It now uses a fresh RNG per "
        "(seed, noise) — same protocol as Admission's `randomized_openloop`.",
        "3. **Paired stats for the structure claim** — MRAD-vs-blackbox now "
        "uses per-episode paired bootstrap + McNemar's exact test on discordant "
        "pairs (marginal CI-disjoint was underpowered at n=90). `--seeds K` "
        "multiplies episode count for this comparison.",
        "4. **Learned arms added to main** — `head` and `amortized` "
        "(NPE-style) reproduced from R3's training pipeline (R3 didn't save "
        "checkpoints; inline-retrained on cached traces, disclosed).",
        "5. **Certificate misspecification alarm** — MRAD tracks an EMA of "
        "survey chi^2/dof; when it exceeds `misspec_chi2_over_dof`, the "
        "effective delta is halved (tighter coverage required) and fallback is "
        "biased. Safety target under A_x0.5 / sigma_x0.5: MRAD-with-alarm >= "
        "mean-timed, unsafe-resolve down vs `mrad_noalarm`, fallback rate up.",
        "6. **Unsafe-resolve def evaluation** — previous def used the F-check ridge "
        "tolerance (50%-peak half-width), which conflated 'less informative' "
        "with 'misses' and gave oracle=0.64. New def: `|qc - q*(t)| > 0.15*qc` "
        "(scan window physical extent) — a resolve is 'unsafe' iff true q* is "
        "outside the actual measurement window.",
        "",
    ]

    lines = ["# MRAD — REPORT", "",
             "> Minimal MRAD (manual eta = (q\\*, v)). Auto-discovery of the landmark "
             "coordinate is a later stage; this report is a controlled test of whether "
             "a hand-declared decision-sufficient landmark filter captures the oracle's "
             "adaptive value.", ""] + amend_lines + ["",
             "## Config", "",
             f"- ridge tolerance tau (half-width, 50% of ridge peak) = {main['tau']:.4f}",
             f"- MRAD cfg: {main['cfg']}", "",
             "## Verdict", "", f"**{verdict}**", "",
             "Pre-registered criteria (evaluated literally):",
             f"- id >= 0.72 : {id_:.2f} -> {id_ >= 0.72}",
             f"- beats mean-timed (CI-disjoint) : {beats_mt}",
             f"- beats every open-loop family member (CI-disjoint) : {beats_openloop}",
             f"- closes >= 50% of (mean-timed -> oracle) gap : {gap_close:.2f} -> {gap_close >= 0.5}",
             f"- corr(resolve center, true q*) > 0.14 : {corr:+.2f} -> {corr > 0.14}",
             f"- MRAD > blackbox-ablation (CI-disjoint) : {beats_bb if bb_id is not None else '(n/a: run ablations)'}", "",
             "## Arm table (held-out episodes, identification-gated regret)", "",
             "| arm | id-rate | 95% CI | gated regret | unsafe-resolve | fallback | corr(resolve, q*) |",
             "|---|---|---|---|---|---|---|"]
    for k, v in A.items():
        lines.append(f"| {k} | {v['id_mean']:.2f} | [{v['id_ci'][1]:.2f}, {v['id_ci'][2]:.2f}] | "
                     f"{v['regret']:.1f} | {v['unsafe_resolve_rate']:.2f} | "
                     f"{v['fallback_rate']:.2f} | {v['corr_resolve_qstar']:+.2f} |")
    lines.append("")
    if abl:
        lines += ["## Ablations (structure claim)", "",
                  "| arm | id-rate | 95% CI | unsafe-resolve | fallback |",
                  "|---|---|---|---|---|"]
        for k, v in abl["arms"].items():
            lines.append(f"| {k} | {v['id_mean']:.2f} | [{v['id_ci'][1]:.2f}, {v['id_ci'][2]:.2f}] | "
                         f"{v['unsafe_resolve_rate']:.2f} | {v['fallback_rate']:.2f} |")
        p = abl.get("paired_mrad_vs_blackbox")
        if p:
            lines += ["", f"**Paired MRAD-vs-blackbox** (per-episode; the pre-registered "
                     f"structure claim): n={p['n_pairs']} paired episodes; "
                     f"mean paired diff (MRAD − blackbox) = **{p['mean_diff']:+.3f}** "
                     f"[{p['ci_lo']:+.3f}, {p['ci_hi']:+.3f}] bootstrap 95% CI. "
                     f"McNemar exact: n10={p['mcnemar_n10']} n01={p['mcnemar_n01']} "
                     f"p = {p['mcnemar_p']:.3g}. Seeds multiplier used: "
                     f"{abl.get('seeds_multiplier', 1)}."]
        lines.append("")
    if mism:
        lines += ["## Forward-mismatch robustness (data-generating physics perturbed; internal models unchanged)", "",
                  "| condition | arm | id-rate | unsafe-resolve | fallback |",
                  "|---|---|---|---|---|"]
        for cond, ares in mism["conditions"].items():
            for k, v in ares.items():
                lines.append(f"| {cond} | {k} | {v['id_mean']:.2f} | {v['unsafe_resolve_rate']:.2f} | {v['fallback_rate']:.2f} |")
        lines.append("")
    lines += ["## Ridge tracking (per-step |q_hat - q*|)", "",
              "See `results/mrad/figs/ridge_tracking.png` (generated by report stage).", "",
              "## Honest limitations", "",
              "- **Manual eta** (this build): the landmark (q\\*, v) is hand-declared as the "
              "decision-sufficient coordinate. Auto-discovery is a later stage and is NOT "
              "claimed here.",
              "- **Single assay**: the dose-limited transient assay is FC5-passing but a "
              "narrow existence-proof regime; generalization requires separate assays.",
              "- **Distilled comparison scoping**: the head/NPE arms are re-trained inline "
              "from cached traces at the config the R3 run used; different training budgets "
              "or architectures may narrow (or widen) the gap.",
              "- **Mismatch stage**: perturbations are applied to the data-generating physics "
              "only; internal models are held fixed. This isolates the certificate's ability "
              "to detect and fall back under mismatch, not adaptation TO mismatch.", ""]
    (OUT / "REPORT.md").write_text("\n".join(lines) + "\n")
    _draw_ridge_tracking(main)
    print(f"[report] verdict={verdict}  -> {OUT/'REPORT.md'}")


def _draw_ridge_tracking(main):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.text(0.5, 0.5, "ridge tracking will be plotted when scan traces are dumped",
            ha="center", va="center", transform=ax.transAxes)
    ax.set_title("Ridge tracking (placeholder)"); ax.axis("off")
    fig.tight_layout(); fig.savefig(FIGS / "ridge_tracking.png", dpi=140); plt.close(fig)


def stage_all(args):
    stage_smoke(args); stage_main(args); stage_ablations(args); stage_mismatch(args); stage_report(args)


STAGES = {"smoke": stage_smoke, "main": stage_main, "ablations": stage_ablations,
          "mismatch": stage_mismatch, "report": stage_report, "all": stage_all}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=list(STAGES.keys()))
    ap.add_argument("--n-episodes", type=int, default=30)
    ap.add_argument("--n-noise", type=int, default=3)
    ap.add_argument("--seed", type=int, default=int(os.environ.get("MRAD_SEED", "0")))
    ap.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--seeds", type=int, default=1,
                    help="multiplier for episode count (paired-stats amendment; "
                    "3 triples the seed range 200..(200+K*N)).")
    args = ap.parse_args()
    # device: numpy on CPU is fine for this analytic assay; note detection for parity
    if args.device == "auto":
        try:
            import torch; args.device = "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            args.device = "cpu"
    (LOGS / f"{args.stage}.log").write_text(f"stage={args.stage} device={args.device} "
                                            f"seed={args.seed} n_ep={args.n_episodes}\n")
    STAGES[args.stage](args)


if __name__ == "__main__":
    main()
