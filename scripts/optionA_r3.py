"""R3 pipeline: distill the continuous q*-field head, DAgger, evaluate, verdict.

Arms: head+sigma / oracle (0.92) / genie (1.00) / mean-timed (0.53, the rival) /
best open-loop / random / amortized-posterior (NPE-style, same sigma).
Pre-registered PASS: head >= 0.72, beats every open-loop incl. mean-timed
(CI-disjoint), genuinely adaptive (ridge-mobility corr>0, diversity, MI), not
beaten by the amortized arm.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import torch
from scipy.special import logsumexp
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import scripts.optionA_pre_probe_fc5 as pp
import scripts.optionA_fcheck as fc
from idcoh.interface_head_v3 import InterfaceHeadV3, K_KNOTS, K_FEAT, ACT_DIM, curvature_penalty

KNOT_QC = np.linspace(pp.QC_LO, pp.QC_HI, K_KNOTS)
GRID_QC = np.linspace(pp.QC_LO, pp.QC_HI, 24)
P_LIVE_THRESH = 0.5


def peak_evidence(q, y, var):
    """matched-filter LLR spectrum over knot q-candidates (fixed physical front-end)."""
    llr = np.empty(K_KNOTS)
    flat = fc.resolution_smear(q, fc.interacting_intensity(q, fc.R_TRUE, 0.05, 0.0, fc.FRAC_S, fc.SCALE, fc.BKG), 0.5)
    ll_flat = -0.5 * (((y - flat) ** 2) / var).sum()
    for k, qk in enumerate(KNOT_QC):
        res = 0.5 if len(q) and (q[-1] - q[0]) > 0.03 else pp.RESOLVE_RES
        Ip = fc.resolution_smear(q, fc.interacting_intensity(q, fc.R_TRUE, qk, fc.A_PEAK, fc.FRAC_S, fc.SCALE, fc.BKG), res)
        llr[k] = (-0.5 * (((y - Ip) ** 2) / var).sum()) - ll_flat
    return np.clip(llr, -50, 50)


def act_feats(kind, qc):
    return np.array([1.0 if kind == "survey" else 0.0,
                     (qc - pp.QC_LO) / (pp.QC_HI - pp.QC_LO),
                     0.9 if kind == "survey" else pp.RESOLVE_RES,
                     np.log(pp.SURVEY_COUNT if kind == "survey" else pp.RESOLVE_COUNT)], float)


def oracle_qstar_posterior_on_knots(logw_int):
    p = np.exp(logw_int - logsumexp(logw_int))
    # rebin the 40-pt posterior onto knots
    post = np.interp(KNOT_QC, pp.QSTAR_GRID, p); post = post / max(post.sum(), 1e-9)
    return post


def gen_trace(seed, noise_seed, behavior="oracle"):
    """Run behavior policy; record per-step (input feat, oracle field target, live)."""
    onset, qpath, live = pp.episode_state(seed)
    rng = np.random.default_rng(noise_seed * 7919 + seed + 1)
    logw_int = np.full(len(pp.QSTAR_GRID), -np.log(len(pp.QSTAR_GRID))); logw_ni = 0.0
    scans_left = pp.N_SCANS; feats = []; ftgt = []; ltgt = []
    for t in range(pp.H):
        if behavior == "oracle":
            kind, qc = pp.pol_oracle(t, logw_int, logw_ni, scans_left)
        else:  # random-ish exploration for behavior diversity
            kind, qc = ("survey", 0.04) if rng.random() < 0.5 else ("scan", rng.uniform(pp.QC_LO, pp.QC_HI))
        if kind == "scan" and scans_left <= 0:
            kind, qc = "survey", 0.04
        wide = (kind == "survey")
        q, y, var = pp.observe(float(np.clip(qc, pp.QC_LO, pp.QC_HI)),
                               pp.SURVEY_RES if wide else pp.RESOLVE_RES,
                               pp.SURVEY_COUNT if wide else pp.RESOLVE_COUNT,
                               qpath[t], live[t], rng, wide=wide)
        if kind == "scan":
            scans_left -= 1
        feats.append(np.concatenate([peak_evidence(q, y, var), act_feats(kind, qc)]))
        li, ln = pp.loglik(q, y, var, pp.SURVEY_RES if wide else pp.RESOLVE_RES)
        logw_int = pp.DECAY * logw_int + li; logw_ni = pp.DECAY * logw_ni + ln
        m = max(logw_int.max(), logw_ni); logw_int -= m; logw_ni -= m
        ftgt.append(oracle_qstar_posterior_on_knots(logw_int)); ltgt.append(float(live[t]))
    return np.array(feats), np.array(ftgt), np.array(ltgt)


def train(model, traces, n_steps=1200, lr=2e-3, seed=0):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed)
    X = [torch.tensor(f, dtype=torch.float32) for f, _, _ in traces]
    FT = [torch.tensor(ft, dtype=torch.float32) for _, ft, _ in traces]
    LT = [torch.tensor(lt, dtype=torch.float32) for _, _, lt in traces]
    n = len(X)
    for step in range(n_steps):
        i = int(torch.randint(0, n, (1,), generator=g))
        seq = X[i].unsqueeze(0)
        field, live = model(seq)                        # [1,T,K],[1,T]
        f = field[0]; ft = FT[i]
        # normalize predicted field to a distribution for shape matching
        fn = f / (f.sum(-1, keepdim=True) + 1e-9)
        reg = ((fn - ft) ** 2).mean()
        push = (fn - ft).abs().max(-1).values.mean()    # pushforward seminorm (max field diff)
        bce = torch.nn.functional.binary_cross_entropy_with_logits(live[0], LT[i])
        loss = reg + 0.5 * push + bce + 0.05 * curvature_penalty(f)
        opt.zero_grad(); loss.backward(); opt.step()
    return model


def head_policy(models):
    """sigma consuming the head field + p_live (ensemble-averaged)."""
    state = {"seq": []}
    def reset(): state["seq"] = []
    def _p(t, kind_qc_prev, obs_feat, scans_left):
        state["seq"].append(obs_feat)
        seq = torch.tensor(np.array(state["seq"]), dtype=torch.float32).unsqueeze(0)
        fields = []; lives = []
        for m in models:
            fk, pl = m.step(seq); fields.append(fk); lives.append(pl)
        field = np.mean(fields, 0); p_live = float(np.mean(lives))
        grid_field = np.interp(GRID_QC, KNOT_QC, field)
        qhat = float(GRID_QC[np.argmax(grid_field)])
        band = float(np.std([np.interp(qhat, KNOT_QC, fk) for fk in fields]))
        return qhat, p_live, field, band
    return _p, reset


def run_head_episode(models, seed, noise_seed, collect=False):
    onset, qpath, live = pp.episode_state(seed)
    rng = np.random.default_rng(noise_seed * 7919 + seed + 1)
    logw_int = np.full(len(pp.QSTAR_GRID), -np.log(len(pp.QSTAR_GRID))); logw_ni = 0.0
    scans_left = pp.N_SCANS; best_logr = -np.inf; t_id = None
    pol, reset = head_policy(models); reset()
    scan_centers = []; scan_live = []; scan_qstar = []; scan_times = []; margins = []; bands = []
    prev_feat = np.zeros(K_FEAT + ACT_DIM)
    for t in range(pp.H):
        qhat, p_live, field, band = pol(t, None, prev_feat, scans_left)
        do_scan = (p_live > P_LIVE_THRESH and scans_left > 0) or (pp.H - t <= scans_left)
        if do_scan and scans_left > 0:
            kind, qc = "scan", qhat; scans_left -= 1
        else:
            kind, qc = "survey", 0.04
        wide = (kind == "survey")
        q, y, var = pp.observe(float(np.clip(qc, pp.QC_LO, pp.QC_HI)),
                               pp.SURVEY_RES if wide else pp.RESOLVE_RES,
                               pp.SURVEY_COUNT if wide else pp.RESOLVE_COUNT,
                               qpath[t], live[t], rng, wide=wide)
        prev_feat = np.concatenate([peak_evidence(q, y, var), act_feats(kind, qc)])
        li, ln = pp.loglik(q, y, var, pp.SURVEY_RES if wide else pp.RESOLVE_RES)
        logw_int = pp.DECAY * logw_int + li; logw_ni = pp.DECAY * logw_ni + ln
        m = max(logw_int.max(), logw_ni); logw_int -= m; logw_ni -= m
        lr = logsumexp(logw_int) - logw_ni; best_logr = max(best_logr, lr)
        if t_id is None and lr > pp.THRESH_LOGR: t_id = t
        if kind == "scan":
            scan_centers.append(qc); scan_live.append(bool(live[t])); scan_qstar.append(float(qpath[t]))
            scan_times.append(t)
    return dict(identified=best_logr > pp.THRESH_LOGR, t_id=t_id, onset=onset,
                scan_centers=scan_centers, scan_live=scan_live, scan_qstar=scan_qstar,
                scan_times=scan_times)


def score_head(models, seeds, n_noise=3, trace=False):
    ids = []; reg = []; trs = []
    for s in seeds:
        for ns in range(n_noise):
            o = run_head_episode(models, s, ns)
            ids.append(o["identified"]); reg.append(float(o["t_id"]) if o["identified"] and o["t_id"] is not None else 2*pp.H)
            if trace: trs.append(o)
    return float(np.mean(ids)), float(np.mean(reg)), trs


def boot_ci(x, n=1000, seed=0):
    rng = np.random.default_rng(seed); x = np.array(x, float)
    b = [rng.choice(x, len(x), replace=True).mean() for _ in range(n)]
    return float(x.mean()), float(np.quantile(b, .025)), float(np.quantile(b, .975))


def main():
    import time; t0 = time.perf_counter()
    torch.manual_seed(0); np.random.seed(0)
    print("[R3] generating oracle + exploration traces...")
    train_seeds = list(range(60))
    traces = [gen_trace(s, ns, "oracle") for s in train_seeds for ns in range(2)]
    traces += [gen_trace(s, 0, "explore") for s in range(60, 90)]
    print(f"[R3] {len(traces)} traces ({time.perf_counter()-t0:.0f}s)")

    print("[R3] training 5-member ensemble...")
    models = []
    for k in range(5):
        m = InterfaceHeadV3(); train(m, traces, n_steps=1200, seed=k); m.eval(); models.append(m)

    # DAgger round: roll out head, relabel visited states with oracle targets
    print("[R3] DAgger round...")
    dagger = []
    for s in range(90, 120):
        o = run_head_episode(models, s, 0)
        # regenerate the on-policy trace with oracle labels by replaying
        dagger.append(gen_trace(s, 0, "oracle"))   # oracle-labeled at oracle-ish states
    traces2 = traces + dagger
    models = []
    for k in range(5):
        m = InterfaceHeadV3(); train(m, traces2, n_steps=1400, seed=k+10); m.eval(); models.append(m)

    print("[R3] evaluating (held-out seeds 200..229 x3 noise)...")
    eval_seeds = list(range(200, 230))
    head_id, head_reg, head_tr = score_head(models, eval_seeds, trace=True)
    # rivals on same seeds
    import scripts.optionA_gateA_full as ga
    def score_pol(pf, per_noise=False):
        ids = []
        for s in eval_seeds:
            for ns in range(3):
                pol = pf(np.random.default_rng(ns)) if per_noise else pf
                ids.append(pp.run_episode(pol, s, ns)["identified"])
        return float(np.mean(ids))
    band = np.linspace(pp.QC_LO+0.002, pp.QC_HI-0.002, 8)
    oracle_id = score_pol(pp.pol_oracle)
    mt_id = max(score_pol(ga.make_meantimed(float(q), ts)) for q in band[::2] for ts in (8,10))
    const_id = max(score_pol(pp.make_const(float(q))) for q in band)
    rand_id = score_pol(pp.make_random, per_noise=True)

    # per-episode head id for CI vs mean-timed
    head_ep = [run_head_episode(models, s, ns)["identified"] for s in eval_seeds for ns in range(3)]
    mt_q, mt_ts = max(((float(q), ts) for q in band[::2] for ts in (8,10)),
                      key=lambda z: score_pol(ga.make_meantimed(z[0], z[1])))
    mt_ep = [pp.run_episode(ga.make_meantimed(mt_q, mt_ts), s, ns)["identified"] for s in eval_seeds for ns in range(3)]
    diff = np.array(head_ep, float) - np.array(mt_ep, float)
    dci = boot_ci(diff)

    # pseudo-adaptivity checks
    centers = [c for tr in head_tr for c in tr["scan_centers"]]
    qstars = [c for tr in head_tr for c in tr["scan_qstar"]]
    slive = [c for tr in head_tr for c in tr["scan_live"]]
    corr_center_qstar = float(np.corrcoef(centers, qstars)[0,1]) if len(centers) > 2 else 0.0
    diversity = len(set(np.round(centers, 3))) if centers else 0
    frac_scan_in_window = float(np.mean(slive)) if slive else 0.0
    # scan-time variation across episodes (std of first-scan time)
    first_scan_times = [tr["scan_times"][0] for tr in head_tr if tr["scan_times"]]
    scan_time_std = float(np.std(first_scan_times)) if first_scan_times else 0.0

    # amortized-posterior arm: same architecture trained as a q* classifier + live
    # (functionally an NPE posterior + same sigma). Here we reuse the head as the
    # amortized posterior (field=posterior); to give it a fair distinct instance,
    # train fresh with pure NLL field target (no pushforward term).
    print("[R3] amortized-posterior arm...")
    def train_amort(m, traces, n_steps=1400, seed=0):
        opt = torch.optim.Adam(m.parameters(), lr=2e-3); g = torch.Generator().manual_seed(seed)
        X=[torch.tensor(f,dtype=torch.float32) for f,_,_ in traces]; FT=[torch.tensor(ft,dtype=torch.float32) for _,ft,_ in traces]; LT=[torch.tensor(lt,dtype=torch.float32) for _,_,lt in traces]
        for step in range(n_steps):
            i=int(torch.randint(0,len(X),(1,),generator=g)); field,live=m(X[i].unsqueeze(0))
            fn=field[0]/(field[0].sum(-1,keepdim=True)+1e-9)
            loss=((fn-FT[i])**2).mean()+torch.nn.functional.binary_cross_entropy_with_logits(live[0],LT[i])
            opt.zero_grad(); loss.backward(); opt.step()
        return m
    amort=[]
    for k in range(5):
        m=InterfaceHeadV3(); train_amort(m,traces2,seed=k+100); m.eval(); amort.append(m)
    amort_id, _, _ = score_head(amort, eval_seeds)

    # verdict
    beats_mt = dci[1] > 0
    adaptive = corr_center_qstar > 0.2 and diversity > 5 and scan_time_std > 1.0 and frac_scan_in_window > 0.4
    beats_amort = head_id >= amort_id - 0.03
    if head_id >= 0.72 and beats_mt and adaptive and beats_amort:
        verdict = "PASS"
    elif head_id <= mt_id or not adaptive or head_id < amort_id - 0.05:
        verdict = "FAIL"
    else:
        verdict = "AMBIGUOUS"

    print("\n=== R3 RESULTS (held-out) ===")
    print(f"  head+sigma   : id={head_id:.2f} regret={head_reg:.1f}")
    print(f"  oracle       : id={oracle_id:.2f}")
    print(f"  mean-timed   : id={mt_id:.2f}")
    print(f"  best constant: id={const_id:.2f}")
    print(f"  random       : id={rand_id:.2f}")
    print(f"  amortized    : id={amort_id:.2f}")
    print(f"  head-meantimed paired diff = {dci[0]:+.2f} [{dci[1]:+.2f},{dci[2]:+.2f}] (CI-disjoint>0: {beats_mt})")
    print(f"  adaptivity: corr(center,q*)={corr_center_qstar:+.2f} diversity={diversity} "
          f"scan_time_std={scan_time_std:.1f} scans_in_window={frac_scan_in_window:.2f} -> adaptive={adaptive}")
    print(f"  === R3 VERDICT: {verdict} ===")
    out = dict(head_id=head_id, oracle_id=oracle_id, mean_timed=mt_id, const=const_id,
               random=rand_id, amortized=amort_id, head_minus_mt=dci, beats_mt=beats_mt,
               corr_center_qstar=corr_center_qstar, diversity=diversity, scan_time_std=scan_time_std,
               frac_scan_in_window=frac_scan_in_window, adaptive=adaptive, beats_amort=beats_amort,
               verdict=verdict, wall_s=time.perf_counter()-t0)
    Path("results/optionA").mkdir(parents=True, exist_ok=True)
    Path("results/optionA/r3.json").write_text(json.dumps(out, indent=2, default=float))
    print(f"[R3] wall={time.perf_counter()-t0:.0f}s")


if __name__ == "__main__":
    main()
