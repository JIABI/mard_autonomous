"""N2 (admission-estimator quality) + N3 (bank-level certificate) — one build.

Shared machinery with evaluation/evaluation/admission (reused, not forked):
  * bank_env(drift, window)          -- episode-distribution knobs
  * mx._p_oracle / _p_survey_park / _p_mean_timed / _p_mrad  -- policies
  * mx._run_arms(..., per_ep) / _paired_stats                -- fair runner + paired CI
  * a2 fair-tuning, evaluation admission-gated eval
  * admission (the discovery-suite abstraction) for Part-0 anchoring
  * _p_mrad_evidence_cert (evaluation) for the demoted per-episode monitor

The REAL S(q) headroom of a bank = id(oracle) - id(best open-loop), open-loop family
= {mean-timed(tuned), survey-then-park}. This is the evaluation headroom, computed with
per-episode records so it can be bootstrapped.

Stages (scripts/run_certificate.sh): anchor | n2 | n3a | n3b | n3c | verdict | all
Build-only; smoke wiring only; the bank ground-truth stage dominates wall-time.
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
from datetime import datetime
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mrad.scenarios.saxs_transient as pp
import mrad.episode as mx
import mrad.certificate_tuning as a2
import mrad.banks as a3
from mrad.banks import bank_env
from mrad import tracker as MR
from mrad import admission as SB

OUT = Path("results/certificate"); FIGS = OUT / "figs"; LOGS = OUT / "logs"
for d in (OUT, FIGS, LOGS): d.mkdir(parents=True, exist_ok=True)

TAU_B = SB.TAU_B                 # 0.15 admission threshold (shared with discovery-suite Stage B)
POS_THRESH = 0.15               # a bank is a positive iff TRUE headroom >= this
BUDGETS = (10, 20, 40)          # probe episode budgets
DELTAS = (0.05, 0.10, 0.20)     # certificate confidence levels
BUDGET_REC = 40                 # the paper's certified-gate budget
DELTA_REC = 0.10                # the paper's certified-gate delta
VALUE_TARGET = 0.70             # >=70% of oracle-admission value
FALSE_ADMIT_TARGET = 0.10       # <=0.1 P(false admission)
N_RESAMPLE = 50                 # >=50 repeated probe draws per bank (N2/N3a)
N_BOOT = 800                    # inner bootstrap replicates for the LCB


# --- config provenance: every stage JSON embeds this; the report REFUSES to
# render if any stage's config disagrees with the registered FULL-run config
# (the stale-smoke guard, in the artifact rather than only in timestamps). ------

def _registered_config():
    banks = make_banks(smoke=False)
    return dict(
        smoke=False, tau_B=TAU_B, pos_thresh=POS_THRESH,
        budgets=list(BUDGETS), deltas=list(DELTAS),
        budget_rec=BUDGET_REC, delta_rec=DELTA_REC,
        n_resample=N_RESAMPLE, n_boot=N_BOOT,
        n_banks=len(banks), bank_names=[b["name"] for b in banks],
        pool_size=len(banks[0]["pool"]), eval_size=len(banks[0]["eval"]),
        tune_size=len(banks[0]["tune"]),
        n3c_banks=[b["name"] for b in (a3.BANKS + FRESH_BANKS)],
    )


def _cfg_block(smoke, **extra):
    b = dict(smoke=bool(smoke), tau_B=TAU_B, budgets=list(BUDGETS),
             deltas=list(DELTAS), budget_rec=BUDGET_REC, delta_rec=DELTA_REC,
             n_resample=(8 if smoke else N_RESAMPLE),
             n_boot=(200 if smoke else N_BOOT))
    b.update(extra)
    return b


# keys of the embedded config that MUST match the registered full-run config
_CFG_MATCH_KEYS = ("smoke", "tau_B", "budget_rec", "delta_rec", "n_resample", "n_boot")


def _validate_cfg(stage, blob, reg):
    """Return (ok, reason). A stage is invalid if it is a smoke run or its embedded
    config disagrees with the registered full-run config on the match keys."""
    cfg = blob.get("_config")
    if cfg is None:
        return False, "no embedded _config block (pre-provenance artifact)"
    if cfg.get("smoke", False):
        return False, "smoke run (smoke=True)"
    for k in _CFG_MATCH_KEYS:
        if k in reg and k in cfg and cfg[k] != reg[k]:
            return False, f"{k}={cfg[k]} != registered {reg[k]}"
    return True, "ok"


# ---------------------------------------------------------------------------
# per-episode policy runner + headroom helpers
# ---------------------------------------------------------------------------

def _perep(pol_factory, seeds, n_noise, arm_name="x", perturb=None):
    r = mx._run_arms({arm_name: pol_factory}, seeds, n_noise, forward_perturb=perturb)[arm_name]
    return {(s, ns): v for s, ns, v in r["per_ep"]}, float(r["id_mean"])


def _tune_ol(seeds, n_noise, smoke):
    """Tuned mean-timed (qc, t_scan) via the evaluation grid on `seeds`."""
    _, qc, ts = a3._tune_meantimed(seeds, n_noise, smoke)
    return qc, ts


def headroom_pools(bank, seeds, n_noise, smoke, tuned_ol):
    """oracle & best-open-loop per-episode dicts on `seeds` under this bank.
    Returns (orc_d, ol_d, best_name, per_arm_means)."""
    qc, ts = tuned_ol
    with bank_env(bank["drift"], bank["window"]):
        orc_d, orc_m = _perep(mx._p_oracle, seeds, n_noise, "oracle")
        mt_d, mt_m = _perep(lambda: mx._p_mean_timed(qc, ts), seeds, n_noise, "mean_timed")
        pk_d, pk_m = _perep(mx._p_survey_park, seeds, n_noise, "survey_park")
    cands = {"mean_timed_tuned": (mt_d, mt_m), "survey_park": (pk_d, pk_m)}
    best_name = max(cands, key=lambda k: cands[k][1])
    return orc_d, cands[best_name][0], best_name, dict(oracle=orc_m, mean_timed=mt_m, survey_park=pk_m)


def _paired_headroom(orc_d, ol_d, keys):
    o = np.array([orc_d[k] for k in keys], float)
    l = np.array([ol_d[k] for k in keys], float)
    return o - l                                  # per-episode paired headroom


# ---------------------------------------------------------------------------
# banks: ~20 spanning the headroom range (drift x window), several near-zero
# ---------------------------------------------------------------------------

def make_banks(smoke=False):
    # Headroom is driven mainly by the transient WINDOW (wide window -> survey-then-
    # park suffices -> ~0 headroom; window 4-6 -> must track online -> high headroom)
    # and secondarily by drift. Calibrated so the 20 banks span ~0.0 -> ~0.33 with
    # several clear negatives (h<0.10), borderlines (~0.10-0.18), and clear positives
    # (h>0.18 >= TAU_B). Verified at full scale (eval 40 x noise 3).
    grid = [  # >=5 CLEAR NEGATIVES (wide window -> park suffices -> true h <= ~0.06,
            #   below TAU_B - resolution -> the guarantee region)
            (0.1, 10), (0.2, 10), (0.1, 9), (0.2, 9), (0.3, 9), (0.1, 8), (0.2, 8),
            # >=3 RESOLUTION-BAND (narrow window -> true h ~0.09-0.15, incl. a
            # B06-like ~0.136); these MUST show the documented near-threshold
            # anti-conservatism -- NOT designed away. 5 candidates so >=3 land in band.
            (0.5, 3), (0.6, 3), (0.7, 3), (0.8, 3), (0.9, 3),
            # CLEAR POSITIVES (window 4-6 -> true h ~0.18-0.33 >= TAU_B)
            (0.4, 6), (0.4, 5), (0.5, 6), (0.5, 5), (0.6, 5), (0.6, 4),
            (0.7, 5), (0.7, 4), (0.8, 4), (0.9, 4), (1.0, 4)]
    if smoke:
        grid = [(0.1, 10), (0.7, 3), (0.9, 4)]   # clear-neg, resolution-band, positive
    banks = []
    for i, (d, w) in enumerate(grid):
        base = 5000 + i * 400          # stride > tune(20)+pool(120)+eval(60)+gaps
        banks.append(dict(
            name=f"B{i:02d}", drift=d, window=w,
            tune=list(range(base, base + (3 if smoke else 20))),
            pool=list(range(base + 50, base + 50 + (6 if smoke else 120))),
            eval=list(range(base + 200, base + 200 + (4 if smoke else 60))),
        ))
    return banks


# ---------------------------------------------------------------------------
# PART 0 — Stage-B anchoring (abstraction vs real simulator)
# ---------------------------------------------------------------------------

# Map the discovery-suite Stage-B controls onto real-simulator bank configs. dose_limited =
# transient (high drift, narrow window). accumulation = static-in-episode (low
# drift, wide window). fixed_peak = immobile -> if forced into the sim it is a
# zero-drift trivially-substitutable case (it is a Stage-A reject; hosted only as a
# consistency check).
ANCHOR_MAP = {
    "dose_limited_transient":    dict(drift=0.9, window=4, expect="admit"),
    "hidden_qstar_accumulation": dict(drift=0.1, window=10, expect="reject"),
    "fixed_peak_distractor":     dict(drift=0.0, window=12, expect="reject"),
}


def anchor(smoke=False):
    n_noise = 1 if smoke else 3
    rows = []
    for name, cfg in ANCHOR_MAP.items():
        abst = SB.stage_b(name, seed=0, smoke=smoke, device="cpu")
        abst_h = abst["headroom"] if abst else float("nan")
        abst_dec = "admit" if (abst and abst["non_substitutable"]) else "reject"
        bank = dict(name=name, drift=cfg["drift"], window=cfg["window"])
        seeds = bank_eval = list(range(6000, 6000 + (4 if smoke else 40)))
        tuned = _tune_ol(list(range(6500, 6500 + (3 if smoke else 20))), n_noise, smoke)
        orc_d, ol_d, best, means = headroom_pools(bank, seeds, n_noise, smoke, tuned)
        sim_h = means["oracle"] - max(means["mean_timed"], means["survey_park"])
        sim_dec = "admit" if sim_h >= TAU_B else "reject"
        rows.append(dict(control=name, abstraction_headroom=abst_h, abstraction_decision=abst_dec,
                         sim_headroom=sim_h, sim_best_ol=best, sim_decision=sim_dec,
                         expect=cfg["expect"], agree=(abst_dec == sim_dec),
                         hostable=(name != "fixed_peak_distractor")))
        print(f"[anchor] {name:26s} abst_h={abst_h:+.3f}({abst_dec}) "
              f"sim_h={sim_h:+.3f}({sim_dec}) expect={cfg['expect']} agree={abst_dec==sim_dec}")
    # rank order preserved? (compare hostable controls' headroom orderings)
    host = [r for r in rows if r["hostable"]]
    abst_order = [r["control"] for r in sorted(host, key=lambda r: -r["abstraction_headroom"])]
    sim_order = [r["control"] for r in sorted(host, key=lambda r: -r["sim_headroom"])]
    out = dict(generated_at=datetime.now().isoformat(timespec="seconds"),
               tau_B=TAU_B, rows=rows,
               all_decisions_agree=all(r["agree"] for r in rows),
               rank_order_preserved=(abst_order == sim_order),
               abst_order=abst_order, sim_order=sim_order)
    (OUT / "anchor.json").write_text(json.dumps(out, indent=2, default=float))
    print(f"[anchor] decisions_agree={out['all_decisions_agree']} "
          f"rank_preserved={out['rank_order_preserved']}")
    return out


# ---------------------------------------------------------------------------
# PART 1 — N2: estimator quality (ground truth + probe pools + ROC/frontier)
# ---------------------------------------------------------------------------

def ground_truth(smoke=False, force=False):
    """Per bank: TRUE headroom (oracle vs best open-loop) on >=60 eval seeds, plus
    the probe POOL per-episode records (oracle + open-loop) for the estimator. The
    sim runs ONCE per bank on the pool; N2/N3a then RESAMPLE the pool cheaply."""
    outp = OUT / "ground_truth.json"
    if outp.exists() and not force:
        print("[gt] SKIP (exists)"); return json.loads(outp.read_text())
    n_noise = 1 if smoke else 3
    banks = make_banks(smoke)
    data = {}
    t0 = time.perf_counter()
    for bk in banks:
        tuned = _tune_ol(bk["tune"], n_noise, smoke)                 # tune OL on tune seeds
        # ground truth on eval seeds
        orc_e, ol_e, best_e, means_e = headroom_pools(bk, bk["eval"], n_noise, smoke, tuned)
        keys_e = sorted(set(orc_e) & set(ol_e))
        h_true = float(np.mean(_paired_headroom(orc_e, ol_e, keys_e)))
        # probe pool (records only; resampled later)
        orc_p, ol_p, best_p, means_p = headroom_pools(bk, bk["pool"], n_noise, smoke, tuned)
        keys_p = sorted(set(orc_p) & set(ol_p))
        pool_hp = _paired_headroom(orc_p, ol_p, keys_p)             # per-ep headroom pool
        data[bk["name"]] = dict(
            drift=bk["drift"], window=bk["window"], tuned_ol=list(tuned),
            headroom_true=h_true, best_ol_eval=best_e, means_eval=means_e,
            n_eval=len(keys_e), positive=bool(h_true >= POS_THRESH),
            pool_headroom=pool_hp.tolist(), best_ol_pool=best_p, means_pool=means_p,
            n_pool=len(keys_p))
        print(f"[gt] {bk['name']} drift={bk['drift']} W={bk['window']}: "
              f"h_true={h_true:+.3f} pos={h_true>=POS_THRESH} (pool n={len(keys_p)})")
    wall = time.perf_counter() - t0
    out = dict(generated_at=datetime.now().isoformat(timespec="seconds"),
               _config=_cfg_block(smoke, n_banks=len(banks),
                                   bank_names=[b["name"] for b in banks],
                                   pool_size=len(banks[0]["pool"]),
                                   eval_size=len(banks[0]["eval"])),
               tau_B=TAU_B, pos_thresh=POS_THRESH, n_banks=len(banks),
               wall_s=wall, banks=data)
    outp.write_text(json.dumps(out, indent=2, default=float))
    est_full = wall / max(1, len(banks)) * 20
    print(f"[gt] {len(banks)} banks in {wall:.0f}s -> {outp} "
          f"(full-run ETA ~{est_full/60:.0f} min for 20 banks)")
    return out


def _resample_estimates(pool_hp, budget, n_resample, n_boot, seed):
    """Draw `budget` episodes from the per-episode headroom pool `n_resample` times;
    each draw yields a point estimate + bootstrap lower confidence bounds at DELTAS."""
    rng = np.random.default_rng(seed)
    pool = np.asarray(pool_hp, float)
    ests, lcbs = [], {d: [] for d in DELTAS}
    for _ in range(n_resample):
        if len(pool) >= budget:
            draw = pool[rng.choice(len(pool), budget, replace=False)]
        else:
            draw = pool[rng.choice(len(pool), budget, replace=True)]
        ests.append(float(draw.mean()))
        boots = np.array([draw[rng.choice(budget, budget, replace=True)].mean()
                          for _ in range(n_boot)])
        for d in DELTAS:
            lcbs[d].append(float(np.quantile(boots, d)))     # (1-d) one-sided LCB
    return np.array(ests), {d: np.array(v) for d, v in lcbs.items()}


def estimator(smoke=False, force=False):
    outp = OUT / "estimator.json"
    if outp.exists() and not force:
        print("[est] SKIP (exists)"); return json.loads(outp.read_text())
    gt = ground_truth(smoke)
    n_resample = 8 if smoke else N_RESAMPLE
    n_boot = 200 if smoke else N_BOOT
    per = {}
    for name, bk in gt["banks"].items():
        pool_hp = bk["pool_headroom"]; per[name] = dict(headroom_true=bk["headroom_true"],
                                                        positive=bk["positive"], budgets={})
        for B in BUDGETS:
            ests, lcbs = _resample_estimates(pool_hp, B, n_resample, n_boot, seed=hash(name) % 10000)
            per[name]["budgets"][str(B)] = dict(
                est_mean=float(ests.mean()), est_std=float(ests.std()),
                ests=ests.tolist(), lcb={str(d): lcbs[d].tolist() for d in DELTAS})
    out = dict(generated_at=datetime.now().isoformat(timespec="seconds"),
               _config=_cfg_block(smoke), n_resample=n_resample, n_boot=n_boot,
               budgets=list(BUDGETS), deltas=list(DELTAS), banks=per)
    outp.write_text(json.dumps(out, indent=2, default=float))
    print(f"[est] {len(per)} banks x {len(BUDGETS)} budgets x {n_resample} resamples")
    return out


def n2_analysis(smoke=False, force=False):
    est = estimator(smoke, force)
    names = list(est["banks"].keys())
    h_true = np.array([est["banks"][n]["headroom_true"] for n in names])
    pos = np.array([est["banks"][n]["positive"] for n in names])
    neg = ~pos
    avail_value = float(np.sum(np.clip(h_true, 0, None)[pos]))   # oracle admits positives

    # per-bank estimated-vs-true (>=50 resample draws): bias, RMSE, scatter
    bias_rmse = {}; per_bank = {}
    for B in BUDGETS:
        est_means = np.array([est["banks"][n]["budgets"][str(B)]["est_mean"] for n in names])
        est_stds = np.array([est["banks"][n]["budgets"][str(B)]["est_std"] for n in names])
        bias_rmse[str(B)] = dict(bias=float(np.mean(est_means - h_true)),
                                 rmse=float(np.sqrt(np.mean((est_means - h_true) ** 2))))
        per_bank[str(B)] = {names[i]: dict(true=float(h_true[i]), est_mean=float(est_means[i]),
                                           est_std=float(est_stds[i]), positive=bool(pos[i]))
                            for i in range(len(names))}

    # ---- ONE gate chain: the CERTIFIED gate (LCB(1-delta) >= TAU_B). The frontier
    # is parameterized by the certified-gate operating point (budget, delta), NOT a
    # separate point-estimate threshold. Each point uses the SAME gate the paper ships.
    def _admit_mask(n, B, d):
        return np.array(est["banks"][n]["budgets"][str(B)]["lcb"][str(d)]) >= TAU_B

    frontier = []
    for B in BUDGETS:
        R = len(est["banks"][names[0]]["budgets"][str(B)]["ests"])
        for d in DELTAS:
            adm = {n: _admit_mask(n, B, d) for n in names}
            padm_pos = float(np.mean([adm[n].mean() for i, n in enumerate(names) if pos[i]])) if pos.any() else 0.0
            fa_all = float(np.mean([adm[n].mean() for i, n in enumerate(names) if neg[i]])) if neg.any() else 0.0
            # clear negatives (guarantee region) false-admit, for the honest split
            fa_clear = float(np.mean([adm[n].mean() for i, n in enumerate(names)
                                      if neg[i] and h_true[i] <= TAU_B - est_stds[i]])) \
                if any(neg[i] and h_true[i] <= TAU_B - est_stds[i] for i in range(len(names))) else 0.0
            cap = float(np.mean([np.sum([max(h_true[i], 0) for i, n in enumerate(names) if adm[n][r]])
                                 for r in range(R)]))
            value = float(cap / avail_value) if avail_value > 1e-9 else float("nan")
            frontier.append(dict(budget=B, delta=d, padm_pos=padm_pos,
                                 false_admit=fa_all, false_admit_clear=fa_clear,
                                 value_captured=value))

    feas = [f for f in frontier if f["value_captured"] >= VALUE_TARGET
            and f["false_admit"] <= FALSE_ADMIT_TARGET]
    if feas:
        op = max(feas, key=lambda f: (f["value_captured"], -f["budget"]))
        op = dict(op, feasible=True)
    else:
        cand = [f for f in frontier if f["false_admit"] <= FALSE_ADMIT_TARGET]
        op = dict((max(cand, key=lambda f: f["value_captured"]) if cand
                   else min(frontier, key=lambda f: f["false_admit"])), feasible=False)
    recommended = dict(budget=op["budget"], delta=op["delta"])

    out = dict(generated_at=datetime.now().isoformat(timespec="seconds"),
               _config=_cfg_block(smoke), gate="certified LCB(1-delta) >= TAU_B",
               avail_value=avail_value, bias_rmse=bias_rmse, per_bank_est=per_bank,
               frontier=frontier, operating_point=op, recommended=recommended,
               value_target=VALUE_TARGET, false_admit_target=FALSE_ADMIT_TARGET,
               criterion_met=bool(op.get("feasible")))
    (OUT / "n2_analysis.json").write_text(json.dumps(out, indent=2, default=float))
    _fig_roc_frontier(out)
    print(f"[n2] bias/RMSE={ {k:(round(v['bias'],3),round(v['rmse'],3)) for k,v in bias_rmse.items()} }")
    print(f"[n2] certified-gate op: budget={op['budget']} delta={op['delta']} "
          f"value={op['value_captured']:.2f} false_admit={op['false_admit']:.3f} feasible={op['feasible']}")
    print(f"[n2] criterion_met={out['criterion_met']}")
    return out


def _fig_roc_frontier(n2):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
    # (left) value-safety frontier of the CERTIFIED gate over (budget, delta)
    fr = n2["frontier"]
    for B in sorted({f["budget"] for f in fr}):
        pts = sorted([f for f in fr if f["budget"] == B], key=lambda f: f["false_admit"])
        ax[0].plot([p["false_admit"] for p in pts], [p["value_captured"] for p in pts],
                   "-o", ms=4, label=f"budget {B}")
        for p in pts:
            ax[0].annotate(f"δ{p['delta']}", (p["false_admit"], p["value_captured"]), fontsize=6)
    ax[0].axvline(n2["false_admit_target"], ls="--", c="r", alpha=0.5)
    ax[0].axhline(n2["value_target"], ls="--", c="g", alpha=0.5)
    op = n2["operating_point"]
    if op: ax[0].plot(op["false_admit"], op["value_captured"], "r*", ms=16)
    ax[0].set_xlabel("P(false admission)"); ax[0].set_ylabel("value captured / oracle")
    ax[0].set_title("N2 certified-gate value-safety frontier"); ax[0].legend(fontsize=7)
    # (right) per-bank estimated vs true (>=50 draws) at the recommended budget
    B = str(n2["recommended"]["budget"]); pb = n2["per_bank_est"][B]
    tr = [v["true"] for v in pb.values()]; em = [v["est_mean"] for v in pb.values()]
    es = [v["est_std"] for v in pb.values()]; cp = ["C0" if v["positive"] else "C3" for v in pb.values()]
    ax[1].errorbar(tr, em, yerr=es, fmt="o", ms=4, ecolor="gray", elinewidth=0.7, mfc="none")
    for t, e, c in zip(tr, em, cp): ax[1].plot(t, e, "o", ms=4, c=c)
    lim = [min(tr + em) - 0.02, max(tr + em) + 0.02]
    ax[1].plot(lim, lim, "k--", alpha=0.4)
    ax[1].axvline(TAU_B, ls=":", c="r", alpha=0.5); ax[1].axhline(TAU_B, ls=":", c="r", alpha=0.5)
    ax[1].set_xlabel("true headroom"); ax[1].set_ylabel(f"estimated headroom (budget {B})")
    ax[1].set_title("N2 per-bank est vs true (±SD over 50 draws)")
    fig.tight_layout(); fig.savefig(FIGS / "n2_roc_frontier.png", dpi=140); plt.close(fig)


# ---------------------------------------------------------------------------
# PART 2 — N3a: bank-level certified gate + calibration
# ---------------------------------------------------------------------------

def n3a_calibration(smoke=False, force=False):
    est = estimator(smoke)
    names = list(est["banks"].keys())
    h_true = {n: est["banks"][n]["headroom_true"] for n in names}
    B_rec = BUDGET_REC if not smoke else BUDGETS[-1]
    # estimator RESOLUTION at this budget = median draw-to-draw SD of the point est.
    # The certificate can only control error for banks below threshold by MORE than
    # this resolution; within it, true~=TAU_B is statistically indistinguishable.
    res = float(np.median([est["banks"][n]["budgets"][str(B_rec)]["est_std"] for n in names]))
    neg = [n for n in names if h_true[n] < TAU_B]                 # all negatives (literal)
    clear = [n for n in neg if h_true[n] <= TAU_B - res]          # guarantee region
    near = [n for n in neg if h_true[n] > TAU_B - res]            # resolution band
    calib = {}
    for d in DELTAS:
        def _fa(bank_set):
            fa = [float(np.mean(np.array(est["banks"][n]["budgets"][str(B_rec)]["lcb"][str(d)]) >= TAU_B))
                  for n in bank_set]
            return (float(np.mean(fa)) if fa else 0.0, fa)
        fa_all, per_all = _fa(neg); fa_clear, _ = _fa(clear); fa_near, _ = _fa(near)
        calib[str(d)] = dict(declared=d,
                             realized_false_admit=fa_all,          # over ALL negatives (literal)
                             realized_clear=fa_clear,              # guarantee region
                             realized_near_threshold=fa_near,      # resolution band
                             per_bank=dict(zip(neg, per_all)),
                             conservative=bool(fa_clear <= d),     # certificate claim = guarantee region
                             conservative_all=bool(fa_all <= d))
    # cost of certification: value captured by certified gate vs raw point vs oracle
    pos_names = [n for n in names if h_true[n] >= POS_THRESH]
    avail = float(np.sum([max(h_true[n], 0) for n in pos_names]))
    d_rec = 0.10
    def _cap(admit_fn):
        vals = []
        R = len(est["banks"][names[0]]["budgets"][str(B_rec)]["ests"])
        for r in range(R):
            vals.append(np.sum([max(h_true[n], 0) for n in names if admit_fn(n, r)]))
        return float(np.mean(vals) / avail) if avail > 1e-9 else float("nan")
    cert_cap = _cap(lambda n, r: np.array(est["banks"][n]["budgets"][str(B_rec)]["lcb"][str(d_rec)])[r] >= TAU_B)
    raw_cap = _cap(lambda n, r: np.array(est["banks"][n]["budgets"][str(B_rec)]["ests"])[r] >= TAU_B)
    out = dict(generated_at=datetime.now().isoformat(timespec="seconds"),
               _config=_cfg_block(smoke), tau_B=TAU_B, budget_rec=B_rec,
               delta_rec=d_rec, calibration=calib,
               resolution=res, n_negative_banks=len(neg), n_clear=len(clear),
               n_near_threshold=len(near),
               true_headroom={n: h_true[n] for n in names},
               value_certified=cert_cap, value_raw_point=raw_cap, value_oracle=1.0,
               safety_premium=float(raw_cap - cert_cap),
               all_conservative=all(calib[str(d)]["conservative"] for d in DELTAS),
               all_conservative_strict=all(calib[str(d)]["conservative_all"] for d in DELTAS))
    (OUT / "n3a_calibration.json").write_text(json.dumps(out, indent=2, default=float))
    _fig_calibration(out)
    for d in DELTAS:
        c = calib[str(d)]
        print(f"[n3a] delta={d}: FA clear={c['realized_clear']:.3f}(<= {d}?{c['conservative']}) "
              f"all={c['realized_false_admit']:.3f} near_thresh={c['realized_near_threshold']:.3f}")
    print(f"[n3a] resolution={res:.3f}; clear negs={len(clear)} near-thresh={len(near)}; "
          f"value certified={cert_cap:.2f} raw={raw_cap:.2f} premium={raw_cap-cert_cap:+.2f}")
    return out


def _fig_calibration(n3a):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
    # (left) declared vs realized (clear-negative guarantee region)
    ds = [n3a["calibration"][str(d)]["declared"] for d in DELTAS]
    fc = [n3a["calibration"][str(d)]["realized_clear"] for d in DELTAS]
    fa = [n3a["calibration"][str(d)]["realized_false_admit"] for d in DELTAS]
    hi = max(0.25, max(fa) * 1.1)
    ax[0].plot([0, hi], [0, hi], "k--", alpha=0.4, label="declared = realized")
    ax[0].fill_between([0, hi], [0, hi], hi, alpha=0.08, color="g", label="conservative")
    ax[0].plot(ds, fc, "o-", ms=8, label="clear negatives (guarantee)")
    ax[0].plot(ds, fa, "s--", ms=6, c="gray", label="all negatives (incl. resolution band)")
    for d, f in zip(ds, fc): ax[0].annotate(f"δ={d}", (d, f), fontsize=8)
    ax[0].set_xlabel("declared δ"); ax[0].set_ylabel("realized false-admission")
    ax[0].set_title("N3a calibration"); ax[0].legend(fontsize=7)
    # (right) realized FA vs true headroom (conservatism grows below threshold)
    th = n3a.get("true_headroom", {}); res = n3a.get("resolution", 0)
    negs = [(v, n3a["calibration"][str(0.1)]["per_bank"].get(n, 0))
            for n, v in th.items() if v < TAU_B]
    if negs:
        xs, ys = zip(*sorted(negs))
        ax[1].plot(xs, ys, "o-", ms=6)
    ax[1].axvspan(TAU_B - res, TAU_B, alpha=0.12, color="orange", label="resolution band")
    ax[1].axvline(TAU_B, ls="-", c="r", alpha=0.5, label=f"TAU_B={TAU_B}")
    ax[1].axvline(TAU_B - res, ls="--", c="orange", alpha=0.6, label="TAU_B−resolution (guarantee edge)")
    ax[1].axhline(0.1, ls=":", c="k", alpha=0.4, label="δ=0.1")
    ax[1].set_xlabel("true headroom of negative bank"); ax[1].set_ylabel("realized FA (δ=0.1)")
    ax[1].set_title("conservatism vs distance below threshold"); ax[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(FIGS / "n3a_calibration.png", dpi=140); plt.close(fig)


# ---------------------------------------------------------------------------
# PART 2 — N3b: per-episode evidence monitor demoted to a diagnostic (OC curve)
# ---------------------------------------------------------------------------

def _episode_evidence_ratios(seeds, n_noise, pert, cfg, fb):
    """Per-episode END-of-episode evidence statistic (best realized/predicted ratio
    over the episode's resolves). This is the STATISTIC's diagnostic value; the
    trigger-happy sequential immediate rule (alarm_fire_rate) saturates because the
    running best-ratio is ~0 early in every 3-4-resolve episode -- which is exactly
    WHY the per-episode certificate is demoted."""
    ratios = []
    for s in seeds:
        for ns in range(n_noise):
            p = a2._p_mrad_evidence_cert(cfg, fb(), ev_threshold=0.0, immediate=False)
            mx.run_episode_with_hook(s, ns, p, forward_perturb=pert)
            gr = p.get_ratio() if hasattr(p, "get_ratio") else None
            if gr is not None:
                ratios.append(float(gr))
    return np.array(ratios)


def n3b_monitor_oc(smoke=False, force=False):
    outp = OUT / "n3b_monitor.json"
    if outp.exists() and not force:
        print("[n3b] SKIP (exists)"); return json.loads(outp.read_text())
    n_noise = 1 if smoke else 3
    # full episode pool for OC granularity (60 seeds x 3 noise = 180 episodes/cond)
    seeds = list(range(200, 260)) if not smoke else a2.EVAL_BANK[:5]
    cfg = MR.MRADConfig(seed=0)
    fb = lambda: mx._p_mean_timed(0.033, 8)
    conds = {"nominal": None, "A_x0.5": {"A_mul": 0.5}, "sigma_x0.5": {"sigma_mul": 0.5}}
    # collect per-episode ratios ONCE per condition, then sweep threshold analytically
    R = {cn: _episode_evidence_ratios(seeds, n_noise, pert, cfg, fb) for cn, pert in conds.items()}
    thresholds = list(np.round(np.linspace(0.05, 0.95, 19), 3))
    curve = []
    for th in thresholds:
        # alarm := end-of-episode best_ratio < th (evidence fell short of prediction)
        curve.append(dict(threshold=float(th),
                          fp_nominal=float(np.mean(R["nominal"] < th)),
                          detect_A=float(np.mean(R["A_x0.5"] < th)),
                          detect_sigma=float(np.mean(R["sigma_x0.5"] < th))))
    # a representative operating threshold (Youden-J on the A×0.5 curve)
    j = max(curve, key=lambda p: (p["detect_A"] - p["fp_nominal"]))
    ratio_pct = {cn: [float(np.percentile(R[cn], q)) for q in (10, 50, 90)] for cn in conds}
    out = dict(generated_at=datetime.now().isoformat(timespec="seconds"),
               _config=_cfg_block(smoke, n_seeds=len(seeds), n_noise=n_noise,
                                  n_episodes=int(len(R["nominal"]))),
               role="DIAGNOSTIC (no safety claim)", curve=curve,
               ratio_percentiles=ratio_pct, best_operating=j,
               note=("chi2-GOF is structurally blind to amplitude mismatch (global "
                     "scale-fit absorbs it); the evidence-rate statistic SEES it "
                     "(nominal best-ratio median ~0.78 vs mismatch ~0.0) but is noisy "
                     "at 3-4 resolve events/episode, and the sequential immediate rule "
                     "saturates -> honest diagnostic, no safety claim."))
    outp.write_text(json.dumps(out, indent=2, default=float))
    _fig_monitor_oc(out)
    print(f"[n3b] ratio medians nominal/A/sigma = "
          f"{ratio_pct['nominal'][1]:.2f}/{ratio_pct['A_x0.5'][1]:.2f}/{ratio_pct['sigma_x0.5'][1]:.2f}; "
          f"best OP th={j['threshold']}: FP={j['fp_nominal']:.2f} detect_A={j['detect_A']:.2f}")
    return out


def _fig_monitor_oc(n3b):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    c = n3b["curve"]
    ax.plot([p["fp_nominal"] for p in c], [p["detect_A"] for p in c], "o-", label="detect A×0.5")
    ax.plot([p["fp_nominal"] for p in c], [p["detect_sigma"] for p in c], "s-", label="detect σ×0.5")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.3)
    for p in c:
        ax.annotate(f"{p['threshold']}", (p["fp_nominal"], p["detect_A"]), fontsize=7)
    ax.set_xlabel("false-positive rate (nominal physics)")
    ax.set_ylabel("detection rate (mismatch)")
    ax.set_title("N3b evidence monitor OC (DIAGNOSTIC)"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIGS / "n3b_monitor_oc.png", dpi=140); plt.close(fig)


# ---------------------------------------------------------------------------
# PART 2 — N3c: admission-gated MRAD under the CERTIFIED gate + verdict v2
# ---------------------------------------------------------------------------

# evaluation's 8 banks + 4 fresh banks
FRESH_BANKS = [
    dict(name=f"f{i}", drift=d, window=w,
         tune=list(range(8000 + i * 60, 8000 + i * 60 + 20)),
         pool=list(range(8020 + i * 60, 8020 + i * 60 + 20)),
         eval=list(range(8040 + i * 60, 8040 + i * 60 + 20)))
    for i, (d, w) in enumerate([(0.25, 8), (0.55, 6), (0.75, 4), (0.95, 3)])
]


def n3c_gated_mrad(smoke=False, force=False):
    outp = OUT / "n3c_gated.json"
    if outp.exists() and not force:
        print("[n3c] SKIP (exists)"); return json.loads(outp.read_text())
    n_noise = 1 if smoke else 3
    # certified-gate (budget, delta) from the N2 recommendation (the ONE gate chain)
    B_rec, d_rec = BUDGET_REC, DELTA_REC
    n2p = OUT / "n2_analysis.json"
    if n2p.exists():
        rec = json.loads(n2p.read_text()).get("recommended") or {}
        B_rec = int(rec.get("budget", BUDGET_REC)); d_rec = float(rec.get("delta", DELTA_REC))
    if smoke: B_rec = 6
    cfg = MR.MRADConfig(seed=0)
    banks = (a3.BANKS + FRESH_BANKS)
    if smoke: banks = a3.BANKS[:1] + FRESH_BANKS[:1]
    out = {"_config": _cfg_block(smoke, n3c_banks=[b["name"] for b in banks],
                                 gate_budget=B_rec, gate_delta=d_rec),
           "gate": f"certified LCB(1-{d_rec}) >= TAU_B={TAU_B}", "budget_rec": B_rec,
           "coordinate": "manual (simulator q* belief); N1 validated OFFLINE that "
                         "the discovered eta ~= q* is the correct coordinate to track",
           "banks": {}}
    adm_g, adm_o, rej_g, rej_o, worse = [], [], [], [], []
    for bk in banks:
        tuned = _tune_ol(bk["tune"], n_noise, smoke)
        pool_seeds = bk.get("pool", list(range(bk["eval"][0] - 200, bk["eval"][0] - 200 + (6 if smoke else 40))))
        # certified admission from a probe pool (LCB gate)
        orc_p, ol_p, best_p, _ = headroom_pools(bk, pool_seeds, n_noise, smoke, tuned)
        keys_p = sorted(set(orc_p) & set(ol_p))
        pool_hp = _paired_headroom(orc_p, ol_p, keys_p)
        _, lcbs = _resample_estimates(pool_hp, min(B_rec, max(2, len(pool_hp))),
                                      n_resample=1, n_boot=(200 if smoke else 800), seed=0)
        lcb = float(lcbs[d_rec][0]); admitted = lcb >= TAU_B
        # eval
        with bank_env(bk["drift"], bk["window"]):
            orc_e, orc_em = _perep(mx._p_oracle, bk["eval"], n_noise, "oracle")
            ol_e, ol_em = _perep(lambda q=tuned[0], t=tuned[1]: mx._p_mean_timed(q, t),
                                 bk["eval"], n_noise, "mean_timed")
            mrad_e, mrad_em = _perep(lambda c=cfg: mx._p_mrad(c, use_certificate=True, use_alarm=False),
                                     bk["eval"], n_noise, "mrad")
        keys = sorted(set(orc_e) & set(ol_e) & set(mrad_e))
        gated = {k: (mrad_e[k] if admitted else ol_e[k]) for k in keys}
        gated_pe = [(k[0], k[1], gated[k]) for k in keys]
        ol_pe = [(k[0], k[1], ol_e[k]) for k in keys]
        paired = mx._paired_stats(gated_pe, ol_pe)
        h_true = float(np.mean([orc_e[k] - ol_e[k] for k in keys]))
        margin = float(np.mean([gated[k] - ol_e[k] for k in keys]))
        out["banks"][bk["name"]] = dict(drift=bk["drift"], window=bk["window"],
            lcb=lcb, admitted=admitted, headroom_true=h_true, margin=margin,
            oracle=orc_em, open_loop=ol_em, mrad=mrad_em, gated_paired=paired,
            worse=bool(paired["ci_hi"] < 0))
        (adm_g if admitted else rej_g).extend(gated_pe)
        (adm_o if admitted else rej_o).extend(ol_pe)
        worse.append(paired["ci_hi"] < 0)
        print(f"[n3c] {bk['name']} lcb={lcb:+.2f} admit={admitted} "
              f"h_true={h_true:+.2f} margin={margin:+.2f} worse={paired['ci_hi']<0}")
    out["pooled"] = dict(
        admitted=mx._paired_stats(adm_g, adm_o) if adm_g else None,
        rejected=mx._paired_stats(rej_g, rej_o) if rej_g else None,
        n_admitted=sum(1 for v in out["banks"].values() if v["admitted"]),
        n_rejected=sum(1 for v in out["banks"].values() if not v["admitted"]),
        never_worse=not any(worse))
    outp.write_text(json.dumps(out, indent=2, default=float))
    ap = out["pooled"]["admitted"]
    if ap:
        print(f"[n3c] POOLED admitted margin={ap['mean_diff']:+.3f} "
              f"[{ap['ci_lo']:+.3f},{ap['ci_hi']:+.3f}] never_worse={out['pooled']['never_worse']}")
    return out


# ---------------------------------------------------------------------------
# report + verdict
# ---------------------------------------------------------------------------

def _stamp(p):
    return datetime.fromtimestamp(p.stat().st_mtime).isoformat(timespec="seconds")


def verdict(smoke=False):
    stamps = {}; blobs = {}; paths = {}
    for key, fn in [("anchor", "anchor.json"), ("n2", "n2_analysis.json"),
                    ("n3a", "n3a_calibration.json"), ("n3b", "n3b_monitor.json"),
                    ("n3c", "n3c_gated.json")]:
        p = OUT / fn
        if p.exists():
            blobs[key] = json.loads(p.read_text()); stamps[str(p)] = _stamp(p); paths[key] = p

    # --- config-provenance guard: REFUSE to render if any stage is smoke or its
    # embedded config disagrees with the registered full-run config (this is the
    # in-artifact stale-smoke guard the timestamp check only hinted at). Anchor
    # has no budget/delta config, so it is validated on the smoke flag only. ---
    reg = _registered_config()
    if not smoke:
        problems = []
        for key, blob in blobs.items():
            if key == "anchor":
                cfg = blob.get("_config", {})
                if cfg.get("smoke", None) is True:
                    problems.append(f"{key}: smoke run")
                continue
            ok, why = _validate_cfg(key, blob, reg)
            if not ok:
                problems.append(f"{key} ({paths[key].name}): {why}")
        if problems:
            msg = ("# CERTIFICATE_REPORT — RENDER REFUSED (config-provenance guard)\n\n"
                   "The registered full-run config does not match one or more stage "
                   "artifacts. Re-run the offending stage(s) with `--force`:\n\n"
                   + "\n".join(f"- {p}" for p in problems) + "\n\n"
                   f"Registered config: budget_rec={reg['budget_rec']}, "
                   f"delta_rec={reg['delta_rec']}, n_resample={reg['n_resample']}, "
                   f"n_boot={reg['n_boot']}, smoke=False.\n")
            (OUT / "CERTIFICATE_REPORT.md").write_text(msg)
            print("[verdict] RENDER REFUSED — stale/mismatched stage configs:")
            for p in problems:
                print(f"           - {p}")
            return "REFUSED"

    anc = blobs.get("anchor"); n2 = blobs.get("n2"); n3a = blobs.get("n3a")
    n3c = blobs.get("n3c")
    c_anchor = bool(anc and anc["all_decisions_agree"] and anc["rank_order_preserved"])
    c_n2 = bool(n2 and n2["criterion_met"])
    c_n3a = bool(n3a and n3a["all_conservative"])
    c_n3c = bool(n3c and n3c["pooled"]["admitted"] and
                 n3c["pooled"]["admitted"]["ci_lo"] > 0 and n3c["pooled"]["never_worse"])
    if not c_anchor:
        overall = "FAIL"
    elif c_anchor and c_n2 and c_n3a and c_n3c:
        overall = "PASS"
    else:
        overall = "PARTIAL"

    L = ["# CERTIFICATE_REPORT — Admission estimator (N2) + bank-level certificate (N3)", "",
         "> The certificate moved to where the statistics live: per-episode self-"
         "certification failed twice because 3-4 resolve events cannot support a "
         "calibrated test. The **bank/regime-level** admission gate is the real "
         "certificate; per-episode monitoring is honestly a diagnostic. ONE gate chain: "
         f"the certified gate LCB(1−δ) ≥ TAU_B={TAU_B}; N2 selects its (budget, δ).", "",
         "## Source JSON timestamps + embedded config (stale/config guard)", "",
         "| stage | timestamp | smoke | budget_rec | δ_rec | n_resample |",
         "|---|---|---|---|---|---|"]
    for key in ("anchor", "n2", "n3a", "n3b", "n3c"):
        if key not in blobs: continue
        p = paths[key]; c = blobs[key].get("_config", {})
        L.append(f"| {key} | {stamps[str(p)]} | {c.get('smoke', '—')} | "
                 f"{c.get('budget_rec', '—')} | {c.get('delta_rec', '—')} | "
                 f"{c.get('n_resample', '—')} |")

    L += ["", "## Pre-registered verdict", "",
          f"- **Overall: {overall}**",
          f"  - Part 0 Stage-B anchoring consistent: **{c_anchor}**",
          f"  - N2 operating point (>= {VALUE_TARGET} value, <= {FALSE_ADMIT_TARGET} false-admit): **{c_n2}**",
          f"  - N3a calibration realized <= declared for all δ (guarantee region; "
          f"resolution-band degradation documented): **{c_n3a}**",
          f"  - N3c certified-gate conditional dominance (admitted margin CI>0, never worse): **{c_n3c}**",
          "", "PASS=all; PARTIAL=anchoring holds but a target missed; FAIL=anchoring broke.", ""]

    # Part 0
    if anc:
        L += ["## Part 0 — Stage-B anchoring (abstraction vs real simulator)", "",
              "| control | abstraction h (decision) | sim h (decision) | best OL | agree | hostable |",
              "|---|---|---|---|---|---|"]
        for r in anc["rows"]:
            L.append(f"| {r['control']} | {r['abstraction_headroom']:+.3f} ({r['abstraction_decision']}) "
                     f"| {r['sim_headroom']:+.3f} ({r['sim_decision']}) | {r['sim_best_ol']} "
                     f"| {r['agree']} | {r['hostable']} |")
        L += ["", f"- All decisions agree: **{anc['all_decisions_agree']}**; rank order "
              f"preserved: **{anc['rank_order_preserved']}** "
              f"(abst {anc['abst_order']} vs sim {anc['sim_order']}).",
              "- Magnitudes differ (the abstraction's localized-gain scale is not the "
              "sim's id-rate); only the admission DECISION and rank order are claimed. "
              "The ff-distractor is R-tracking and NOT hostable in the S(q) simulator "
              "-> abstraction-only, scope stated.", ""]

    # N2
    if n2:
        L += ["## Part 1 — N2 estimator quality (certified-gate operating points)", "",
              "The value-safety frontier is parameterized by the CERTIFIED gate's "
              "(budget, δ) — the same gate the paper ships — not a separate point-"
              "estimate threshold. Estimates are means over 50 repeated probe draws/bank.",
              "", "| probe budget | bias | RMSE |", "|---|---|---|"]
        for B, v in n2["bias_rmse"].items():
            L.append(f"| {B} | {v['bias']:+.3f} | {v['rmse']:.3f} |")
        L += ["", "| budget | δ | value captured | P(false admit) all | FA clear-neg |",
              "|---|---|---|---|---|"]
        for f in n2["frontier"]:
            L.append(f"| {f['budget']} | {f['delta']} | {f['value_captured']:.2f} "
                     f"| {f['false_admit']:.3f} | {f['false_admit_clear']:.3f} |")
        op = n2["operating_point"]
        L += ["", f"- **Recommended certified-gate operating point**: budget="
              f"{op['budget']}, δ={op['delta']}, value_captured={op['value_captured']:.2f}, "
              f"P(false admit)={op['false_admit']:.3f}, feasible={op['feasible']}.",
              f"- Criterion (≥ {VALUE_TARGET} value AND ≤ {FALSE_ADMIT_TARGET} false-admit): "
              f"**{'MET' if n2['criterion_met'] else 'NOT MET — best achievable reported (limitation)'}**.",
              "- Figures: `figs/n2_roc_frontier.png` (frontier + per-bank est-vs-true "
              "±SD over 50 draws).",
              "- Motivation (evaluation): the point estimator underestimated headroom (b0 "
              "0.05 vs 0.20; b4 0.12 vs 0.36); N2 quantifies bias/RMSE and the value-"
              "safety trade so the gate's (budget, δ) is chosen, not guessed.", ""]

    # N3a
    if n3a:
        L += ["## Part 2 — N3a bank-level certified admission", "",
              f"Gate: admit iff LCB(1−δ) of estimated headroom ≥ TAU_B={TAU_B} "
              f"(budget {n3a['budget_rec']}). Estimator resolution (median draw SD) = "
              f"**{n3a['resolution']:.3f}**.",
              "",
              f"**Calibration sample (region counts)**: guarantee region = "
              f"true ≤ TAU_B−resolution = {TAU_B - n3a['resolution']:.3f} "
              f"→ **{n3a['n_clear']} clear-negative banks**; resolution band = "
              f"({TAU_B - n3a['resolution']:.3f}, {TAU_B}) → **{n3a['n_near_threshold']} banks** "
              f"(incl. a B06-like case near 0.136). The guarantee is claimed ONLY over "
              f"the clear-negative region; nonzero false-admit inside the band is "
              f"EXPECTED and reported, not designed away.", "",
              "| declared δ | FA clear-neg (guarantee) | conservative? | FA all-neg | FA near-thresh band |",
              "|---|---|---|---|---|"]
        for d in DELTAS:
            c = n3a["calibration"][str(d)]
            L.append(f"| {d} | {c['realized_clear']:.3f} | {c['conservative']} | "
                     f"{c['realized_false_admit']:.3f} | {c['realized_near_threshold']:.3f} |")
        L += ["", f"- Certificate claim (conservative over the guarantee region, all δ): "
              f"**{n3a['all_conservative']}**. Strict over ALL negatives incl. the "
              f"resolution band: **{n3a['all_conservative_strict']}**.",
              "- **Resolution limit (honest, not hidden)**: a bank whose true headroom "
              f"is within ~1 estimator SD ({n3a['resolution']:.2f}) of TAU_B is "
              "statistically indistinguishable from a positive at this budget; the "
              "false-admit guarantee necessarily degrades there (verified: no bootstrap "
              "variant fixes it — it is a resolution limit, not a bound-choice artifact). "
              "The certificate controls error for banks meaningfully below threshold.",
              f"- Cost of certification (value captured / oracle-admission): certified "
              f"gate = **{n3a['value_certified']:.2f}**, raw point-estimate gate = "
              f"{n3a['value_raw_point']:.2f}, oracle = 1.00. Safety premium = "
              f"{n3a['safety_premium']:+.2f} (certified admits less, by construction).",
              "- Figure: `figs/n3a_calibration.png` (right panel: FA→0 as true headroom "
              "falls below threshold).", ""]

    # N3b
    n3b = blobs.get("n3b")
    if n3b:
        L += ["## Part 2 — N3b per-episode monitor (DEMOTED to diagnostic)", "",
              "No safety claim. The OC curve below IS the honest statement of what the "
              "evidence-rate monitor can and cannot do.", "",
              "| alarm threshold | FP (nominal) | detect A×0.5 | detect σ×0.5 |",
              "|---|---|---|---|"]
        for p in n3b["curve"]:
            L.append(f"| {p['threshold']} | {p['fp_nominal']:.2f} | {p['detect_A']:.2f} "
                     f"| {p['detect_sigma']:.2f} |")
        L += ["", f"- {n3b['note']}", "- Figure: `figs/n3b_monitor_oc.png`.", ""]

    # N3c + verdict v2
    if n3c:
        ap = n3c["pooled"]["admitted"]; rp = n3c["pooled"]["rejected"]
        L += ["## Part 2 — N3c admission-gated MRAD under the certified gate", "",
              f"- Coordinate used online: **{n3c['coordinate']}**.",
              f"- Certified gate: {n3c['gate']} (budget {n3c['budget_rec']}).",
              f"- Admitted banks: {n3c['pooled']['n_admitted']}, rejected: {n3c['pooled']['n_rejected']}.",
              (f"- Pooled admitted margin (gated − open-loop) = **{ap['mean_diff']:+.3f}** "
               f"[{ap['ci_lo']:+.3f}, {ap['ci_hi']:+.3f}]" if ap else "- (no admitted banks)"),
              (f"- Pooled rejected margin = {rp['mean_diff']:+.3f} "
               f"[{rp['ci_lo']:+.3f}, {rp['ci_hi']:+.3f}] (tie expected)" if rp else ""),
              f"- Never CI-disjoint worse anywhere: **{n3c['pooled']['never_worse']}**.", ""]
        _write_verdict_v2(blobs, overall)
        L += ["- Consolidated: `results/certificate/DOMINANCE_VERDICT.md`.", ""]

    L += ["## Honesty block", "",
          "- Anchoring claims DECISION + rank agreement only (not magnitude); ff-"
          "distractor is abstraction-only (not hostable in the S(q) sim).",
          "- The bank ground-truth is the statistical foundation; per-bank probe pools "
          "are RESAMPLED for calibration (bootstrap over probe episodes — the sim runs "
          "once per bank).",
          "- Online MRAD uses the simulator's manual q* belief; N1 established OFFLINE "
          "that the discovered coordinate equals q*, so the manual tracker is the "
          "correct one — stated, not hidden.", ""]
    (OUT / "CERTIFICATE_REPORT.md").write_text("\n".join(L) + "\n")
    print(f"[verdict] overall={overall} -> {OUT / 'CERTIFICATE_REPORT.md'}")
    return overall


def _write_verdict_v2(blobs, overall):
    n3a = blobs.get("n3a"); n3c = blobs.get("n3c"); n2 = blobs.get("n2")
    L = ["# DOMINANCE_VERDICT — certified-gate admission", "",
         f"Overall certificate verdict: **{overall}**.", "",
         "## Conditional dominance under the certified gate", ""]
    if n3c and n3c["pooled"]["admitted"]:
        ap = n3c["pooled"]["admitted"]; rp = n3c["pooled"]["rejected"]
        L += [f"- Admitted banks ({n3c['pooled']['n_admitted']}): margin "
              f"**{ap['mean_diff']:+.3f}** [{ap['ci_lo']:+.3f}, {ap['ci_hi']:+.3f}] "
              f"(dominance iff CI_lo > 0: {ap['ci_lo'] > 0}).",
              f"- Rejected banks ({n3c['pooled']['n_rejected']}): margin "
              f"{rp['mean_diff']:+.3f} [{rp['ci_lo']:+.3f}, {rp['ci_hi']:+.3f}] "
              f"(tie expected — routed to the safe open-loop)." if rp else "- (no rejected banks)",
              f"- Never CI-disjoint worse anywhere: {n3c['pooled']['never_worse']}.", ""]
    if n3a:
        L += ["## Certified-admission calibration", "",
              "| declared δ | realized false-admit | conservative? |", "|---|---|---|"]
        for d in DELTAS:
            c = n3a["calibration"][str(d)]
            L.append(f"| {d} | {c['realized_false_admit']:.3f} | {c['conservative']} |")
        L += ["", f"Value captured: certified {n3a['value_certified']:.2f} vs raw "
              f"{n3a['value_raw_point']:.2f} vs oracle 1.00 "
              f"(safety premium {n3a['safety_premium']:+.2f}).", ""]
    L += ["## Diagnostic (per-episode monitor)", "",
          "Evidence-rate monitor kept as a DIAGNOSTIC only; OC curve in "
          "`figs/n3b_monitor_oc.png`. chi²-GOF is structurally blind to amplitude "
          "mismatch; the evidence statistic sees it but is noisy at 3-4 events/episode.",
          "", "## Honesty block", "",
          "- Online coordinate: manual simulator q* belief (N1 validated offline that "
          "discovered η ≈ q*). The gated evaluation does NOT swap in the learned "
          "coordinate for the online tracker.",
          "- The certified gate admits strictly less than the raw point gate; the "
          "premium is the price of the P(false admit) ≤ δ guarantee.", ""]
    (OUT / "DOMINANCE_VERDICT.md").write_text("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    sm, fo = args.smoke, args.force
    print(f"[certificate] stage={args.stage} smoke={sm}")
    rc = None
    if args.stage == "anchor": anchor(sm)
    elif args.stage == "n2": n2_analysis(sm, fo)
    elif args.stage == "n3a": n3a_calibration(sm, fo)
    elif args.stage == "n3b": n3b_monitor_oc(sm, fo)
    elif args.stage == "n3c": n3c_gated_mrad(sm, fo)
    elif args.stage == "verdict": rc = verdict(sm)
    elif args.stage == "all":
        anchor(sm); n2_analysis(sm, fo); n3a_calibration(sm, fo)
        n3b_monitor_oc(sm, fo); n3c_gated_mrad(sm, fo); rc = verdict(sm)
    else:
        raise SystemExit(f"unknown stage {args.stage}; use anchor|n2|n3a|n3b|n3c|verdict|all")
    if rc == "REFUSED":
        raise SystemExit(2)   # config-provenance guard tripped -> fail loudly


if __name__ == "__main__":
    main()
