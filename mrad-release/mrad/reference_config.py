"""Single frozen canonical config for the MRAD evaluation.

Every arm run under `evaluation` reads from this dict. Anything downstream that
differs from it is a drift and must be justified in the reconciliation.
"""
from __future__ import annotations

# ---- physics / assay (must match Admission / R3 exactly) -----------------------
CANONICAL = dict(
    # timing / dose
    H=20, N_SCANS=4, W_WINDOW=5,
    # action band
    QC_LO=0.011, QC_HI=0.075,
    # drift
    DRIFT_FRAC=0.5,
    # measurement
    SURVEY_RES=0.9, SURVEY_COUNT=1.2,
    RESOLVE_RES=0.02, RESOLVE_COUNT=300.0,
    # belief update
    DECAY=0.7,
    # identification rule
    THRESH_LOGR=6.0,
    # peak model
    A_PEAK=0.5, FRAC_S=0.025,
    # eval protocol
    EVAL_SEED_LO=200, EVAL_SEED_HI=230,   # 30 held-out episodes
    N_NOISE=3,
    # training-seed conventions (for the leakage evaluation)
    R3_TRAIN_SEED_LO=0, R3_TRAIN_SEED_HI=90,      # oracle + explore
    R3_DAGGER_SEED_LO=90, R3_DAGGER_SEED_HI=120,
    # mean-timed reference (used to reconcile 0.80 vs 0.63)
    MEAN_TIMED_QC=0.033, MEAN_TIMED_TSCAN=8,
)


# ---- record of the historical configs used in each prior run ----------------
# All are the SAME physics import chain (scripts/scenarios.saxs_transient.py), but
# the eval protocol / policy definitions drifted. This table is the ground
# truth of what each report actually ran under.
HISTORICAL = {
    "Admission_full": dict(
        # scripts/baselines_openloop.py, script's N_EP=30 with range(N_EP) => 0..29
        eval_seeds="range(0, 30)", n_noise=3,
        random_policy="pp.make_random(rng.default_rng(ns)), single-rng-per-noise",
        mean_timed="grid search over q x t_scan (best on train seeds)",
        notes="random 0.02 comes from a single-noise-seed RNG shared across all "
              "seeds -> low-diversity fixed schedule that mostly misses.",
    ),
    "R3": dict(
        eval_seeds="range(200, 230)", n_noise=3,
        random_policy="pp.make_random per-noise (same as Admission)",
        mean_timed="grid over qc x t_scan; reports mt_id computed on eval seeds",
        head_arm="proper feature update loop (prev_feat from actual observation)",
        notes="head 0.64 on 200..229 with correct featurizer.",
    ),
    "MRAD_round1_smoke": dict(
        eval_seeds="range(300, 300+n_episodes)", n_noise=3,
        random_policy="_p_random(seed_bias) — SEEDED ONCE at policy construction "
                     "and reused across every (s, ns) -> deterministic",
        mean_timed="fixed (qc=0.033, t_scan=8) — NOT re-grid-optimized",
        head_arm="omitted",
        notes="random 0.57 = fixed lucky draw. mean-timed at 0.033/8 -> different "
              "id-rate from R3's optimized mean-timed. Head absent.",
    ),
    "MRAD_round2_patched": dict(
        eval_seeds="range(200, 200+n_episodes)  # patched to R3 range",
        random_policy="_p_random(s*10_000+ns) fresh per episode (Patch 1 fix)",
        mean_timed="fixed (qc=0.033, t_scan=8)",
        head_arm="present but prev['feat'] never updated -> head reads all-zero "
                "features every step (BUG). Runs essentially open-loop with "
                "learned time-varying preferences.",
        notes="Explains head 0.93 = open-loop learned schedule that happens to "
              "identify often on 200..229. NOT genuine adaptivity.",
    ),
}


def as_dict() -> dict:
    return dict(CANONICAL)
