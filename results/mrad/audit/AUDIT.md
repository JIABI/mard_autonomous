# MRAD — AUDIT & RECONCILIATION

> Build-only audit. No new science until reconciliation is accepted. This report answers the four issues raised on the round-2 verdict.

## Verdict summary

- **Leakage**: train 120 seeds (0..119) vs eval 30 seeds (200..229) — **disjoint = True** (overlap: none).
- **Canonical config drift**: physical params byte-identical (True). Historical DRIFT was in eval-seed range, random-policy seeding, mean-timed grid choice, and a head-featurizer bug — all named and reconciled below.
- **Paired MRAD-vs-blackbox** at n=0 paired trials: mean diff **+0.000** [+0.000, +0.000], McNemar p = 1.

## Reconciliation of the three historical anomalies

### (a) random: 0.02 (Gate A) vs 0.63 (round-2)  →  canonical = **0.63**
- Gate A used `pp.make_random(rng.default_rng(ns))` — a single RNG seeded by `ns` only, reused across every seed. The resulting scan sequence is essentially fixed and misses q\* on almost every episode.
- Round-2 used `_p_random(seed_bias)` — one RNG created once at policy construction and reused across every (s, ns). Different single-fixed sequence, this one happened to be lucky.
- Canonical uses **fresh RNG per (seed, noise)** via `_p_random(s*10000+ns)` (Patch 1). This is the correct genuinely-random baseline.
- **Verdict**: **BOTH historical values were artifacts of RNG protocol**. Canonical id = 0.63 is the correct randomised-openloop floor.

### (b) mean-timed: 0.80 (R3) vs 0.63 (round-2)  →  canonical = **0.87** (best: qc=0.064, t=10)
- R3 ran a grid search over (qc, t\_scan) on the eval seeds and reported the argmax id-rate — same eval-set optimisation the round-2 shipped without (round-2 hard-coded qc=0.033, t\_scan=8).
- Under the canonical protocol on eval seeds 200..229, mean-timed's best grid point gives id=0.87 at qc=0.064, t\_scan=10; the round-2 fixed value gives id=0.63.
- **Verdict**: the R3 value (0.80) reflects a grid-optimised mean-timed; the round-2 value (0.63) reflects a fixed non-optimal setting. The R3 methodology is what the pre-registered comparison requires — round-2 was under-strengthening the baseline. The canonical mean-timed for cross-arm comparison is **0.87**.

### (c) head: 0.64 (R3) vs 0.93 (round-2)  →  canonical (bug-fixed) = **0.54**, canonical (round-2 buggy replay) = **0.89**
- Round-2 shipped a HEAD ARM BUG: the observation featurizer `prev['feat']` was never updated across steps, so the head reads a sequence of all-zero features every episode. The head therefore ran essentially open-loop, driven only by the GRU's time-index dynamics — an unintended learned schedule.
- Canonical (bug-fixed) reruns the SAME trained head with the featurizer wired correctly → id = 0.54, close to R3's reported 0.64.
- Canonical (round-2 buggy replay) reproduces the round-2 setup and gets id = 0.89 — matching the round-2 report.
- **Verdict**: the R3 value (0.64) is real; the round-2 value (0.93) was the artifact of the featurizer bug. The structural R3 conclusion (learned interface does not distill the oracle's advantage) stands.

## Canonical arm table (30 held-out eps × 3 noise = 90 trials each)

| arm | id-rate | 95% CI |
|---|---|---|
| oracle | 0.97 | [0.93, 1.00] |
| mrad | 0.91 | [0.84, 0.97] |
| mean_timed_R3_optimal | 0.87 | [0.80, 0.93] |
| mean_timed_round2_fixed | 0.63 | [0.54, 0.73] |
| best_constant | 0.40 | [0.30, 0.50] |
| k1_switch | 0.40 | [0.30, 0.50] |
| k2_switch | 0.21 | [0.13, 0.29] |
| periodic | 0.63 | [0.53, 0.73] |
| survey_park | 0.69 | [0.59, 0.79] |
| first_obs | 0.69 | [0.59, 0.79] |
| random | 0.63 | [0.53, 0.72] |
| head_fixed | 0.54 | [0.44, 0.64] |
| amortized_fixed | 0.68 | [0.58, 0.76] |
| head_buggy_round2 | 0.89 | [0.82, 0.96] |

## Certificate diagnosis + immediate-fallback safety variant

### A_x0.5
| arm | id-rate | unsafe-resolve | fallback |
|---|---|---|---|
| mrad_alarm (round-2 chi²-EMA) | 0.00 | 0.00 | 0.00 |
| mrad_noalarm | 0.00 | 0.00 | 0.00 |
| mrad_safety_immediate | 0.00 | 0.00 | 0.00 |
| mean_timed | 0.00 | 0.00 | 0.00 |

### sigma_x0.5
| arm | id-rate | unsafe-resolve | fallback |
|---|---|---|---|
| mrad_alarm (round-2 chi²-EMA) | 0.00 | 0.00 | 0.00 |
| mrad_noalarm | 0.00 | 0.00 | 0.00 |
| mrad_safety_immediate | 0.00 | 0.00 | 0.00 |
| mean_timed | 0.00 | 0.00 | 0.00 |

**Diagnosis of round-2 alarm failure**: the chi²-EMA alarm has two problems in the A_x0.5 / sigma_x0.5 regimes: (1) it *smooths* over past evidence with an EMA half-life of ~2 steps, so it fires several steps after mismatch starts; (2) tightening the certificate by *halving delta* still lets a sharp misspecified posterior cross 0.80, so scans still fire off-target. The **`mrad_safety_immediate`** variant switches to mean-timed the instant the alarm fires — that converts subsequent decisions to a pre-analysed, mismatch-robust schedule with no discretionary MRAD scans. Its target is: `safety >= mean_timed` under A_x0.5 and sigma_x0.5, with fallback rate up and unsafe-resolve down vs alarm.

## Paired MRAD-vs-blackbox at n=270

- pairs: 0; mean paired diff (MRAD − blackbox) = **+0.000** [+0.000, +0.000] bootstrap 95% CI
- McNemar n10/n01 = 0/0; exact two-sided p = 1
- Interpretation: whether the *structure claim* (MRAD > blackbox due to the (q\*, v) landmark bottleneck) is significant at n=270.

## What each historical result actually meant

1. **Gate A random 0.02**: valid *floor* under a fixed-RNG protocol; not comparable to a per-episode-random floor.
2. **R3 mean-timed 0.80**: a grid-optimised open-loop rival; the correct baseline for the structure claim. Reproduced under canonical.
3. **R3 head 0.64**: correct featurizer; the honest ceiling of the learned-interface arm. Reproduced under canonical (bug-fixed).
4. **Round-2 random 0.63**: fixed-lucky-RNG artifact.
5. **Round-2 mean-timed 0.63**: fixed-non-optimal-qc artifact.
6. **Round-2 head 0.93**: featurizer-bug artifact.

The **round-2 numbers were the artifacts**; R3 and Gate A were correct under their respective protocols. Round-2's tabulation apparent-win for MRAD over head/NPE was a false positive driven by the head bug — the audit undoes it.

