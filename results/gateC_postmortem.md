# Gate C postmortem — Phase C0.1

**Verdict: FAIL (qualified), and I am STOPPING here per protocol — not building Phases D–H.**

The pilot's headline claim — *a decision-level coherence gap predicts closed-loop
failure beyond what prediction-space metrics predict* — is **not supported** by
C0.1, and is **weakly contradicted**. But the failure is confounded and
underpowered in specific ways documented below, so this kills *this
operationalization*, not necessarily the underlying phenomenon. Read all of §3
before deciding what (if anything) to salvage.

## 1. This is a VALID result (unlike C0)

- **V1 PASS** (task valid): oracle 0.80, oracle−random +0.47, κ-peaked 1.00.
- **V2 PASS** (population valid): best-quartile posterior rank-center-dev 0.012;
  graded regret varies (range 28→48, CV 0.15); id-rate spans 0.00→0.88.

The floor artifact that made C0 untestable is gone. Regret has resolution.
So the pre-registered FAIL condition — "prediction metrics predict regret as
well as G" — is now meaningfully checkable, and it is met.

## 2. The headline numbers (primary bank; full bank agrees)

| measure | partial Spearman with regret (| L_obs, ECE, ens_var) | within-band quartile ratio |
|---|---:|---:|
| raw G | +0.14  [−0.47, +0.47] | 1.02× |
| bounded companion (decision-changed frac) | +0.03  [−0.65, +0.10] | 1.00× |
| — plain Spearman: **ECE→regret** | **+0.75** | — |
| — plain Spearman: ens_var→regret | +0.67 | — |
| — plain Spearman: L_obs→regret | +0.36 | — |

Neither the unbounded (G) nor the pre-registered bounded companion beats the
prediction metrics. A **calibration** metric (ECE) is the strongest predictor of
closed-loop regret. That is the opposite of the thesis.

## 3. WHY it failed — three mechanisms, in order of importance

### 3a. The population signal is a backbone confound (biggest issue)

The ECE→regret correlation is driven almost entirely by NPE-vs-ensemble:

| backbone | L_obs | ECE | id-rate | regret | dec_frac |
|---|---:|---:|---:|---:|---:|
| npe | 1426 | 0.023 | 0.67 | 36.2 | 0.629 |
| ensemble | 2281 | 0.154 | 0.15 | 46.6 | 0.629 |

Ensembles are worse at **everything** — worse one-step prediction (L_obs 2281 vs
1426), worse calibration, worse closed-loop. They are **not** "prediction-accurate
but incoherent"; they are just worse models. So the population-level "prediction
metrics predict regret" is really "ensembles are bad across the board, and ECE
happens to track that." This confound means the population result cannot
cleanly support OR refute the thesis.

### 3b. The ensemble arm is likely crippled by my extraction (not a clean test)

Ensemble id-rate 0.15 is implausibly low given ensemble val-NLL (0.75–1.56) is
as good as or better than NPE. The suspect is the ensemble → `ModelBelief`
extraction: I aggregate 5 members via a log-mean-exp mixture and convert
`−2·log q_mixture` to χ². A mixture of sharp Gaussians produces a ragged
log-density on the candidate pool, so the consistent set (and hence `I[b̂]`) is
mis-shaped. **This is an implementation artifact, not evidence about deep
ensembles.** Any future run must fix ensemble extraction before the ensemble arm
counts.

### 3c. The coherence measure conflates "different" with "worse" (deepest issue)

**Every model has dec_frac ≈ 0.63 — including the best NPE (id 0.88).** A model
that identifies the true state 88% of the time still disagrees with the oracle's
*specific action* on 63% of steps. That is not incoherence; it is that **the task
admits many successful action paths**, and the κ-greedy model simply takes a
different-but-valid one.

Both G and dec_frac measure **divergence from the oracle's action trajectory**.
That is oracle-mimicry, not decision quality. Because success decouples from
path (many paths identify), these measures decouple from regret **by
construction** — which is exactly what we observe:
- `Spearman(dec_frac, id_rate) = −0.58` — some signal, but…
- …it is dominated by a **constant offset** (~0.63 for all), so within-band
  spread is ~0 (quartile ratio 1.00×), and controlling for ECE it adds nothing
  (+0.03).

The right operationalization of "coherence" is **decision-quality divergence**
(regret of the model's chosen action under the oracle's value / true state), not
argmax-agreement with the oracle's path. This touches how G is defined (still
via ‖·‖_π and γ — not a new primitive, a different reduction) and is a decision
for you, not me.

### 3d. Underpowered within backbone

Within NPE alone (n=12, backbone controlled), nothing predicts regret cleanly:
G +0.09, dec_frac −0.36, L_obs −0.53, ECE +0.09 — signs inconsistent, all within
noise at n=12. The design (24 models, but only 12 per backbone) cannot resolve a
within-backbone effect. A real test needs backbone-matched, prediction-matched
models and more of them.

## 4. What is genuinely established

- The task is a valid measurement ground (V1/V2). That work is reusable.
- Graded regret (F3) works and has resolution.
- **Negative for the pilot claim as operationalized:** divergence-from-oracle
  coherence (G and its bounded companion) does not predict closed-loop regret
  beyond prediction metrics.
- A specific, likely-fatal flaw in the operationalization was identified (3c):
  G measures oracle-path-mimicry, which decouples from decision quality.

## 5. What is NOT established (do not overclaim the negative)

- We did **not** show the underlying phenomenon (prediction-accurate but
  closed-loop-incoherent beliefs) is absent. The test was confounded by
  backbone (3a), crippled on the ensemble arm (3b), used a coherence measure
  that decouples from quality by construction (3c), and was underpowered (3d).

## 6. Cheapest disambiguating follow-ups (for discussion — I am NOT running these)

Ranked by information-per-hour:

1. **Redefine coherence as decision-quality divergence**, not oracle-argmax
   agreement: `e_t = σ(d*(s*); s*) − σ(d̂; s*)` — the oracle-scored quality lost by
   taking the model's action instead of the oracle's. Still inside ‖·‖_π/γ. This
   directly fixes 3c and is a ~1-day code change + a re-eval on cached
   checkpoints (now saved to `results/phaseC0.1/checkpoints/`).
2. **Fix ensemble extraction** (3b) — validate ensemble id-rate recovers toward
   NPE before trusting that arm.
3. **Backbone-matched, prediction-matched population**: select models to equalize
   L_obs across a coherence range, so the headline isn't a backbone proxy.

## 7. Decision

Per the pre-registered protocol (FAIL → postmortem → STOP, do not build D–H),
I am stopping. Phases D–H are **not** started. Checkpoints, data cache, and all
metrics are saved for a follow-up if you choose one of §6.

My recommendation: the pilot's real lesson is **§3c — the coherence gap was
operationalized as oracle-path-mimicry, which is provably decoupled from
decision quality on a multi-path task.** Before declaring the thesis dead, I'd
run §6.1 (redefine coherence as quality divergence) on the saved checkpoints —
it's cheap and it is the single change most likely to change the verdict. If it
still fails, the thesis is in serious trouble.
