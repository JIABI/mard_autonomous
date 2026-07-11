# Rethink 2 — distilled interface head: REPORT

## Verdict: **FAIL** (the apparent success is a trivial-policy artifact)

The distilled head did **not** learn the identifiability interface. It collapsed
to a **constant open-loop policy** — it fires the same single action on 100% of
steps — which happens to reach near-oracle identification in this assay. Its
outcome numbers (beats the incumbent, closes >50% of the id gap) are real but
**spurious**: they come from a constant schedule, not from a learned decision-
aware interface. Per protocol I am stopping; do NOT build E–H.

This is a *deeper* FAIL than the pre-registered binary anticipated (none of the
literal FAIL triggers fired), and it is more informative: it also reveals the
assay itself cannot validate the method.

## The outcome table (why it looked like it might work)

| bank | arm | id | gated regret | dec-frac |
|---|---|---|---|---|
| primary | head Φ_head | 0.75 | 18.2 | 0.834 |
| | incumbent I[b̂] | 0.69 | 20.7 | 0.691 |
| | oracle (ceiling) | 0.88 | 17.2 | 0.000 |
| | random (floor) | 0.38 | 28.8 | — |
| full | head Φ_head | 0.77 | 17.3 | 0.823 |
| | incumbent I[b̂] | 0.70 | 20.5 | 0.693 |
| | oracle (ceiling) | 0.83 | 17.4 | 0.000 |
| | random (floor) | 0.47 | 26.0 | — |

id-gap closed +0.73 (primary) / +0.85 (full); head beats incumbent on id AND
gated regret. Taken alone this looks like a PASS-adjacent result — which is why
the diagnosis below matters.

## The smoking gun — head learned a CONSTANT policy

On 10 held-out primary episodes (200 decision steps):

| policy | distinct actions used | most-common action share |
|---|---|---|
| **head** | **1** | **100%** (action 20 on every step) |
| oracle | 9 | 26% |

Action 20 = contrast 6.3, q∈(0.01, 0.12), count 30 — a cheap high-contrast mid-q
measurement. The head fires it every step regardless of history. It is an
open-loop schedule, not an adaptive interface.

## Per-field characterization (head vs oracle at head-visited states, n=200)

| field | agreement / error | meaning |
|---|---|---|
| κ argmax agreement | **0.00** | head never picks the oracle's action (it's constant; oracle varies) |
| κ top-3 overlap | **0.00** | head's top actions never overlap the oracle's |
| κ rank Spearman | 0.14 | κ field barely correlated with oracle |
| ρ relative error | 0.78 | ρ̂ poorly learned |
| witness class-pair accuracy | **0.85** | the ONE thing it learned — which classes are confusable |

The head learned the easy auxiliary (witness = trajectory phase) but **not the
decision-relevant κ field**. With no useful κ gradient signal beating the
constant solution, it defaulted to a constant κ̂ → constant action.

## Two findings, both negative for the current plan

1. **Distillation did not learn the functional.** A head trained on oracle
   traces with the pushforward-seminorm loss (+ margin weighting + DAgger)
   collapsed to a constant policy. DAgger added nothing (BC and BC+DAgger eval
   identical) — not because it is on-policy robust in a good way, but because a
   constant policy has no distribution shift to correct.
2. **The assay cannot validate the method.** A single constant action reaches
   id 0.75 vs the oracle's 0.88 — adaptivity buys only **+0.13**. In an assay
   where a constant schedule is nearly as good as the adaptive oracle, **no
   interface-learning method can be distinguished from a constant baseline**,
   because there is almost nothing for adaptivity to win. This is the root
   problem: the closed loop here does not strongly require the identifiability
   functional the whole project is about.

## Why the constant policy nearly ties the oracle (mechanism)

V1b separation (oracle − random = +0.47) came from budget scarcity punishing
random's *wasted* measurements. But a constant *good* action is not wasteful, so
it sidesteps exactly the weakness V1 tested for. The oracle's advantage over a
good constant action is small because most of the identification signal in this
scenario is available from one well-chosen contrast+q window, applied
repeatedly. The degeneracy is real (V1c κ-peaked), but breaking it does not
require *adapting* the action over time — one good action suffices.

## Recommendation: STOP the current method line

Three rethinks have now failed or been undercut:
- belief-space coherence regularization (D-pilot): wrecks prediction;
- distilled interface head (this): collapses to a constant policy, and the
  assay can't tell a learned interface from a constant one.

Before ANY further method work, the **assay** must be redesigned so that
**adaptive** measurement is decisively better than the best constant action
(a large oracle-vs-best-constant-schedule gap, not just oracle-vs-random).
Candidate fixes: a moving/branching hidden state that no single action tracks;
per-step-varying informative windows (so the best action changes with belief);
action costs that make the best-single-action strategy infeasible within budget.
Until such an assay exists, the identifiability-coherent-world-model thesis
cannot be validated OR cleanly killed — a constant baseline confounds every
comparison.

## Honest bottom line

The distilled head did not learn the interface; its apparent gap-closure is a
constant-policy artifact (action 20, 100% of steps; κ-argmax agreement 0.00 with
the oracle). Worse, the assay is revealed too weak to require adaptivity (best
constant action ≈ oracle), so it cannot validate the method even in principle.
The NMI framing does not survive on this evidence, and the immediate blocker is
the assay, not the head. Stopping for go/no-go.
