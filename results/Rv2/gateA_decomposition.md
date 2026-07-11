# Rv2 Gate-A decomposition (P0–P3): corrected finding — I RETRACT "primitive rewards loud"

The decomposition was right: my Gate-A writeup conflated three failures and blamed
the wrong one. After P0–P2 the picture is different and cleaner. **The primitive
is fine. The witness is fine. The real blocker is the physics: this degeneracy's
informative action is m-INDEPENDENT, so no hidden per-episode parameter can force
adaptivity.**

## P0 — assay-gating autopsy (true cross-class twin discriminability vs c)

For the true core-shell z_cs and its best-fit polydisperse twin z_pd:

| q-window | χ²/dof @ c=0.2 | χ²/dof @ c=m(0.60) | peak c |
|---|---|---|---|
| qw0 (low-q) | 0.1 | 83.4 | 0.98 |
| qw1 (mid-q) | 0.5 | 34.7 | 0.98 |
| qw2 (high-q) | 0.8 | 0.5 | 0.98 |

A real twin exists at c=0.2 (χ²/dof 0.38 at the fit point). Discriminability rises
away from the fit point and **peaks at the contrast extreme (c=0.98), NOT at the
matching point m**. Across episodes (m ∈ {0.57, 0.60, 0.66, 0.71}) the peak is
always ~0.98; for m=0.02 it is 0.51 — **the peak location does not track m**.

**Verdict on P0:** the R1 physics did not implement revelation-by-absence, and —
more importantly — it *cannot* with this class pair. A core-shell with distinct
core/shell SLDs has a contrast-dependent *shape* (a c-weighted mix of two form
factors); a polydisperse sphere has a c-independent shape scaled by (ρ−c)². Two
such curves can only match at isolated contrasts, and their difference is
largest where the signal is loudest (extreme contrast). So discrimination is
broad and **signal-scale-peaked at the extreme, independent of m**.

## P1 — the decisive primitive question (answered by P0)

κ(c) = ‖F_c(z⁺)−F_c(z⁻)‖²_Σ / cost for the true cross-class twin **is** the
discriminability curve above (up to the 1/cost factor). It peaks exactly where
identification value is highest (the extreme). **κ is NOT misaligned — "loud"
and "informative" coincide here.** My Gate-A claim that "the primitive rewards
loud, not informative" was based on the confound P0 exposes and is **retracted**.

## P2 — witness autopsy

Over a full oracle episode the argmax-D_phys witness was **cross-class on 20/20
steps (100%)**. It already selects the decision-relevant pair. The "class-aware
witness" fix I proposed is **not needed**; that hypothesis was wrong too.

## Why the oracle appeared to lose to a constant (the real, mundane causes)

1. **m-independent informative action.** Because the best contrast is the extreme
   for (almost) all episodes regardless of m, a *constant high-contrast* policy
   is near-optimal everywhere. The oracle has no adaptive advantage to exploit —
   there is nothing hidden that changes the right action.
2. **Contrast alternation + pool density.** The oracle field is bimodal at the
   two extremes (both loud) and alternated c∈{0.02,0.98}, so no single contrast
   accumulated enough repeated signal under belief decay; meanwhile the constant
   at c=0.2 "identified" partly via a pool-density artifact (the fitting twin is
   not in the discrete 2500-sample pool). Both are engineering confounds, not a
   primitive flaw — and both are moot given cause #1.

## P3 — verdict: STOP, terminal-grade, but with the CORRECTED finding

Per the P3 rule (oracle cannot be shown to dominate constants after diagnosis),
this stops. But the finding is not the one in my Gate-A report. Precisely:

> The core-shell vs polydisperse contrast-variation degeneracy has an
> **m-independent informative action** (discrimination peaks at extreme contrast,
> not at the hidden matching point). Revelation-by-absence — the mechanism that
> would make the right action depend on a hidden per-episode parameter and thus
> *require* adaptivity — is not realized by this class pair, and cannot be by
> twin choice (contrast-dependent shape vs contrast-independent shape can't be
> matched off a few isolated contrasts). Therefore no constant-beating adaptive
> advantage exists here, which is exactly why Rethink-2 and Rv2 both collapse to
> constants. **The primitive and witness are not at fault.**

## The decision this leaves you (updated from the Gate-A three options)

- **Option 1 (redefine primitive toward info-gain / EIG) is NO LONGER
  motivated** — κ already points to the most discriminable action. Scratch it.
- **Option A (new):** find/construct a degeneracy whose informative action
  genuinely depends on a hidden per-episode parameter — i.e. discrimination
  peaked AT a hidden landmark, not at a fixed extreme. Contrast-matching with
  core-shell/poly does not do this. Candidates that might: a hidden **resonant
  q** (a structure-factor peak at a hidden spacing → informative q-window depends
  on hidden lattice constant), or a hidden **kinetic timing** where the
  informative *time* to measure is hidden. This is real assay design with
  uncertain payoff.
- **Option 3 (terminal / close the project):** accept that across the
  degeneracies reachable in this analytic scattering assay, the informative
  action is not hidden-parameter-dependent, so adaptivity is never required and
  the identifiability-coherent-world-model thesis has no home assay here. The
  primitive works; there is just nothing for it to adaptively exploit.

## Standing rule now in DECISION.md

No oracle used as ceiling/teacher until shown to dominate {random, best constant,
first-obs} on the current assay. This decomposition is the second time that rule
paid for itself — it caught a wrong "terminal" conclusion (the primitive) and
replaced it with the right one (the assay's m-independent informative action).

## Honest bottom line

I was wrong in the Gate-A report; the decomposition corrected it. The primitive
is aligned and the witness is correct. The genuine, likely-terminal obstacle is
that the available scattering degeneracies have m-independent optimal actions, so
a constant is near-optimal and adaptivity buys nothing. Whether an assay with a
hidden-parameter-dependent informative action can be built (Option A) or the
project closes (Option 3) is your call — I do not think another κ/witness/head
change is warranted on this evidence.
