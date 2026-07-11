# Rv2 — Gate A probe: STOP (pre-probe finding, A2 not reachable as built)

## Status

Gate A cannot be assessed as built, for a reason more fundamental than a tuning
miss: **the oracle-interface controller underperforms a constant policy.** An
oracle can always fall back to a constant action, so if it loses to one, the
interface's action-value is misaligned with identification value. That must be
resolved before A2 (oracle − best history-independent ≥ 0.25) is even meaningful.

## The numbers (small pre-probe, v2 assay, continuous contrast)

| policy | id-rate |
|---|---|
| **oracle continuous-κ field** | **0.17** |
| constant (qw=1 mid-q, c=0.2) | **1.00** |
| constant (qw=2 high-q, c=0.2) | 1.00 |
| constant (qw=1, c=0.5) | 0.50 |
| oracle corr(chosen c, m) | +0.27 (weak) |

The oracle's chosen contrast oscillates to the **extremes** (c ∈ {0.02, 0.98})
while the hidden matching point m ≈ 0.50. It systematically avoids the
identifying contrast.

## Root cause — the κ primitive rewards LOUD, not INFORMATIVE, contrast

κ(a) = ‖F_a(z⁺) − F_a(z⁻)‖²_{Σ_a} / c(a) is the decision-pushforward sensitivity
the whole project is built on. Ported to a continuous contrast axis it is
**dominated by signal scale, not discrimination**:

- At **extreme** contrast, both witness structures scatter strongly (large
  Δρ²), so the absolute intensity difference ‖ΔF‖² is large — even when their
  *shapes* are similar. The Σ⁻¹ (∝ 1/I) weighting does not fully cancel this, so
  κ peaks at the extremes.
- At the **matching** contrast (c ≈ m), the shell is contrast-matched → weaker
  scattering → smaller absolute ‖ΔF‖ — even though this is exactly where the
  *class* degeneracy breaks (core-shell collapses to core-only, which a
  polydisperse twin cannot mimic).

So κ points to the loudest action, identification needs the most *informative*
one, and in the contrast-variation regime these are opposite. This is why the
oracle picks c ∈ {0.02, 0.98} and fails to identify.

## Why this is a finding, not a bug

The witness-based κ = ‖ΔF‖²_Σ is *the* one primitive (‖·‖_π is built from it).
The result says: **on a continuous physical action axis where discrimination
comes from a contrast-match (revelation-by-absence), the identifiability
primitive is not aligned with identification value.** It rewards high-SNR
measurements over high-information ones. That is a substantive limitation of the
decision-pushforward-sensitivity object itself, surfaced the moment the action
space stopped being a curated discrete menu.

## Secondary finding — contrast-matching is not the binding constraint here

A constant (qw=1 or qw=2, low contrast) identifies 100% across episodes with
varying m. So in this construction the class degeneracy is broken by the
**q-window** (form-factor content), not by contrast-matching. To make
contrast-matching binding, the twin would have to be confusable at *all* q
except at the matched contrast — a genuine contrast-variation degeneracy (two
structures with identical I(q) at reference contrast, divergent only when the
shell is matched out). Constructing that is real scattering-physics design, and
even if built, finding #1 means the κ oracle still would not exploit it.

## The decision this forces (why I am stopping for go/no-go)

Both fixes are design decisions that are yours, not mine to assume:

1. **Redefine the interface's action-value toward information gain** about the
   identity (expected consistent-set / class-ambiguity reduction per cost). This
   would make the oracle pick the matching contrast — but it moves the primitive
   toward EIG/BOED, exactly the family the thesis positioned itself *against*
   ("why not just SBI+EIG"). Is that acceptable, or does it collapse the
   contribution?
2. **Redesign the degeneracy** so the maximum-‖ΔF‖ contrast coincides with the
   identifying contrast (align the physics to the existing primitive). Possible
   but delicate, and it narrows the claim to degeneracies where loud = informative.
3. **Accept this as a terminal finding:** the decision-pushforward-sensitivity
   primitive does not drive adaptive measurement value on a continuous physical
   action axis when discrimination is revelation-by-absence. Combined with the
   D-pilot (belief-regularization wrecks prediction) and Rethink-2 (distillation
   collapses to a constant; assay can't require adaptivity), this would close
   the project: the identifiability functional, as operationalized, does not
   yield a trainable, adaptivity-driving advantage.

## What was built (reusable regardless of decision)

- `idcoh/dynamics_v2.py` — history-contingent assay with a hidden, drifting
  per-episode matching point m_t (defeats constant + first-obs by construction).
- `idcoh/rv2.py` — continuous-contrast action, continuous κ*(c) field with FM4
  instrument-resolution smoothing, global-vs-local-max margin, pluggable-policy
  episode runner.
- `latent.shell_sld_override` — widens the hidden m range for v2 without
  touching v1.

Per the strict gate ordering, no Gate B and no head work were started. Stopping
for go/no-go on which of the three above (or a different call) to take.
