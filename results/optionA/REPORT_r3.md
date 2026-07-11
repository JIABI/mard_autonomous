# R3 — continuous q*-field head: REPORT

## Verdict: **FAIL** (the distilled interface does not capture the oracle's adaptive value)

The oracle's adaptive advantage is real, but it **does not distill into a
deployable learned head** on this assay. Both the κ-field head and a plain
amortized posterior underperform the trivial mean-timed baseline on held-out
episodes. Per the binding exit condition, the learned-method line closes; the
paper is the characterization + the oracle existence proof, WITHOUT a learned
interface contribution.

## Results (held-out seeds 200–229 × 3 noise)

| arm | id-rate |
|---|---|
| oracle (belief + interface, ceiling) | 0.97 |
| **mean-timed (the rival)** | **0.80** |
| amortized-posterior (NPE-style + σ) | 0.67 |
| **head + σ (distilled κ-field)** | **0.64** |
| best constant | 0.14 |
| random | 0.03 |

- **head − mean-timed = −0.16 [−0.28, −0.03]** — head LOSES, CI-disjoint. (FAIL cond.)
- **head ≤ amortized** (0.64 ≤ 0.67). (FAIL cond: distilled framing does not beat SBI+rule.)
- **Not genuinely adaptive:** scan-center diversity = 4, corr(scan center, true q*)
  = +0.14, scans-in-window 0.89, scan-time std 4.6. The WHEN signal transferred
  (scans land in-window 0.89, times vary), but the WHERE signal did NOT — the
  field's argmax barely tracks q* (corr 0.14, only 4 distinct centers). (FAIL
  cond: pseudo-adaptive on the load-bearing output.)

## Why it failed (and why it is informative)

The value decomposition said WHERE (q*-tracking) is the primary lever (+0.34) and
Gate B measured its observability at only R² 0.21 (live steps). The head had to
learn precisely that noisy signal — and it could not distill it into a tracker
good enough to beat a distribution-timed open-loop policy. The WHEN signal
(strongly observable, AUC 0.84) DID transfer (scans-in-window 0.89), but WHEN
alone is not enough (timing-only oracle was 0.78, and mean-timed already exploits
timing to 0.80 here).

So the honest picture across the arc:
- **Oracle existence proof holds** (0.97 vs mean-timed 0.80, +0.17 on these seeds;
  +0.39 on the Gate-A seeds).
- **The learned/deployable interface fails** — the gap between "an oracle with
  the full belief can do it" and "a learned head can do it" is large here because
  the load-bearing WHERE signal is only modestly observable. The plain amortized
  posterior fails too, so this is not merely a κ-field-parameterization problem.

## Honest caveats

- This is ONE head implementation (GRU + 16-knot field, 5-ensemble, 1 DAgger
  round). A heavier head might close some gap. But BOTH learned arms failing,
  plus the Gate-B R²=0.21 observability ceiling, point to a genuine
  distillation-difficulty, not just an under-tuned net. The binding exit
  condition forbids further iteration.
- mean-timed = 0.80 on these eval seeds is higher than the 0.53 on the Gate-A
  seeds — the held-out seed set happens to favour mean-timed. The oracle still
  beats it (+0.17), so the assay's adaptive value holds; the head simply does not
  capture it. Reporting both seed sets avoids cherry-picking.

## Consequence

Per the binding exit condition (R3 was the final phase), the method line closes.
The publishable contribution is the CHARACTERIZATION:

1. Two falsification-earned admission criteria — **ridge-mobility** and
   **non-substitutability** — for when identifiability-aware adaptive measurement
   matters.
2. The full **counterexample ledger** (universal incoherence; belief-regularization
   impossibility; distillation constant-collapse; contrast-matching m-independence;
   accumulation-substitutability).
3. A constructive **oracle existence proof** on the dose-limited transient assay
   (both criteria met → adaptive oracle dominates the full open-loop family;
   Gate A A2 +0.39; Gate B observability PASS; value decomposition WHERE+WHEN).
4. A **negative on the deployable learned interface**: the oracle's advantage
   does not distill into a head that beats the trivial rival, because the
   load-bearing q*-tracking signal is only modestly observable — itself a
   finding about the limits of learned identifiability interfaces.

No paper skeleton is sketched (reserved for a PASS). Stopping at the verdict per
protocol; all artifacts and scripts preserved as the evidence base.
