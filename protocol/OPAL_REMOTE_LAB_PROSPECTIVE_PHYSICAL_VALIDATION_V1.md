# OPAL Remote Lab prospective physical validation V1

**OFFLINE IMPLEMENTATION DRAFT — ACCESS PENDING — NO LIVE SUBMISSION OR PHYSICAL CLAIM AUTHORIZED**

## 1. Purpose and evidence role

This study is the prospective physical evidence layer for OPAL. It asks whether
a decision rule constructed only from information available at decision time can
activate when additional experimental capacity is useful, fall back when it is
not, and improve executed physical value over a frozen fixed-capacity policy.

The offline implementation uses a synthetic fixture solely to test mechanics.
It cannot support a physical, causal, external-validation or performance claim.
The formal evidence role will not exist until Remote Lab access, capability
inspection, power certification, a signed protocol and a new hash-bound freeze.

## 2. Public interface contract

The implementation is bound to the public `causalchamber` Python client,
version 0.2.8 at commit
`9fb5d82e391bb91a89a64f2e1c9b6ae8e7aed6d6`. The official interface exposes:

- queue protocols through `Lab.new_experiment(chamber_id, config)`;
- `SET`, `WAIT` and `MSR` instructions through `Protocol`;
- submission through `Protocol.submit(tag=...)`;
- status and checksum-verified data download through `Lab`;
- real-time `Chamber.set`, `measure` and `new_batch`; queued `Batch` supplies
  `wait` and batched submission.

Offline code may build and inspect instruction strings but may not instantiate
`Lab` or `Chamber`, open the documented endpoint, read credentials or call
`submit`. Credentials, usernames, passwords and API keys are forbidden from
configuration, ledgers and readiness files.

## 3. Candidate physical decision problem

The candidate task uses the Light Tunnel Mk2. After a fixed baseline pilot, the
policy chooses how many members of a nested, pre-registered set of physical
light/polarizer settings to execute. The candidate capacities contain 1, 2 and 4
settings and are denoted K0, K1 and K2. Executed value is the best registered
target-matching reward among the settings actually measured, less the physical
action, latency and pilot costs.

This is not yet the formal action contract. The chamber identifier,
configuration, response sensor, valid ranges, settling time and quotas must be
obtained from the authenticated capability response. Any incompatible item
returns `NOT_COMPATIBLE`; it does not trigger an alternative action chosen after
seeing physical outcomes.

## 4. Deployment-isomorphic information

The deployable score \(S^{\mathrm{dep}}\) may use only:

1. the pre-specified target/context;
2. baseline measurements acquired before the K decision;
3. registered metadata available before execution.

The evaluation-only full-capacity characterization, truth stratum, oracle
headroom, selected-action measurements and locked-validation outcomes are
forbidden. The assignment ledger is sealed before the selected physical
protocol is joined to its measurements.

Non-finite scores, missing required inputs, unsupported chamber states and
out-of-domain pilots force the development-selected fixed K.

## 5. Prospective family, randomization and measured value

One independently reset physical campaign is one inferential family. Repeated
sensor reads, frames and settings within a campaign are clustered measurements,
not independent samples.

Calibration uses registered forced exploration over K0/K1/K2 with known
propensity. Locked validation randomizes each family between:

- `ARM_OPAL`: execute the action selected from \(S^{\mathrm{dep}}\);
- `ARM_FIXED`: execute the frozen development-selected fixed K.

The arm propensity is recorded before execution. A separate, costed full-K2
characterization protocol is run for each family solely to assign NULL,
AMBIGUOUS or POSITIVE opportunity status. Its measurements cannot be used by the
deployment policy.

Policy value relative to fixed K is estimated from the randomized arms using
the registered propensity. Active selection, fallback, false activation in the
NULL stratum and executed value are all reported. No recovered fraction is
defined unless the measured positive-opportunity denominator is finite and
strictly positive under the identical cost contract.

## 6. Claims and stopping rules

The intended binding risk statement is a one-sided family-level upper
confidence bound for false activation in the NULL population. Sensitivity and
active selection in POSITIVE opportunity are estimation targets, not binding
pass/fail gates. Executed value versus fixed K is reported with a
randomization-compatible family-level interval.

The study fails closed if:

- a candidate physical action or response is unsupported;
- calibration and locked-validation families overlap;
- propensity is absent or inconsistent with the committed seed;
- characterization enters the decision information set;
- family-level power or quota feasibility fails;
- any code/config/protocol hash drifts after freeze;
- physical output is missing, incomplete or fails checksum validation.

Adverse or inactive results are sealed and reported. There is no threshold
retuning, action remapping or replacement validation run after results are
observed.

## 7. Power and cost

The offline stage reports a grid of quota scenarios only. It does not freeze a
sample size because physical variance, session duration, queue limits and price
are not yet authenticated. The final calculation must include:

- independent calibration and locked-validation family counts;
- exact NULL-risk assurance;
- randomized-arm executed-value precision;
- full characterization, pilot, reset and failed-session costs;
- queue and wall-time limits.

The final sample sizes and cost ceiling are frozen after capability inspection
and before the first physical calibration experiment.

## 8. Governance sequence

1. Complete public-package contract audit, power scenarios and synthetic smoke.
2. Emit only
   `READY_FOR_REMOTE_LAB_ACCESS_COMPATIBILITY_CHECK` with
   `formal_physical_evaluation_permitted=false`.
3. After access, export a credential-free capability snapshot.
4. Validate the snapshot; fill only the fields explicitly listed as
   access-dependent.
5. Complete power certification and author approval; hash-freeze code, protocol,
   configuration, physical actions and cost ceiling.
6. Register hashes of secret calibration and validation seeds. Raw seeds remain
   outside the repository.
7. Run calibration, freeze the threshold, then run independent validation once.
8. Seal all outcomes irrespective of result.

The offline runner contains no authorized path that can perform steps 6--8.

## 9. Offline operator commands

From the `OPAL_G3` directory:

```bash
./run_opal_remote_lab_offline.sh --protocol-audit
./run_opal_remote_lab_offline.sh --power-scenarios
./run_opal_remote_lab_offline.sh --smoke-only
./run_opal_remote_lab_offline.sh --readiness
```

After access approval, fill a copy of
`config/opal_remote_lab_capabilities.template.json` using credential-free
metadata only, then run:

```bash
./run_opal_remote_lab_offline.sh --access-check \
  --capabilities /absolute/path/to/credential_free_capabilities.json
```

A passing compatibility audit still does not authorize physical submission. It
only supplies the inputs for the final cost, power, action and protocol freeze.
