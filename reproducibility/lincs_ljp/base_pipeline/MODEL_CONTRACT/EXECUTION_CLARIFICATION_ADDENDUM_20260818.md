# Complete-case estimand execution amendment V2

Protocol: `LINCS_LJP_GATE1_COMPLETE_CASE_EXECUTION_AMENDMENT_V2_20260820`

Status: outcome-unopened amendment. The V1.2 safe return stopped at structural mapping; development, certification and final outcomes remained unopened. This amendment changes the frame boundary but no official source, X/Z/M representation, split algorithm or quota, learner, comparator, threshold, numerical implementation, endpoint, FDP/value rule, support threshold or primary stage-time E=0 treatment.

The estimand scope is `FIXED_COMPLETE_CASE_105_COMPONENT_FRAME_ONLY`: 105 complete-XZM singleton components and 4,049 primary episodes. Only these components receive the deterministic 42/21/21/21 allocation and only these episodes may enter model fitting, action maps, registries, support, FDP or value evaluation.

The two missing-only singleton IDs and their 70 XZ-without-M episodes have zero overlap with the primary IDs and components. They are outside the estimand and are not partitioned. No action, registry or sensitivity calculation is authorized for them, and the analysis is not expanded to 107 components or 4,119 episodes.

The structural return may contain only the exact identifier-free `excluded_xz_without_m` aggregate specified in `../DATA_CONTRACT/COMPLETE_CASE_EXCLUSION_CONTRACT_V2.json`. Its fixed mapping-PASS values are 2 components, 2 direct IDs, 70 episodes, zero overlap with primary components and direct IDs, one cross-source candidate-inventory direct ID, one signature-only direct ID, role `DESCRIPTIVE_OUT_OF_ESTIMAND_LIMITATION`, no identifiers, and all partition/action/registry/sensitivity authorization flags false. Until source mapping completes, those numeric fields are null; the scope, role and prohibition flags remain fixed.

The primary action map remains outcome-locked. If a locked primary CERTIFICATION or FINAL_LOCK episode later becomes unevaluable after action hashing, a selected `E=0` episode retains false indicator 1, gross gain -2 and net value -2.02; an inactive episode contributes zero. This does not bring a pre-excluded episode into the primary frame.

Any later scientific claim is conditional on M observability within the 105-component complete-XZM frame. Missing-only generalization is `NOT_CLAIMED`; missing-at-random, missingness robustness and transport to the two excluded IDs are not supported.
