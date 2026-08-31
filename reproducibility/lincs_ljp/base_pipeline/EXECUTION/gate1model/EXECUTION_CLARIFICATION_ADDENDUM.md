# Complete-case primary execution amendment

Protocol: `LINCS_LJP_GATE1_COMPLETE_CASE_EXECUTION_AMENDMENT_V2_20260820`

The Gate 1 estimand is limited to the fixed complete-case frame: 105 singleton components, 105 direct identifiers and 4,049 episodes. The four frozen partitions contain 42, 21, 21 and 21 components. Only this primary frame may be partitioned, modeled, predicted, assigned actions, registered, or evaluated.

The post-quality-filter `X∩Z` records without `M` are represented only by a structural aggregate: 2 direct identifiers, 2 components and 70 episodes, with zero overlap with the primary identifiers and components. One identifier is from the cross-source candidate inventory and one is signature-only. Their identifiers are not returned. They receive no partition, action, registry or sensitivity authorization.

The claim remains conditional on observed `M`; missing-only generalization, missing-at-random, missingness-robustness and transport-to-excluded-identifiers claims are not made.

The stage-time primary `E=0` rule is unchanged. A selected structurally unevaluable primary episode is evaluated least favourably with false indicator 1, gross gain −2 and net value −2.02.

Before confirmatory outcome access, the backend commits exactly the CERTIFICATION/PRIMARY and FINAL_LOCK/PRIMARY registries. Support and outcome projections contain primary fields only. Terminal success is `FINAL_PASS_COMPLETE_CASE_ONLY` with detail `FINAL_PRIMARY_COMPLETE_CASE_GATES_PASS`.
