"""Stage-1 v2 plan freeze: bind v1 code/output hashes, frozen D2 hashes, corrigendum plan/config
hashes, cost scenarios, baseline identity rules, estimand definitions, bootstrap plan, H scenarios,
no-best-lambda and no-new-generation rules. --write / --verify (fail-closed)."""
from __future__ import annotations

import json
import sys

import v2_common as C


def build():
    cfg = C.config()
    return {
        "schema": "D2_V4_STAGE1_V2_PLAN_FREEZE_MANIFEST_V1",
        "run_role": "DESCRIPTIVE_EXPLORATORY_BASELINE_COST_ESTIMAND_CORRIGENDUM",
        "confirmatory": False, "author_signed": False, "new_generation_experiment": False,
        "plan_md_sha256": C.sha256_file(C.PLAN_MD),
        "config_sha256": C.sha256_file(C.CONFIG),
        "code_lineage_sha256": {rel: C.sha256_file(C.ROOT / rel) for rel in C.CODE_FILES
                                if (C.ROOT / rel).is_file()},
        "frozen_d2_manifest_sha256": C.sha256_file(C.D2_FREEZE),
        "frozen_d2_source_tree_sha256": C.tree_hash(C.SRC),
        "d2_config_sha256": C.sha256_file(C.D2_CONFIG),
        "amortization_contract_sha256": C.sha256_file(C.AMORT),
        "v1_code_tree_sha256": C.v1_code_tree_hash(),
        "v1_output_tree_sha256": C.tree_hash(C.V1_OUT),
        "cost_scenarios": cfg["cost_scenarios"],
        "baseline_identity_rules": cfg["baseline_identity_rules"],
        "estimand_definitions": cfg["estimand_definitions"],
        "lambda_grid": cfg["core_lambda_grid_v1"],
        "bootstrap_seed": cfg["bootstrap"]["seed"], "bootstrap_reps": cfg["bootstrap"]["reps"],
        "h_scenarios": cfg["h_scenarios"],
        "no_best_lambda_rule": True, "no_new_generation_rule": True,
        "output_dir": "outputs/d2_v4_selector_frontier_stage1_v2_corrected",
    }


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "--verify"
    m = build()
    if mode == "--write":
        C.PLAN_FREEZE.write_text(json.dumps(m, indent=2))
        print(json.dumps({"v2_plan_freeze": "WRITTEN",
                          "frozen_d2_source_tree_sha256": m["frozen_d2_source_tree_sha256"][:16],
                          "v1_output_tree_sha256": m["v1_output_tree_sha256"][:16]}, indent=2))
        return 0
    if not C.PLAN_FREEZE.is_file():
        print(json.dumps({"v2_plan_freeze": "MISSING"})); return 2
    on_disk = C.load_json(C.PLAN_FREEZE)
    drift = [k for k in ("plan_md_sha256", "config_sha256", "frozen_d2_manifest_sha256",
                         "frozen_d2_source_tree_sha256", "d2_config_sha256", "amortization_contract_sha256",
                         "v1_code_tree_sha256", "v1_output_tree_sha256", "cost_scenarios",
                         "baseline_identity_rules", "estimand_definitions", "lambda_grid",
                         "bootstrap_seed", "bootstrap_reps", "h_scenarios")
             if on_disk.get(k) != m.get(k)]
    print(json.dumps({"v2_plan_freeze": "OK" if not drift else "DRIFT", "drift": drift,
                      "frozen_d2_source_tree_sha256": m["frozen_d2_source_tree_sha256"][:16]}, indent=2))
    return 0 if not drift else 3


if __name__ == "__main__":
    raise SystemExit(main())
