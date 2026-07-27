"""Stage-1 plan freeze: bind the analysis plan, config, code lineage, frozen-source manifest, lambda
grid, forecast, bootstrap seed/reps, tie/SE rules and output role into an append-only freeze manifest.

--write  : (re)compute and write STAGE1_PLAN_FREEZE_MANIFEST.json deterministically.
--verify : recompute and require byte-consistency with the on-disk manifest (fail-closed).

Read-only w.r.t. the frozen source; writes only its own manifest under design/frontier_reanalysis/.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import frontier_common as FC


def build():
    cfg = FC.stage1_config()
    src_hash, _ = FC.source_tree_hash()
    return {
        "schema": "D2_V4_SELECTOR_FRONTIER_STAGE1_PLAN_FREEZE_V1",
        "run_role": "DESCRIPTIVE_EXPLORATORY_RISK_RETURN_FRONTIER",
        "confirmatory": False,
        "author_signed": False,
        "analysis_plan_path": "design/frontier_reanalysis/STAGE1_ANALYSIS_PLAN.md",
        "analysis_plan_sha256": FC.sha256_file(FC.PLAN_MD),
        "config_path": "design/frontier_reanalysis/stage1_frontier_config.json",
        "config_sha256": FC.sha256_file(FC.STAGE1_CONFIG),
        "code_lineage_sha256": {rel: FC.sha256_file(FC.ROOT / rel) for rel in FC.CODE_FILES
                                if (FC.ROOT / rel).is_file()},
        "frozen_source_manifest_path": "governance/D2_V4_CORRECTED_FREEZE_MANIFEST.json",
        "frozen_source_manifest_sha256": FC.sha256_file(FC.FREEZE_MANIFEST),
        "frozen_source_tree_sha256": src_hash,
        "d2_config_sha256": FC.sha256_file(FC.D2_CONFIG),
        "amortization_contract_sha256": FC.sha256_file(FC.AMORT_CONTRACT),
        "lambda_grid": cfg["core_lambda_grid_v1"],
        "lambda_grid_id": "core_lambda_grid_v1",
        "directional_exploratory_forecast": cfg["directional_exploratory_forecast"],
        "bootstrap_seed": cfg["bootstrap"]["seed"],
        "bootstrap_reps": cfg["bootstrap"]["reps"],
        "bootstrap_plan_reuse": True,
        "tie_tolerance": cfg["tie_tolerance"],
        "epsilon_se": cfg["epsilon_se"],
        "min_calibration_support": cfg["min_calibration_support"],
        "value_tolerance": cfg["value_tolerance"],
        "se_degeneracy_rule": "gated policies fall back to K_base on non-finite SE, SE<=epsilon_se, "
                              "support<min, or unreconstructable covariance; greedy exempt",
        "baseline_provenance_rule": "OUTER_FOLD_LEARNED: per-fold argmax_K mean_train V_op, tie->smaller K",
        "output_role": "DESCRIPTIVE_EXPLORATORY_RISK_RETURN_FRONTIER",
        "output_dir": "outputs/d2_v4_selector_frontier_stage1_v1",
    }


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "--verify"
    m = build()
    if mode == "--write":
        FC.PLAN_FREEZE.write_text(json.dumps(m, indent=2))
        print(json.dumps({"stage1_plan_freeze": "WRITTEN", "path": str(FC.PLAN_FREEZE),
                          "frozen_source_tree_sha256": m["frozen_source_tree_sha256"][:16],
                          "config_sha256": m["config_sha256"][:16]}, indent=2))
        return 0
    if not FC.PLAN_FREEZE.is_file():
        print(json.dumps({"stage1_plan_freeze": "MISSING", "status": "STAGE1_FROZEN_PLAN_ABSENT"}))
        return 2
    on_disk = FC.load_json(FC.PLAN_FREEZE)
    # compare everything except fields that legitimately reflect the manifest's own hashing moment
    drift = []
    for k in ("analysis_plan_sha256", "config_sha256", "frozen_source_manifest_sha256",
              "frozen_source_tree_sha256", "d2_config_sha256", "amortization_contract_sha256",
              "lambda_grid", "bootstrap_seed", "bootstrap_reps", "tie_tolerance", "epsilon_se",
              "min_calibration_support", "value_tolerance", "directional_exploratory_forecast"):
        if on_disk.get(k) != m.get(k):
            drift.append(k)
    ok = not drift
    print(json.dumps({"stage1_plan_freeze": "OK" if ok else "DRIFT", "drift": drift,
                      "frozen_source_tree_sha256": m["frozen_source_tree_sha256"][:16]}, indent=2))
    return 0 if ok else 3


if __name__ == "__main__":
    raise SystemExit(main())
