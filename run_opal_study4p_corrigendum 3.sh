#!/usr/bin/env bash
# OPAL Study 4P — Governance Corrigendum runner.
# Read-only on science: NEVER re-runs the scientific analysis, NEVER reads the locked DS03
# suffix, NEVER modifies sealed Study 4P outputs / D6 / DS03 raw / manuscript v3/v4.
# Only three modes exist; there is deliberately NO --rerun / --full-descriptive /
# --corrective-development / --study4a / --confirmatory.
set -euo pipefail
cd "$(dirname "$0")"
DESIGN="design/study4p_corrigendum"
export PYTHONPATH="${DESIGN}:src:${PYTHONPATH:-}"
OUT="outputs/opal_study4p_governance_corrigendum_v1"

audit_only() {
  echo ">> [audit-only] transcript + execution-order + mapping-provenance + supersession + corrected memo/boundary"
  python3 "${DESIGN}/corrigendum.py" --build
}

validate_only() {
  echo ">> [validate-only] running corrigendum validator (30 checks)"
  python3 "${DESIGN}/validate_study4p_corrigendum.py"
}

run_targeted_tests() {
  echo ">> [tests] Study 4P original 30 + corrigendum 25 (targeted only; no whole-repo)"
  mkdir -p "${OUT}/tests"
  set +e
  python3 -m pytest tests/test_study4p.py tests/test_study4p_corrigendum.py -q
  rc=$?
  set -e
  python3 - "$rc" <<'PY'
import json, sys, time
from pathlib import Path
rc = int(sys.argv[1])
Path("outputs/opal_study4p_governance_corrigendum_v1/tests").mkdir(parents=True, exist_ok=True)
Path("outputs/opal_study4p_governance_corrigendum_v1/tests/targeted_tests_result.json").write_text(
    json.dumps({"suites": ["tests/test_study4p.py", "tests/test_study4p_corrigendum.py"],
                "returncode": rc, "passed": rc == 0,
                "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, indent=2) + "\n")
PY
  return $rc
}

full_check() {
  echo "===== STUDY 4P GOVERNANCE CORRIGENDUM — FULL CHECK ====="
  # 1. hash protected history, 2. verify transcript, 3. audit execution order,
  # 4. audit mapping provenance, 5. write supersession, 6. write corrected memo/claim boundary
  #    (all performed by the build step, which also records pre/post protected-dir signatures)
  audit_only
  # 7. run targeted tests
  run_targeted_tests
  # 8. run validator, 9. recheck protected history (validator checks 21-23), 10. seal corrigendum
  python3 - <<'PY'
import json, sys
sys.path.insert(0, "design/study4p_corrigendum")
import corrigendum as CO
import validate_study4p_corrigendum as V
res = V.validate()
CO.write_json(CO.OUT / "reports" / "study4p_corrigendum_validation_report.json", res)
seal = CO.seal_corrigendum(res)
print(json.dumps({"validator_status": res["status"], "n_failed": res["n_failed"],
                  "failed": res["failed"]}, indent=2))
if res["status"] != "STUDY4P_CORRIGENDUM_VALIDATION_PASS":
    sys.exit(1)
# ---- final completion gate ----
status = CO.read_json(CO.CURRENT_STATUS_V2)
adj = CO.read_json(CO.OUT / "reports" / "study4p_corrigendum_adjudication.json")
carry = CO.hash_carryforward_rows()
conds = {
  "old_sealed_output_preserved": CO.OLD_MANIFEST.is_file(),
  "old_numeric_hashes_unchanged": all(r["byte_identical"] for r in carry),
  "transcript_preserved_hashed": CO.TRANSCRIPT_DST.is_file(),
  "prefreeze_full_run_acknowledged": CO.read_json(CO.EXEC_ORDER_AUDIT)["pre_freeze_real_data_run_acknowledged"] is True,
  "old_freeze_claim_superseded": CO.read_json(CO.SUPERSESSION)["original_freeze_claim_superseded"] is True,
  "frozen_before_locked_evaluation_false": status["frozen_before_locked_evaluation"] is False,
  "post_selection_contamination_true": status["post_selection_contamination"] is True,
  "study4a_remains_false": status["formal_study4a_started"] is False,
  "no_scientific_rerun": status["scientific_rerun_performed"] is False,
  "manuscript_unmodified": status["manuscript_modified"] is False,
  "validator_pass": res["status"] == "STUDY4P_CORRIGENDUM_VALIDATION_PASS",
}
ok = all(conds.values())
print(json.dumps({"completion_conditions": conds, "ALL": ok}, indent=2))
if not ok:
    sys.exit(1)
print()
print("STUDY4P_GOVERNANCE_CORRIGENDUM_COMPLETE")
print("current_evidence_role=" + status["current_evidence_role"])
print("frozen_before_locked_evaluation=false")
print("specification_locked=false")
print("post_selection_contamination=true")
print("formal_study4a_started=false")
print("scientific_rerun_performed=false")
print("manuscript_modified=false")
PY
}

case "${1:-}" in
  --audit-only)    audit_only ;;
  --validate-only) validate_only ;;
  --full-check)    full_check ;;
  *)
    echo "usage: $0 {--audit-only|--validate-only|--full-check}" >&2
    exit 2 ;;
esac
