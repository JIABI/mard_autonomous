#!/usr/bin/env bash
# OPAL-G3 D2 cost-aligned v2 runner (v4 schema, H=100000). Fail-closed, named-argument parsing.
#
#   bash run_opal_g3_d2_costaligned_v2.sh --smoke-only    [--output /abs/new/path]
#   bash run_opal_g3_d2_costaligned_v2.sh --development    [--output /abs/new/path]
#
# --smoke-only runs the FULL new-schema pipeline (tests -> v4 generate -> reduce -> main validate ->
# completeness -> readiness). --development runs the full new-schema development generation after the
# smoke gates. Neither runs internal validation or confirmatory; neither touches the exploratory run,
# D1, or output_sythetic; neither overwrites an existing output directory.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
export PYTHONPATH="${ROOT_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-${TMPDIR:-/tmp}/opal_mplconfig}"; mkdir -p "$MPLCONFIGDIR" 2>/dev/null || true
PY="${PYTHON_BIN:-python3}"

MODE=""; OUT_OVERRIDE=""
while [ $# -gt 0 ]; do
  case "$1" in
    --smoke-only)  [ -n "$MODE" ] && { echo "REFUSED: both modes given"; exit 2; }; MODE="smoke"; shift ;;
    --development) [ -n "$MODE" ] && { echo "REFUSED: both modes given"; exit 2; }; MODE="development"; shift ;;
    --output)      OUT_OVERRIDE="${2:-}"; [ -z "$OUT_OVERRIDE" ] && { echo "REFUSED: --output needs a path"; exit 2; }; shift 2 ;;
    *) echo "REFUSED: unknown argument '$1'"; exit 2 ;;
  esac
done
[ -z "$MODE" ] && { echo "REFUSED: must pass exactly one of --smoke-only | --development"; exit 2; }

CONTRACT="${ROOT_DIR}/governance/DEPLOYMENT_AMORTIZATION_CONTRACT_V1.json"

verify_contract () {
  "$PY" - "$CONTRACT" "$1" <<'PYEOF'
import json, hashlib, sys
contract, cfg = sys.argv[1], sys.argv[2]
c = json.load(open(contract)); body = dict(c); body.pop("contract_sha256", None)
self_h = hashlib.sha256(json.dumps(body, indent=2, sort_keys=True).encode()).hexdigest()
d = json.load(open(cfg))["deployment_amortization_contract"]
ok = (self_h == c["contract_sha256"] == d["contract_sha256"]
      and d["deployment_amortization_population"] == 100000
      and abs(d["shared_model_cost_per_deployment"] - 0.02845152) < 1e-12)
print("contract+config consistent:", ok)
sys.exit(0 if ok else 1)
PYEOF
}

run_tests () {
  echo ">> tests: base + cost-aligned v2"
  ( cd "${ROOT_DIR}/tests" && "$PY" -m unittest test_opal test_costaligned_v2 ) || { echo "FAIL: tests"; exit 1; }
}

pipeline () {   # $1 config  $2 output  $3 phase-label
  local CFG="$1" OUT="$2" LABEL="$3"
  [ -e "$OUT" ] && { echo "REFUSED: output exists (no overwrite): $OUT"; exit 3; }
  echo ">> [$LABEL] contract/config verification"; verify_contract "$CFG" || { echo "FAIL: contract/config"; exit 1; }
  echo ">> [$LABEL] v4 generate"; "$PY" -m opal.generate_d2 --config "$CFG" --output "$OUT" --smoke || { echo "FAIL: generate"; exit 1; }
  echo ">> [$LABEL] v4 reduce"; "$PY" -m opal.reduce_d2 --config "$CFG" --output "$OUT" --smoke || { echo "FAIL: reduce"; exit 1; }
  echo ">> [$LABEL] main validate_d2"; "$PY" -m opal.validate_d2 --config "$CFG" --output "$OUT" --smoke || { echo "FAIL: main validator"; exit 1; }
  echo ">> [$LABEL] summary/manifest completeness"
  "$PY" - "$OUT" <<'PYEOF' || { echo "FAIL: completeness"; exit 1; }
import json, sys, csv
from pathlib import Path
out = Path(sys.argv[1])
val = json.loads((out / "reports" / "d2_validation.json").read_text())
man = json.loads((out / "reports" / "generation_manifest.json").read_text())
need_sum = ["02e_c4_boundary_shift.csv","03b_equal_resource_budget_audit.csv","05b_evidence_efficiency.csv",
            "11_oracle_gap_summary.csv","17_evidence_recycling_summary.csv","21_registered_claim_checks.csv",
            "10b_k_selection_summary.csv"]
need_raw = ["resource_cost_ledger.csv","k_decision_ledger.csv","probe_decision_ledger.csv",
            "moe_nested_cv_diagnostics.csv","max_t_bootstrap_family_manifest.csv"]
miss = [f for f in need_sum if not (out/"summaries"/f).is_file()] + [f for f in need_raw if not (out/"raw"/f).is_file()]
assert not miss, f"missing files: {miss}"
assert val["status"] == "PASS", "validator not PASS"
assert man["cost_schema"] == "OPAL-G3-D2-COST-v4", "manifest not v4"
# no AUTHOR_PENDING in the claim table
ap = [r["claim_id"] for r in csv.DictReader(open(out/"summaries"/"21_registered_claim_checks.csv")) if "AUTHOR_PENDING" in r["status"]]
assert not ap, f"AUTHOR_PENDING claims: {ap}"
print("completeness PASS")
PYEOF
}

if [ "$MODE" = "smoke" ]; then
  CFG="${ROOT_DIR}/config/opal_g3_d2_costaligned_v2.json"
  OUT="${OUT_OVERRIDE:-${ROOT_DIR}/outputs/opal_g3_d2_costaligned_v2_smoke_H100000}"
  run_tests
  pipeline "$CFG" "$OUT" "smoke"
  "$PY" - "$OUT" "$ROOT_DIR" <<'PYEOF'
import json, sys
from pathlib import Path
out, root = Path(sys.argv[1]), Path(sys.argv[2])
val = json.loads((out / "reports" / "d2_validation.json").read_text())
readiness = {"status": "READY_TO_RERUN_DEVELOPMENT_H100000", "cost_schema": "OPAL-G3-D2-COST-v4",
             "deployment_amortization_population": 100000, "author_signed": False,
             "evidentiary_status": "DEVELOPMENT_ONLY_NOT_CONFIRMATORY", "tests_pass": True, "smoke_pass": True,
             "main_validator_pass": val["status"] == "PASS", "c4_joint_family_size": val.get("c4_joint_family_size"),
             "dual_scale_summaries_complete": val.get("dual_scale_summaries_complete"),
             "old_schema_rows": val.get("old_schema_rows"), "smoke_output": str(out)}
(root / "FINAL_COSTALIGNED_V2_READINESS.json").write_text(json.dumps(readiness, indent=2) + "\n")
(root / "FINAL_COSTALIGNED_V2_READINESS.md").write_text(
    "# OPAL-G3 D2 cost-aligned v2 readiness\n\n**READY_TO_RERUN_DEVELOPMENT_H100000**\n\n"
    f"- cost_schema: OPAL-G3-D2-COST-v4\n- H: 100000 (author_signed=false, DEVELOPMENT_ONLY_NOT_CONFIRMATORY)\n"
    f"- main validator: {val['status']}\n- C4 joint family size: {val.get('c4_joint_family_size')}\n"
    f"- dual-scale summaries complete: {val.get('dual_scale_summaries_complete')}\n- old schema rows: {val.get('old_schema_rows')}\n"
    f"- smoke output: {out}\n\nNext:\n\n```bash\ncd {root}\nbash run_opal_g3_d2_costaligned_v2.sh --development\n```\n")
print("READY_TO_RERUN_DEVELOPMENT_H100000")
PYEOF
  echo ">> smoke gates PASS -> READY_TO_RERUN_DEVELOPMENT_H100000"
else
  CFG="${ROOT_DIR}/config/opal_g3_d2_costaligned_v2_development.json"
  OUT="${OUT_OVERRIDE:-${ROOT_DIR}/outputs/opal_g3_d2_costaligned_v2_development_H100000}"
  RJSON="${ROOT_DIR}/FINAL_COSTALIGNED_V2_READINESS.json"
  [ -f "$RJSON" ] || { echo "REFUSED: run --smoke-only first (no readiness marker)"; exit 2; }
  [ -e "$OUT" ] && { echo "REFUSED: output exists (no overwrite): $OUT"; exit 3; }
  echo ">> [development] contract/config verification"; verify_contract "$CFG" || { echo "FAIL: contract/config"; exit 1; }
  run_tests
  echo ">> [development] full-scale generate (author PRE-SPECIFIED, not signed; no confirmatory freeze)"
  "$PY" -m opal.generate_d2 --config "$CFG" --output "$OUT" --development-prespecified || { echo "FAIL: development generate"; exit 1; }
  echo ">> [development] reduce"; "$PY" -m opal.reduce_d2 --config "$CFG" --output "$OUT" --development-prespecified || { echo "FAIL: development reduce"; exit 1; }
  echo ">> [development] main validate_d2"; "$PY" -m opal.validate_d2 --config "$CFG" --output "$OUT" --development-prespecified || { echo "FAIL: development validate"; exit 1; }
  "$PY" - "$OUT" "$ROOT_DIR" <<'PYEOF' || { echo "FAIL: completion checks"; exit 1; }
import json, sys
from pathlib import Path
out, root = Path(sys.argv[1]), Path(sys.argv[2])
val = json.loads((out / "reports" / "d2_validation.json").read_text())
assert val["status"] == "PASS", "development validator not PASS"
report = {"status": "DEVELOPMENT_COMPLETE_VALIDATED_H100000", "cost_schema": "OPAL-G3-D2-COST-v4",
          "deployment_amortization_population": 100000, "author_signed": False,
          "protocol_status": "DEVELOPMENT_PRE_SPECIFIED_NOT_AUTHOR_SIGNED",
          "evidentiary_status": "DEVELOPMENT_ONLY_NOT_CONFIRMATORY",
          "main_validator_pass": True, "output": str(out)}
(out / "reports" / "DEVELOPMENT_COMPLETION_REPORT.json").write_text(json.dumps(report, indent=2) + "\n")
print("DEVELOPMENT_COMPLETE_VALIDATED_H100000")
PYEOF
  echo ">> development complete -> DEVELOPMENT_COMPLETE_VALIDATED_H100000"
fi
