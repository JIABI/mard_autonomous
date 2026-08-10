#!/usr/bin/env bash
# OPAL-G3 D2 cost-aligned v3 runner (result_schema v3, cost_schema v4, H=100000). Corrected pipeline:
# C4 phi-key fix, real C1 dual-scale, C7 3-claim dual-scale, model-ledger H=100000, hardened validator.
# Fail-closed, named-argument parsing. Never touches the v2 output, D1, or output_sythetic.
#
#   bash run_opal_g3_d2_costaligned_v3.sh --smoke-only  [--output /abs/new/path]
#   bash run_opal_g3_d2_costaligned_v3.sh --development  [--output /abs/new/path]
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
print("contract+config consistent:", ok); sys.exit(0 if ok else 1)
PYEOF
}

run_tests () {
  echo ">> tests: base + cost-aligned v2 + v3"
  ( cd "${ROOT_DIR}/tests" && "$PY" -m unittest test_opal test_costaligned_v2 test_costaligned_v3 ) || { echo "FAIL: tests"; exit 1; }
}

completeness () {   # $1 output
  "$PY" - "$1" <<'PYEOF' || { echo "FAIL: completeness"; exit 1; }
import json, sys, csv
from pathlib import Path
out = Path(sys.argv[1])
val = json.loads((out / "reports" / "d2_validation.json").read_text())
man = json.loads((out / "reports" / "generation_manifest.json").read_text())
assert val["status"] == "PASS", "validator not PASS"
assert man["cost_schema"] == "OPAL-G3-D2-COST-v4", "manifest not v4"
for k in ("c4_all_family_members_finite", "c1_dual_scale_independent_reconstruction_pass",
          "c7_dual_scale_claims_consistent", "model_cost_ledger_h_consistent"):
    assert val.get(k) is True, f"{k} not true"
assert val.get("author_pending_count") == 0, "author_pending_count != 0"
assert val.get("old_schema_rows") == 0, "old_schema_rows != 0"
need = ["02e_c4_boundary_shift.csv","03b_equal_resource_budget_audit.csv","05b_evidence_efficiency.csv","21_registered_claim_checks.csv"]
miss = [f for f in need if not (out/"summaries"/f).is_file()]
assert not miss, f"missing: {miss}"
print("completeness PASS")
PYEOF
}

pipeline () {   # $1 config  $2 output  $3 genflag
  local CFG="$1" OUT="$2" GENFLAG="$3"
  [ -e "$OUT" ] && { echo "REFUSED: output exists (no overwrite): $OUT"; exit 3; }
  echo ">> contract/config verification"; verify_contract "$CFG" || { echo "FAIL: contract/config"; exit 1; }
  echo ">> v4 generate ($GENFLAG)"; "$PY" -m opal.generate_d2 --config "$CFG" --output "$OUT" $GENFLAG || { echo "FAIL: generate"; exit 1; }
  echo ">> v4 reduce";   "$PY" -m opal.reduce_d2   --config "$CFG" --output "$OUT" $GENFLAG || { echo "FAIL: reduce"; exit 1; }
  echo ">> main validate_d2"; "$PY" -m opal.validate_d2 --config "$CFG" --output "$OUT" $GENFLAG || { echo "FAIL: main validator"; exit 1; }
  echo ">> completeness"; completeness "$OUT"
}

if [ "$MODE" = "smoke" ]; then
  CFG="${ROOT_DIR}/config/opal_g3_d2_costaligned_v3.json"
  OUT="${OUT_OVERRIDE:-${ROOT_DIR}/outputs/opal_g3_d2_costaligned_v3_smoke_H100000}"
  run_tests
  pipeline "$CFG" "$OUT" "--smoke"
  "$PY" - "$OUT" "$ROOT_DIR" <<'PYEOF'
import json, sys
from pathlib import Path
out, root = Path(sys.argv[1]), Path(sys.argv[2])
val = json.loads((out / "reports" / "d2_validation.json").read_text())
readiness = {"status": "READY_TO_RERUN_CORRECTED_DEVELOPMENT_H100000", "result_schema": "OPAL-G3-D2-RESULT-v3",
             "cost_schema": "OPAL-G3-D2-COST-v4", "deployment_amortization_population": 100000, "author_signed": False,
             "evidentiary_status": "DEVELOPMENT_ONLY_NOT_CONFIRMATORY", "tests_pass": True, "smoke_pass": True,
             "main_validator_pass": val["status"] == "PASS", "c4_joint_family_size": val.get("c4_joint_family_size"),
             "c4_all_family_members_finite": val.get("c4_all_family_members_finite"),
             "c1_operational_common_support": val.get("c1_operational_common_support"),
             "c1_lifecycle_common_support": val.get("c1_lifecycle_common_support"),
             "c1_dual_scale_independent_reconstruction_pass": val.get("c1_dual_scale_independent_reconstruction_pass"),
             "c7_dual_scale_claims_consistent": val.get("c7_dual_scale_claims_consistent"),
             "model_cost_ledger_h_consistent": val.get("model_cost_ledger_h_consistent"),
             "author_pending_count": val.get("author_pending_count"), "old_schema_rows": val.get("old_schema_rows"),
             "smoke_output": str(out)}
(root / "FINAL_COSTALIGNED_V3_READINESS.json").write_text(json.dumps(readiness, indent=2) + "\n")
(root / "FINAL_COSTALIGNED_V3_READINESS.md").write_text(
    "# OPAL-G3 D2 cost-aligned v3 readiness\n\n**READY_TO_RERUN_CORRECTED_DEVELOPMENT_H100000**\n\n"
    f"- result_schema OPAL-G3-D2-RESULT-v3 / cost_schema OPAL-G3-D2-COST-v4 / H=100000 (author_signed=false)\n"
    f"- main validator: {val['status']}; author_pending_count: {val.get('author_pending_count')}\n"
    f"- C4 family 28/28 finite: {val.get('c4_all_family_members_finite')}\n"
    f"- C1 operational common support: {val.get('c1_operational_common_support')}; lifecycle: {val.get('c1_lifecycle_common_support')}\n"
    f"- C1 independent dual-scale reconstruction: {val.get('c1_dual_scale_independent_reconstruction_pass')}\n"
    f"- C7 dual-scale claims consistent: {val.get('c7_dual_scale_claims_consistent')}\n"
    f"- model ledger H consistent: {val.get('model_cost_ledger_h_consistent')}\n- smoke output: {out}\n\n"
    f"Next:\n\n```bash\ncd {root}\nbash run_opal_g3_d2_costaligned_v3.sh --development\n```\n")
print("READY_TO_RERUN_CORRECTED_DEVELOPMENT_H100000")
PYEOF
  echo ">> smoke gates PASS -> READY_TO_RERUN_CORRECTED_DEVELOPMENT_H100000"
else
  CFG="${ROOT_DIR}/config/opal_g3_d2_costaligned_v3_development.json"
  OUT="${OUT_OVERRIDE:-${ROOT_DIR}/outputs/opal_g3_d2_costaligned_v3_development_H100000}"
  [ -f "${ROOT_DIR}/FINAL_COSTALIGNED_V3_READINESS.json" ] || { echo "REFUSED: run --smoke-only first (no v3 readiness)"; exit 2; }
  run_tests
  pipeline "$CFG" "$OUT" "--development-prespecified"
  "$PY" - "$OUT" <<'PYEOF'
import json, sys
from pathlib import Path
out = Path(sys.argv[1]); val = json.loads((out / "reports" / "d2_validation.json").read_text())
assert val["status"] == "PASS"
(out / "reports" / "DEVELOPMENT_COMPLETION_REPORT.json").write_text(json.dumps(
    {"status": "CORRECTED_DEVELOPMENT_COMPLETE_VALIDATED_H100000", "result_schema": "OPAL-G3-D2-RESULT-v3",
     "cost_schema": "OPAL-G3-D2-COST-v4", "deployment_amortization_population": 100000, "author_signed": False,
     "evidentiary_status": "DEVELOPMENT_ONLY_NOT_CONFIRMATORY", "output": str(out)}, indent=2) + "\n")
print("CORRECTED_DEVELOPMENT_COMPLETE_VALIDATED_H100000")
PYEOF
  echo ">> corrected development complete -> CORRECTED_DEVELOPMENT_COMPLETE_VALIDATED_H100000"
fi
