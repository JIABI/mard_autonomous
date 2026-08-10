#!/usr/bin/env bash
# OPAL-S2/D4 finite-campaign runner.
# Scientific outputs are never overwritten. Smoke is the only disposable output.
source "$(dirname "$0")/scripts/_common.sh"

SMOKE_CFG="${ROOT_DIR}/config/opal_s2_d4_smoke.json"
DEV1_CFG="${ROOT_DIR}/config/opal_s2_d4_development_v1.json"
DEV2_CFG="${ROOT_DIR}/config/opal_s2_d4_development_v2.json"
IV_CFG="${ROOT_DIR}/config/opal_s2_d4_internal_validation.json"
SMOKE_OUT="${ROOT_DIR}/outputs/opal_s2_d4_smoke"
DEV1_OUT="${ROOT_DIR}/outputs/opal_s2_d4_development_v1"
DEV2_OUT="${ROOT_DIR}/outputs/opal_s2_d4_development_v2"
IV_OUT="${ROOT_DIR}/outputs/opal_s2_d4_internal_validation"

MODE=""
GATE_CHECK_ONLY=0
RESUME=0
VALIDATE_DIR=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --status) MODE="status" ;;
    --smoke-only) MODE="smoke" ;;
    --development) MODE="development" ;;
    --internal-validation) MODE="internal_validation" ;;
    --validate-only)
      MODE="validate"
      VALIDATE_DIR="${2:?--validate-only requires an output directory}"
      shift
      ;;
    --gate-check-only) GATE_CHECK_ONLY=1 ;;
    --resume) RESUME=1 ;;
    *) echo "unknown argument: $1"; exit 2 ;;
  esac
  shift
done

[[ -n "$MODE" ]] || {
  echo "usage: $0 --status|--smoke-only|--development [--gate-check-only|--resume]|--internal-validation [--gate-check-only]|--validate-only <dir>"
  exit 2
}

resolve_config() {
  local output="$1"
  "$PY" - "$output" "$SMOKE_CFG" "$DEV1_CFG" "$DEV2_CFG" "$IV_CFG" <<'PY'
import json,sys
from pathlib import Path
out=Path(sys.argv[1])
man=json.loads((out/"reports/generation_manifest.json").read_text())
mapping={
  "opal_s2_d4_smoke":sys.argv[2],
  "opal_s2_d4_development_v1":sys.argv[3],
  "opal_s2_d4_development_v2":sys.argv[4],
  "opal_s2_d4_internal_validation":sys.argv[5],
}
if man.get("config_id") not in mapping:
    raise SystemExit("S2_D4_UNKNOWN_CONFIG_ID")
print(mapping[man["config_id"]])
PY
}

run_one() {
  local config="$1" output="$2" flag="$3"
  "$PY" -m opal.generate_s2_d4 --config "$config" --output "$output" "$flag"
  "$PY" -m opal.reduce_s2_d4 --config "$config" --output "$output"
  "$PY" -m opal.validate_s2_d4 --config "$config" --output "$output"
}

case "$MODE" in
  status)
    echo "== OPAL-S2/D4 status =="
    "$PY" -m opal.s2_d4_gate base-check || true
    "$PY" - <<PY
import json
from pathlib import Path
for label,path in [
 ("readiness",Path("${ROOT_DIR}/governance/FINAL_READINESS_OPAL_S2_D4.json")),
 ("development_lock",Path("${ROOT_DIR}/governance/OPAL_S2_D4_DEVELOPMENT_LOCK_V1.json")),
]:
    if path.is_file():
        d=json.loads(path.read_text())
        print(label,":",d.get("status"),"| run:",d.get("run_command"))
    else:
        print(label,": (none)")
PY
    ;;

  smoke)
    "$PY" -m opal.s2_d4_gate base-check
    echo "== S2/D4 non-evidentiary smoke =="
    if [[ -d "$SMOKE_OUT" ]]; then
      "$PY" - "$SMOKE_OUT" <<'PY'
import shutil,sys
from pathlib import Path
p=Path(sys.argv[1]).resolve()
if p.name!="opal_s2_d4_smoke":
    raise SystemExit("REFUSED_TO_CLEAR_NON_SMOKE_PATH")
shutil.rmtree(p)
PY
    fi
    run_one "$SMOKE_CFG" "$SMOKE_OUT" --smoke
    "$PY" -m opal.s2_d4_gate write-readiness --smoke-output "$SMOKE_OUT"
    echo "S2_D4_SMOKE_PASS_READY_FOR_DEVELOPMENT"
    ;;

  development)
    "$PY" -m opal.s2_d4_gate check-development --smoke-output "$SMOKE_OUT"
    if [[ "$GATE_CHECK_ONLY" == "1" ]]; then
      echo "S2_D4_DEVELOPMENT_GATE_PASS_NO_OUTPUT_CREATED"
      exit 0
    fi
    echo "== S2/D4 development iteration 1 and 2 (not confirmatory) =="
    for spec in "$DEV1_CFG|$DEV1_OUT" "$DEV2_CFG|$DEV2_OUT"; do
      cfg="${spec%%|*}"
      out="${spec#*|}"
      if [[ -d "$out" ]]; then
        if [[ "$RESUME" != "1" ]]; then
          echo "REFUSED: $out exists; outputs are never overwritten. Use --resume to revalidate."
          exit 3
        fi
        resolved="$(resolve_config "$out")"
        [[ "$resolved" == "$cfg" ]] || { echo "REFUSED: existing output config mismatch"; exit 3; }
        "$PY" -m opal.reduce_s2_d4 --config "$cfg" --output "$out"
        "$PY" -m opal.validate_s2_d4 --config "$cfg" --output "$out"
      else
        run_one "$cfg" "$out" --development
      fi
    done
    "$PY" -m opal.s2_d4_gate write-development-lock --dev1 "$DEV1_OUT" --dev2 "$DEV2_OUT"
    echo "S2_D4_DEVELOPMENT_COMPLETE_INTERNAL_VALIDATION_GATE_OPEN"
    ;;

  internal_validation)
    "$PY" -m opal.s2_d4_gate check-internal-validation
    if [[ "$GATE_CHECK_ONLY" == "1" ]]; then
      echo "S2_D4_INTERNAL_VALIDATION_GATE_PASS_NO_OUTPUT_CREATED"
      exit 0
    fi
    [[ ! -e "$IV_OUT" ]] || {
      echo "REFUSED: $IV_OUT exists; internal-validation evidence is never overwritten."
      exit 3
    }
    echo "== S2/D4 internal validation (evidentiary, not confirmatory) =="
    run_one "$IV_CFG" "$IV_OUT" --internal-validation
    echo "S2_D4_INTERNAL_VALIDATION_COMPLETE"
    ;;

  validate)
    cfg="$(resolve_config "$VALIDATE_DIR")"
    "$PY" -m opal.reduce_s2_d4 --config "$cfg" --output "$VALIDATE_DIR"
    "$PY" -m opal.validate_s2_d4 --config "$cfg" --output "$VALIDATE_DIR"
    ;;
esac
