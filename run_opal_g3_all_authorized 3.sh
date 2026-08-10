#!/usr/bin/env bash
source "$(dirname "$0")/scripts/_common.sh"
# Run ONLY phases with a valid independent author-freeze manifest; STOP at the first unauthorized.
run_if() { # phase config manifest state outdir
  local name="$1" cfg="$2" man="$3" state="$4" out="$5"
  if "$PY" -m opal.phase_control gate --config "$cfg" --manifest "$man" --expected-state "$state" --output "$out" --root "$ROOT_DIR" >/dev/null 2>&1; then
    echo ">> running $name"
    if [[ "$name" == "development" ]]; then
      bash "${ROOT_DIR}/run_opal_g3_d2_development.sh" "$cfg" "$out"
    else
      bash "${ROOT_DIR}/run_opal_g3_d2_${name}.sh" "$out"
    fi
  else
    echo ">> $name NOT authorized (no valid independent freeze) — STOPPING."; exit 0
  fi
}
run_if development "${ROOT_DIR}/config/opal_g3_d2.json" "${ROOT_DIR}/governance/OPAL_D2_DEVELOPMENT_FREEZE_MANIFEST.json" AUTHOR_FROZEN_D2_DEVELOPMENT "${ROOT_DIR}/outputs/opal_g3_d2_development"
run_if internal_validation "${ROOT_DIR}/config/opal_g3_d2_internal_validation.json" "${ROOT_DIR}/governance/OPAL_D2_INTERNAL_VALIDATION_FREEZE_MANIFEST.json" AUTHOR_FROZEN_INTERNAL_VALIDATION "${ROOT_DIR}/outputs/opal_g3_d2_internal_validation"
run_if confirmatory "${ROOT_DIR}/config/opal_g3_d2_confirmatory.json" "${ROOT_DIR}/governance/OPAL_D2_CONFIRMATORY_FREEZE_MANIFEST.json" AUTHOR_FROZEN_CONFIRMATORY "${ROOT_DIR}/outputs/opal_g3_d2_confirmatory"
echo "ALL_AUTHORIZED_PHASES_COMPLETE"
