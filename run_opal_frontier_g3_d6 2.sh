#!/usr/bin/env bash
# OPAL-FRONTIER G3-D6 Corrigendum V1 — gated runner.
# Secret calibration/validation seeds are read ONLY from an external --seed-file (outside this repository);
# only their SHA-256 commitment is ever persisted. This script never accepts a plaintext seed on the CLI.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="src:${PYTHONPATH:-}"
G="python3 -m opal.frontier_d6_gate"

case "${1:-}" in
  --build-baseline)            $G --build-baseline ;;
  --scope-note)                $G --scope-note ;;
  --audit-only)                $G --audit-only ;;
  --smoke-only)                $G --smoke-only "config/opal_frontier_g3_d6_implementation_smoke_v1.json" ;;
  --validate-only)             $G --validate-only "${2:?usage: --validate-only <output_dir>}" ;;
  --implementation-gate)       $G --implementation-gate ;;
  --full-evidence-check)       $G --full-evidence-check ;;
  --register-run-commitments)
      shift
      $G --register-run-commitments "$@" ;;
  --calibration)
      shift
      $G --calibration "$@" ;;
  --independent-validation)
      shift
      $G --independent-validation "$@" ;;
  *)
      echo "usage: $0 {--build-baseline|--scope-note|--audit-only|--smoke-only|--validate-only <dir>|--implementation-gate|--full-evidence-check|--register-run-commitments --calibration-commitment <sha256> --validation-commitment <sha256>|--calibration --seed-file <external_path>|--independent-validation --seed-file <external_path>}" >&2
      exit 2 ;;
esac
