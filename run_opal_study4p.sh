#!/usr/bin/env bash
# OPAL Study 4P — descriptive public physical-system constructibility runner.
# Never starts Study 4A; there is no --study4a / --confirmatory / --independent-risk-validation mode.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="src:${PYTHONPATH:-}"
R="python3 -m opal.study4p.study4p_run"
case "${1:-}" in
  --preflight)            $R --preflight ;;
  --baseline)             $R --baseline ;;
  --smoke-only)           $R --smoke-only ;;
  --freeze-design)        $R --freeze-design ;;
  --full-descriptive)     $R --full-descriptive ;;
  --validate-only)        $R --validate-only "${2:?usage: --validate-only <output_dir>}" ;;
  --full-evidence-check)  $R --full-evidence-check ;;
  *)
    echo "usage: $0 {--preflight|--baseline|--smoke-only|--freeze-design|--full-descriptive|--validate-only <dir>|--full-evidence-check}" >&2
    exit 2 ;;
esac
