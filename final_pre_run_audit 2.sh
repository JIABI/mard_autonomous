#!/usr/bin/env bash
source "$(dirname "$0")/scripts/_common.sh"
# Final pre-run audit: runs every engineering/governance check, generates NO evidentiary data,
# writes deliverables, prints exactly one readiness state, and exits non-zero unless READY.
"$PY" -m opal.final_audit
