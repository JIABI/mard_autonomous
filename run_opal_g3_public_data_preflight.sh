#!/usr/bin/env bash
source "$(dirname "$0")/scripts/_common.sh"
# Public-data preflight: schema/licence checks only; fail-closed. No third-party raw data stored.
"$PY" -m opal.publicdata.chambers_inspect 2>/dev/null || echo "Causal Chambers schema inspection (C1-C3); C4-C6 need measurement download"
echo '{"status":"BLOCKED_PENDING_DATA_DOWNLOAD","note":"Olympus OPTIONAL_DESCRIPTIVE (0 provenance-verified families); Causal Chambers C4-C6 pending. No external scientific results generated."}'
