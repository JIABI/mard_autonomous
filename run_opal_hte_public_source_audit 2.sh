#!/usr/bin/env bash
# Public measured-HTE source compatibility and family-power audit.
set -euo pipefail
cd "$(dirname "$0")"
exec python3 design/hte_exact/audit_public_sources.py "$@"
