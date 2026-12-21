#!/usr/bin/env bash
# Compatibility alias: all services are now lazy and managed by model.sh.
set -euo pipefail
exec "$(dirname "$0")/model.sh" "$@"
