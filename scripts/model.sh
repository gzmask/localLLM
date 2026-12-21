#!/usr/bin/env bash
# The only public service entry point. Python owns processes, locks and ports.
set -euo pipefail
umask 077
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
exec "${PYTHON:-python3}" "$ROOT/scripts/supervisor.py" "$@"
