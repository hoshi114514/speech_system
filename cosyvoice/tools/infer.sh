#!/usr/bin/env bash
set -euo pipefail
APP_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$APP_DIR/tools/env.sh"
if [[ -z "${PYTHON:-}" ]]; then PYTHON="$(command -v python || command -v python3)"; fi
exec "$PYTHON" "$APP_DIR/tools/infer.py" "$@"
