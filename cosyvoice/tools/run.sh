#!/usr/bin/env bash
set -euo pipefail
APP_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
# Runtime always uses the plugin built and recorded by this component.
source "$APP_DIR/tools/env.sh"
if [[ -z "${PYTHON:-}" ]]; then
    PYTHON="$(command -v python || command -v python3)"
fi
exec "$PYTHON" "$APP_DIR/server.py" "$@"
