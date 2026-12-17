#!/usr/bin/env bash
set -euo pipefail
APP_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PLUGIN_OVERRIDE="${EDGELLM_PLUGIN_PATH:-$APP_DIR/build/lib/libNvInfer_edgellm_plugin.so}"
source "$APP_DIR/tools/env.sh"
export COSYVOICE_PLUGIN_PATH="${COSYVOICE_PLUGIN_PATH:-$PLUGIN_OVERRIDE}"
if [[ -z "${PYTHON:-}" ]]; then PYTHON="$(command -v python || command -v python3)"; fi
exec "$PYTHON" "$APP_DIR/tools/infer.py" "$@"
