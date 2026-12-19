#!/usr/bin/env bash
# Model build only; never invokes CMake, nvcc or rebuilds Python bindings.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${TRT_PYTHON:-${PYTHON:-python3}}"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --python) [[ $# -ge 2 ]] || { printf 'Missing --python value\n' >&2; exit 2; }; PYTHON="$2"; shift 2 ;;
    -h|--help) printf 'Usage: bash build_engine.sh [--python /path/to/python]\nDefault input: ../models/sensevoice/sensevoice_ffn_awq_bf16_fsmnfp32.onnx\nOverride MODEL_DIR, ONNX, ENGINE or PLUGIN using environment variables.\n'; exit 0 ;;
    *) printf 'Unknown option: %s\n' "$1" >&2; exit 2 ;;
  esac
done
"$PYTHON" -c 'import tensorrt, onnx; print("TensorRT", tensorrt.__version__)'
export TRT_PYTHON="$PYTHON"
export MODEL_DIR="${MODEL_DIR:-$ROOT/../models/sensevoice}"
exec bash "$ROOT/scripts/build_awq_bf16_engine.sh"
