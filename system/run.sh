#!/usr/bin/env bash
set -euo pipefail
SYSTEM_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "$SYSTEM_DIR/.." && pwd)"
# All defaults refer to this checkout; no historical experiment environment.
export QWEN_ROOT="${QWEN_ROOT:-$PROJECT_DIR/qwen}"
export COSYVOICE_ROOT="${COSYVOICE_ROOT:-$PROJECT_DIR/cosyvoice}"
export EDGELLM_BUILD_DIR="${EDGELLM_BUILD_DIR:-$QWEN_ROOT/build/orin}"
export EDGELLM_BINDING_DIR="${EDGELLM_BINDING_DIR:-$EDGELLM_BUILD_DIR/pybind}"
export EDGELLM_PLUGIN_PATH="${EDGELLM_PLUGIN_PATH:-$EDGELLM_BUILD_DIR/libNvInfer_edgellm_plugin.so}"
export EDGELLM_MODEL_DIR="${EDGELLM_MODEL_DIR:-$PROJECT_DIR/models/qwen/llm}"
export COSYVOICE_MODEL_DIR="${COSYVOICE_MODEL_DIR:-$PROJECT_DIR/models/cosyvoice}"
export COSYVOICE_CONFIG="${COSYVOICE_CONFIG:-$COSYVOICE_ROOT/config/runtime.json}"
export EDGELLM_MMAP_EMBEDDING="${EDGELLM_MMAP_EMBEDDING:-1}"
LIB_PATH="$EDGELLM_BUILD_DIR:${CUDA_HOME:-/usr/local/cuda}/lib64"
if [[ -n "${TRT_PACKAGE_DIR:-}" ]]; then
    LIB_PATH="$TRT_PACKAGE_DIR/lib:$TRT_PACKAGE_DIR/lib64:$TRT_PACKAGE_DIR/lib/aarch64-linux-gnu:$LIB_PATH"
fi
if [[ -n "${TRT_LIB_DIR:-}" ]]; then
    LIB_PATH="$TRT_LIB_DIR:$LIB_PATH"
fi
export LD_LIBRARY_PATH="$LIB_PATH${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec "${PYTHON:-python3}" "$SYSTEM_DIR/speech_system.py" "$@"
