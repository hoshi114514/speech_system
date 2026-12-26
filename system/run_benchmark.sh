#!/usr/bin/env bash
set -euo pipefail

# Use the same relative bundle layout and environment overrides as system_test/run.sh.
# Do not put machine-specific model paths in this benchmark launcher.
SYSTEM_TEST_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "$SYSTEM_TEST_DIR/.." && pwd)"
export QWEN_ROOT="${QWEN_ROOT:-$PROJECT_DIR/qwen}"
export COSYVOICE_ROOT="${COSYVOICE_ROOT:-$PROJECT_DIR/cosyvoice}"
export QWEN_BINDING_DIR="${QWEN_BINDING_DIR:-$QWEN_ROOT/build/qwen-owned}"
export QWEN_PLUGIN_PATH="${QWEN_PLUGIN_PATH:-$QWEN_ROOT/build/pristine-libs/libNvInfer_edgellm_plugin.so}"
export EDGELLM_PLUGIN_PATH="${EDGELLM_PLUGIN_PATH:-$QWEN_PLUGIN_PATH}"
export EDGELLM_MODEL_DIR="${EDGELLM_MODEL_DIR:-$PROJECT_DIR/models/qwen/llm}"
export COSYVOICE_MODEL_DIR="${COSYVOICE_MODEL_DIR:-$PROJECT_DIR/models/cosyvoice}"
export COSYVOICE_CONFIG="${COSYVOICE_CONFIG:-$COSYVOICE_ROOT/config/runtime.json}"
export EDGELLM_MMAP_EMBEDDING="${EDGELLM_MMAP_EMBEDDING:-1}"

LIB_PATH="$QWEN_ROOT/build/qwen-owned:$QWEN_ROOT/build/pristine-libs:${CUDA_HOME:-/usr/local/cuda}/lib64"
if [[ -n "${TRT_PACKAGE_DIR:-}" ]]; then
    LIB_PATH="$TRT_PACKAGE_DIR/lib:$TRT_PACKAGE_DIR/lib64:$TRT_PACKAGE_DIR/lib/aarch64-linux-gnu:$LIB_PATH"
fi
if [[ -n "${TRT_LIB_DIR:-}" ]]; then
    LIB_PATH="$TRT_LIB_DIR:$LIB_PATH"
fi
export LD_LIBRARY_PATH="$LIB_PATH${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec "${PYTHON:-python3}" "$SYSTEM_TEST_DIR/benchmark_tts_modes.py" "$@"
