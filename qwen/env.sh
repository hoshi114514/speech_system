#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export EDGELLM_SDK_DIR="${EDGELLM_SDK_DIR:-$ROOT/sdk}"
export EDGELLM_BUILD_DIR="${EDGELLM_BUILD_DIR:-$ROOT/build/orin}"
export PYTHON="${PYTHON:-python3}"
: "${TRT_PACKAGE_DIR:?Set TRT_PACKAGE_DIR to the target TensorRT root (include/ and lib/ or lib64/)}"
export CUDA_DIR="${CUDA_DIR:-/usr/local/cuda}"
export LD_LIBRARY_PATH="$TRT_PACKAGE_DIR/lib:$TRT_PACKAGE_DIR/lib64:$TRT_PACKAGE_DIR/lib/aarch64-linux-gnu:$CUDA_DIR/lib64:$EDGELLM_BUILD_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export QWEN_RUNTIME_BACKEND="${QWEN_RUNTIME_BACKEND:-owned}"
export QWEN_BINDING_DIR="${QWEN_BINDING_DIR:-$ROOT/build/qwen-owned}"
if [[ "$QWEN_RUNTIME_BACKEND" == owned ]]; then
    DEFAULT_PLUGIN="$ROOT/build/pristine-libs/libNvInfer_edgellm_plugin.so"
else
    DEFAULT_PLUGIN="$EDGELLM_BUILD_DIR/libNvInfer_edgellm_plugin.so"
fi
export EDGELLM_PLUGIN_PATH="${EDGELLM_PLUGIN_PATH:-$DEFAULT_PLUGIN}"
export EDGELLM_BINDING_DIR="${EDGELLM_BINDING_DIR:-$EDGELLM_BUILD_DIR/pybind}"
export EDGELLM_MMAP_EMBEDDING="${EDGELLM_MMAP_EMBEDDING:-1}"
