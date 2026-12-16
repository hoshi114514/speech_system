#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export EDGELLM_SDK_DIR="${EDGELLM_SDK_DIR:-$ROOT/sdk}"
export QWEN_SDK_BUILD_DIR="${QWEN_SDK_BUILD_DIR:-$ROOT/build/pristine-libs}"
export PYTHON="${PYTHON:-python3}"
: "${TRT_PACKAGE_DIR:?Set TRT_PACKAGE_DIR to the target TensorRT root (include/ and lib/ or lib64/)}"
export CUDA_DIR="${CUDA_DIR:-/usr/local/cuda}"
export LD_LIBRARY_PATH="$TRT_PACKAGE_DIR/lib:$TRT_PACKAGE_DIR/lib64:$TRT_PACKAGE_DIR/lib/aarch64-linux-gnu:$CUDA_DIR/lib64:$QWEN_SDK_BUILD_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export EDGELLM_MODEL_DIR="${EDGELLM_MODEL_DIR:-$ROOT/../models/qwen/llm/engine}"
export QWEN_BINDING_DIR="${QWEN_BINDING_DIR:-$ROOT/build/qwen-owned}"
export EDGELLM_PLUGIN_PATH="${EDGELLM_PLUGIN_PATH:-$ROOT/build/pristine-libs/libNvInfer_edgellm_plugin.so}"
export EDGELLM_BINDING_DIR="$QWEN_BINDING_DIR"
export EDGELLM_MMAP_EMBEDDING="${EDGELLM_MMAP_EMBEDDING:-1}"
