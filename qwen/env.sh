#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export EDGELLM_SDK_DIR="${EDGELLM_SDK_DIR:-$ROOT/sdk}"
export EDGELLM_BUILD_DIR="${EDGELLM_BUILD_DIR:-$ROOT/build/orin}"
export PYTHON="${PYTHON:-python3}"
: "${TRT_PACKAGE_DIR:?Set TRT_PACKAGE_DIR to the target TensorRT root (include/ and lib/ or lib64/)}"
export CUDA_DIR="${CUDA_DIR:-/usr/local/cuda}"
export LD_LIBRARY_PATH="$TRT_PACKAGE_DIR/lib:$TRT_PACKAGE_DIR/lib64:$TRT_PACKAGE_DIR/lib/aarch64-linux-gnu:$CUDA_DIR/lib64:$EDGELLM_BUILD_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export EDGELLM_PLUGIN_PATH="${EDGELLM_PLUGIN_PATH:-$EDGELLM_BUILD_DIR/libNvInfer_edgellm_plugin.so}"
export EDGELLM_BINDING_DIR="${EDGELLM_BINDING_DIR:-$EDGELLM_BUILD_DIR/pybind}"
export EDGELLM_MMAP_EMBEDDING="${EDGELLM_MMAP_EMBEDDING:-1}"
