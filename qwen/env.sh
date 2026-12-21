#!/usr/bin/env bash
# This file is sourced: do not change the caller's shell error-handling options.
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$ROOT/.." && pwd)"

# Prefer the active environment's Python; otherwise use the system Python.
if [[ -z "${PYTHON:-}" ]]; then
    PYTHON="$(command -v python 2>/dev/null || command -v python3)"
fi
export PYTHON

# Set the SDK checkout here once; all other paths are derived automatically.
# Jetson deployment lives under /home/jetson/liuheng; workstation SDK is in HOME.
if [[ "$(uname -m)" == aarch64 ]]; then
    export QWEN_SDK_DIR="${QWEN_SDK_DIR:-$HOME/liuheng/TensorRT-Edge-LLM}"
else
    export QWEN_SDK_DIR="${QWEN_SDK_DIR:-$HOME/TensorRT-Edge-LLM}"
fi
export QWEN_SDK_BUILD_DIR="${QWEN_SDK_BUILD_DIR:-$ROOT/build/pristine-libs}"
export QWEN_BINDING_DIR="${QWEN_BINDING_DIR:-$ROOT/build/qwen-owned}"
export TRT_PACKAGE_DIR="${TRT_PACKAGE_DIR:-/usr}"
export CUDA_DIR="${CUDA_DIR:-/usr/local/cuda}"
export EDGELLM_MODEL_DIR="${EDGELLM_MODEL_DIR:-$PROJECT_ROOT/models/qwen/llm}"
export QWEN_PLUGIN_PATH="${QWEN_PLUGIN_PATH:-$QWEN_SDK_BUILD_DIR/libNvInfer_edgellm_plugin.so}"
export EDGELLM_BINDING_DIR="$QWEN_BINDING_DIR"
export EDGELLM_MMAP_EMBEDDING="${EDGELLM_MMAP_EMBEDDING:-1}"
export LD_LIBRARY_PATH="$TRT_PACKAGE_DIR/lib:$TRT_PACKAGE_DIR/lib64:$TRT_PACKAGE_DIR/lib/aarch64-linux-gnu:$CUDA_DIR/lib64:$QWEN_SDK_BUILD_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
