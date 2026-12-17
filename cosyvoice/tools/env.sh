#!/usr/bin/env bash
# One SDK checkout/build supplies both kernels and plugin; overrides remain optional.
set -euo pipefail
P="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
ROOT="$(cd -- "$P/.." && pwd)"
export LLM_SDK_DIR="${LLM_SDK_DIR:-}"
if [[ -z "$LLM_SDK_DIR" ]]; then
    for candidate in "$ROOT/../TensorRT-Edge-LLM" "$ROOT/TensorRT-Edge-LLM" "$HOME/TensorRT-Edge-LLM"; do
        if [[ -d "$candidate/cpp" ]]; then
            LLM_SDK_DIR="$(cd -- "$candidate" && pwd)"
            break
        fi
    done
fi
export LLM_SDK_DIR
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export TRT_PACKAGE_DIR="${TRT_PACKAGE_DIR:-/usr}"
if [[ -z "${TRT_LIB_DIR:-}" ]]; then
    TRT_LIBRARY="$(ldconfig -p 2>/dev/null | awk '/libnvinfer\.so\.10 / && !found {found=$NF} END {if (found) print found}')"
    if [[ -n "$TRT_LIBRARY" ]]; then
        TRT_LIB_DIR="$(dirname "$TRT_LIBRARY")"
    else
        TRT_LIB_DIR="/usr/lib/$(uname -m)-linux-gnu"
    fi
fi
export TRT_LIB_DIR
if [[ -n "$LLM_SDK_DIR" ]]; then
    export COSYVOICE_SDK_BUILD_DIR="${COSYVOICE_SDK_BUILD_DIR:-$P/build/edgellm-sdk}"
    export EDGELLM_KERNEL_LIB="${EDGELLM_KERNEL_LIB:-$COSYVOICE_SDK_BUILD_DIR/cpp/libedgellmKernels.a}"
    if [[ -z "${EDGELLM_PLUGIN_PATH:-}" ]]; then
        EDGELLM_PLUGIN_PATH="$COSYVOICE_SDK_BUILD_DIR/libNvInfer_edgellm_plugin.so"
        for suffix in '' .1 .1.0; do
            candidate="$COSYVOICE_SDK_BUILD_DIR/libNvInfer_edgellm_plugin.so$suffix"
            if [[ -f "$candidate" ]]; then EDGELLM_PLUGIN_PATH="$candidate"; break; fi
        done
    fi
    export EDGELLM_PLUGIN_PATH
fi
export LD_LIBRARY_PATH="$TRT_LIB_DIR:$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
