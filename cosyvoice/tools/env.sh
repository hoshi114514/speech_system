#!/usr/bin/env bash
# Discover the local SDK/CUDA/TensorRT layout; each value can be overridden.
set -euo pipefail
P="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
ROOT="$(cd -- "$P/.." && pwd)"

find_first() {
    local pattern=$1 root=$2
    [[ -d "$root" ]] || return 0
    find "$root" -type f -name "$pattern" -print -quit 2>/dev/null
}

export LLM_SDK_DIR="${LLM_SDK_DIR:-}"
if [[ -z "$LLM_SDK_DIR" ]]; then
    for candidate in "$ROOT/TensorRT-Edge-LLM" "$ROOT/../TensorRT-Edge-LLM" "$ROOT/sdk" "$HOME/liuheng/TensorRT-Edge-LLM" "$HOME/TensorRT-Edge-LLM" /home/jetson/liuheng/TensorRT-Edge-LLM; do
        if [[ -d "$candidate/cpp" ]]; then LLM_SDK_DIR="$candidate"; break; fi
    done
    if [[ -z "$LLM_SDK_DIR" ]]; then
        for candidate in "$HOME/liuheng/TensorRT-Edge-LLM" "$HOME/TensorRT-Edge-LLM"; do
            if [[ -d "$candidate/cpp" ]]; then LLM_SDK_DIR="$candidate"; break; fi
        done
    fi
fi
export LLM_SDK_DIR

export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export TRT_PACKAGE_DIR="${TRT_PACKAGE_DIR:-/usr}"
if [[ -z "${TRT_LIB_DIR:-}" ]]; then
    TRT_LIBRARY="$(ldconfig -p 2>/dev/null | awk '/libnvinfer\.so\.10 / {print $NF; exit}')"
    if [[ -n "$TRT_LIBRARY" ]]; then TRT_LIB_DIR="$(dirname "$TRT_LIBRARY")"; else TRT_LIB_DIR="/usr/lib/aarch64-linux-gnu"; fi
fi
export TRT_LIB_DIR

if [[ -n "$LLM_SDK_DIR" ]]; then
    CORE_LIB="$(find_first libedgellmCore.a "$LLM_SDK_DIR")"
    export EDGELLM_CORE_LIB="${EDGELLM_CORE_LIB:-$CORE_LIB}"
    if [[ -z "${EDGELLM_PLUGIN_PATH:-}" ]]; then
        for candidate in "$LLM_SDK_DIR/build/libNvInfer_edgellm_plugin.so" "$LLM_SDK_DIR/build/libNvInfer_edgellm_plugin.so.1"; do
            if [[ -f "$candidate" ]]; then EDGELLM_PLUGIN_PATH="$candidate"; break; fi
        done
        [[ -n "${EDGELLM_PLUGIN_PATH:-}" ]] || EDGELLM_PLUGIN_PATH="$(find_first 'libNvInfer_edgellm_plugin.so*' "$LLM_SDK_DIR/build")"
    fi
    export EDGELLM_PLUGIN_PATH
fi

export LD_LIBRARY_PATH="${TRT_LIB_DIR}:${CUDA_HOME}/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
