#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
# This file is sourced by users as well as scripts. Never change the caller's
# shell options: enabling errexit here can close an interactive SSH session
# when an unrelated command subsequently fails. Build/run entrypoints set
# their own strict options.
P="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
# Jetson deployment lives under /home/jetson/liuheng; workstation SDK is in HOME.
if [[ "$(uname -m)" == aarch64 ]]; then
    export LLM_SDK_DIR="${LLM_SDK_DIR:-$HOME/liuheng/TensorRT-Edge-LLM}"
else
    export LLM_SDK_DIR="${LLM_SDK_DIR:-$HOME/TensorRT-Edge-LLM}"
fi
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export TRT_PACKAGE_DIR="${TRT_PACKAGE_DIR:-/usr}"
export PYTHON="${PYTHON:-$(command -v python3)}"
if [[ -z "${TRT_LIB_DIR:-}" ]]; then
    if [[ -f "$TRT_PACKAGE_DIR/lib/libnvinfer.so.10" ]]; then
        TRT_LIB_DIR="$TRT_PACKAGE_DIR/lib"
    else
        TRT_LIB_DIR="/usr/lib/$(uname -m)-linux-gnu"
    fi
fi
export TRT_LIB_DIR
# No search for old SDKs, plugins or cores. All non-system artifacts are owned here.
export COSYVOICE_SDK_BUILD_DIR="$P/build/edgellm-sdk"
export EDGELLM_KERNEL_LIB="$COSYVOICE_SDK_BUILD_DIR/cpp/libedgellmKernels.a"
# Native workers resolve their plugin from runtime.json; do not overwrite
# Qwen's SDK environment in a shared launching shell.
export COSYVOICE_PLUGIN_PATH="${COSYVOICE_PLUGIN_PATH:-$P/build/lib/libNvInfer_edgellm_plugin.so}"
export LD_LIBRARY_PATH="$P/build/lib:$TRT_LIB_DIR:$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
