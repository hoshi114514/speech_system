#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$ROOT/env.sh"
: "${QWEN_SDK_DIR:?Set QWEN_SDK_DIR to pristine SDK commit 873ca223a844509f93ec081095d98db2de57c470 with submodules}"
ARCH="${QWEN_CUDA_ARCH:-87}"
LIB_BUILD="${QWEN_SDK_BUILD_DIR:-$ROOT/build/pristine-libs}"
OWNED_BUILD="${QWEN_OWNED_BUILD_DIR:-$ROOT/build/qwen-owned}"
PYBIND_DIR="${pybind11_DIR:-$("$PYTHON" -m pybind11 --cmakedir)}"
# Defined AARCH64_BUILD suppresses upstream's unconditional architecture list;
# OFF does not select cross compilation. No source edit is required.
cmake -S "$QWEN_SDK_DIR" -B "$LIB_BUILD" \
 -DAARCH64_BUILD=OFF -DCMAKE_CUDA_ARCHITECTURES="$ARCH" \
 -DCMAKE_CUDA_COMPILER="$CUDA_DIR/bin/nvcc" -DCUDA_DIR="$CUDA_DIR" \
 -DCUDA_CTK_VERSION="${CUDA_CTK_VERSION:-$("$CUDA_DIR/bin/nvcc" --version | grep -oE 'release [0-9]+\.[0-9]+' | cut -d' ' -f2)}" -DTRT_PACKAGE_DIR="$TRT_PACKAGE_DIR" \
 -DENABLE_CUTE_DSL=OFF -DBUILD_UNIT_TESTS=OFF -DBUILD_PYTHON_BINDINGS=OFF \
 -DCMAKE_BUILD_TYPE=Release "$@"
cmake --build "$LIB_BUILD" --parallel "${JOBS:-2}" --target NvInfer_edgellm_plugin llm_build
cmake -S "$ROOT/runtime" -B "$OWNED_BUILD" \
 -DCMAKE_CUDA_ARCHITECTURES="$ARCH" -DCMAKE_CUDA_COMPILER="$CUDA_DIR/bin/nvcc" \
 -DQWEN_SDK_DIR="$QWEN_SDK_DIR" -DTRT_PACKAGE_DIR="$TRT_PACKAGE_DIR" \
 -DQWEN_KERNEL_LIBRARY="$LIB_BUILD/cpp/libedgellmKernels.a" \
 -DPython_EXECUTABLE="$(command -v "$PYTHON")" -Dpybind11_DIR="$PYBIND_DIR" \
 -DCMAKE_BUILD_TYPE=Release
cmake --build "$OWNED_BUILD" --parallel "${JOBS:-2}"
printf '%s\n' "Built owned runtime. Set QWEN_RUNTIME_BACKEND=owned QWEN_BINDING_DIR=$OWNED_BUILD EDGELLM_PLUGIN_PATH=$LIB_BUILD/libNvInfer_edgellm_plugin.so"
