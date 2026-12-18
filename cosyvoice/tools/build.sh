#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
P="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$P/tools/env.sh"
trap 'printf "CosyVoice build failed at line %s; no legacy artifacts will be used.\n" "$LINENO" >&2' ERR
EXPECTED_SDK=f9cc74623d95d7acf1addab6026b9d410ba81f52
[[ "$(git -C "$LLM_SDK_DIR" rev-parse HEAD)" == "$EXPECTED_SDK" ]] || {
    printf 'SDK must be exactly %s\n' "$EXPECTED_SDK" >&2; exit 1;
}
# Same validator is used before compilation and when recording build provenance.
# Only googletest HEAD mismatch is excluded: BUILD_UNIT_TESTS is fixed OFF below.
"$PYTHON" "$P/tools/artifacts.py" check-sdk
ARCH="${CUDA_ARCH:-}"
if [[ -z "$ARCH" ]]; then
    ARCH="$("$PYTHON" -I -c 'import ctypes; c=ctypes.CDLL("libcuda.so.1"); assert c.cuInit(0)==0; d=ctypes.c_int(); assert c.cuDeviceGet(ctypes.byref(d),0)==0; a=ctypes.c_int(); b=ctypes.c_int(); assert c.cuDeviceComputeCapability(ctypes.byref(a),ctypes.byref(b),d)==0; print(str(a.value)+str(b.value))')"
fi
ARCH="${ARCH#sm_}"; ARCH="${ARCH#compute_}"
[[ "$ARCH" == 89 || "$ARCH" == 87 ]] || { printf 'Expected architecture 89 (4090) or 87 (Orin), got %s\n' "$ARCH" >&2; exit 1; }
PLATFORM=()
if [[ "$(uname -m)" == aarch64 ]]; then
    [[ "$ARCH" == 87 ]] || { printf 'This unified native build supports Orin sm87 on aarch64.\n' >&2; exit 1; }
    PLATFORM+=(-DEMBEDDED_TARGET=jetson-orin)
fi
# TensorRT tarballs use include/; JetPack packages use include/aarch64-linux-gnu/.
TRT_INCLUDE_DIR="${TRT_INCLUDE_DIR:-}"
if [[ -z "$TRT_INCLUDE_DIR" ]]; then
    for candidate in "$TRT_PACKAGE_DIR/include" "$TRT_PACKAGE_DIR/include/$(uname -m)-linux-gnu"; do
        if [[ -f "$candidate/NvInfer.h" ]]; then TRT_INCLUDE_DIR="$candidate"; break; fi
    done
fi
if [[ -z "$TRT_INCLUDE_DIR" || ! -f "$TRT_INCLUDE_DIR/NvInfer.h" ]]; then
    printf 'TensorRT headers missing under %s/include{,/platform-linux-gnu}; set TRT_INCLUDE_DIR to the directory containing NvInfer.h.\n' "$TRT_PACKAGE_DIR" >&2
    exit 1
fi
for file in "$CUDA_HOME/bin/nvcc" "$TRT_INCLUDE_DIR/NvInfer.h" "$TRT_INCLUDE_DIR/NvOnnxParser.h" \
    "$TRT_LIB_DIR/libnvinfer.so.10" "$TRT_LIB_DIR/libnvonnxparser.so.10"; do
    [[ -f "$file" ]] || { printf 'Missing toolchain input: %s\n' "$file" >&2; exit 1; }
done
CUDA_CTK_VERSION="$("$CUDA_HOME/bin/nvcc" --version | grep -oE 'release [0-9]+\.[0-9]+' | cut -d' ' -f2)"
printf 'SDK %s (%s)\nCUDA %s, sm%s; TensorRT headers %s, libs %s\n' "$LLM_SDK_DIR" "$EXPECTED_SDK" "$CUDA_CTK_VERSION" "$ARCH" "$TRT_PACKAGE_DIR" "$TRT_LIB_DIR"
# The pinned SDK tests DEFINED(AARCH64_BUILD), not its truth value. Define it
# identically on both native hosts to retain the explicit architecture (no cross toolchain).
cmake -S "$LLM_SDK_DIR" -B "$COSYVOICE_SDK_BUILD_DIR" \
    -DAARCH64_BUILD=OFF -DCMAKE_CUDA_ARCHITECTURES="$ARCH" "${PLATFORM[@]}" \
    -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" -DCUDA_DIR="$CUDA_HOME" \
    -DCUDA_CTK_VERSION="$CUDA_CTK_VERSION" -DTRT_PACKAGE_DIR="$TRT_PACKAGE_DIR" \
    -DTensorRT_INCLUDE_DIR="$TRT_INCLUDE_DIR" -DTensorRT_OnnxParser_INCLUDE_DIR="$TRT_INCLUDE_DIR" \
    -DTensorRT_LIBRARY="$TRT_LIB_DIR/libnvinfer.so.10" \
    -DTensorRT_OnnxParser_LIBRARY="$TRT_LIB_DIR/libnvonnxparser.so.10" \
    -DPython3_EXECUTABLE="$PYTHON" -DENABLE_CUTE_DSL=OFF \
    -DBUILD_UNIT_TESTS=OFF -DBUILD_PYTHON_BINDINGS=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build "$COSYVOICE_SDK_BUILD_DIR" --parallel "${JOBS:-2}" \
    --target edgellmKernels NvInfer_edgellm_plugin
cmake -S "$P" -B "$P/build/cmake" \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" \
    -DCUDAToolkit_ROOT="$CUDA_HOME" -DCMAKE_CUDA_ARCHITECTURES="$ARCH" \
    -DLLM_SDK_DIR="$LLM_SDK_DIR" -DTRT_PACKAGE_DIR="$TRT_PACKAGE_DIR" \
    -DTRT_LIB_DIR="$TRT_LIB_DIR" -DTRT_INCLUDE_DIR="$TRT_INCLUDE_DIR" -DEDGELLM_KERNEL_LIB="$EDGELLM_KERNEL_LIB" \
    -DEDGELLM_PLUGIN_PATH="$COSYVOICE_SDK_BUILD_DIR/libNvInfer_edgellm_plugin.so"
cmake --build "$P/build/cmake" --parallel "${JOBS:-2}"
"$PYTHON" "$P/tools/artifacts.py" record-build --arch "$ARCH"
printf 'Fresh workers, bounded llm_build, bridge and plugin recorded in build/manifest.json\n'
