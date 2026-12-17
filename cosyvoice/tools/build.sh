#!/usr/bin/env bash
set -euo pipefail
P="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
trap 'printf "CosyVoice build failed at line %s. See the compiler output above.\n" "$LINENO" >&2' ERR
source "$P/tools/env.sh"
: "${LLM_SDK_DIR:?SDK not found; set LLM_SDK_DIR in tools/env.sh}"
: "${EDGELLM_KERNEL_LIB:?SDK kernels not found; set EDGELLM_KERNEL_LIB}"
: "${EDGELLM_PLUGIN_PATH:?SDK plugin not found; set EDGELLM_PLUGIN_PATH}"
for file in "$LLM_SDK_DIR/cpp/runtime/legacy/llmEngineRunner.cpp" \
    "$EDGELLM_KERNEL_LIB" "$EDGELLM_PLUGIN_PATH" "$CUDA_HOME/bin/nvcc"; do
    [[ -f "$file" ]] || { printf 'Missing build input: %s\n' "$file" >&2; exit 1; }
done
command -v cmake >/dev/null
ARCH="${CUDA_ARCH:-sm_87}"
ARCH="${ARCH#sm_}"
ARCH="${ARCH#compute_}"
[[ "$ARCH" =~ ^[0-9]+$ ]] || { printf 'Invalid CUDA_ARCH: %s (example: sm_87)\n' "$ARCH" >&2; exit 1; }
printf 'SDK source: %s\nKernels: %s\nPlugin: %s\nCUDA architecture: %s\n' \
    "$LLM_SDK_DIR" "$EDGELLM_KERNEL_LIB" "$EDGELLM_PLUGIN_PATH" "$ARCH"
printf 'Configuring CosyVoice native build...\n'
cmake -S "$P" -B "$P/build/cmake" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" \
    -DCUDAToolkit_ROOT="$CUDA_HOME" \
    -DCMAKE_CUDA_ARCHITECTURES="$ARCH" \
    -DLLM_SDK_DIR="$LLM_SDK_DIR" \
    -DTRT_PACKAGE_DIR="$TRT_PACKAGE_DIR" -DTRT_LIB_DIR="$TRT_LIB_DIR" \
    -DEDGELLM_KERNEL_LIB="$EDGELLM_KERNEL_LIB" \
    -DEDGELLM_PLUGIN_PATH="$EDGELLM_PLUGIN_PATH"
printf 'Compiling bridge and workers...\n'
cmake --build "$P/build/cmake" --parallel "${JOBS:-2}"
printf 'Built CosyVoice workers: %s/build/bin/{duplex,acoustic,tokenize}\n' "$P"
