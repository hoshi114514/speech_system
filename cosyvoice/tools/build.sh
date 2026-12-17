#!/usr/bin/env bash
set -euo pipefail
P="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
trap 'printf "CosyVoice build failed at line %s. See output above.\n" "$LINENO" >&2' ERR
source "$P/tools/env.sh"
: "${LLM_SDK_DIR:?SDK not found; set LLM_SDK_DIR in tools/env.sh}"
EXPECTED_SDK=f9cc74623d95d7acf1addab6026b9d410ba81f52
ACTUAL_SDK="$(git -C "$LLM_SDK_DIR" rev-parse HEAD)"
if [[ "$ACTUAL_SDK" != "$EXPECTED_SDK" ]]; then
    printf 'SDK version mismatch: expected %s, got %s. SDK was not modified.\n' "$EXPECTED_SDK" "$ACTUAL_SDK" >&2
    exit 1
fi
for file in "$LLM_SDK_DIR/cpp/runtime/exec/engineExecutor.cpp" "$CUDA_HOME/bin/nvcc"; do
    [[ -f "$file" ]] || { printf 'Missing build input: %s\n' "$file" >&2; exit 1; }
done
command -v cmake >/dev/null
ARCH="${CUDA_ARCH:-sm_87}"
ARCH="${ARCH#sm_}"
ARCH="${ARCH#compute_}"
[[ "$ARCH" =~ ^[0-9]+$ ]] || { printf 'Invalid CUDA_ARCH: %s\n' "$ARCH" >&2; exit 1; }
if [[ -z "${PYTHON:-}" ]]; then PYTHON="$(command -v python || command -v python3)"; fi
CUDA_CTK_VERSION="$("$CUDA_HOME/bin/nvcc" --version | grep -oE 'release [0-9]+\.[0-9]+' | cut -d' ' -f2)"
printf 'SDK: %s (%s)\nPrivate SDK build: %s\nCUDA architecture: %s\n' "$LLM_SDK_DIR" "$ACTUAL_SDK" "$COSYVOICE_SDK_BUILD_DIR" "$ARCH"
# Like Qwen, build a matching kernel/plugin pair without CuTe DSL dependencies.
# Neither the SDK source nor its existing build directory is changed.
cmake -S "$LLM_SDK_DIR" -B "$COSYVOICE_SDK_BUILD_DIR" \
    -DAARCH64_BUILD=OFF -DCMAKE_CUDA_ARCHITECTURES="$ARCH" \
    -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" -DCUDA_DIR="$CUDA_HOME" \
    -DCUDA_CTK_VERSION="$CUDA_CTK_VERSION" -DTRT_PACKAGE_DIR="$TRT_PACKAGE_DIR" \
    -DPython3_EXECUTABLE="$PYTHON" \
    -DENABLE_CUTE_DSL=OFF -DBUILD_UNIT_TESTS=OFF -DBUILD_PYTHON_BINDINGS=OFF \
    -DCMAKE_BUILD_TYPE=Release
cmake --build "$COSYVOICE_SDK_BUILD_DIR" --parallel "${JOBS:-2}" \
    --target edgellmKernels NvInfer_edgellm_plugin
for file in "$EDGELLM_KERNEL_LIB" "$EDGELLM_PLUGIN_PATH"; do
    [[ -f "$file" ]] || { printf 'Missing SDK artifact: %s\n' "$file" >&2; exit 1; }
done
printf 'Configuring CosyVoice owned append runtime...\n'
cmake -S "$P" -B "$P/build/cmake" \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" \
    -DCUDAToolkit_ROOT="$CUDA_HOME" -DCMAKE_CUDA_ARCHITECTURES="$ARCH" \
    -DLLM_SDK_DIR="$LLM_SDK_DIR" \
    -DTRT_PACKAGE_DIR="$TRT_PACKAGE_DIR" -DTRT_LIB_DIR="$TRT_LIB_DIR" \
    -DEDGELLM_KERNEL_LIB="$EDGELLM_KERNEL_LIB" -DEDGELLM_PLUGIN_PATH="$EDGELLM_PLUGIN_PATH"
cmake --build "$P/build/cmake" --parallel "${JOBS:-2}"
printf 'Built CosyVoice workers: %s/build/bin/{duplex,acoustic,tokenize}\n' "$P"
