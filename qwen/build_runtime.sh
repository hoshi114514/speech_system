#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$ROOT/env.sh"
if [[ "$(uname -m)" != aarch64 ]]; then
    printf '%s\n' 'Run this native build script on Jetson aarch64, not the desktop host.' >&2
    exit 1
fi
command -v cmake >/dev/null
[[ -x "$CUDA_DIR/bin/nvcc" ]] || { printf '%s\n' "Missing $CUDA_DIR/bin/nvcc" >&2; exit 1; }
"$PYTHON" -c 'import sys; assert sys.version_info >= (3,10), "Python >= 3.10 required"; import sysconfig; print("Target Python ABI:", sysconfig.get_config_var("SOABI"))'
if [[ -z "${pybind11_DIR:-}" ]]; then
    pybind11_DIR="$("$PYTHON" -m pybind11 --cmakedir)" || {
        printf '%s\n' 'pybind11 missing for selected PYTHON; provision it explicitly or set pybind11_DIR. Nothing was installed.' >&2
        exit 1
    }
fi
CUDA_CTK_VERSION="${CUDA_CTK_VERSION:-$("$CUDA_DIR/bin/nvcc" --version | grep -oE 'release [0-9]+\.[0-9]+' | cut -d' ' -f2)}"
cmake -S "$EDGELLM_SDK_DIR" -B "$EDGELLM_BUILD_DIR" \
    -DTRT_PACKAGE_DIR="$TRT_PACKAGE_DIR" -DCUDA_DIR="$CUDA_DIR" \
    -DCMAKE_CUDA_COMPILER="$CUDA_DIR/bin/nvcc" -DCUDA_CTK_VERSION="$CUDA_CTK_VERSION" \
    -DEDGELLM_CUDA_ARCHITECTURES=87 -DEMBEDDED_TARGET=jetson-orin \
    -DBUILD_PYTHON_BINDINGS=ON -DBUILD_UNIT_TESTS=OFF -DENABLE_CUTE_DSL=OFF \
    -DPython_EXECUTABLE="$(command -v "$PYTHON")" -Dpybind11_DIR="$pybind11_DIR" \
    -DCMAKE_BUILD_TYPE=Release "$@"
cmake --build "$EDGELLM_BUILD_DIR" --parallel "${JOBS:-2}" \
    --target llm_build NvInfer_edgellm_plugin _edgellm_runtime
printf '%s\n' 'Native runtime built. Next: ./build_engine.sh'
