#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
: "${TRT_ROOT:?Set TRT_ROOT to matching TensorRT SDK}"
: "${TRT_LIB_DIR:?Set TRT_LIB_DIR to matching TensorRT runtime libraries}"
: "${OUTPUT_DIR:?Set a separate OUTPUT_DIR for this build}"
CUDA_ROOT="${CUDA_ROOT:-/usr/local/cuda-12.2}"
CUDA_ARCH="${CUDA_ARCH:-89}"
case "$CUDA_ARCH" in 87|89) ;; *) printf 'Expected CUDA_ARCH=87 or 89\n' >&2; exit 2;; esac
mkdir -p "$OUTPUT_DIR"
"$CUDA_ROOT/bin/nvcc" -std=c++17 -O3 -DEDGE_SELECTED_N=64 --shared -Xcompiler -fPIC \
  -gencode "arch=compute_${CUDA_ARCH},code=sm_${CUDA_ARCH}" \
  -I"$TRT_ROOT/include" "$ROOT/ffn_edge_plugin.cu" \
  -L"$TRT_LIB_DIR" -Xlinker -rpath -Xlinker "$TRT_LIB_DIR" -l:libnvinfer.so.10 \
  -o "$OUTPUT_DIR/libsensevoice_ffn_w4bf16.so"
