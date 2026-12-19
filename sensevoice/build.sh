#!/usr/bin/env bash
# Self-contained source build: CUDA/TRT/Python dev packages remain system prerequisites.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python3}"
SKIP_ENGINE=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --skip-engine) SKIP_ENGINE=1; shift ;;
    --python) PYTHON="$2"; shift 2 ;;
    -h|--help) printf 'Usage: bash build.sh [--python /path/to/python] [--skip-engine]\nModels remain in ../models. No downloads or pip installs.\n'; exit 0 ;;
    *) printf 'Unknown option: %s\n' "$1" >&2; exit 2 ;;
  esac
done
PYTHON="$("$PYTHON" -c 'import sys;print(sys.executable)')"
CUDA_ROOT="${CUDA_ROOT:-/usr/local/cuda}"
[[ -x "$CUDA_ROOT/bin/nvcc" ]] || { printf 'CUDA Toolkit nvcc missing under %s\n' "$CUDA_ROOT" >&2; exit 2; }
ARCH="${CUDA_ARCH:-}"
if [[ -z "$ARCH" ]]; then
 case "$(uname -m)" in
  aarch64) ARCH=87 ;;
  x86_64) ARCH=89 ;;
  *) printf 'Set CUDA_ARCH for this GPU.\n' >&2; exit 2 ;;
 esac
fi
BUILD="$ROOT/build/native"
cmake -S "$ROOT" -B "$BUILD" \
 -DCMAKE_BUILD_TYPE=Release -DSENSEVOICE_BUILD_PYTHON=ON \
 -DPython3_EXECUTABLE="$PYTHON" \
 -DCMAKE_CUDA_COMPILER="$CUDA_ROOT/bin/nvcc" -DCUDAToolkit_ROOT="$CUDA_ROOT" \
 -DCMAKE_CUDA_ARCHITECTURES="$ARCH" \
 -DTRT_ROOT="${TRT_ROOT:-/usr}" \
 -DKNF_ROOT="$ROOT/third_party/kaldi-native-fbank" \
 -DKNF_INCLUDE_DIR="$ROOT/third_party/kaldi-native-fbank" \
 -DJSON_ROOT="$ROOT/third_party/nlohmann_json" \
 -DJSON_INCLUDE_DIR="$ROOT/third_party/nlohmann_json" \
 -DPYBIND11_INCLUDE_DIR="$ROOT/third_party/pybind11/include"
cmake --build "$BUILD" -j "${BUILD_JOBS:-2}"
ctest --test-dir "$BUILD" --output-on-failure
# Use CMake's resolved system SDK paths; do not require other project paths.
TRT_INCLUDE_DIR="$(grep '^TRT_INCLUDE_DIR:PATH=' "$BUILD/CMakeCache.txt" | cut -d= -f2-)"
TRT_LIBRARY="$(grep '^TRT_LIBRARY:FILEPATH=' "$BUILD/CMakeCache.txt" | cut -d= -f2-)"
PLUGIN_DIR="$ROOT/build/ffn_w4bf16_edge"
mkdir -p "$PLUGIN_DIR"
"$CUDA_ROOT/bin/nvcc" -std=c++17 -O3 -DEDGE_SELECTED_N=64 --shared -Xcompiler -fPIC \
 -gencode "arch=compute_${ARCH},code=sm_${ARCH}" \
 -I"$TRT_INCLUDE_DIR" "$ROOT/plugins/ffn_w4bf16_edge/ffn_edge_plugin.cu" \
 "$TRT_LIBRARY" -Xlinker -rpath -Xlinker "$(dirname -- "$TRT_LIBRARY")" \
 -o "$PLUGIN_DIR/libsensevoice_ffn_w4bf16.so"
"$PYTHON" -c "import sys;sys.path.insert(0, '$ROOT/build/python');import _sensevoice_runtime;print('Python binding import passed')"
if [[ "$SKIP_ENGINE" -eq 0 ]]; then
 "$PYTHON" -c 'import tensorrt,onnx' || { printf 'Engine build requires onnx and matching TensorRT in the selected Python. Nothing was installed automatically.\n' >&2; exit 2; }
 ENGINE="$ROOT/../models/engines/ffn_awq_bf16_fsmnfp32.engine"
 if [[ -f "$ENGINE" ]]; then
  printf 'Existing engine preserved: %s\nRemove/move desktop artifacts before Jetson build; existing engine was NOT rebuilt.\n' "$ENGINE"
 else
  TRT_PYTHON="$PYTHON" bash "$ROOT/scripts/build_awq_bf16_engine.sh"
 fi
fi
printf 'Done. Source dependencies bundled; binaries in sensevoice/build; models in ../models.\n'
