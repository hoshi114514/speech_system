#!/usr/bin/env bash
# Self-contained source build: CUDA/TRT/Python dev packages remain system prerequisites.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python3}"
# Source build only. Model conversion is separate: bash build_engine.sh.
while [[ $# -gt 0 ]]; do
  case "$1" in
    --skip-engine) shift ;; # Legacy compatibility; this script never builds engines.
    --python) [[ $# -ge 2 ]] || { printf 'Missing --python value\n' >&2; exit 2; }; PYTHON="$2"; shift 2 ;;
    -h|--help) printf 'Usage: bash build.sh [--python /path/to/python]\nBuild C++/Python binding and plugin only. Build the model separately with bash build_engine.sh.\n'; exit 0 ;;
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
printf 'Code build complete. Model was not compiled. Next: bash build_engine.sh\n'
