#!/usr/bin/env bash
# Configure the pure-C++ frontend/TensorRT runner using existing dependencies.
# No model conversion, package installation or dependency downloads.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
: "${TRT_ROOT:?Set TRT_ROOT to matching TensorRT headers/libraries}"
: "${KNF_ROOT:?Set KNF_ROOT to kaldi-native-fbank source root}"
: "${JSON_ROOT:?Set JSON_ROOT to a directory containing nlohmann/json.hpp}"
BUILD_DIR="${BUILD_DIR:-$ROOT/sensevoice/build/native}"
CUDA_ROOT="${CUDA_ROOT:-/usr/local/cuda-12.2}"
cmake -S "$ROOT/sensevoice" -B "$BUILD_DIR" \
  -DCMAKE_BUILD_TYPE="${BUILD_TYPE:-Release}" \
  -DTRT_ROOT="$TRT_ROOT" -DKNF_ROOT="$KNF_ROOT" -DJSON_ROOT="$JSON_ROOT" \
  -DCUDAToolkit_ROOT="$CUDA_ROOT" -DSENSEVOICE_BUILD_TRT=ON \
  -DSENSEVOICE_BUILD_RUNNER=ON -DSENSEVOICE_BUILD_INT4_PLUGIN=OFF
cmake --build "$BUILD_DIR" -j "${BUILD_JOBS:-4}"
ctest --test-dir "$BUILD_DIR" --output-on-failure
