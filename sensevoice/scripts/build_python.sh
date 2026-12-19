#!/usr/bin/env bash
# Build with exactly the interpreter that will import the extension. No installs.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
PYTHON=${PYTHON:-python3}
PYTHON=$("$PYTHON" -c 'import sys; print(sys.executable)')
BUILD_DIR=${BUILD_DIR:-"$ROOT/build"}
: "${TRT_ROOT:?Set TRT_ROOT to your TensorRT SDK}"
: "${KNF_ROOT:?Set KNF_ROOT to existing kaldi-native-fbank sources}"
: "${JSON_ROOT:?Set JSON_ROOT to existing nlohmannJson headers}"
cmake -S "$ROOT" -B "$BUILD_DIR" \
  -DSENSEVOICE_BUILD_PYTHON=ON -DPython3_EXECUTABLE="$PYTHON" \
  -DTRT_ROOT="$TRT_ROOT" -DKNF_ROOT="$KNF_ROOT" -DJSON_ROOT="$JSON_ROOT" \
  -DCMAKE_BUILD_TYPE=Release "$@"
cmake --build "$BUILD_DIR" --target _sensevoice_runtime -j "${JOBS:-2}"
"$PYTHON" -c 'import sys; print("Built binding for", sys.executable, sys.version.split()[0])'
