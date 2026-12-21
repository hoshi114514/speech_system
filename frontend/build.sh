#!/usr/bin/env bash
set -euo pipefail
SOURCE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
: "${ONNXRUNTIME_ROOT:?Set ONNXRUNTIME_ROOT to the target architecture ONNX Runtime SDK}"
: "${BUILD_DIR:?Set BUILD_DIR outside this source package}"
: "${INSTALL_DIR:?Set INSTALL_DIR for the Python extension and frontend.py}"
PYTHON="${PYTHON:-python3}"
cmake -S "$SOURCE" -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release \
  -DONNXRUNTIME_ROOT="$ONNXRUNTIME_ROOT" -DPython_EXECUTABLE="$(command -v "$PYTHON")" \
  -DCMAKE_INSTALL_PREFIX="$INSTALL_DIR"
cmake --build "$BUILD_DIR" --parallel "${JOBS:-2}"
cmake --install "$BUILD_DIR"
