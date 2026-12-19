#!/usr/bin/env bash
# Build on the target machine; no platform/timestamp engine subdirectory.
# Uses an already compiled matching-platform plugin; never downloads deps.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
: "${TRT_PYTHON:?Set TRT_PYTHON to the Python with matching TensorRT installed}"
MODEL_DIR="${MODEL_DIR:-$ROOT/models/sensevoice}"
ONNX="${ONNX:-$MODEL_DIR/sensevoice_ffn_awq_bf16_fsmnfp32.onnx}"
PLUGIN="${PLUGIN:-$ROOT/sensevoice/build/ffn_w4bf16_edge/libsensevoice_ffn_w4bf16.so}"
ENGINE="${ENGINE:-$MODEL_DIR/engines/ffn_awq_bf16_fsmnfp32.engine}"
MAX_FRAMES="${MAX_FRAMES:-480}"
WORKSPACE_MIB="${WORKSPACE_MIB:-256}"
BUILD_TIMEOUT_SECONDS="${BUILD_TIMEOUT_SECONDS:-300}"
REPORT="${ENGINE%.*}.build.json"
LOG="${ENGINE%.*}.build.log"
EXIT_CODE="${ENGINE%.*}.build.exit-code"
for path in "$ONNX" "$PLUGIN"; do
  if [[ ! -f "$path" ]]; then printf 'Missing build input: %s\n' "$path" >&2; exit 2; fi
done
for path in "$ENGINE" "$REPORT" "$LOG" "$EXIT_CODE"; do
  if [[ -e "$path" ]]; then
    printf 'Refusing to overwrite existing artifact: %s\nMove old artifacts aside or set ENGINE to a new filename.\n' "$path" >&2
    exit 2
  fi
done
mkdir -p "$(dirname -- "$ENGINE")"
printf 'Building: %s\nLog: %s\n' "$ENGINE" "$LOG"
set +e
timeout --signal=TERM --kill-after=30 "$BUILD_TIMEOUT_SECONDS" \
  "$TRT_PYTHON" "$ROOT/sensevoice/python/build_trt_baseline.py" \
  --onnx "$ONNX" --engine "$ENGINE" \
  --ffn-w4bf16-plugin "$PLUGIN" --expected-ffn-nodes 139 \
  --max-frames "$MAX_FRAMES" --workspace-mib "$WORKSPACE_MIB" --optimization-level 0 \
  > "$LOG" 2>&1
STATUS=$?
set -e
printf '%s\n' "$STATUS" > "$EXIT_CODE"
if [[ "$STATUS" -ne 0 ]]; then
  printf 'Build did not complete (exit %s); see %s\n' "$STATUS" "$LOG" >&2
  printf 'A .build.json state of "building" after exit is not success.\n' >&2
  exit "$STATUS"
fi
printf 'Engine built. Actual TensorRT CER and target memory still require validation.\n'
