#!/usr/bin/env bash
# Bounded segmented streaming: no Python required at runtime.
# Input default stdin is raw 16kHz mono signed PCM16LE, NOT a WAV header.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
RUNNER="${RUNNER:-$ROOT/sensevoice/build/native/sensevoice-run}"
MODEL_DIR="${MODEL_DIR:-${SENSEVOICE_MODEL_DIR:-$ROOT/models/sensevoice}}"
ENGINE="${ENGINE:-$MODEL_DIR/engines/ffn_awq_bf16_fsmnfp32.engine}"
PLUGIN="${PLUGIN:-$ROOT/sensevoice/build/ffn_w4bf16_edge/libsensevoice_ffn_w4bf16.so}"
FRONTEND="${FRONTEND:-$MODEL_DIR/assets/frontend.json}"
for path in "$RUNNER" "$ENGINE" "$PLUGIN" "$FRONTEND"; do
  if [[ ! -f "$path" ]]; then printf 'Missing runtime asset: %s\n' "$path" >&2; exit 2; fi
done
ARGS=(--engine "$ENGINE" --frontend "$FRONTEND" --plugin "$PLUGIN"
      --language 3 --textnorm 15 --endpoint 1 --chunk-samples "${CHUNK_SAMPLES:-1600}"
      --max-segment-ms "${MAX_SEGMENT_MS:-28000}"
      --partial "${PARTIAL:-0}" --partial-interval-ms "${PARTIAL_INTERVAL_MS:-240}")
if [[ $# -eq 1 ]]; then
  ARGS+=(--wav "$1")
elif [[ $# -eq 0 ]]; then
  ARGS+=(--stdin-pcm 1)
else
  printf 'Usage: bash run_stream.sh [16k-mono-PCM16.wav]\n' >&2
  exit 2
fi
exec "$RUNNER" "${ARGS[@]}"
