#!/usr/bin/env bash
# Evaluate an already-built AWQ FFN BF16 engine on the fixed dev set.
# No calibration or parameter selection is performed here.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
: "${TRT_PYTHON:?Set TRT_PYTHON to matching TensorRT Python}"
: "${ENGINE:?Set ENGINE to the freshly built .engine}"
: "${OUTPUT_DIR:?Set a new OUTPUT_DIR for validation reports}"
REFERENCE_PYTHON="${REFERENCE_PYTHON:-$ROOT/.venv/bin/python}"
PLUGIN="${PLUGIN:-$ROOT/sensevoice/build/ffn_w4bf16_edge/libsensevoice_ffn_w4bf16.so}"
FEATURES="${FEATURES:-$ROOT/reports/fp32_baseline_dev_features}"
MODEL_DIR="${MODEL_DIR:-$ROOT/../pretrain_models}"
if [[ -e "$OUTPUT_DIR" ]]; then
  printf 'Refusing to reuse output directory: %s\n' "$OUTPUT_DIR" >&2
  exit 2
fi
for path in "$ENGINE" "$PLUGIN" "$FEATURES/manifest.json" "$MODEL_DIR/chn_jpn_yue_eng_ko_spectok.bpe.model"; do
  if [[ ! -f "$path" ]]; then printf 'Missing input: %s\n' "$path" >&2; exit 2; fi
done
mkdir -p "$OUTPUT_DIR"
"$TRT_PYTHON" "$ROOT/sensevoice/python/validate_trt_baseline.py" execute \
  --engine "$ENGINE" --plugin "$PLUGIN" --features "$FEATURES" \
  --output "$OUTPUT_DIR/dev_ids.jsonl" > "$OUTPUT_DIR/runtime.log" 2>&1
"$REFERENCE_PYTHON" "$ROOT/sensevoice/python/validate_trt_baseline.py" score \
  --ids "$OUTPUT_DIR/dev_ids.jsonl" --manifest "$ROOT/manifests/diagnostic_dev.jsonl" \
  --bpe-model "$MODEL_DIR/chn_jpn_yue_eng_ko_spectok.bpe.model" \
  --output "$OUTPUT_DIR/dev_text.jsonl" > "$OUTPUT_DIR/score.log" 2>&1
printf 'Validation completed; inspect %s\n' "$OUTPUT_DIR/dev_text.summary.json"
printf 'This is desktop CER validation, not Jetson memory or C++ streaming acceptance.\n'
