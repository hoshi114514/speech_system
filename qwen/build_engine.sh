#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$ROOT/.." && pwd)"
source "$ROOT/env.sh"
MODEL_SOURCE_DIR="${QWEN_ONNX_DIR:-$PROJECT_ROOT/models/qwen/llm}"
if [[ "$(uname -m)" != aarch64 ]]; then
    printf '%s\n' 'Build the Orin engine on the target Jetson aarch64.' >&2
    exit 1
fi
OVERWRITE=0
if [[ "${1:-}" == --overwrite ]]; then
    OVERWRITE=1
    shift
fi
[[ "$#" -eq 0 ]] || { printf '%s\n' 'Usage: build_engine.sh [--overwrite]' >&2; exit 1; }
BUILDER="${QWEN_SDK_BUILD_DIR:-$ROOT/build/pristine-libs}/examples/llm/llm_build"
[[ -x "$BUILDER" ]] || { printf '%s\n' 'Run ./build_owned_runtime.sh first.' >&2; exit 1; }
ENGINE_DIR="${EDGELLM_MODEL_DIR:-$PROJECT_ROOT/models/qwen/llm/engine}"
[[ -f "$MODEL_SOURCE_DIR/model.onnx" ]] || { printf '%s\n' "Missing $MODEL_SOURCE_DIR/model.onnx" >&2; exit 1; }
if [[ -e "$ENGINE_DIR" && "$OVERWRITE" != 1 ]]; then
    printf '%s\n' "Refusing to overwrite $ENGINE_DIR; choose EDGELLM_MODEL_DIR or explicitly pass --overwrite (backs up existing directory)." >&2
    exit 1
fi
# Run tools/verify_package.py separately when verifying a downloaded source bundle.
# Documentation checksums must not gate model engine builds.
if [[ -e "$ENGINE_DIR" ]]; then
    BACKUP="${ENGINE_DIR}.backup.$(date +%Y%m%dT%H%M%S).$$"
    mv -- "$ENGINE_DIR" "$BACKUP"
    printf 'Previous engine preserved at %s\n' "$BACKUP"
fi
mkdir -p -- "$(dirname -- "$ENGINE_DIR")"
"$BUILDER" --onnxDir "$MODEL_SOURCE_DIR" --engineDir "$ENGINE_DIR" \
    --maxBatchSize 1 --maxInputLen 3072 --maxKVCacheCapacity 4096
printf 'Engine built at %s\n' "$ENGINE_DIR"
