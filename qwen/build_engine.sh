#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$ROOT/.." && pwd)"
source "$ROOT/env.sh"
MODEL_SOURCE_DIR="${QWEN_ONNX_DIR:-$PROJECT_ROOT/models/qwen/llm}"
case "$(uname -m):${QWEN_PLATFORM:-auto}" in
    aarch64:auto|aarch64:jetson)
        [[ -r /etc/nv_tegra_release ]] || grep -aq 'Jetson' /proc/device-tree/model 2>/dev/null || { printf '%s\n' 'Jetson platform detection failed.' >&2; exit 1; }
        ;;
    x86_64:workstation)
        [[ "${QWEN_CUDA_ARCH:-}" == 89 ]] || { printf '%s\n' 'Workstation validation requires explicit QWEN_CUDA_ARCH=89.' >&2; exit 1; }
        printf '%s\n' 'WORKSTATION PIPELINE VALIDATION ONLY: this engine cannot be deployed on Jetson.'
        ;;
    *) printf '%s\n' 'Build on Jetson, or explicitly set QWEN_PLATFORM=workstation QWEN_CUDA_ARCH=89.' >&2; exit 1 ;;
esac
OVERWRITE=0
if [[ "${1:-}" == --overwrite ]]; then
    OVERWRITE=1
    shift
fi
[[ "$#" -eq 0 ]] || { printf '%s\n' 'Usage: build_engine.sh [--overwrite]' >&2; exit 1; }
BUILDER="${QWEN_SDK_BUILD_DIR:-$ROOT/build/pristine-libs}/examples/llm/llm_build"
[[ -x "$BUILDER" ]] || { printf '%s\n' 'Run ./build_owned_runtime.sh first.' >&2; exit 1; }
ENGINE_DIR="${EDGELLM_MODEL_DIR:-$PROJECT_ROOT/models/qwen/llm}"
[[ -f "$MODEL_SOURCE_DIR/model.onnx" ]] || { printf '%s\n' "Missing $MODEL_SOURCE_DIR/model.onnx" >&2; exit 1; }
if [[ -e "$ENGINE_DIR/llm.engine" && "$OVERWRITE" != 1 ]]; then
    printf '%s\n' "Refusing to overwrite $ENGINE_DIR/llm.engine; pass --overwrite to back up only engine and runtime config." >&2
    exit 1
fi
# Preserve the original exporter configuration: builder config.json is a runtime config.
if [[ ! -f "$MODEL_SOURCE_DIR/onnx_config.json" ]]; then
    "$PYTHON" -I -c 'import json,pathlib,shutil,sys; p=pathlib.Path(sys.argv[1]); c=json.loads((p/"config.json").read_text()); assert "builder_config" not in c, "Missing original onnx_config.json; do not use runtime config as exporter input"; shutil.copy2(p/"config.json",p/"onnx_config.json")' "$MODEL_SOURCE_DIR"
fi
mkdir -p -- "$ENGINE_DIR" "$ROOT/build"
if [[ -e "$ENGINE_DIR/llm.engine" ]]; then
    SUFFIX="backup.$(date +%Y%m%dT%H%M%S).$$"
    mv -- "$ENGINE_DIR/llm.engine" "$ENGINE_DIR/llm.engine.$SUFFIX"
    [[ ! -f "$ENGINE_DIR/config.json" ]] || cp -p -- "$ENGINE_DIR/config.json" "$ENGINE_DIR/config.json.$SUFFIX"
fi
# Input assets are hardlinks, not copies. SDK copyFile detects equivalent inodes
# and skips existing flat output assets, so large weights are never duplicated.
INPUT_DIR="$(mktemp -d "$ROOT/build/onnx-input.XXXXXX")"
cleanup() { find "$INPUT_DIR" -maxdepth 1 -type f -delete; rmdir "$INPUT_DIR"; }
trap cleanup EXIT
"$PYTHON" -I -c 'import os,pathlib,shutil,sys; src,dst=map(pathlib.Path,sys.argv[1:]); [(os.link(p,dst/p.name)) for p in src.iterdir() if p.is_file() and p.name not in ("config.json","onnx_config.json","llm.engine") and ".backup." not in p.name]; shutil.copy2(src/"onnx_config.json",dst/"config.json")' "$MODEL_SOURCE_DIR" "$INPUT_DIR"
"$BUILDER" --onnxDir "$INPUT_DIR" --engineDir "$ENGINE_DIR" \
    --maxBatchSize 1 --maxInputLen 3072 --maxKVCacheCapacity 4096
printf 'Engine built at %s/llm.engine (shared flat model assets)\n' "$ENGINE_DIR"
