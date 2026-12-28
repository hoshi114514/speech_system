#!/usr/bin/env bash
# Build separately from the ordinary model and existing verification engines.
if [[ "${BASH_SOURCE[0]}" != "$0" ]]; then
    printf '%s\n' 'Run with bash, do not source build_engine.sh.' >&2
    return 2
fi
set +e
fail() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
run_step() {
    local label="$1" log="$2" rc
    shift 2
    printf '[build] %s; log: %s\n' "$label" "$log"
    "$@" >"$log" 2>&1
    rc=$?
    if [[ "$rc" -ne 0 ]]; then
        printf 'FAILED: %s (exit %s). Log: %s\n' "$label" "$rc" "$log" >&2
        tail -n 50 "$log" >&2
        exit "$rc"
    fi
}
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$ROOT/env.sh" || fail "Could not load env.sh"
case "$(uname -m):${QWEN_PLATFORM:-auto}" in
    aarch64:auto|aarch64:jetson)
        [[ -r /etc/nv_tegra_release ]] || grep -aq Jetson /proc/device-tree/model || fail "Jetson detection failed"
        ;;
    x86_64:workstation)
        [[ "${QWEN_CUDA_ARCH:-}" == 89 ]] || { printf '%s\n' 'Set QWEN_CUDA_ARCH=89 explicitly.' >&2; exit 1; }
        printf '%s\n' 'SM89 WORKSTATION VALIDATION ONLY; rebuild on Jetson before deployment.'
        ;;
    *) printf '%s\n' 'Use Jetson, or explicit QWEN_PLATFORM=workstation QWEN_CUDA_ARCH=89.' >&2; exit 1 ;;
esac
OVERWRITE=0
if [[ "${1:-}" == --overwrite ]]; then
    OVERWRITE=1
    shift
fi
[[ "$#" -eq 0 ]] || { printf '%s\n' 'Usage: build_engine.sh [--overwrite]'; exit 1; }
CAP="${QWEN_MAX_DRAFT_TOKENS-100}"
[[ "$CAP" =~ ^0*([1-9][0-9]?|100)$ ]] || fail "QWEN_MAX_DRAFT_TOKENS must be in [1, 100]"
ENGINE_DIR="${QWEN_PREDGEN_ENGINE_DIR:-$ROOT/build/predgen$CAP/engine-sm${QWEN_CUDA_ARCH:-87}}"
SOURCE_DIR="${QWEN_ONNX_DIR:-$EDGELLM_MODEL_DIR}"
[[ "$(realpath -m "$SOURCE_DIR")" != "$(realpath -m "$ENGINE_DIR")" ]] || fail "Use a separate verification output directory"
[[ -f "$SOURCE_DIR/model.onnx" ]] || { printf 'Missing %s/model.onnx\n' "$SOURCE_DIR" >&2; exit 1; }
if [[ -e "$ENGINE_DIR/llm.engine" && "$OVERWRITE" != 1 ]]; then
    printf 'Refusing to overwrite %s/llm.engine; use --overwrite to back up engine/config only.\n' "$ENGINE_DIR" >&2
    exit 1
fi
if [[ ! -f "$SOURCE_DIR/onnx_config.json" ]]; then
    "$PYTHON" -I -c 'import json,pathlib,shutil,sys; p=pathlib.Path(sys.argv[1]); c=json.loads((p/"config.json").read_text()); assert "builder_config" not in c, "Original onnx_config.json required; runtime config cannot replace exporter config"; shutil.copy2(p/"config.json",p/"onnx_config.json")' "$SOURCE_DIR" || fail "Cannot preserve original ONNX config"
fi
PRISTINE="$QWEN_SDK_BUILD_DIR"
MAIN="$PRISTINE/examples/llm/CMakeFiles/llm_build.dir/llm_build.cpp.o"
ARCHIVE="$PRISTINE/cpp/libedgellmBuilder.a"
[[ -f "$MAIN" && -f "$ARCHIVE" ]] || { printf '%s\n' 'Build pristine SDK builder first.' >&2; exit 1; }
mkdir -p -- "$ROOT/build" "$ENGINE_DIR" || fail "Cannot create directories"
OUT="$(mktemp -d "$ROOT/build/predgen-build.XXXXXX")" || fail "Cannot create workspace"
printf 'Build workspace and logs: %s\n' "$OUT"
run_step "Prepare verification ONNX" "$OUT/prepare.log" "$PYTHON" -I "$ROOT/tools/prepare_predgen_engine.py" \
    --source "$SOURCE_DIR" --destination "$OUT/onnx" \
    --sdk-builder-source "$QWEN_SDK_DIR/cpp/builder/llmBuilder.cpp" \
    --builder-output "$OUT/llmBuilder.cpp" --max-candidates "$CAP"
# Recompile one C++ translation unit only; reuse builder archive and main object.
# No modifications to SDK source/archive and no kernel rebuild.
run_step "Compile builder" "$OUT/compile.log" "${CXX:-g++}" -std=c++17 -O3 -DNDEBUG -fPIC -Wno-deprecated-declarations \
    -I"$QWEN_SDK_DIR/cpp/builder" -I"$QWEN_SDK_DIR/cpp" \
    -I"$QWEN_SDK_DIR/examples/multimodal" -I"$QWEN_SDK_DIR/3rdParty/nlohmannJson/include" \
    -I"$QWEN_SDK_DIR/3rdParty/stb" -I"$CUDA_DIR/include" -I"$TRT_PACKAGE_DIR/include" \
    -c "$OUT/llmBuilder.cpp" -o "$OUT/llmBuilder.cpp.o"
run_step "Link builder" "$OUT/link.log" "${CXX:-g++}" "$MAIN" "$OUT/llmBuilder.cpp.o" "$ARCHIVE" \
    -L"$TRT_PACKAGE_DIR/lib" -L"$TRT_PACKAGE_DIR/lib64" \
    -L"$TRT_PACKAGE_DIR/lib/$(uname -m)-linux-gnu" \
    -Wl,-rpath,"$TRT_PACKAGE_DIR/lib/$(uname -m)-linux-gnu" \
    -lnvonnxparser -lnvinfer \
    "$CUDA_DIR/lib64/libcudart.so" -ldl -o "$OUT/llm_build"
# Staged assets are hardlinks on the same filesystem; the SDK skips
# equivalent source/destination files rather than duplicating their payloads.
if [[ -e "$ENGINE_DIR/llm.engine" ]]; then
    SUFFIX="backup.$(date +%Y%m%dT%H%M%S).$$"
    mv -- "$ENGINE_DIR/llm.engine" "$ENGINE_DIR/llm.engine.$SUFFIX" || fail "Cannot back up engine"
    if [[ -f "$ENGINE_DIR/config.json" ]]; then
        cp -p -- "$ENGINE_DIR/config.json" "$ENGINE_DIR/config.json.$SUFFIX" || fail "Cannot back up config"
    fi
fi
run_step "Build TensorRT engine" "$OUT/build-engine.log" env EDGELLM_PLUGIN_PATH="$QWEN_PLUGIN_PATH" "$OUT/llm_build" --onnxDir "$OUT/onnx" --engineDir "$ENGINE_DIR" \
    --maxBatchSize 1 --maxInputLen 3072 --maxKVCacheCapacity 4096
printf 'Built verification engine: %s/llm.engine\nBuild logs: %s\n' "$ENGINE_DIR" "$OUT"
