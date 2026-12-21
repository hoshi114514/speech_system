#!/usr/bin/env bash
# Build an independent verification engine for the app-owned verify/stream APIs.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$ROOT/env.sh"
case "$(uname -m):${QWEN_PLATFORM:-auto}" in
    aarch64:auto|aarch64:jetson)
        [[ -r /etc/nv_tegra_release ]] || grep -aq Jetson /proc/device-tree/model
        ;;
    x86_64:workstation)
        [[ "${QWEN_CUDA_ARCH:-}" == 89 ]] || { printf '%s\n' 'Set QWEN_CUDA_ARCH=89 explicitly.' >&2; exit 1; }
        printf '%s\n' 'SM89 WORKSTATION VALIDATION ONLY; rebuild on Jetson before deployment.'
        ;;
    *) printf '%s\n' 'Use Jetson, or explicit QWEN_PLATFORM=workstation QWEN_CUDA_ARCH=89.' >&2; exit 1 ;;
esac
[[ "$#" -eq 1 ]] || { printf '%s\n' 'Usage: build_predgen_engine.sh NEW_OUTPUT_DIRECTORY'; exit 1; }
OUT="$1"
[[ ! -e "$OUT" ]] || { printf '%s\n' 'Refusing existing output directory.' >&2; exit 1; }
[[ -d "$(dirname -- "$OUT")" ]] || { printf '%s\n' 'Output parent must exist.' >&2; exit 1; }
[[ "$OUT" = /* ]] || { printf '%s\n' 'Use an absolute output directory.' >&2; exit 1; }
PRISTINE="$QWEN_SDK_BUILD_DIR"
MAIN="$PRISTINE/examples/llm/CMakeFiles/llm_build.dir/llm_build.cpp.o"
ARCHIVE="$PRISTINE/cpp/libedgellmBuilder.a"
[[ -f "$MAIN" && -f "$ARCHIVE" ]] || { printf '%s\n' 'Build pristine SDK builder first.' >&2; exit 1; }
mkdir -- "$OUT"
"$PYTHON" -I "$ROOT/tools/prepare_predgen_engine.py" \
    --source "${QWEN_ONNX_DIR:-$EDGELLM_MODEL_DIR}" --destination "$OUT/onnx" \
    --sdk-builder-source "$QWEN_SDK_DIR/cpp/builder/llmBuilder.cpp" \
    --builder-output "$OUT/llmBuilder.cpp" --max-candidates "${QWEN_MAX_DRAFT_TOKENS:-8}" \
    > "$OUT/prepare.log"
# Recompile one C++ translation unit only; reuse builder archive and main object.
# No modifications to SDK source/archive and no kernel rebuild.
"${CXX:-g++}" -std=c++17 -O3 -DNDEBUG -fPIC -Wno-deprecated-declarations \
    -I"$QWEN_SDK_DIR/cpp/builder" -I"$QWEN_SDK_DIR/cpp" \
    -I"$QWEN_SDK_DIR/examples/multimodal" -I"$QWEN_SDK_DIR/3rdParty/nlohmannJson/include" \
    -I"$QWEN_SDK_DIR/3rdParty/stb" -I"$CUDA_DIR/include" -I"$TRT_PACKAGE_DIR/include" \
    -c "$OUT/llmBuilder.cpp" -o "$OUT/llmBuilder.cpp.o"
"${CXX:-g++}" "$MAIN" "$OUT/llmBuilder.cpp.o" "$ARCHIVE" \
    -L"$TRT_PACKAGE_DIR/lib" -Wl,-rpath,"$TRT_PACKAGE_DIR/lib" \
    "$TRT_PACKAGE_DIR/lib/libnvonnxparser.so" "$TRT_PACKAGE_DIR/lib/libnvinfer.so" \
    "$CUDA_DIR/lib64/libcudart.so" -ldl -o "$OUT/llm_build"
mkdir -- "$OUT/engine"
# Existing output links make SDK copyFile skip giant weight copies.
"$PYTHON" -I -c 'import os,pathlib,sys; src,dst=map(pathlib.Path,sys.argv[1:]); [(os.link(p,dst/p.name)) for p in src.iterdir() if p.is_file() and p.name not in ("model.onnx","config.json","onnx_config.json")]' "$OUT/onnx" "$OUT/engine"
"$OUT/llm_build" --onnxDir "$OUT/onnx" --engineDir "$OUT/engine" \
    --maxBatchSize 1 --maxInputLen 3072 --maxKVCacheCapacity 4096 > "$OUT/build-engine.log" 2>&1
printf '%s\n' "Built separate engine: $OUT/engine" 'Use the matching app-owned runtime (build_owned_runtime.sh); validate on the deployment GPU.'
