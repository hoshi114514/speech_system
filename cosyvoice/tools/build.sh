#!/usr/bin/env bash
set -euo pipefail
P="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
ROOT="$(cd -- "$P/../.." && pwd)"
source "$P/tools/env.sh"
: "${LLM_SDK_DIR:?Could not find TensorRT-Edge-LLM SDK; set LLM_SDK_DIR}"
: "${EDGELLM_CORE_LIB:?Could not find libedgellmCore.a; set EDGELLM_CORE_LIB}"
: "${EDGELLM_KERNEL_LIB:?Could not find libedgellmKernels.a; build the SDK kernels or set EDGELLM_KERNEL_LIB}"
: "${EDGELLM_PLUGIN_PATH:?Could not find Edge-LLM plugin; set EDGELLM_PLUGIN_PATH}"
[[ -f "$EDGELLM_CORE_LIB" ]] || { printf 'Missing SDK library: %s\\n' "$EDGELLM_CORE_LIB" >&2; exit 1; }
[[ -f "$EDGELLM_KERNEL_LIB" ]] || { printf 'Missing SDK kernel library: %s\\n' "$EDGELLM_KERNEL_LIB" >&2; exit 1; }
[[ -f "$EDGELLM_PLUGIN_PATH" ]] || { printf 'Missing plugin: %s\\n' "$EDGELLM_PLUGIN_PATH" >&2; exit 1; }
[[ -f "$TRT_LIB_DIR/libnvinfer.so.10" ]] || { printf 'Missing TensorRT library: %s\\n' "$TRT_LIB_DIR/libnvinfer.so.10" >&2; exit 1; }
printf 'Building CosyVoice workers with SDK: %s\\nTensorRT libraries: %s\\n' "$LLM_SDK_DIR" "$TRT_LIB_DIR"
mkdir -p "$P/build/bin" "$P/build/lib"
I=(-I"$P/include" -I"$LLM_SDK_DIR/cpp" -I"$LLM_SDK_DIR/3rdParty/nlohmannJson/include" -I"$CUDA_HOME/include" -I"$TRT_PACKAGE_DIR/include")
L=("$TRT_LIB_DIR/libnvinfer.so.10" -L"$CUDA_HOME/lib64" -lcudart -Wl,-rpath,"$TRT_LIB_DIR:$CUDA_HOME/lib64")
"$CUDA_HOME/bin/nvcc" -dlink -arch="${CUDA_ARCH:-sm_87}" -Xcompiler=-fPIC "$EDGELLM_CORE_LIB" "$EDGELLM_KERNEL_LIB" -o "$P/build/edgeDeviceLink.o"
g++ -std=c++17 -O3 -fPIC -shared "$P/src/edgeBridge.cpp" -o "$P/build/lib/libcosyEdgeAppend.so" "${I[@]}" "$P/build/edgeDeviceLink.o" -Wl,--whole-archive "$EDGELLM_CORE_LIB" "$EDGELLM_KERNEL_LIB" -Wl,--no-whole-archive "${L[@]}" -L"$CUDA_HOME/lib64/stubs" -lcuda -lcudadevrt -lcudart_static -ldl -lrt -lpthread
if [[ "$EDGELLM_PLUGIN_PATH" != "$P/build/lib/libNvInfer_edgellm_plugin.so" ]]; then
  cp -- "$EDGELLM_PLUGIN_PATH" "$P/build/lib/libNvInfer_edgellm_plugin.so"
fi
EDGELLM_PLUGIN_PATH="$P/build/lib/libNvInfer_edgellm_plugin.so"
g++ -std=c++17 -O2 "$P/src/duplex.cpp" -o "$P/build/bin/duplex" "${I[@]}" -L"$P/build/lib" '-Wl,-rpath,$ORIGIN/../lib' -lcosyEdgeAppend "${L[@]}" -ldl -pthread
g++ -std=c++17 -O2 "$P/src/acoustic.cpp" -o "$P/build/bin/acoustic" "${I[@]}" "${L[@]}" -pthread
g++ -std=c++17 -O2 "$P/src/tokenize.cpp" -o "$P/build/bin/tokenize" "${I[@]}" -L"$P/build/lib" '-Wl,-rpath,$ORIGIN/../lib' -lcosyEdgeAppend "${L[@]}" -ldl -pthread
