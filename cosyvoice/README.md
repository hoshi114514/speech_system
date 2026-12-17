# CosyVoice 原生 WebSocket 服务

`cosyvoice/` 只放代码；模型、tokenizer 和 TensorRT engine 位于仓库根目录 `models/cosyvoice/`。`config/runtime.json` 按配置文件位置解析模型目录，仓库移动后无需改绝对路径，也无需创建软链接。

## 构建（目标设备）

需要 CMake >= 3.20、兼容的 CUDA/TensorRT 开发环境，以及 Edge-LLM SDK 源码和该源码对应的已编译 kernels/plugin。脚本自动定位仓库同级的 SDK；SDK 在其他位置时，只需在 `tools/env.sh` 中设置一次 `LLM_SDK_DIR`。

```bash
cd /path/to/speech_system
bash cosyvoice/tools/build.sh
```

构建直接编译 SDK runtime 源码（保留 legacy `LLMEngineRunner`）与 CosyVoice bridge，仅链接 `libedgellmKernels.a`；不再链接重叠的 Core 静态库。CUDA device link 交给 CMake 处理，不修改或重编共享 SDK 的 kernel/plugin。首次会编译 runtime 源码，后续增量构建。

默认从同一个 SDK `build/` 目录读取 `cpp/libedgellmKernels.a` 和插件。可选覆盖：`COSYVOICE_SDK_BUILD_DIR`、`EDGELLM_KERNEL_LIB`、`EDGELLM_PLUGIN_PATH`、`TRT_PACKAGE_DIR`、`TRT_LIB_DIR`、`CUDA_HOME`。Jetson 默认 `CUDA_ARCH=sm_87`、`JOBS=2`；其他 GPU 需指定对应架构。产物仍位于 `cosyvoice/build/bin/` 和 `cosyvoice/build/lib/`。SDK 源码必须与 kernels/plugin 一致，路径存在不代表版本兼容。

程序和插件生成在 `cosyvoice/build/`；模型与 engine 放在 `models/cosyvoice/`。所有 engine 必须与目标设备、CUDA 和 TensorRT 版本匹配；工作站 engine 不保证能在 Jetson 使用。

## 配置与启动

默认配置 `cosyvoice/config/runtime.json`，默认模型 `models/cosyvoice/`。模型目录按配置相对路径解析。只有目录布局不同才需要覆盖 `COSYVOICE_MODEL_DIR`；配置或插件需覆盖时分别用 `COSYVOICE_CONFIG`、`EDGELLM_PLUGIN_PATH`。

```bash
export TRT_LIB_DIR=/path/to/tensorrt-libs
bash cosyvoice/tools/run.sh --check-config
TTS_PORT=8771 bash cosyvoice/tools/run.sh
```

服务只监听 `127.0.0.1`，WebSocket 地址为 `ws://127.0.0.1:8771/tts`。Ctrl-C 会关闭本服务及其 worker。在线服务不导入 Torch。

## 检查

```bash
TTS_URI=ws://127.0.0.1:8771/tts "$PYTHON" cosyvoice/tools/smoke.py
TTS_URI=ws://127.0.0.1:8771/tts "$PYTHON" cosyvoice/tools/test_protocol.py
```

检查会使用真实模型并占用设备资源；运行前确认设备有足够空闲内存。测试不会替你停止其他服务。
