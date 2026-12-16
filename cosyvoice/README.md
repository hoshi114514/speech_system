# CosyVoice 原生 WebSocket 服务

`cosyvoice/` 只放代码；模型、tokenizer 和 TensorRT engine 位于仓库根目录 `models/cosyvoice/`。`config/runtime.json` 按配置文件位置解析模型目录，仓库移动后无需改绝对路径，也无需创建软链接。

## 构建（目标设备）

需要兼容的 CUDA、TensorRT headers/runtime、C++ 编译器和 Edge-LLM SDK（含 append session 接口）。在目标设备上准备依赖后：

```bash
cd /path/to/speech_system
export LLM_SDK_DIR=/path/to/TensorRT-Edge-LLM
export TRT_PACKAGE_DIR=/path/to/tensorrt-headers-package
export TRT_LIB_DIR=/path/to/tensorrt-libs
export EDGELLM_CORE_LIB=/path/to/libedgellmCore.a
export EDGELLM_PLUGIN_PATH=/path/to/libNvInfer_edgellm_plugin.so
export CUDA_HOME=/usr/local/cuda
bash cosyvoice/tools/build.sh
```

程序和插件生成在 `cosyvoice/build/`；不要把编译产物放进模型目录或提交 Git。插件会复制到 `cosyvoice/build/lib/`，运行默认使用该副本。所有 engine 必须与目标设备、CUDA 和 TensorRT 版本匹配；工作站 engine 不保证能在 Jetson 使用。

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
