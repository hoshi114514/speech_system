# CosyVoice 原生 WebSocket 服务

`cosyvoice/` 只放代码；模型、tokenizer 和 TensorRT engine 位于仓库根目录 `models/cosyvoice/`。`config/runtime.json` 按配置文件位置解析模型目录，仓库移动后无需改绝对路径，也无需创建软链接。

## 构建（目标设备）

需要兼容的 CUDA、TensorRT headers/runtime、C++ 编译器和已编译的 Edge-LLM SDK（含 append session 接口）。构建脚本会自动查找常见 SDK、静态库、插件和 TensorRT 安装位置；仅在自动检测不到或 SDK 放在非标准路径时设置对应变量：

```bash
cd /path/to/speech_system
export LLM_SDK_DIR=/path/to/TensorRT-Edge-LLM  # 仅 SDK 不在仓库旁边时需要
bash cosyvoice/tools/build.sh
```

可选覆盖变量：`LLM_SDK_DIR`、`EDGELLM_CORE_LIB`、`EDGELLM_PLUGIN_PATH`、`TRT_PACKAGE_DIR`、`TRT_LIB_DIR`、`CUDA_HOME`。脚本会在缺少文件时指出具体变量，不要求手工填写可自动检测的路径。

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
