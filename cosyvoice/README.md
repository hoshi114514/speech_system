# CosyVoice 原生 WebSocket 服务

`cosyvoice/` 只放代码；模型、tokenizer 和 TensorRT engine 位于仓库根目录 `models/cosyvoice/`。`config/runtime.json` 按配置文件位置解析模型目录，仓库移动后无需改绝对路径，也无需创建软链接。

## 构建（目标设备）

需要 CMake >= 3.20、兼容的 CUDA/TensorRT 开发环境，以及 Jetson 当前使用的 NVIDIA Edge-LLM SDK commit `f9cc74623d95d7acf1addab6026b9d410ba81f52`（含子模块）。脚本检查版本但不会切换或修改 SDK。SDK 默认在仓库同级；其他位置只需在 `tools/env.sh` 中设置一次 `LLM_SDK_DIR`。

```bash
cd /path/to/speech_system
bash cosyvoice/tools/build.sh
```

CosyVoice 自有 append runtime 复用 SDK 的 `EngineExecutor`、`SharedResources`、`PipelineIO`、`StepPreparer` 和 KV 提交逻辑，不再使用 legacy runner。原有 mmap embedding 查表、speech token 采样和增量输入不变；不会等待完整文本才生成。

与 Qwen 一样，首次在 `cosyvoice/build/edgellm-sdk/` 单独编译匹配的 kernels/plugin，并设置 `ENABLE_CUTE_DSL=OFF`，避免把外部 SDK build 中启用 CuTe DSL 的 kernels archive 与缺失的 MLIR 实现混用。随后编译 append runtime 和 worker；后续为增量构建。不会修改共享 SDK 源码或其已有 build，不链接 Core 静态库。**这会编译 SDK kernels/plugin，但不重建模型 engine。**

Jetson 默认 `CUDA_ARCH=sm_87`、`JOBS=2`；产物仍位于 `cosyvoice/build/bin/` 和 `cosyvoice/build/lib/`。当前 adapter 针对 batch-1、896 hidden / 6564 logits 的 dense plugin engine；其他架构明确拒绝。新 runtime 尚需 Jetson 编译及真实 engine 的 append/reset/cancel 验证。

程序和插件生成在 `cosyvoice/build/`；模型与 engine 放在 `models/cosyvoice/`。所有 engine 必须与目标设备、CUDA 和 TensorRT 版本匹配；工作站 engine 不保证能在 Jetson 使用。

## 本地推理（不需要 WebSocket，不加载 Qwen）

```bash
bash cosyvoice/tools/infer.sh '你好，这是语音合成测试。' --output response.wav
# 多个参数作为依次发送的文本增量，不额外插入空格
bash cosyvoice/tools/infer.sh '你好，' '这是流式语音合成测试。' --output streaming.wav
```

使用当前 Python 环境，只依赖标准库和已构建的 native workers；自动设置动态库路径。输出为 24 kHz 单声道 WAV，拒绝覆盖已有文件；默认超时 180 秒，可用 `--timeout` 修改。进程退出会关闭本次启动的 worker，不播放音频。失败可能留下空输出文件，不能当作成功音频。

## WebSocket 配置与启动（可选）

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
