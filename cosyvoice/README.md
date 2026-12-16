# 原生持久化 CosyVoice WebSocket 服务

正式目录：`cosyvoice/`。在线 Python 仅负责 WebSocket / JSON / PCM 文件转发，不导入 Torch；LLM 与声学分别由持久 C++ worker 持有。未接入 Qwen，也不播放声音。

## 仓库与模型分离

Git 仓库只保存 `cosyvoice/` 的源代码、配置模板和工具。模型、TensorRT engine、tokenizer、aux、固定参考音色均放在仓库外的 `models/cosyvoice/`，由 `config/runtime.json` 中的模型路径指向。模型目录被 `.gitignore` 忽略，不随代码提交。

预期模型目录结构：

```text
models/cosyvoice/
├── cosyvoice_edge_aux.bin
├── cosyvoice_edge_aux.json
├── trt/flow.encoder.bf16.engine
├── trt/meanflow.estimator.bf16.engine
└── native/
    ├── reference/voice.{bin,json}
    ├── edge/{llm.engine,config.json,tokenizer.json,merges.txt,vocab.json,tokenizer_config.json}
    └── hift/hift_cached_fp32.engine
```

模型包必须与配置文件中的相对路径一致。`resources.json` 应保存文件尺寸和 SHA256，便于检查传输完整性。当前 engine 是工作站 4090 产物，Jetson 必须使用目标机编译的可用 engine，不能直接复制工作站 engine 使用。

## 文件布局

- `src/`：原生 LLM、声学、append bridge 与 tokenizer 工具源码。
- `include/`：session / buffer / TensorRT 生命周期与路径配置。
- `config/runtime.json`：唯一运行时模型配置，路径相对项目根目录；内部文件路径相对 `model_dir`。
- `tools/`：构建、启动、协议测试、离线导出。
- `build/bin/`、`build/lib/`：本机生成的程序、bridge、SDK 插件，不提交 Git。
- 模型根目录 `pretrain_models/CosyVoice2-0.5B-MeanFlow-W4A16-DSpark3/`：原有 aux 和 `trt/` 不变；新增 `native/{reference,edge,flow,hift}/`，含 reference、原始 tokenizer / merges、W4 Edge engine、Flow ONNX、cached HiFT ONNX / engine。`native/resources.json` 记录尺寸与 SHA256。Flow engine 已逐字节哈希匹配，直接复用现有文件。

## 本机构建

使用已安装 CUDA 12.2、TensorRT 10.3，不下载或升级依赖。SDK 必须包含 append session 所需的新接口和相应静态库；不能换成缺少接口的 SDK。按安装位置设置：

```bash
export LLM_SDK_DIR=/path/to/TensorRT-Edge-LLM
export TRT_PACKAGE_DIR=/path/to/tensorrt-headers-package
export TRT_LIB_DIR=/path/to/site-packages/tensorrt_libs
export EDGELLM_CORE_LIB=/path/to/sdk-build/cpp/libedgellmCore.a
export EDGELLM_PLUGIN_PATH=/path/to/sdk-build/libNvInfer_edgellm_plugin.so
export CUDA_HOME=/usr/local/cuda-12.2
export CUDA_ARCH=sm_89
bash runtime/native_cosyvoice/tools/build.sh
# 构建时将插件复制进正式 build/lib；启动默认使用此副本。
unset EDGELLM_PLUGIN_PATH
```

构建输出为 `build/bin/{duplex,acoustic,tokenize}` 和 `build/lib/{libcosyEdgeAppend.so,libNvInfer_edgellm_plugin.so}`。外部 SDK 只用于编译，不从历史工作目录装载任何源文件或模型。

## 检查与启动

```bash
export PYTHON=/path/to/cosyvoice/bin/python
export TRT_LIB_DIR=/path/to/site-packages/tensorrt_libs
bash runtime/native_cosyvoice/tools/run.sh --check-config
TTS_PORT=8771 bash runtime/native_cosyvoice/tools/run.sh
```

仅监听 `127.0.0.1`，地址 `ws://127.0.0.1:8771/tts`。Ctrl-C / SIGTERM 关闭此服务及其 worker，不自动重启。不会操作已运行的其他服务。

可选环境变量：`COSYVOICE_CONFIG` 指向另一个配置；`COSYVOICE_MODEL_DIR` 覆盖单一模型根目录（相对路径以项目根目录解析）；`EDGELLM_PLUGIN_PATH` 覆盖插件；`CUDA_VISIBLE_DEVICES` 由调用者选择 GPU。没有空权重或缺文件静默回退。

## WebSocket 协议

发送 `{"op":"start","request_id":"demo"}`，等待 `ready`，再发送 `text_delta` / `token_delta`，最后 `text_end`。文本路由每次收到增量立即独立 tokenizer，不等待全文；token 路由只接受原始 tokenizer ID，同一个请求不可混用。取消用 `{"op":"cancel"}`。

服务输出 JSON `audio` 元信息后紧跟二进制 PCM，格式 24 kHz / mono / signed int16 little-endian。客户端应同时消费输出，不要等发送全部文本才读。结束为 `done` / `cancelled` / `error`，均有 generation。`client.py` 提供异步调用接口。保留 wall-clock 收发调试日志，文本会写入日志，请注意隐私。

保留已验证算法：`[SOS fullreftext fullrefspeech]` prefill，再接 5 个新文本 token；首块 12+3 lookahead，后续 25+3；完整参考 + 25 token history + 真实 historyMelcond；四步 cosine MeanFlow；HiFT source / mel / waveform overlap。保留输入 credit/backpressure、first-abort-wins、generation 隔离、cancel 后同 worker 复用。PCM 仍经临时 WAV 文件适配，不宣称零拷贝。

## 有界实机检查（无播放）

先确认空闲 GPU 显存充足；不要为测试停止其他服务。

```bash
# 自行启动一个空闲端口上的服务、完成两次请求以及 cancel/reuse，并 finally 关闭自身服务。
LD_LIBRARY_PATH="$TRT_LIB_DIR:$CUDA_HOME/lib64" TTS_PORT=8771   "$PYTHON" runtime/native_cosyvoice/tools/check_live.py
# 已有正式测试服务时可单独测试，目标 URI 可配置。
TTS_URI=ws://127.0.0.1:8771/tts "$PYTHON" runtime/native_cosyvoice/tools/smoke.py
# 更完整协议测试（不会自行启动/停止服务）
TTS_URI=ws://127.0.0.1:8771/tts "$PYTHON" runtime/native_cosyvoice/tools/test_protocol.py
```

测试证据位于忽略目录 `results/`、`build/smoke*.log`。实测 PID 不变，LLM loads=1 / 声学 loads=3，正常结束 `samples = generated_tokens * 960`，取消后可复用。详细结果不构成音质认证。

## 离线重导出与硬件限制

当前预生成二进制 / engine **仅在 x86_64 RTX 4090 / TensorRT 10.3 上验证**；绝不代表 Jetson Orin 可直接使用。Orin 必须在目标外部环境重编译程序、append bridge、SDK 插件及全部 engine；BF16 Flow ONNX 的目标支持也需验证。仓库保留 cached HiFT 和 Flow ONNX，以便后续目标适配，而不是承诺可直接运行。

离线工具允许使用 Torch / 项目 cosyvoice 模块，但在线不使用。工具默认拒绝覆盖既有 reference / engine / ONNX；输出到新的目录：

```bash
COSYVOICE_EXPORT_DIR=/new/empty/hift "$PYTHON" runtime/native_cosyvoice/tools/export_hift.py export
COSYVOICE_EXPORT_DIR=/new/empty/hift "$PYTHON" runtime/native_cosyvoice/tools/export_hift.py build
COSYVOICE_REFERENCE_DIR=/new/empty/reference "$PYTHON" runtime/native_cosyvoice/tools/export_reference.py   --prompt-cache /path/to/actual/prompt_cache.pt
```

reference 工具需要实际 prompt cache、现有权重、Flow engine，采用固定参考文本“希望你以后能够做的比我还好呦。”。完整重新导出尚未在本次整理中执行，不能把脚本语法检查当作目标硬件验证。本次使用的 reference / ONNX / engine 为原有已验证资源的完整副本。
