# Jetson Orin 本地推理包

本包固定最终 Qwen2.5-3B-Instruct：**AWQ INT4 主体、FP16 LM head、35749 输出词表**；输入 embedding / tokenizer 保留原始词表。`persona.md` 是默认 system prompt。`EdgeLLM` 常驻进程、串行调用、无 HTTP、无隐式历史；默认启用 decoding CUDA Graph 和 mmap embedding。

**尚未在 Jetson 实测。** 已导出模型并在 RTX4090 上构建/推理；包内不含桌面 engine、动态库或 Python 环境。TensorRT engine 必须在目标机重建。现有工作站使用 TensorRT 10.3 的匹配源码补丁，这不意味着可推断或复制 ARM TensorRT 库；目标 JetPack / TensorRT / CUDA 组合必须实机验证，遇到 API/算子兼容问题需保留本包源码补丁进行适配，不应直接换成未打补丁的 upstream。

## 目标机依赖与构建

准备 Jetson Orin aarch64、CUDA Toolkit（含 nvcc）、目标 ARM TensorRT 开发文件/ONNX parser、CMake >=3.20、C++17 编译器、Python >=3.10 及对应开发头文件、该 Python 的 pybind11（或独立安装的 pybind11 CMake package）。不自动安装或升级任何依赖。仅原生编译，不设置交叉编译 toolchain。

```bash
cd /path/to/jetson_deploy
export TRT_PACKAGE_DIR=/path/to/target/TensorRT
export CUDA_DIR=/usr/local/cuda
export PYTHON=/path/to/python3
# 如 pybind11 不是 Python 模块，另设 export pybind11_DIR=/path/to/share/cmake/pybind11
"$PYTHON" tools/verify_package.py
JOBS=2 ./build_runtime.sh
./build_engine.sh
./run_chat.sh --max-new-tokens 64 '你好，请简单介绍自己。'
```

`TRT_PACKAGE_DIR` 使用目标机真实安装根目录，需能找到 `include/NvInfer.h`（或发行版 multiarch include）及 `lib`/`lib64`/`lib/aarch64-linux-gnu` 下的库；脚本不下载库、不把桌面库当 ARM 库。CUDA 版本由 nvcc 检测，可用 `CUDA_CTK_VERSION` 显式指定。脚本传入现有 CMake 选项 `BUILD_PYTHON_BINDINGS=ON`、`EDGELLM_CUDA_ARCHITECTURES=87`、`EMBEDDED_TARGET=jetson-orin`，只构建 `llm_build`、plugin、Python binding。选定 Python ABI 必须与运行时一致。

默认输出 `build/orin/`、`engines/orin/`；可用 `EDGELLM_SDK_DIR`、`EDGELLM_BUILD_DIR`、`EDGELLM_MODEL_DIR` 覆盖。可单独指定 `EDGELLM_BINDING_DIR` / `EDGELLM_PLUGIN_PATH`；`env.sh` 设置 TRT/CUDA 动态库路径，直接 import 时需自行设置相同 `LD_LIBRARY_PATH`。引擎参数固定 batch=1、max input=3072、KV=4096（含 persona 和模板），输出默认256 tokens。目标目录已存在则拒绝；`./build_engine.sh --overwrite` **先重命名备份旧目录**再构建，不静默覆盖。构建失败时保留现场；再次执行应选新目录或显式备份重建。

## Python 接口

```python
from edge_llm import EdgeLLM

with EdgeLLM() as model:
    text = model.generate('你好', max_new_tokens=128)
    print(text)
    # 可再次 generate；同一实例只加载一次，但不会携带前次对话。
```

可传 `persona_path=None` 关闭 persona、`capture_cuda_graph=False` 调试关闭 CUDA Graph；`EDGELLM_MMAP_EMBEDDING=0` 可关闭 mmap。`generate()` 返回字符串，适合直接交给独立 TTS 管线；本包不更改或包含 CosyVoice。

## 文件与来源

- `model/onnx/llm/`：完整 ONNX、`model.onnx.data`、external AWQ / LM head / embedding weights、tokenizer、chat template、vocab_map。勿只复制 `.onnx` 文件。
- `sdk/`：完整离线源码快照，包含三个已初始化子模块、用户 dirty patches 及必要未跟踪源码，不含 `.git`、build、缓存、模型或桌面二进制；内嵌 cubin 的 `.cpp` 是 SDK 源码组成部分。原始许可证随源码保留，部分文件有 NVIDIA 专有许可标记，**请遵守各文件许可，不代表可以公开再分发**。
- `provenance/sdk_source.json`、`sdk_dirty.patch`：精确 base commit、子模块 commit、dirty 状态及未跟踪源码清单。binding 已包含 plugin 生命周期修复（先销毁 runtime，再卸载 plugin）。源码快照本身已应用 patch，勿重复套用。
- `provenance/vocab/`：35749 token 候选清单、vocab_map 与选择说明；`provenance/quantization/`：校准样本、manifest、量化配置与历史环境记录。**不包含完整原始/量化 checkpoint**，本包足够离线构建/推理，不宣称单独完成重新量化。
- `tools/` 中 quantize/export/inspect 脚本为历史复现来源，保留原始路径用于追溯；要重新量化/导出需显式改成本机 checkpoint/SDK 路径和准备相应 Python 依赖，不是目标机首次部署步骤。
- `provenance/memory/`：本机内存分析结论，非 Jetson 保证值；mmap 不等于权重零驻留，Jetson 统一内存的峰值与压力需目标实测。
- `manifest.json`：所有交付文件的大小与 SHA256（不递归校验 manifest 本身，不含后续生成 build/engine/cache）。`tools/verify_package.py` 仅依赖 Python 标准库，部署前执行。

当前测试范围记录在 `provenance/validation.json`：原始 ONNX 的外部数据依赖及 package hashes 已检查，portable wrapper 通过现有桌面 binding/engine 的环境覆盖实测。它只证明拷贝后的调用层可工作，**不证明 ARM 编译、Jetson 推理或内存上限已通过**。


## WebSocket：Qwen 原生流式文本 → CosyVoice

先用运行 binding 的同一个 Python 安装唯一额外依赖，然后启动；默认模型只加载一次，CUDA Graph / mmap 保持开启。不是完整 generate 后分片，无 HTTP、无播放。

```bash
"$PYTHON" -m pip install -r requirements-ws.txt
./run_ws.sh --tts-url ws://127.0.0.1:8767/tts
# 另一个终端，选用相同 Python（客户端本身不需要 GPU）
"$PYTHON" example_ws_client.py '你好，请介绍一下自己。' --pcm response.pcm
```

本工作站便捷入口：`/home/liuheng/qwen_jetson/run_ws.sh`，默认使用现有 desktop venv、binding 和 RTX4090 engine。不是 Jetson 入口；Jetson 应按前文在目标 ABI 上重建 SDK binding 与 engine，然后运行包内 `run_ws.sh`。

### 精确客户端协议

连接 `ws://127.0.0.1:8766/chat`，每条控制消息为一个 JSON 文本帧：

```json
{"op":"start","request_id":"chat-1","text":"你好","max_new_tokens":256,"temperature":0.7,"top_p":0.9,"top_k":50}
```

- `request_id` 必填，1–128 字符。`text` 或 `prompt` 二选一，非空、最多32768字符；真实 token 上限仍由引擎检查。采样参数可省略；`max_new_tokens` 为1–4096且不超过引擎 context。不接收 token IDs，不携带隐式历史。未知字段/非法类型返回 `type:error,code:invalid_input`。
- 单模型全局只接纳一个请求，直到 TTS 完成及 native owner 清理结束；同时请求返回 `type:error,code:busy`。收到 `done` 后可在同一连接发下一个 `start`。
- 先连接下游，发送 `{"op":"start","request_id":"chat-1"}`，收到真实下游 `type:ready` 后才启动 Qwen。下游 `ready` 原样转发，不伪造 speaker 配置。仅操作员可通过 `--tts-start-options '{"实际支持的字段":"值"}'` 配置额外 start 参数；当前检查到的 CosyVoice 实现不接受额外字段，默认 `{}`。
- Qwen 每个原生文本增量向下游发送 `{"op":"text_delta","text":"你好"}`，向客户端发 `{"type":"text_delta","request_id":"chat-1","text":"你好"}`。使用原生 UTF-8 decoder 文本，不重新解释 reduced vocabulary IDs。
- 仅原生 `END_ID`（真正 EOS）向下游发送 `{"op":"text_end"}`，向客户端发 `{"type":"text_end","request_id":"chat-1","finish_reason":"END_ID","complete":true}`。这只表示文本完成，音频须继续读到下游 `type:done`。
- 长度截断返回 `type:error,code:truncated,finish_reason:LENGTH,complete:false`，随后可能有 `bridge_error`；取消下游，不发送假的 `text_end`。已收到的文本/音频只是部分结果。
- 下游 JSON 元数据、`ready` / `audio` / `done` / `error` 等保留原始帧；音频为**二进制 WebSocket 帧**，不转 JSON/base64。`audio` 元数据及紧随其后的 binary PCM 保持相邻。当前 CosyVoice 格式为24000Hz单声道pcm_s16le，接收端以实际元数据为准。
- 客户端发送 `{"op":"cancel"}` 或断开连接会停止原生 StreamChannel；TTS 失败/断开也取消 native，清理 CUDA owner 后才释放模型。客户端取消返回 `type:cancelled,complete:false`。桥接错误返回 `type:error,code:bridge_error`，部分音频不可当完整结果。

队列上限：native StreamChannel 32 chunks、Python交接8 chunks、WebSocket接收8 frames；发送超时5s、ready超时30s、请求超时180s。SDK的native队列补丁同步到包内和现有桌面SDK；所有消费者 pop 均唤醒阻塞producer，cancel亦唤醒producer。避免网络背压时无限积累。

### 已执行验证与边界

`test_ws_bridge.py` 使用真实 RTX4090 / AWQ reduced-vocab engine + 仅本测试新建的 loopback mock TTS，不访问真实8767服务。测试通过：ready握手后开始、两次顺序请求同一模型、每次15个增量、首增量时native尚未返回、中文UTF-8、音频元数据+binary逐字节转发、非法输入、busy、长度截断不发text_end、主动cancel、TTS失败、客户端断开。六次生成只加载一次；Graph capture及mmap均由真实runtime日志确认。测试服务均随测试退出。

**没有执行真实 CosyVoice 合成、播放或 Jetson 验证。** 本机8767虽在监听，未擅自调用或停止该服务。协议只读检查主目录未发现WS服务后，定位到 `/home/liuheng/Cosyvoice_jetson/.claude/worktrees/agent-a889cc2ad39f76394/runtime/persistent_websocket_tts/server.py`；该目录没有修改。远端Jetson服务请通过 `--tts-url` 显式指定可达地址。

复测（先按前文设置目标engine/binding环境）：
```bash
LLM_SDK_DIR="$EDGELLM_SDK_DIR" "$PYTHON" test_ws_bridge.py
```
