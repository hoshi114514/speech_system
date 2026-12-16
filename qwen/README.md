# Qwen Jetson 部署

`qwen/` 只放代码；模型输入和生成的 TensorRT engine 都放在仓库根目录 `models/qwen/llm/`。脚本按自身位置定位目录，从仓库任意路径执行都不需要软链接。

## 首次构建（Jetson Orin）

先把仓库和完整模型目录放到 Jetson；`git pull` 不会下载模型权重。安装好 CUDA、TensorRT、CMake、C++ 编译器及与运行 Python ABI 匹配的 pybind11，并准备 SDK checkout（来源和精确 commit 见 `provenance/sdk_source.json`）。

```bash
cd /path/to/speech_system
conda activate cosyvoice
export PYTHON="$(command -v python)"
export TRT_PACKAGE_DIR=/usr
export CUDA_DIR=/usr/local/cuda
export QWEN_SDK_DIR=/path/to/TensorRT-Edge-LLM  # pristine commit，含 submodules

bash qwen/build_owned_runtime.sh
bash qwen/build_engine.sh
```

`build_engine.sh` 从 `models/qwen/llm/` 读取 ONNX 和外置权重，生成 `models/qwen/llm/engine/`。模型、engine、SDK 和编译产物均不进 Git。若要重建已有 engine，显式传 `--overwrite`；脚本会先保留旧目录备份。

## 运行

```bash
bash qwen/run_chat.sh --max-new-tokens 64 '塔菲你好'
bash qwen/run_chat.sh  # 交互模式，输入 /quit 退出
```

默认使用 `qwen/persona.md`、CUDA Graph 和 owned `_qwen_runtime`；同一模型对象可连续生成，不保存隐式对话历史。Python 环境需有脚本所需依赖，WebSocket 模式另需 `websockets`。

## WebSocket 模式（可选）

先启动 CosyVoice 服务，再启动 Qwen 桥接：

```bash
bash cosyvoice/tools/run.sh --port 8767
bash qwen/run_ws.sh --port 8768 --tts-url ws://127.0.0.1:8767/tts
```

Jetson 本机客户端示例：

```bash
python qwen/example_ws_client.py '塔菲，今天有点累。' --url ws://127.0.0.1:8768/chat
```

## 更新后重建

- 仅 Python 代码或 persona 改动：`git pull` 后重启程序。
- Qwen C++/CUDA runtime 或 Python ABI 改动：重新运行 `qwen/build_owned_runtime.sh`。
- ONNX、模型权重或 engine 参数改动：重新运行 `qwen/build_engine.sh --overwrite`。

RTX 4090/x86 验证不代表 Jetson 构建或运行已验证；engine 必须在目标 Jetson 上生成。Qwen 与 CosyVoice 同时运行时，需监控 Jetson 共享内存和 swap。
