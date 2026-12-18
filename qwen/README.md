# Qwen 隔离暂存验证

本目录不是生产 `/home/liuheng/speech_system`。工作站完整命令、SDK 版本及验证范围见上级 `README.md` 与 `provenance.json`；当前 RTX 4090 SM89 构建不能作为 Jetson 验证或部署 engine。

`qwen/` 只放代码；模型输入和生成的 TensorRT engine 都放在仓库根目录 `models/qwen/llm/`。脚本按自身位置定位目录，从仓库任意路径执行都不需要软链接。

## 首次构建（Jetson Orin）

先把仓库和完整模型目录放到 Jetson；`git pull` 不会下载模型权重。安装好 CUDA、TensorRT、CMake、C++ 编译器及与运行 Python ABI 匹配的 pybind11，并准备外部 SDK checkout（来源和精确 commit 见上级 `provenance.json`）。

```bash
cd /path/to/jetson_qwen_test
conda activate cosyvoice  # 若使用该环境
bash qwen/build_owned_runtime.sh
bash qwen/build_engine.sh
```

构建脚本从 `qwen/env.sh` 自动选择当前 Python、系统 CUDA/TensorRT 默认位置，并探测仓库同级的 `TensorRT-Edge-LLM` SDK。若 SDK 放在其他位置，只需在 `qwen/env.sh` 顶部设置 `QWEN_SDK_DIR=/你的/SDK/目录` 一次；不需要写入 `.bashrc`。`build_engine.sh` 从 `models/qwen/llm/` 读取 ONNX 和外置权重，生成 `models/qwen/llm/`，最终 `llm.engine` 直接位于该目录，不创建 engine 子目录；原始小配置保留为 `onnx_config.json`，`config.json` 是生成的 runtime 配置。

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
