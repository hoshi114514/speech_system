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

默认使用 `qwen/persona.md`、CUDA Graph、mmap embedding 和 owned `_qwen_runtime`。启动时使用 native tokenizer 的原生 chat template 预计算 system 前缀，保留在**已有的 active KV allocation** 中，不复制另一份 persona/4096-token GPU cache；`persona_cache_tokens`、`persona_warmup_seconds`、`persona_cache_gpu_bytes`（额外 snapshot bytes，当前为 0）可查看启动开销。`last_prefill_metrics` 提供上一请求 `reused_tokens` / `computed_tokens`。日志不输出 persona 原文；也不创建磁盘 KV 文件。前缀仍占用 engine 上下文容量。

同一 `EdgeLLM` 对象默认保留多轮历史，仅正常 EOS 回复提交完整 user/assistant 轮；取消、提前关闭迭代器、长度截断和异常不提交。每次通过 native tokenizer 统计真实 chat-template token 数，输入不超过 `max_input_len`，输入+输出预算不超过 KV 容量；超限删除最旧完整轮，固定 system 不删，当前单条过长则拒绝。`reset()` / `clear_history()` 清空默认会话；`session = model.new_session()` 和 `generate(..., history=session)` / `stream_generate(..., history=session)` 用于独立会话，`reset(session)` 清空指定会话。WebSocket 自动按连接创建独立会话，`request_id` 仅用于请求关联。

native 只记录已实际写入 KV 的 token（不包含最后一个尚未 decode 的采样 token），下一请求精确匹配 token 最长公共前缀并原位复用，仅 prefill 后缀。至少重算最后 2 token 以避开当前 executor 的单 token prefill/decode CUDA Graph key 碰撞（不是零重算）；单 token 输入在 plugin engine 上禁用复用，用 empty-cache 的独立 binding 分支。会话切换/裁剪后仅复用仍完全相同的前缀，不移动旧 KV 或错用旧 RoPE 位置；一个 active buffer 并不等于给每个会话保留整份 GPU KV。所有 CUDA 操作串行，流式调用提前退出时必须 `iterator.close()`。当前原位缓存限定 batch=1、vanilla、纯文本、full-attention 模型。

独立请求兼容模式用 `EdgeLLM(history=False)` 或每次传 `history=False`；完全关闭 active KV 复用和启动 persona prewarm 用 `EdgeLLM(cache_persona=False)`（多轮文本历史仍可独立开启）。persona 在构造时读取，修改后需创建新对象/重启。WebSocket 模式另需 `websockets`。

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
