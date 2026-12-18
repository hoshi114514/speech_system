# 本地双模型流式联调

面向维护和部署此系统的开发者。输入文本后，常驻 Qwen 将生成的 **text 增量**立即送入常驻 CosyVoice，CosyVoice 按块生成音频。不会等 Qwen 完整回答后才启动 TTS；不把 Qwen token ID 当作 CosyVoice token ID 使用。

## 架构

```text
文本 → Qwen EdgeLLM.stream_generate（Python / 原生线程）
     → text_delta → 匿名管道 → CosyVoice duplex
     → speech_token → CosyVoice acoustic → PCM 回调 / WAV
```

这是本地多进程流水线，不启动 WebSocket。两个组件的 CUDA/plugin 保持独立进程所有权；CosyVoice 沿用原生临时 WAV 文件适配，并非零拷贝。发送文本和接收音频并发执行，队列有界，慢回调会形成背压。

## 打包后的使用

默认只使用包内相对目录，不自动查找本机历史测试目录：

```bash
bash system_test/run.sh --text '你好，请简单介绍自己。'
bash system_test/run.sh  # 交互模式，/quit 退出
```

默认模型根目录为 `models/qwen/llm`（其中直接放 config.json、llm.engine 等）和 `models/cosyvoice`。先按组件 README 准备目标设备对应的 build、模型及动态库；本机 RTX 4090 的 build/engine 不能直接作为 Jetson 的验证结果。

参数：

- `--text`：单条输入；省略进入常驻交互模式。
- `--repeat N`：在同一进程内重复 `--text`，验证模型/worker 复用。
- `--output-dir`：WAV 目录，默认 `system_test/outputs`，文件独立命名、拒绝覆盖。
- `--max-new-tokens`：Qwen 上限，默认 256；到达 LENGTH 视为截断失败。
- `--timeout`：每次请求超时，默认 180 秒。
- `--require-overlap`：要求首 PCM 早于 Qwen 原生流结束，否则退出失败。短回答可能在 TTS 首块形成之前已经生成结束，这不等于代码没有增量传输。

CLI 流式打印文本、流式写 WAV，**默认不播放**。音频回调接收 24000 Hz、单声道、signed int16 little-endian 的原始 PCM，无 WAV 头。失败时保留的文件可能只有部分音频，不能当作完整回答。

## 本机外部组件与模型联调

以下路径只用于本机测试，不写入部署默认配置：

```bash
QWEN_ROOT=/home/liuheng/qwen_jetson/jetson_qwen_test/qwen \
COSYVOICE_ROOT=/home/liuheng/Cosyvoice_jetson/jetson_cosyvoice_test/cosyvoice \
EDGELLM_MODEL_DIR=/home/liuheng/qwen_jetson/jetson_qwen_test/models/qwen/llm \
COSYVOICE_MODEL_DIR=/home/liuheng/Cosyvoice_jetson/jetson_cosyvoice_test/models/cosyvoice \
TRT_LIB_DIR=/home/liuheng/Qwen3-TTS/experiments/edgellm_repro/trt_root/lib \
CUDA_VISIBLE_DEVICES=0 \
bash system_test/run.sh --text '请用五句话解释为什么天空是蓝色的。每句话二十字左右，直接回答。' --repeat 2
```

测试机器的 Qwen binding 为 Python 3.12 ABI，请使用匹配的 `PYTHON`。`TRT_LIB_DIR` 也应按设备实际安装设置。

环境变量：`QWEN_ROOT`、`COSYVOICE_ROOT`、`PYTHON`、`QWEN_BINDING_DIR`、`EDGELLM_PLUGIN_PATH`（Qwen）、`EDGELLM_MODEL_DIR`、`COSYVOICE_CONFIG`、`COSYVOICE_MODEL_DIR`、`COSYVOICE_PLUGIN_PATH`（TTS）、`TRT_PACKAGE_DIR`、`TRT_LIB_DIR`、`CUDA_VISIBLE_DEVICES`。

如只借用外部 CosyVoice 编译产物而保留当前组件源码，可设置 `COSYVOICE_RUNTIME_ROOT`；默认为 `COSYVOICE_ROOT`。该目录必须具有完整的 `build/manifest.json` 和对应 build 文件，不只是两个可执行文件。

CosyVoice 的相对 model_dir 按配置文件目录解析；相对 plugin 按组件/运行库根目录解析。启动时生成私有绝对路径配置，不修改原 JSON，并复用组件的 build、engine、resource、plugin 哈希验证，不绕过兼容性检查。两个模型的容量不同；长回答可能先触及 CosyVoice 的 KV/input 容量，此时会取消本轮并报告失败，不能仅通过提高 Qwen token 上限解决。

## Python 回调接入

在与 run.sh 相同的动态库 / Python 环境中，将 `system_test` 加入 Python 搜索路径：

```python
import asyncio
from speech_system import SpeechSystem, NativeTTS, load_module, QWEN, MODEL

async def main():
    module = load_module('local_edge', QWEN / 'edge_llm.py')
    model = module.EdgeLLM(model_dir=MODEL, persona_path=QWEN / 'persona.md')
    tts = NativeTTS()
    try:
        await tts.start()
        system = SpeechSystem(model, tts)
        stats = await system.speak(
            '你好',
            on_text=lambda delta: print(delta, end='', flush=True),
            on_audio=lambda pcm: audio_consumer(pcm))  # 替换为自己的播放器/消费者
        print(stats)
    finally:
        await tts.close()
        model.close()

asyncio.run(main())
```

回调可为同步或 async 函数，应快速返回。单实例串行处理请求；结束/取消时关闭 Qwen 生成器并等待原生线程退出，向两个 TTS worker 发送 cancel 并等待确认后再复用。

## 验证与统计

```bash
python3 -m unittest discover -s system_test -p 'test_*.py' -v
```

这些是 CPU 编排回归测试，覆盖并发音频消费、终止块文本、重复请求、截断和异常传播，**不代替真实双模型测试**。

真实 CLI 每次输出首文本、首音频、Qwen 原生流结束、总耗时及 WAV 路径；`audio_before_qwen_finished` 表示实测是否时间重叠。`workers` 包含 PID、engine_loads、context_creates，重复请求应保持不变；Qwen 的 load_count 应为 1，generation_count 递增。时间不包含模型加载与全局 warmup。未做听感认证；波形文件非空不能证明语音内容正确。
