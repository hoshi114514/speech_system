# 本地流式语音系统

面向维护和调用此系统的开发者。复用现有 Qwen / CosyVoice 模型和原生流式实现，不修改两个原项目，不启动 WebSocket 服务，不下载依赖。

## 架构

```text
文本 → 常驻 Qwen（主 Python 进程 / 原生推理线程）
     → text_delta → 匿名 stdin/stdout 管道
     → 常驻 CosyVoice duplex → speech_token
     → 常驻 CosyVoice acoustic → PCM chunk → 回调 / WAV
```

这是**统一入口、多进程本地流水线**，不是将全部 CUDA 引擎塞进同一个进程。Qwen 进程内调用已有的 `edge_llm.py::stream_generate`；CosyVoice 复用其现成 C++ worker，不再经过 Python WebSocket server。这样保留原来的 CUDA 所有权和取消协议，也避免不同 Edge-LLM 插件在同一进程冲突。

Qwen 每个增量立即传给 CosyVoice，不等整句、标点或完整回答。TTS 自身仍需要凑够文本 token / speech token 才能出首块。PCM 仍沿用原生临时 WAV 文件适配，不是零拷贝；消除 WebSocket 不代表消除推理、缓冲和磁盘延迟。

## 使用

默认路径以当前项目目录为基准，不再自动加载历史实验目录的环境：

```bash
# 单次运行：终端流式显示回答，实时追加写入独立 WAV 文件
bash /home/liuheng/speech_system/system/run.sh --text '你好，请用一句简短的话介绍你自己。'

# 交互模式：加载一次，连续多轮请求；/quit 退出
bash /home/liuheng/speech_system/system/run.sh
```

参数：`--output-dir`、`--max-new-tokens`（默认 256）、`--timeout`（默认 180 秒）。CLI 默认不播放音频；通过 `on_audio` 可接入播放器或其他消费者。每个 PCM chunk 为 24000 Hz、单声道、signed int16 little-endian，没有 WAV 头。

输出目录使用独立文件名且拒绝覆盖。请求失败时可能保留已写出的部分音频，不能将其视为完整回答。`LENGTH` 等非 EOS 结束按失败处理。默认沿用 Qwen 原有 persona，不增加会话历史。

## Python 接入

在与 `run.sh` 相同的动态库 / Python 环境中：

```python
import asyncio
from speech_system import SpeechSystem, NativeTTS, load_module, QWEN, MODEL

async def main():
    module = load_module('local_edge', QWEN / 'edge_llm.py')
    model = module.EdgeLLM(
        model_dir=MODEL,
        persona_path=QWEN / 'persona.md')
    tts = NativeTTS()
    try:
        await tts.start()
        system = SpeechSystem(model, tts)
        stats = await system.speak(
            '你好',
            on_text=lambda delta: print(delta, end='', flush=True),
            on_audio=lambda pcm: audio_consumer(pcm))  # 替换为你的 PCM 消费函数
        print(stats)
    finally:
        await tts.close()
        model.close()

asyncio.run(main())
```

回调可以是普通函数或 async 函数。回调应快速返回；慢消费者会产生背压。一个实例串行处理请求；关闭 / 取消时等待 Qwen 原生线程退出、向两个 TTS worker 发 cancel 并等待确认，再允许下一轮。

## 环境与部署

可覆盖：`QWEN_ROOT`、`COSYVOICE_ROOT`、`PYTHON`、`EDGELLM_BUILD_DIR`、`EDGELLM_BINDING_DIR`、`EDGELLM_MODEL_DIR`、`COSYVOICE_CONFIG`、`COSYVOICE_MODEL_DIR`、`COSYVOICE_PLUGIN_PATH`、`TRT_LIB_DIR`、`CUDA_VISIBLE_DEVICES`。

Qwen 和 CosyVoice worker 的插件分别设置，不能误用同一个 `EDGELLM_PLUGIN_PATH`。迁移 Jetson 时必须提供目标平台重编译的 binding、worker、engine 和兼容 TensorRT 环境；当前 4090 测试不能代表 Orin 已通过。

## 实机验证

2026-12-16，本机 RTX 4090 单次完整链路通过：

- 首文本约 119 ms，首 PCM 约 292 ms，总耗时约 659 ms。
- 音频 124800 samples / 6 chunks / 5.2 秒；完成原因 END_ID。
- 时间从模型加载完成后的请求开始计算，包含会话 reset，不包含冷启动；不是与 WebSocket 的对照测试，也不是延迟承诺。
- 未进行听感认证或 Jetson 验证。

## 整理后的路径

- Qwen 接口：`../qwen/edge_llm.py`；persona：`../qwen/persona.md`。
- Qwen 模型：`../models/qwen/llm`。
- Qwen binding / 插件：`../qwen/build/orin/pybind`、`../qwen/build/orin/libNvInfer_edgellm_plugin.so`。
- CosyVoice 模型：`../models/cosyvoice`。
- CosyVoice worker：`../cosyvoice/build/bin/{duplex,acoustic}`。
- CosyVoice 配置：`../cosyvoice/config/runtime.json`；插件默认按 cosyvoice 目录解析，或使用 `COSYVOICE_PLUGIN_PATH`。

以上相对路径均相对于 system 目录。可通过环境变量指定目标平台的 Python、TensorRT 库、binding 和 engine；不自动回退到旧模型目录。默认输出写入 system/outputs。

注意：整理后的当前目录尚未包含 Qwen 的 llm.engine、Qwen binding / 插件和 CosyVoice build 产物。须构建或指定匹配目标平台的文件后才能运行。上面的实机数据是整理目录前的测试记录，不代表本次路径调整后重新完成了推理验证。
