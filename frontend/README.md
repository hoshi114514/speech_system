# C++ CPU speech frontend with Python interface

供集成 ASR/LLM/TTS 的工程使用。底层 Fbank、CMVN 和 ONNX 推理均为 C++；Python 只做并行调度、缓冲和决策。无需 torch、Python onnxruntime、silero_vad 包或原始模型仓库。

## 移植清单

复制本目录 `frontend/` 和相邻 `models/`。另准备目标设备兼容的 **ONNX Runtime CPU 原生 SDK**，必须包括 include/ 和 lib/。

- Jetson 使用 **Linux aarch64/ARM64** SDK，不能使用当前服务器的 x64 SDK或扩展二进制。
- 本包内嵌 kaldi-native-fbank C/C++ 源码、pybind11 2.12 头文件及许可证，不再引用其他项目。
- 系统依赖：C/C++17 编译器、CMake >=3.18、Python 3.8–3.12 开发头文件、运行环境 numpy。
- 不自动联网、不自动安装软件；准备好 SDK 和系统依赖后可以离线构建。
- CPU ORT 不要求 TensorRT；实际 SDK 是否兼容设备 glibc 等仍需上板检查。

示例目录：

```
workspace/
  frontend/             # 本源码包
  models/               # silero_vad.onnx, turnsense_int8.onnx, am.mvn
  ort-arm64/            # 用户准备的 include/ 和 lib/
  build/               # 本机编译产生
  install/             # _frontend*.so 和 frontend.py
```

## 编译

激活最终调用它的 Python 环境，在 Jetson 本机执行（把 /path/workspace 改为实际路径）：

```bash
export ONNXRUNTIME_ROOT=/path/workspace/ort-arm64
export BUILD_DIR=/path/workspace/build
export INSTALL_DIR=/path/workspace/install
export PYTHON=python3
bash /path/workspace/frontend/build.sh
export PYTHONPATH="$INSTALL_DIR${PYTHONPATH:+:$PYTHONPATH}"
```

构建不会写入源码目录。安装时记录本设备 SDK lib 的运行时搜索路径；SDK 后续换位置需重新编译安装或配置 LD_LIBRARY_PATH。运行时不依赖 SDK 头文件，但需要其动态库。不要跨架构复制 build/install；更换 Python ABI 后也要重新编译。

## 低层接口

```python
from _frontend import Silero, TurnSense
vad = Silero('/path/models/silero_vad.onnx', threads=1)
turn = TurnSense('/path/models/turnsense_int8.onnx', '/path/models/am.mvn', threads=1)
p = vad.process(chunk)       # 512点、16kHz、单声道 float32 [-1,1]
probs = turn.predict(audio)  # complete/incomplete/invalid；自动保留最近8秒
vad.reset()                 # 独立流开始前重置，不能每块重置
```

C++ 释放 GIL，两个不同实例可以并行。单实例不是线程安全的，process/predict/reset 必须串行调用。输入音频的采样率转换由上游负责。

## 联合决策接口

```python
from frontend import StreamingFrontend
with StreamingFrontend('/path/models', silence_ms=300, turn_interval_ms=100) as f:
    for chunk in microphone_chunks:  # 每块严格512点，新音频，不是累计前缀
        for event in f.feed(chunk):
            if event['event'] == 'prepare':
                pass  # 上层基于当前ASR文本启动草稿，仅缓存不播放
            elif event['event'] == 'draft_cancel':
                pass  # 取消/作废对应draft_id
            elif event['event'] == 'release':
                pass  # 核对ASR版本、草稿是否就绪，再交给TTS/播放
            elif event['event'] == 'interrupt':
                pass  # 用户重新说话，上层停止播放
```

- VAD 每32ms；TurnSense 独立 worker，约每128ms（100ms按32ms输入块取整），无任务堆积。
- 默认 complete 概率 >=0.70 且为最大类别才算完整；仅“不完整→完整”上升沿发送一次 prepare，持续完整不重复发。首次状态按不完整处理。
- 回到不完整撤销草稿；新一轮话语或 ASR 修订重置完整状态。turn_result 是逐次诊断日志，不是 LLM 准备消息。
- release 必须 VAD结束且最新有效语义完整，结果覆盖最近语音。
- 事件只发出请求，不调用真实 LLM/TTS，也不保证草稿已生成完毕。
- ASR 修订需调用 `invalidate_draft()` 并处理返回的取消事件；上层仍必须按自己的文本版本校验异步生成结果。
- 需持续 feed 静音块才能确认静音结束；文件EOF不自动放行。
- 一个实例一条音频流，feed/invalidate_draft/close由同一线程调用。close等待在途推理但不强制放行。
- 不再因每个有声块自动撤销草稿；新语音会使旧语义结果不能直接放行，ASR 文本变化必须由上层调用 invalidate_draft()，避免播放过时草稿。

## 回放

replay.py 仅依赖 numpy+标准库，输入须为16kHz单声道PCM16 WAV：

```bash
python /path/workspace/frontend/replay.py --models /path/workspace/models --audio /path/test16k.wav
```

默认额外追加500ms模拟尾部静音，`--tail-ms 0`可关闭。仅打印决策，不实际播放。

## 验证状态与限制

已在 x86_64 / Python3.10 / ORT1.23.2 使用内嵌依赖全新构建、安装并回放3.48秒样本：prepare/撤销/再prepare → 3.552秒VAD结束且release。无需原始仓库参与构建。

Silero原生输出与官方Python ONNX逐块初测最大绝对误差0。TurnSense整段概率最大绝对误差约0.000634；本地内嵌的fbank源码来自已有1.13构建，Python参考包为1.24，尚未完成全前缀/边界数值对齐。Jetson尚未实测，不能保证当前SDK在目标机可直接运行，性能须与ASR/LLM/TTS共同测试。

第三方来源：kaldi-native-fbank 为本机现有源码副本（原项目 csukuangfj/kaldi-native-fbank）；pybind11 为本机2.12.0头文件副本（pybind/pybind11），保留各文件原始版权声明及附带许可证。模型权重授权请遵循各模型仓库，不因本包复制而改变。
