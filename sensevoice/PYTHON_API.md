# SenseVoice Python 原生流式入口

`edge_asr.py` 参考 Qwen 的常驻 Python 包装方式，构造时仅创建一次 C++ `StreamingRecognizer`。PCM、端点、Fbank、LFR、TensorRT、GPU argmax 和文本解码全部沿用 C++；Python 不导入 Torch/NumPy，不运行模型，不通过子进程调用模型。测试中的 CLI 子进程仅作为结果对照。

## 用同一 Python ABI 构建

需要已有的 CUDA ≥12.2、TensorRT、kaldi-native-fbank、nlohmannJson、Python 开发头文件和 pybind11 头文件。脚本不安装或下载依赖。可使用已安装 pybind11 的头文件，或已安装 Torch 附带的 `torch/include/pybind11`；构建探测只定位文件，不导入 Torch。运行时也不依赖 Torch。

```bash
PYTHON=/path/to/conda/envs/sensevoice/bin/python \
TRT_ROOT=/path/to/tensorrt \
KNF_ROOT=/path/to/kaldi-native-fbank \
JSON_ROOT=/path/to/nlohmannJson/single_include \
bash scripts/build_python.sh \
  -DCUDAToolkit_ROOT=/usr/local/cuda-12.2 \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.2/bin/nvcc
```

可显式传 `-DPYBIND11_INCLUDE_DIR=/existing/include`。这是包含 `pybind11/pybind11.h` 的父目录。`BUILD_DIR` 默认 `sensevoice/build`，扩展位于其 `python/` 子目录。`SENSEVOICE_BUILD_PYTHON` 默认 **OFF**，现有 CLI 构建流程不变；开启绑定必须同时开启 TRT 和 RUNNER。可指定 `JOBS` 控制并发。

**构建和调用必须使用同一 Python ABI**（例如 CPython 3.10 对应 `cpython-310`，不能用 3.11 直接加载），同时匹配机器架构、CUDA、TensorRT 和 engine/plugin。切换 Python 或平台建议使用新的 `BUILD_DIR`，不要复用旧 CMake 缓存。应用使用不同构建目录时设置 `SENSEVOICE_BINDING_DIR`。扩展的构建 RPATH 包含本次 SDK 路径；部署移动 SDK 时请正确配置动态库搜索路径。

## 接口

```python
from array import array
from edge_asr import StreamingASR

with StreamingASR(partial=True, partial_interval_ms=240) as asr:
    events = asr.accept_pcm16(pcm_bytes)  # bytes: 16kHz, mono, PCM16LE
    events += asr.accept_pcm16(memoryview(array("h", [0] * 1600)))
    events += asr.finish()
    for event in events:
        print(event["segment"], event["revision"], event["is_final"], event["text"])
```

音频格式固定为 **16kHz 单声道有符号 PCM16**，不做采样率转换。除了 PCM16LE `bytes`，可传一维 C 连续、原生端序的 signed int16 buffer（例如 `array('h')`、其 memoryview，或原生 `numpy.int16` 数组；NumPy 完全可选）。扩展在持有 GIL 时复制输入，再释放 GIL 执行原生推理，不保留 Python 音频指针。调用期间不要从其他原生线程写入同一缓冲区。

奇数字节数抛 `ValueError`；list、str、bytearray、uint16/float buffer、多维及非连续 memoryview 抛 `TypeError`。空 bytes/int16 buffer 有效。原始字节的 memoryview 是 uint8，不会被误作 int16；请传 bytes 或正确 cast 的 int16 视图。

构造参数及默认值：

| 参数 | 默认值 / 含义 |
| --- | --- |
| `engine` | `sensevoice/../models/engines/ffn_awq_bf16_fsmnfp32.engine` |
| `frontend` | `sensevoice/../models/assets/frontend.json` |
| `plugin` | `sensevoice/build/ffn_w4bf16_edge/libsensevoice_ffn_w4bf16.so` |
| `binding_dir` | `sensevoice/build/python` |
| `partial` | `True`；设置 `False` 仅输出 final |
| `partial_interval_ms` | `240`，范围 1–28000，按已有 C++ 稳定 LFR 帧时钟触发 |
| `rms_threshold` | `200` |
| `silence_ms` | `600` |
| `min_speech_ms` | `100` |
| `preroll_ms` | `200` |
| `max_segment_ms` | `28000` |

路径优先级是显式参数 > 环境变量 > 默认值。对应环境变量为 `SENSEVOICE_ENGINE`、`SENSEVOICE_FRONTEND`、`SENSEVOICE_PLUGIN`、`SENSEVOICE_BINDING_DIR`。默认路径相对 `edge_asr.py` 而不是工作目录。frontend JSON 内部资产解析继续使用 C++ 规则。一个进程只允许加载一个绑定目录，避免误混 Python/native ABI。

每个实例为单流；所有方法通过 Python 锁序列化，原生绑定也有互斥保护。加载、推理、finish 和 close 的原生工作释放 GIL；C++ 回调只把结果收集到 C++ vector，不持有或调用 Python 回调。close 与 accept 并发时等待正在执行的调用完成，不强行取消推理。

- `accept_pcm16(pcm) -> list[dict]`：返回**本次调用产生的全部事件**，可能为空或包含多个 segment。
- `finish() -> list[dict]`：冲刷 EOS；重复调用返回 `[]`；之后 accept 抛 `RuntimeError`。静音或空流可无事件。
- `close()`：释放原生资源，不自动 finish（不隐式输出或丢弃用户尚未读取的 final）。重复 close 安全；关闭后 accept、finish、进入 context 均抛 `RuntimeError`。需要尾段时先显式 finish。
- 原生推理异常后该流不可继续，应 close 并创建新实例。
- context manager 保证退出时 close；不要每个音频块重新构造。

## 事件协议

所有事件均为完整替换假设，而非增量 token：

```python
{
    "segment": 0, "revision": 0, "is_final": False,
    "start_sample": 0, "end_sample": 6400,
    "start_ms": 0.0, "end_ms": 400.0,
    "text": "识别内容", "token_ids": [250, 1, 2],
    "feature_frames": 7, "output_frames": 11, "inference_ms": 1.23,
}
```

以上数值仅演示结构，不是实际模型输出。`segment`、`revision` 均从 0 开始；同一 segment 的新 revision 替换旧内容，最后仅一个 `is_final=True`。`token_ids` 保留已有模型查询/control token，`text` 按既有 CLI 规则过滤。partial 默认间隔为 240ms，实际触发受端点和稳定特征帧约束，不保证每个 accept 都返回事件。segment final 表示 ASR 分段完成，不表示上层对话轮结束。

partial 事件字段及边界与 CLI `--stdin-pcm 1 --partial 1` 相同（不带输入文件专属 `id`）。final-only 使用既有 C++ `Emit` 并适配为同一字典结构，`revision=0,is_final=True`；其 tokens、文本、采样点边界与 CLI `--partial 0` 一致。未修改现有 partial 协议、engine 或 GPU argmax。

## 示例与测试

```bash
/path/to/same/python examples/example_stream.py /path/to/16k_mono.wav
/path/to/same/python examples/example_stream.py /path/to/16k_mono.wav --final-only
/path/to/same/python tests/test_edge_asr.py -v
```

真实模型测试需显式启用，并提供现有资产（不自动下载或构建 engine）：

```bash
SENSEVOICE_TEST_NATIVE=1 \
SENSEVOICE_ENGINE=/path/to/ffn_awq_bf16_fsmnfp32.engine \
SENSEVOICE_FRONTEND=/path/to/frontend.json \
SENSEVOICE_PLUGIN=/path/to/libsensevoice_ffn_w4bf16.so \
SENSEVOICE_TEST_CLI=/path/to/sensevoice-run \
SENSEVOICE_TEST_PCM=/path/to/two_utterances.pcm \
/path/to/same/python tests/test_edge_asr.py -v
```

测试覆盖真实 two_utterances 的 partial/final CLI token 与事件边界一致性、非标准块大小、无尾部静音 EOS、静音、空块、错误 buffer、finish 幂等、关闭状态和并发 close。没有 opt-in 时仅运行包装生命周期单元测试，原生用例显示 skip。

本次验证环境为 Linux x86_64、RTX 4090、CPython 3.10.19、CUDA 12.2；**不是 Jetson 实机验证**。Jetson 上需使用目标架构、同 Python ABI 重新构建，并使用匹配目标 TensorRT/GPU 的 engine/plugin 验证。
