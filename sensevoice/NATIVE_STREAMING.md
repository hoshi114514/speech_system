# Native C++ 分段流式接口

目标：加载已验证的TensorRT engine，接收上游降噪后的音频chunk。默认final-only；可选累计重算的可修订partial/final模式。不是KV/cache增量encoder，不连接麦克风或ALSA，模型和engine不变。

## partial模式（主目录真实验证通过）

```bash
# 从jetson_sensevoice_test目录执行
PARTIAL=1 PARTIAL_INTERVAL_MS=240 bash sensevoice/scripts/run_stream.sh input.wav
```

每个事件包含 `segment/revision/is_final/text/token_ids` 等字段。text是完整当前假设，按segment替换旧版本，允许空文本、变短和改字，不能直接append全文。final标识ASR段结束，不是Smart Turn的对话轮次结束。

默认每累计4个稳定LFR帧（约240ms）对该活动段全部历史重新推理；前端partial不补尾帧，final使用原离线补齐规则。上游chunk粒度不会改变触发时基。默认最大28秒。

C++使用 `StreamingConfig{true,240}` 与 `StreamingRecognizer::EventEmit` 构造重载，回调接收 `RecognitionEvent`；旧final-only构造保持兼容，`Accept/Finish`不变。详见 `include/sensevoice/runner.h` 和 `PARTIAL_PROTOCOL.md`。

主目录报告 `reports/native_partials_main_v1/summary.json`：chunk320/1600/5120均34事件（32 partial、2 final），除id/耗时事件一致，3次非前缀回改；final与final-only原字段一致，静音零事件、EOS恰一次final。ctest2/2通过。仅桌面fixture正确性验证，未声称Jetson吞吐或流式CER验收。

主目录已重新编译并加载真实engine运行通过：`sensevoice/build/native/sensevoice-run`、可嵌入静态库 `sensevoice/build/native/libsensevoice_runtime.a`。`reports/native_stream_main_v1/summary.json` 记录9个CLI验收案例全部通过：3种WAV chunk、相同PCM stdin、WAV/PCM静音、两种EOS尾段输入、35秒强切。chunk/源不同仅id和耗时允许变化，其余分段边界/token/text一致。CPU ctest 1/1通过。

31项Python模型/量化回归测试在集成前通过；流式模拟只验证接口与最终段行为，不代表Jetson、实时吞吐或流式CER已验收。

## 构建

不安装/下载依赖，不依赖Python或SentencePiece C++运行时。源码使用已有kaldi-native-fbank和nlohmann JSON头，TensorRT/CUDA SDK必须与运行库匹配。

在 `jetson_sensevoice_test` 中：

```bash
TRT_ROOT=/home/liuheng/Qwen3-TTS/experiments/edgellm_repro/trt_root \
KNF_ROOT=/home/liuheng/SenseVoice/FunASR/runtime/onnxruntime/third_party/kaldi-native-fbank \
JSON_ROOT=/home/liuheng/TensorRT-Edge-LLM/3rdParty/nlohmannJson/single_include \
  bash sensevoice/scripts/build_native.sh
```

本机默认产物 `sensevoice/build/native/sensevoice-run`。Jetson需本机编译的ARM runner/SM87插件及TRT10.7本机重建engine，不能直接使用下面桌面engine。

## 可嵌入的上游chunk接口

`include/sensevoice/runner.h` 提供 `sensevoice::StreamingRecognizer`：构造时加载engine/插件/前端，并传入final段回调；上游降噪每产生一块PCM就调用 `Accept(const int16_t* pcm, size_t count)`，结束调用 `Finish()`。`count` 是sample数而非byte数。同步调用、单线程使用；回调收到该段起止样本、特征帧数、文本/token和推理耗时。WAV模拟和stdin都调用同一接口，不是另写一条推理路径。

实例的生命周期对应一条流；结束后不复用已Finish的实例，下一条流创建新实例或由上层明确管理重置。不在ASR层隐式降噪、重采样或改变PCM幅值。接入示例见 `examples/chunk_integration.cpp`，已对主目录头文件通过C++17语法检查；上游CMake可 `add_subdirectory(sensevoice)` 后链接 `sensevoice_runtime` target，不需手动拼静态库依赖。

## WAV分块识别

WAV必须是16kHz、单声道、signed PCM16格式，不会静默重采样。

```bash
bash sensevoice/scripts/run_stream.sh /absolute/path/16k_mono.wav
```

默认chunk为1600 samples（100ms），只改变喂入粒度，不是识别窗口长度。能量端点使用固定分析帧，因此相同音频在不同chunk下应产生相同分段边界与token。默认最大段28秒以满足engine T<=480 profile；低能量语音可能被能量端点漏检，噪声可能导致误检，可调阈值或后续换VAD。

文件模拟默认按块尽快喂入，不刻意sleep，因此用于验证分段/识别正确性，**不等同于真实时间速率的吞吐验收**。集成时由上游按实际采样率送入chunk；降噪若输出float32或不同采样率，需要在上游边界显式转换到约定的PCM16/16k，不能直接把float字节当PCM16读。

## 原始PCM流（stdin）

无文件参数时读取stdin：**原始16k单声道PCM16LE，不含WAV头**。这是上游音频chunk接入的CLI适配，不是麦克风驱动。

可用已有ffmpeg解码音频后模拟上游输入：

```bash
ffmpeg -v error -i input.wav -f s16le -acodec pcm_s16le -ar 16000 -ac 1 - \
  | bash sensevoice/scripts/run_stream.sh
```

流结束EOS触发尾段flush；纯静音不输出语音段。终止上游采集并让管道自然EOF可完成尾段，不要以直接杀runner代替正常结束。

## 直接CLI

```bash
sensevoice/build/native/sensevoice-run \
  --engine models/engines/ffn_awq_bf16_fsmnfp32.engine \
  --plugin sensevoice/build/ffn_w4bf16_edge/libsensevoice_ffn_w4bf16.so \
  --frontend models/assets/frontend.json \
  --wav /absolute/path/16k_mono.wav \
  --endpoint 1 --chunk-samples 1600 --max-segment-ms 28000 \
  --language 3 --textnorm 15
```

- 必须在反序列化engine之前dlopen插件；程序通过 `--plugin` 显式加载，不依赖系统目录自动发现。
- stdout仅JSONL，诊断日志写stderr。每条含段号、起止sample/ms、text、token_ids、特征/输出帧数、推理耗时等。
- CTC顺序为有效length裁剪→argmax→连续重复合并→去blank→词表查表；`▁`转空格，控制标签从展示text移除，token_ids保留原始序列。
- 词表处理针对当前中文SenseVoice；100条现有dev token结果与Python tokenizer去标签后的文本100/100一致，不宣称通用多语言SentencePiece完整兼容。
- 单线程同步识别、缓冲有界。段final输出前有等待尾静音和模型计算的延迟；阻塞stdin为背压，不是丢包式队列。直接C++接入时上游需考虑同步调用耗时和自己的队列策略。

## 运行时资产

必须保留：engine、匹配的插件.so、frontend.json、am.mvn、tokens.json。前端资产路径相对frontend.json解析；不需要在C++运行时加载原PT或量化Python环境。

可通过 `RUNNER`、`ENGINE`、`PLUGIN`、`FRONTEND`、`CHUNK_SAMPLES`、`MAX_SEGMENT_MS` 环境变量覆盖包装脚本默认值。

## 验证入口

`python/test_native_stream.py` 用真实语音夹具比较WAV chunk320/1600/5120、相同PCM stdin、双句、静音和EOS尾段。`python/score_native.py` 将离线逐句C++输出与固定dev参考对照；**离线CER不代表端点分段后的流式CER**。
