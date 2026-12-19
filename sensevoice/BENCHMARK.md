# 常驻 C++ 推理 RTF 测量

## GPU argmax（当前构建）

engine、插件、量化权重不变。Release，模型一次加载、排除1次warmup、同一8.0739375秒音频连续30次。报告 `../reports/native_persistent_benchmark_gpu_argmax_v2.json`。

| 指标 | Release CPU argmax | Release GPU argmax |
|---|---:|---:|
| 推理及传输/同步ms（新版含GPU归约） | 13.89 | 10.33 |
| CPU后处理及调用差额ms | 62.42 | 0.0082 |
| 完整Infer含解码ms | 76.31 | 10.34 |
| 完整调用RTF | 0.009451 | 0.001280 |
| 30次循环CPU时间s | 2.2898 | 0.3102 |

每帧256线程归约，分数相同取较小id；有效帧NaN/Inf报错、padding不检查。输出D2H从139*25055*4约13.29MiB降到139*4+length/status8=564字节。CPU仅CTC collapse/blank和词表处理。新inference_ms含GPU argmax，不能误称纯GPU kernel或与旧计时包含范围完全相同。完整调用约7.38倍改善；测试非随机交错，不保证所有长度/设备同倍率。

满速重复循环仍约单核100%，不能声称CPU占用百分比已下降；CPU秒数减少约86.5%，残留可能包括CUDA同步忙等，未采样证明。前端只计算一次、排除初始化和warmup，非Jetson/真实节奏/流式CER指标。

正确性：dev100 CER42/1463=2.87%，100条token与优化前CPU argmax逐条一致，报告 `../reports/native_dev_gpu_argmax_v1.summary.json`；流式9例通过 `../reports/native_stream_gpu_argmax_v1/summary.json`。ctest2/2：含FP32/FP16/BF16、tie、非整齐词表、padding NaN/有效NaN/Inf、非法length。实际engine输出FP32。

## Release复测（历史CPU argmax）

已用 `-DCMAKE_BUILD_TYPE=Release` 全量重编C++，确认runtime编译参数 `-O3 -DNDEBUG`；engine/插件/权重未变。相同8.0739375秒音频，模型加载一次，排除1次warm-up，再测30次。报告 `../reports/native_persistent_benchmark_release_v1.json`。

| 指标 | 原无优化 | Release |
|---|---:|---:|
| 平均推理调用ms（不含CPU解码） | 24.54 | 13.89 |
| 推理RTF | 0.003039 | 0.001720 |
| P50/P95推理ms | 23.13/29.29 | 13.21/18.28 |
| CPU解码及调用差额ms | 203.20 | 62.42 |
| 完整Infer含解码ms | 227.74 | 76.31 |
| 含解码RTF | 0.028207 | 0.009451 |
| 单次前端ms（排除于推理RTF） | 28.55 | 7.42 |

完整Infer平均约2.98倍改善，输出文本与旧测试相同、30次token一致。CPU连续压测仍接近单核100%，但30次测量循环CPU时间从6.83秒降至2.29秒；这不是按真实音频节奏送入时的平均CPU利用率。前端只有一次采样，不作为稳定性能统计。两个测试并非随机交错，推理计时含host部分，因此不能把13.89/24.54差异全部归因GPU内核加速。

CPU ctest1/1通过。`scripts/build_native.sh` 默认Release，可用BUILD_TYPE显式覆盖。

## 历史无优化对照

2026-12-19，RTX4090/TRT10.3。使用当前native构建（未启用-O2/-O3），同一8.0739375秒AISHELL WAV。模型/engine只加载一次、特征只提取一次，排除首次1次warm-up，再连续调用30次，输出token逐次完全一致。

报告：`../reports/native_persistent_benchmark_v1.json`。

- 平均模型调用24.5395ms，P50 23.1261ms、P95 29.2943ms。
- 平均推理RTF = sum(30次模型调用秒数) / (30 × 8.0739375) = **0.00303935**。
- 当前模型调用计时包含shape设置、设备buffer复用、host输出分配、H2D、enqueue、logits D2H和同步，不含前端、CPU CTC/文本解码；不是纯GPU kernel计时。
- 若包含CPU CTC/文本解码及调用开销，平均227.7434ms，RTF **0.0282072**。
- 后处理及调用差额平均203.2039ms，当前无优化编译，不能忽略该CPU瓶颈。
- 初始化5711.5ms、一次前端28.5536ms均明确排除，不进入上面的RTF。
- 测量循环CPU约单核心100%，不是冷启动的CPU数字；未在本轮测GPU采样或Jetson。

复现（从测试根目录）：

```bash
sensevoice/build/native/sensevoice-benchmark \
  --engine models/engines/ffn_awq_bf16_fsmnfp32.engine \
  --plugin sensevoice/build/ffn_w4bf16_edge/libsensevoice_ffn_w4bf16.so \
  --frontend models/assets/frontend.json \
  --wav /data1/aishell/data_aishell/wav/dev/S0756/BAC009S0756W0441.wav \
  --warmup 1 --repeats 30
```

这是单条固定shape的稳态对照，不代表全语料、端点等待、不同长度或真实时间节奏吞吐。优化后需同一协议重测，不能把冷启动RTF当作推理RTF。
