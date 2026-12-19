# SenseVoice Jetson：AWQ FFN INT4/BF16 注意力精度对照

目录约定：模型及engine均在`../models/`；engine直接在`../models/engines/`，不建立平台子目录。源码与构建产物均在`sensevoice/`内，默认`build/native/`和`build/ffn_w4bf16_edge/`。Jetson迁移不复制本机engine或build缓存，在目标机重建到同一相对路径。

## C++ chunk 分段推理已在主目录跑通

源码现已整合到 `cpp/`、`include/sensevoice/` 和顶层CMake，主目录重新编译通过，非仅worktree产物。使用现有FSMN-FP32 engine及BF16/INT4插件，不重建/修改模型。

- 可执行程序：`../sensevoice/build/native/sensevoice-run`；可嵌入静态库：`../sensevoice/build/native/libsensevoice_runtime.a`，CMake target `sensevoice_runtime`。
- 接口：`StreamingRecognizer::Accept(const int16_t*, size_t)` 接收上游降噪后的16kHz mono PCM16样本（count为sample数），`Finish()` flush尾段，回调每段最终文本。不接麦克风、不引入ALSA，不是encoder缓存式增量识别。
- 模拟文件：WAV按chunk逐块调用**同一个Accept接口**；原始PCM stdin也复用该接口。默认chunk1600 samples/100ms、max segment28秒。
- 主目录真实验收 `../reports/native_stream_main_v1/summary.json`：9例通过，覆盖WAV chunk320/1600/5120一致、相同PCM stdin、WAV/PCM静音0行、EOS尾段sample49982准确flush、35秒强切两段[0,448000)/[448000,560000)，特征467/117帧均<=480。
- 双句真实输出：`记者陈俊玲` / `采购代理机构也需在采购公告中明确这一内容`，不是声称逐字正确。stdout仅JSONL、stderr日志已capture检查。
- 主目录CPU frontend/endpoint ctest 1/1通过；C++ chunk接入示例语法检查通过。当前engine实际logits FP32，BF16输出分支编译但未被本engine覆盖。
- 另启动固定dev100 C++离线逐句对照，结果尚未汇总；不要把Python TRT的2.87%直接标成C++ CER。当前manifest模式每条WAV重建runner，批量运行较慢但持续chunk模式每流只创建一次engine。
- 全部是桌面RTX4090/TRT10.3验证；Jetson本机重编/显存1.5G预算、真实节奏吞吐仍未验收。

从测试根目录直接模拟：

```bash
bash sensevoice/scripts/run_stream.sh reports/native_stream_fixtures/two_utterances.wav
# 换喂入粒度（边界/token/text应相同，耗时可不同）
CHUNK_SAMPLES=320 bash sensevoice/scripts/run_stream.sh your_16k_mono_pcm16.wav
```

完整构建和上游C++接入说明见 [NATIVE_STREAMING.md](NATIVE_STREAMING.md)，示例 [examples/chunk_integration.cpp](examples/chunk_integration.cpp)。运行时不需要Python或SentencePiece C++库；外部依赖仅在编译时由显式路径提供，没有新增下载。


## 当前候选：仅FSMN卷积FP32，其余注意力BF16（已完成本机dev验证）

- FFN仍为原样139层AWQ INT4/BF16，权重、scale/pre-scale逐bit审计通过；敏感FFN、CTC和外部LayerNorm的FP32保护不变。
- 70个FSMN卷积输入/权重/输出计算FP32，卷积后立即转BF16，再进行BF16分支相加。其余注意力QKV、分数/softmax、上下文与投影图可见浮点类型为BF16；内核累加类型依实现。
- 图：`../models/sensevoice_ffn_awq_bf16_fsmnfp32.onnx`，282,589,309字节=269.50MiB。比全BF16图约多0.78MiB，非整个注意力权重加倍。
- engine：`../models/engines/ffn_awq_bf16_fsmnfp32.engine`，358,267,956字节=**341.67MiB**，约70秒构建及反序列化成功。比全FP32注意力engine小**136.93MiB**，139个INT4/BF16插件保留。
- 实际TensorRT dev100条：**42/1463=2.87% CER**，logits全部有限，与对应PT参考99/100条token一致，1条不同但总CER相同，不能声称逐条完全一致。报告 `../reports/trt_awq_bf16_fsmnfp32_dev/dev_text.summary.json`。
- 执行上下文内存报告32,175,104字节约30.7MiB，不是总显存；目标机1.5G预算尚未验收，C++/Jetson/test集未验证。
- 单注意力与单块约5.0/5.8秒构建成功，31项回归测试通过。默认构建脚本已切到本图，原FP32注意力engine保留。
- 主配置 `configs/ffn_awq_bf16.json` 和 `configs/deployment_target.json` 已同步；原始PT和AWQ checkpoint未修改。

```bash
# 从jetson_sensevoice_test执行；engine直接输出models/engines，5分钟超时；不覆盖已有文件
TRT_PYTHON=/home/liuheng/miniconda3/envs/cosyvoice/bin/python \
  bash sensevoice/scripts/build_awq_bf16_engine.sh
TRT_PYTHON=/home/liuheng/miniconda3/envs/cosyvoice/bin/python \
ENGINE="$PWD/models/engines/ffn_awq_bf16_fsmnfp32.engine" \
OUTPUT_DIR="$PWD/reports/trt_awq_bf16_fsmnfp32_dev_rerun" \
  bash sensevoice/scripts/validate_awq_bf16_engine.sh
```

以下保留历史实验，不代表当前默认配置。


## 当前新增：注意力统一BF16（保留已通过的FP32 engine）

按用户要求，不止停在FP32注意力成功，新增 **全部注意力图可见浮点类型统一BF16** 的版本，而不是此前BF16投影与FP32分数/softmax混合版本。FFN AWQ packed权重、scale/pre-scale、FP32敏感FFN/CTC、外部LayerNorm均不变；GEMM/softmax内核内部累加精度由实现决定，不宣称强制BF16累加。

- ONNX `../models/sensevoice_ffn_awq_bf16_attbf16.onnx`，281,771,539字节=268.72MiB；检查70个注意力模块输出，无FP32/FP16浮点张量。全部initializer与源量化图逐byte一致，139层AWQ byte-audit通过。
- PT参考dev100条：**42/1463=2.87%**，有效logits均有限，报告 `../reports/dev_awq_bf16_attbf16_reference.summary.json`；尚非实际全BF16 engine CER。
- 单注意力动态图45秒超时，但扩至120秒后成功：进程总耗时102.8秒，其中builder88.3秒；固定T128时builder29.5秒。**不能将45秒超时误报为不支持**，也不能认为统一BF16消除了长编译。报告 `../reports/compiler_diagnosis/attbf16_dynamic120_result/summary.json`。
- 完整BF16 engine已以5分钟超时退出（exit124），未获得成功engine；输出目标 `../models/engines/ffn_awq_bf16_attbf16.engine`，日志 `../reports/build_logs/ffn_awq_bf16_attbf16.log`。保留失败记录，不作为运行产物。
- 实测文件大小拆解 `../reports/model_size_breakdown.json`：原RTN全FFN ONNX 251.9MB；当前AWQ+保护层ONNX281.8MB；注意力扩FP32增加148.1MB到429.8MB；TensorRT engine再增加72.0MB到501.8MB=478.6MiB。文件大小不能当作运行显存。
- 30项回归测试通过。旧PT/校准checkpoint/FP32 engine不覆盖，无git提交。

## 当前已跑通的本机部署组合

**FFN方案不变：139层AWQ INT4权重，BF16激活/scale/pre-scale/输出，FP32累加；整个70层SAN-M注意力模块（QKV、FSMN卷积、注意力、输出投影）统一FP32，边界输出再转BF16。** 已知敏感FFN和CTC保留原始FP32保护。

- ONNX：`../models/sensevoice_ffn_awq_bf16_attfp32.onnx`，来自原量化图的精度岛改写，**139层AWQ权重/scale/pre-scale及插件节点逐字节不变**。注意力权重是当前BF16值精确扩展成FP32，不冒充恢复了原始未舍入FP32权重。
- engine：`../models/engines/ffn_awq_bf16_attfp32.engine`，501,844,460字节（约478.6MiB），约70秒构建并反序列化成功。强类型、TF32关闭、aux streams0、256MiB workspace上限、T=1/128/480。
- **真实TensorRT dev100条：CER=42/1463=2.87%，与对应PT量化参考100条token序列全部一致，有效logits全部有限。** inspector确认139个PluginV3保留，非全模型浮点回退。报告 `../reports/trt_awq_bf16_attfp32_dev/dev_text.summary.json`。
- TensorRT报告execution memory 19,412,992字节约18.5MiB，**不是总显存**。权重、CUDA上下文、I/O等需另计；未验证Jetson1.5G预算、max-shape连续稳定性、C++流式和test集。
- 当前主配置 `configs/ffn_awq_bf16.json`，目标清单 `configs/deployment_target.json`。原始PT/量化checkpoint不变，无git提交。29项测试通过。

### 编译异常定位证据

`../reports/compiler_diagnosis/` 保留每例30/45/60秒超时诊断：
- 多个单编码器块、prefix1/2/4已超时，不是仅深层堆叠才触发。
- LayerNorm和含AWQ插件的FFN均约4秒完成；同注意力子图混合BF16/FP32超时45秒，纯FP32约4.7秒。
- QK/softmax、上下文核心可约4.3/4.6秒完成；FSMN分支30秒超时。仅改FSMN卷积FP32、保持其余混合的注意力约5秒成功，提示BF16卷积分支融合组合有关，但未宣称底层编译器确切根因。
- 按用户选择将注意力全FP32后，单注意力约4.8秒，单块（含原AWQ FFN）约5.7秒，完整模型约70秒构建成功，避免继续盲等旧图。

### 复现（从测试根目录运行）

```bash
# 当前默认FSMN-FP32 ONNX，engine直接输出models/engines，无平台/时间戳子目录。
TRT_PYTHON=/home/liuheng/miniconda3/envs/cosyvoice/bin/python \
  bash sensevoice/scripts/build_awq_bf16_engine.sh
# 校验真实engine，输出目录须是新的。
TRT_PYTHON=/home/liuheng/miniconda3/envs/cosyvoice/bin/python \
ENGINE="$PWD/models/engines/ffn_awq_bf16_attfp32.engine" \
OUTPUT_DIR="$PWD/reports/trt_awq_bf16_attfp32_dev_rerun" \
  bash sensevoice/scripts/validate_awq_bf16_engine.sh
```

下面保留此前实验历史，不要误用旧attention混合精度ONNX作为当前默认，也不要把旧RTN的4.46%当作AWQ结果。

## 历史 AWQ BF16 混合注意力方案（被FP32注意力替代）

用户明确要求：**量化仍用AWQ激活感知校准，Flow Edge64只参考BF16执行/打包/FP32累加，不采用其RTN作为量化策略。** 此前RTN实验是误解要求后的历史对照，不是部署候选。

- 主配置 `configs/ffn_awq_bf16.json`；原始PT和旧FP16/RTN产物不覆盖。
- `python/awq_ffn_bf16.py`：256条train校准，全token激活均值、每层512个token用于alpha网格缩放搜索；BF16 scale/pre-scale与插件重建精度一致。**这是本项目独立AWQ-style实现，不冒称NVIDIA ModelOpt产物。**
- 139个FFN Linear保存为Flow布局packed INT4，注意力不量化；原始FP32敏感FFN和CTC保留。只有敏感FFN结果在边界转换回BF16，以保持后续BF16通路，绝不先将原始FP32权重舍入为BF16再转回去冒充保护。
- AWQ必须执行 `x * pre_scale` 后再GEMM；输出先BF16舍入，再单独Add BF16 bias，与Flow插件边界一致。`python/export_awq_ffn_bf16.py` 将该Mul明确保留并审计139个插件节点和FP32保护权重，不调用会覆盖缩放的RTN重写器。
- 最新checkpoint `../models/quantization/ffn_awq_bf16_v2/ffn_awq_bf16.pt`；ONNX `../models/sensevoice_ffn_awq_bf16_v2.onnx`（约268.72MiB）。v1是输出舍入契约尚未固定的诊断产物，不作为后续基线。
- 独立dev100条：同保护策略的BF16浮点 **39/1463=2.67%**；AWQ FFN INT4/BF16参考 **42/1463=2.87%**，增幅 **0.21个百分点**，logits均有限。137/139层的校准局部MSE优于其RTN控制；不据此断言整模型误差必然改善。
- 尚未用此候选运行test；**不要引用下方旧RTN的4.46%作为AWQ结果**。25项测试通过，包含pre-scale导出、防止dense参考缓存进入ONNX、打包和保护层检查。
- 之前两个BF16/RTN完整engine构建任务已在会话结束时被标记stopped，没有成功engine。当前AWQ完整engine构建已重新启动，状态以 `../models/engines/ffn_awq_bf16_v2.build.json` 和实际任务状态为准；构建记录仅写 `building` 不代表成功或进程仍在运行。完整TensorRT/C++ CER和目标机内存未验证。

## 构建当前 AWQ FFN INT4/BF16 engine

当前输入/插件已检查：

- `../reports/awq_bf16_v2_onnx_byte_audit.json`：逐层比对139层packed INT4字节、BF16 scale和AWQ pre-scale，与校准checkpoint逐bit一致，无dense参考缓存进入ONNX。
- `../reports/awq_bf16_backend_v2.json`：两类真实AWQ权重、显式pre-scale和bias，T=1/31/128/480、幅度1和2^20，共16组直接CUDA检查通过，最大相对RMSE约0.000105。
- `../reports/awq_bf16_backend_engine_v2.json`：进一步使用真实AWQ权重构建两种单层ONNX/TensorRT engine，Mul pre-scale → packed INT4/BF16 GEMM → BF16 bias Add，T=1/31/128/480共8组均通过。单层inspector保存在同名无后缀目录。这不是整模型TensorRT验收。
- 本机构建输出 `../models/engines/ffn_awq_bf16_v2.engine`，日志 `../reports/build_logs/ffn_awq_bf16_v2.log`。强类型网络、关闭TF32、无辅助流、workspace上限256MiB、profile 1/128/480，不启用可能改变类型的全局FP16/BF16 flag。

从测试根目录可复现（当前脚本直接输出models/engines/ffn_awq_bf16_fsmnfp32.engine，不覆盖已有产物，默认300秒超时；workspace不是运行显存上限）：

```bash
TRT_PYTHON=/home/liuheng/miniconda3/envs/cosyvoice/bin/python \
  bash sensevoice/scripts/build_awq_bf16_engine.sh
```

成功标准：`.build.json` 为 `built_NOT_inference_verified`、engine反序列化成功并生成inspector；后续还必须跑实际dev CER、非有限值检查和峰值内存。不是看到 `.engine` 文件就验收。桌面engine不可直接复制到Jetson运行；目标机须SM87、匹配TRT10.7重编插件和engine。

engine构建成功后，从测试根目录运行已有dev特征验证（输出目录须不存在）：

```bash
TRT_PYTHON=/home/liuheng/miniconda3/envs/cosyvoice/bin/python \
ENGINE="$PWD/models/engines/ffn_awq_bf16_v2.engine" \
OUTPUT_DIR="$PWD/reports/trt_awq_bf16_v2_dev" \
  bash sensevoice/scripts/validate_awq_bf16_engine.sh
```

runner执行前校验缓存特征hash，按实际输出length执行CTC、检查有效logits有限，再用模型tokenizer参考还原文本并计算CER。它不改量化权重、不用test调参。当前dev参考目标42/1463=2.87%，仍需实际engine结果核实。


## 历史对照：BF16 / Flow Edge64 RTN实验（非部署候选）

用户最新选择：先验证BF16能否解决溢出，再参考 `/home/liuheng/Cosyvoice_jetson/benchmark/ffn_w4bf16_edge_tiles/` 适配SenseVoice，**仅FFN权重量化INT4，激活/输出BF16、FP32累加**。这是独立实验，不覆盖旧FP32/INT4 checkpoint；W8A16仍暂停。实验配置：`configs/ffn_w4bf16_experiment.json`。

### 已验证

- 已知溢出音频 `BAC009S0703W0249` 的敏感FFN输出在BF16下absmax=**72704**，超过FP16上限但仍有限。4条train的Linear/Conv/Norm检查没有非有限输出；dev/test的有效logits均全部有限。
- BF16模型仍保留LayerNorm内部FP32计算、注意力QK/softmax的FP32计算，主要权重、卷积、FFN和残差使用BF16。不把“没有溢出”误当作“每个算子均为BF16”。
- 修复Torch2.3导出bool mask乘BF16时产生 `Cast(to=15)`（ONNX COMPLEX128）的表达问题：改用等价Where零掩码，BF16浮点图为 `../models/sensevoice_bf16_maskfix.onnx`。旧 `sensevoice_bf16.onnx` 仅保留失败记录，不是可用TRT产物。
- 适配源码：`plugins/ffn_w4bf16_edge/`，保留参考许可证、记录来源hash。Edge64四阶段cp.async/WMMA内核算法未改，仅适配K/N=512/2048、2048/512和独立插件名。
- 直接CUDA测试覆盖两种形状、M=1/31/128/480、普通/2^20幅度输入；16组均通过，对BF16舍入FP32参考相对RMSE<0.002（实际最大约0.00011）。两个单层TensorRT engine构建和推理通过。报告 `../reports/ffn_w4bf16_plugin_v1/report.json`。仅4090验证，未验证Jetson。
- `python/export_ffn_w4bf16.py` 将140个FFN MatMul替换为 `SenseVoiceFfnW4BF16Gemm`，146,800,640个INT4权重，ONNX约240.26MiB。**所有非FFN节点与保留initializer字节不变**；注意力权重不量化。量化方法与Flow参考相同为group128对称RTN，不是AWQ；旧FP16量化checkpoint不能直接重用。
- 非持久全局权重解包：插件仅在共享内存重建当前BF16 tile、FP32寄存器累加，plugin workspace=0，不保留完整dense BF16权重缓存。
- 22项单测通过，包括BF16大值范围、INT4打包往返、BF16 ONNX权重精确转换和mask导出回归。

### 实际中文CER（PT/重建权重参考，非完整TensorRT结果）

| 方案 | dev100条 | test100条 |
|---|---:|---:|
| FP32基线 | 39/1463 = 2.67% | 43/1479 = 2.91% |
| BF16浮点 | 40/1463 = 2.73% | 43/1479 = 2.91% |
| FFN-only RTN INT4 + BF16参考 | 46/1463 = 3.14% | 66/1479 = 4.46% |

先dev验证、再冻结运行test，没有根据test调整层。BF16修复已知溢出且本test CER保持；直接RTN量化全部FFN的test CER增幅**1.55个百分点**，未通过原定1个百分点门槛，**不推荐为已验收量产方案**。后续若优化量化应只用train/dev，并用新独立评估集确认，不能围绕这100条test反复调参。

### 后端仍待验收

BF16浮点完整engine、旧RTN FFN W4BF16完整engine曾启动构建，但均在会话结束时被标记stopped，未生成可验收engine。当前没有整模型TRT推理结论，不能把单层通过、ONNX导出或参考CER当作全流程成功。目标机1.5G预算、实际峰值内存、C++分段推理也未验证。

BF16浮点构建：`python/build_trt_baseline.py`（不传插件）；FFN量化构建必须显式传 `--ffn-w4bf16-plugin`，当前默认期望139个AWQ节点，旧RTN图需显式 `--expected-ffn-nodes 140`。BF16 I/O runner用uint16原始位传输/FP32还原后解码，不依赖NumPy原生BF16 dtype。

## 此前W4A16主线（保留对照）

按用户此前要求暂停 W8A16，恢复 **大部分 Linear W4A16 + 敏感位置 FP32**。目标为 Orin Nano Super / TensorRT 10.7，本机 RTX4090 / TensorRT10.3先验证。

**Git事实**：`jetson_sensevoice_test/` 从未提交，Git中没有可reset的W4A16提交。因此没有执行 `git reset --hard` 或 `git clean`，也没有修改HEAD/已有跟踪文件。

已备份并归档到：

`../archive/w8a16-paused-20261219-094244/`

- `source-before-rollback/`：回退前完整源码，不包含Python缓存。
- `archived/`：W8A16专用代码、CUDA插件、checkpoint、ONNX、构建产物与报告。
- `manifest.json`：归档文件清单。

原始 `../../pretrain_models/model.pt`、INT4 checkpoint、AISHELL数据未修改。W8A16期间尝试的注意力split/transpose变更已恢复为此前验证过的chunk/reshape表达；保留已确认必需的FP32数值保护。

## 已完成的W4A16参考验证

- 校准：256条独立AISHELL train；每层512个样本token用于通道缩放搜索。
- 278个Linear存储为真实packed INT4，group128、signed nibble；218,365,952个权重参数，占全模型约93.32%。
- checkpoint：`../models/quantization/local_awq_v1/local_awq_packed.pt`，172,902,718字节，约164.89 MiB。
- SHA256：`1f02eec2e88463980a30d34fb2591215bc81d1f6d44297fed36cdf045fec6d07`，回退后复核未变。
- FP32保护：`encoder.encoders.48.feed_forward.w_2`、CTC、残差、归一化、注意力分数/softmax等。

| 数据集 | 混合浮点CER | INT4权重参考CER |
|---|---:|---:|
| dev 100条 | 39/1463 = 2.67% | 39/1463 = 2.67% |
| test 100条 | 43/1479 = 2.91% | 52/1479 = 3.52% |

dev通过后冻结策略，未按test调参；INT4参考有效logits全部有限。test增幅0.61个百分点，达到既定1个百分点门槛。报告在 `../reports/w4a16_restored_acceptance.json`。

**实现边界**：现有量化是独立AWQ-style搜索，不是ModelOpt产物；INT4 checkpoint的packing不是现有Qwen插件的swizzled packing。参考推理反量化为FP16再计算，**不证明TensorRT原生INT4执行、速度或显存**。不要把checkpoint或浮点ONNX标成已经可运行的W4A16 engine。

## 重新验证顺序

先减少变量，不沿用W8A16自写后端：

1. 对比FP32 wrapper与原始encoder调用路径：已在4条train音频检查，logits最大误差均为0。报告 `../reports/fp32_original_encoder_parity.json`。
2. 使用**不加载任何自定义插件**的 `python/build_trt_baseline.py` 构建浮点TensorRT基线：**纯FP32已成功**，engine为 `../models/engines/baseline_fp32.engine`。`python/validate_trt_baseline.py` 已在100条dev执行真实TensorRT推理，CER=39/1463=2.67%，与PT FP32的100条token序列逐条一致，logits全部有限。报告 `../reports/dev_trt_fp32.summary.json`。
3. 原混合浮点图在**同样不加载任何自定义量化插件**时仍报Myelin内部错误，见 `../models/engines/baseline_mixed.build.json`；因此不能把此前失败仅归因于W8插件。独立original/safe FP32注意力小图在强/弱类型模式均构建成功（`../reports/attention_baseline_repro/build_results.json`）。下一步先隔离整模型混合精度边界/融合问题，保留FP32防溢出，不盲目改回全FP16。
4. 复用已有成熟W4A16后端前，验证实际K/N形状、scale/pre-scale、signed nibble重排及小矩阵数值；**此前外部插件集成被工具权限拒绝，不在未放行时换工具重试**。
5. 导出W4A16 ONNX，确认真实packed INT4插件层、构建engine；再测dev/test CER、运行内存和C++分段输入。
6. Jetson SM87/TRT10.7原机重建，不能直接复用4090 SM89 engine。

配置：`configs/deploy.json` 保持原始保护策略哈希不变，`configs/deployment_target.json` 已恢复W4A16目标。原始PT不变。

## 入口（从测试根目录执行）

环境 `.venv` 复用已有sensevoice Python依赖，未升级源环境。TRT构建使用已有cosyvoice环境。

```bash
.venv/bin/python -m unittest discover -s sensevoice/tests -p 'test_*.py' -v
OMP_NUM_THREADS=4 .venv/bin/python sensevoice/python/verify_local_awq.py \
  --root . --model ../pretrain_models \
  --checkpoint models/quantization/local_awq_v1/local_awq_packed.pt \
  --output reports/w4a16_restored_acceptance.json
.venv/bin/python sensevoice/python/evaluate.py \
  --model ../pretrain_models --manifest manifests/diagnostic_dev.jsonl \
  --output reports/dev_restored_int4.jsonl \
  --local-awq-checkpoint models/quantization/local_awq_v1/local_awq_packed.pt
```

`python/export_onnx.py` 当前只导出FP32/FP16/混合浮点基线，不会偷偷展开INT4权重并声称是W4A16图。

## C++状态

此前C++前端/端点/通用TRT源码仍在隔离worktree，未复制被拒绝的外部插件。

`../../.claude/worktrees/agent-a7767165a056f2a75/jetson_sensevoice_test/sensevoice/`

子任务报告CPU测试和单条真实音频前端比对通过，但主目录尚未完成C++ runner集成/端到端识别。解码计划改用词表查表及必要词片规则，不把SentencePiece C++库作为必需依赖。现阶段没有声称完整C++流式识别已经跑通。
