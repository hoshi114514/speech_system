# CosyVoice2 MeanFlow 原生统一重建组件

此目录 `jetson_cosyvoice_test/cosyvoice/` 是开发源（source of truth），布局与部署端 `speech_system/cosyvoice/` 对齐，保留 CMake、exports map、`EngineExecutor` bridge、推理工具和会话算法。所有代码与 native build 在本目录；模型资源与新 engines 在同级 `../models/cosyvoice/`。旧部署保留，不覆盖、不自动同步。

以下命令均从 bundle 根目录 `jetson_cosyvoice_test/` 执行；`cosyvoice/` 是代码子目录，不是模型目录。目录总览见 `../README.md`。

**必须按同一顺序执行：固定 NVIDIA SDK → 本组件新编译 kernels/plugin/runtime/llm_build → 从 ONNX 新建全部四个 engines → 仅用这一套产物推理。** 工作站 sm89 与 Orin sm87 使用同一脚本、网络、精度、profile、会话和调用顺序；只允许架构及系统工具链安装路径等平台差异。4090 成功也不代表 Jetson 实机通过。

## 本轮实际状态与证据

- 当前机器：RTX 4090，CUDA 12.2，CosyVoice 环境 TensorRT 10.3.0；不是 Jetson。
- 目标 SDK 为 NVIDIA `f9cc74623d95d7acf1addab6026b9d410ba81f52`（0.8.0）。旧 Qwen TTS fork 不是同版本 SDK，不借用其 core、plugin、builder 或 engine。
- 完整 Edge ONNX（包括 external data）、两个 Flow ONNX 和 cached HiFT ONNX 均已通过 ONNX checker；这不是 TensorRT parser/build/inference 通过。I/O 检查记录在 `logs/onnx-inspection.json`。
- 已运行 CPU 路径/门禁测试、Python AST、bash 语法检查、同步 dry-run。它们不证明 CUDA 正确。
- 早期隔离缓存 SDK 的子模块克隆遇到 GitHub TLS 证书校验失败。后续主会话确认正式 SDK 的 NVTX/JSON 已匹配，仅 googletest 当前 `784e0bed096412f1ce2e623283478ad0019411a8` 不同。目标 SDK `CMakeLists.txt` 仅在 `BUILD_UNIT_TESTS=ON` 才使用 googletest，本流程固定 OFF，因此仅允许该未参与构建子模块的 HEAD mismatch；其他 SDK 源码脏改、使用中的 NVTX/JSON mismatch 仍拒绝。manifest 真实记录 `sdk_dirty`/status、googletest 实际 hash、`used:false` 和排除原因，不称整个 checkout 全 clean。未关闭 TLS 校验、未自行改子模块、未升级依赖。
- 已在最终目录完成固定 SDK 的 kernels/plugin/runtime/llm_build 编译、四个 ONNX→engine 构建，以及 `tools/check_live.py` 实际验证。engine 构建曾中断，恢复时只补建缺失 HiFT，真实恢复过程记录在模型根 `fresh-artifacts.json`，没有复制旧 engine 冒充新建。
- 12 项 CPU 回归通过；原生 tokenizer/mmap、whole-vs-split 同 KV append/reset 通过；WebSocket 文字/token 输入、首 PCM 早于 text_end、取消后同 worker 复用通过。结果在 `results/native-smoke.json`、`results/smoke.json`，试听 `results/warm-text.wav`。本轮首 PCM 为输入后约266 ms（单次样本，不是延迟保证），自建服务及 worker 已退出。未执行完整扩展协议套件，未在 Jetson 实测。
- 源码哈希和 `build_id` 仅作来源记录：改路径、日志、Python 工具不强制重建 engine。运行时仍检查已编译产物、模型资源和 engine 哈希，以及构建 engine 时记录的插件哈希。C++ 修改按 CMake 依赖重新编译；ONNX、精度、profile、GPU/TensorRT 或插件变化需重新评估对应 engine。不要手工伪造构建记录。

## 1. SDK 与系统环境

正式 SDK 默认 `$HOME/TensorRT-Edge-LLM`，其他位置显式设置 `LLM_SDK_DIR`。本轮主会话已按用户新授权将该正式 checkout 切至目标提交；构建脚本只读验证，不自行切换或修改 SDK，也不使用其中既有 build。已有 SDK 必须先检查本地改动，**不能对有修改的 checkout 强制 reset**。

```bash
export LLM_SDK_DIR="$HOME/TensorRT-Edge-LLM"
git -C "$LLM_SDK_DIR" rev-parse HEAD
git -C "$LLM_SDK_DIR" status --short
# 在干净且用户授权的 SDK 中执行，网络/CA 必须正常：
git -C "$LLM_SDK_DIR" submodule update --init --recursive
git -C "$LLM_SDK_DIR" submodule status --recursive
```

若需在新机器创建 SDK（仅新/不存在的目录，不覆盖旧 SDK）：

```bash
git clone --no-checkout https://github.com/NVIDIA/TensorRT-Edge-LLM.git "$HOME/TensorRT-Edge-LLM"
git -C "$HOME/TensorRT-Edge-LLM" switch --detach f9cc74623d95d7acf1addab6026b9d410ba81f52
git -C "$HOME/TensorRT-Edge-LLM" submodule update --init --recursive
```

SDK gitlink 精确子模块：NVTX `f71a0342a464b8580ac8573e4349086a631c3992`、googletest `7917641ff965959afae189afb5f052524395525c`、nlohmann/json `22db828de4e24818599931dca17e0f111e1e895f`。本流程固定 `BUILD_UNIT_TESTS=OFF`，只排除未参与编译的 googletest HEAD mismatch；SDK status 只能出现 ` M 3rdParty/googletest`，该模块仍须可读且无工作树源码脏改，记录实际 HEAD，不冒称全 clean。NVTX/JSON 及所有使用中的 SDK 源码仍须精确/干净。相同 HEAD 不保证 Jetson SDK 没有本地修改，板端也必须记录 status 和子模块。

```bash
export COMPONENT="$PWD/cosyvoice"  # 当前工作目录必须是 bundle 根 jetson_cosyvoice_test/
export PYTHON=/path/to/existing/cosyvoice/env/bin/python
export CUDA_HOME=/usr/local/cuda
export TRT_PACKAGE_DIR=/path/to/existing/matching/tensorrt-development-package
export TRT_LIB_DIR=/path/to/existing/matching/tensorrt-libraries
export JOBS=2
```

`TRT_PACKAGE_DIR/include` 必须有与 `TRT_LIB_DIR` 同版本的 NvInfer/NvOnnxParser 头文件，运行库包括 libnvinfer.so.10/libnvonnxparser.so.10。4090 现有 TensorRT 10.3 头文件曾在旧实验 `trt_root` 中找到，仅允许将其作为系统第三方 TRT 开发包只读使用，不链接旧 Edge SDK 产物。脚本没有依赖安装/升级步骤；若 SDK 实际 API 与 CUDA/TRT 不兼容，应保留准确错误并停止，不能删版本检查假装通过。

## 2. 同一命令新编译 SDK 组件及自有 runtime

```bash
# 两端完全同一命令，默认自动检测可见设备 compute capability：
bash cosyvoice/tools/build.sh 2>&1 | tee build-cosyvoice.log
# 仅当检测不可用时显式覆盖：4090 CUDA_ARCH=89，Orin CUDA_ARCH=87。
```

产物只在 `$COMPONENT/build/`：

- `edgellm-sdk/cpp/libedgellmKernels.a`、新插件；不链接旧 `edgellmCore.a`。
- `lib/libcosyEdgeAppend.so`、`lib/libNvInfer_edgellm_plugin.so`。
- `bin/{duplex,acoustic,tokenize,llm_build}`。
- `manifest.json` 记录固定提交、子模块、架构、CUDA/TRT 路径、源码及产物 SHA256。

`llm_build` 使用目标 SDK 的 frontend/builder 源码新编译。该提交原 CLI 无 thread/workspace 参数，因此 CMake 在本组件 build 内生成 `builderUtils.cpp` 副本，只添加 `setMaxThreads(4)`、workspace 2 GiB，不修改 SDK；网络、精度和 profile 仍用 SDK。Hook 不匹配直接失败。

目标 SDK CMake 按 `DEFINED(AARCH64_BUILD)` 而非布尔值控制是否重写架构，所以本流程两端均显式传 `AARCH64_BUILD=OFF` 保留所选 sm；不是让 x86 交叉编译。板端 native aarch64 额外选择 `EMBEDDED_TARGET=jetson-orin`，并记录真实安装的 CUDA 版本。CuTe DSL 两端均关闭。

`tools/env.sh` 不搜索历史 core/plugin，不接受外部旧 SDK binary 覆盖；正式 SDK 源位置可配置，build 与运行产物位置由组件自身确定。

## 3. 从现有 ONNX 新建全部四个 engines

`build_onnx.py` / `rebuild_engines.py` 不导入 Torch、CosyVoice 或离线 exporter。HiFT 重建只需要 ONNX，不需要 hift.pt。模型根预先放好输入；可直接重复执行，已有 engines 和 fresh-artifacts.json 不阻塞。每个新 engine 成功序列化后替换原文件；开始重建后撤销旧完成记录，四项全部成功才写新记录。构建失败时保留日志和已完成产物，不冒充整套完成。不读取/修改 runtime 的 build/manifest.json，不重新编译或备份 build/；只消费现成 llm_build 和插件。aux/reference/tokenizer 与 ONNX 不复制、不改动。

```bash
source "$COMPONENT/tools/env.sh"
MODEL_ROOT="$COMPONENT/../models/cosyvoice"
# 输入：onnx/{edge/llm,flow,hift}；资源：根 aux bin/json、tokenizer.json 与 reference/voice.bin/voice.json。
# tokenizer.json 应与 onnx/edge/llm/tokenizer.json 内容相同；ONNX 目录里的 builder 输入保留。
"$PYTHON" "$COMPONENT/tools/rebuild_engines.py" --model-root "$MODEL_ROOT"
```

顺序与精度：

1. 新 `build/bin/llm_build` + 新插件构建 W4A16 Edge，batch 1、maxInputLen 1024、KV 2048，与既有会话容量一致。
2. BF16 Flow encoder：xs `[1,32,512] / [1,256,512] / [1,512,512]`；length INT32。
3. BF16 MeanFlow estimator：动态 frame 64 / 512 / 1024，x/mu/cond `[1,80,F]`、mask `[1,1,F]`；其余固定输入按 ONNX 保留。
4. FP32 cached HiFT，TF32 关闭、优化等级 2；Mel 2 / 58 / 58，noise/cache samples 960 / 27840 / 27840，严格匹配原生 cache/chunk 范围。

全部构建线程 4、workspace 2 GiB；逐 engine 日志与 Flow/HiFT profile/build JSON 保存在代码目录 `logs/engines-*/`。`engines/` 只留 `edge/{llm.engine,config.json}`、`flow/{flow.encoder.bf16.engine,meanflow.estimator.bf16.engine}`、`hift/hift_cached_fp32.engine`。Edge builder 的额外 source 拷贝先写日志临时目录，逐项与 ONNX 输入比较一致后才清理；原始输入不动。模型根 `fresh-artifacts.json` 仅在四个全部成功后写，记录本次 builder/plugin 哈希、四 engine 哈希、唯一资源映射与 ONNX/external data 来源。

已有重复布局可先运行 `python3 "$COMPONENT/tools/flatten_model_layout.py"` 预览，复核后显式 `--apply`。工具预检全部原哈希与目的路径，只删除内容相同的重复拷贝，移动四个新 engine，不重新构建；原 manifest 与日志保留在 `logs/layout-flatten/`。迁移不修改原 engine 的 build id；源码指纹仅保留作来源记录，不因路径变化强制重建 engine。

如果旧 ONNX 自定义 schema 在目标插件 parser 中不被接受，保留对应日志；只能基于真实权重做明确 export adapter，不允许 fake tensor/旧 engine/旧 plugin fallback。现有 schema 检查不是运行时兼容性保证。

## 4. 检查、推理及真实 WebSocket 测试

默认模型为 bundle 根的 `models/cosyvoice/`（即 `$COMPONENT/../models/cosyvoice`），省略 `--output` 时 builder 写该模型根的 `engines/`，已有 engines 可直接重建覆盖，模型根及输入允许已存在。其他新模型用 `COSYVOICE_MODEL_DIR`；显式相对值（环境变量与 JSON 一致）相对配置文件，绝对值直接使用。`COSYVOICE_CONFIG` 可指定本机配置；省略/空 `model_dir` 默认代码目录的同级 `models/cosyvoice/`。plugin 与 worker bin 始终相对代码目录 `cosyvoice/`，与启动工作目录无关。运行前校验 SDK pin、已编译 binary/plugin、四 engine 及资源完整性。源码/config 指纹和 runtime build_id 仅用于追溯，不要求与 engine 的 build_id 相同；插件需与 engine 的记录一致。纯路径或日志调整不触发 engine 重建。

```bash
source "$COMPONENT/tools/env.sh"
"$PYTHON" "$COMPONENT/tools/test_pipeline.py"          # CPU-only，非模型验证
bash "$COMPONENT/tools/run.sh" --check-config
"$PYTHON" "$COMPONENT/tools/native_smoke.py"           # tokenizer/mmap/同 KV append/reset
bash "$COMPONENT/tools/infer.sh" '你好，' '这是原生语音测试。' \
  --output "$COMPONENT/results/listen-4090.wav"
"$PYTHON" "$COMPONENT/tools/check_live.py"             # 空闲回环端口、两轮+取消复用
```

独立 `infer.sh` 默认自行启动并最终关闭本次 worker，不需要 speech_system 模块或预先起 WS 服务；也可 `--uri ws://127.0.0.1:8771/tts` 访问已有本组件服务。输出 24 kHz 单声道 WAV，拒绝覆盖已有文件，不自动播放；失败留下的空/不完整输出不能当作成功音频。

单独启动服务：

```bash
TTS_PORT=8771 bash "$COMPONENT/tools/run.sh"
# 另一个终端：
TTS_URI=ws://127.0.0.1:8771/tts "$PYTHON" "$COMPONENT/tools/smoke.py"
# 更全的协议错误/断连/背压路径：
TTS_URI=ws://127.0.0.1:8771/tts "$PYTHON" "$COMPONENT/tools/test_protocol.py"
```

真实检查需证明：same-KV split-prefill/decode/reset、两轮 text/original-token 输入、首音早于 text_end、cancel→reuse、同 worker pid/load 计数维持 LLM=1 / acoustic=3、样本数=generated_tokens×960、finite/RMS 非零，保存 WAV 供用户听测。`native_smoke.py` 比较本轮完整 prefill 与 split append（atol .2、rtol .03），不是新旧 engine 数值回归。新旧 ABI 冲突时须分进程比对同输入，不在同进程混载旧/新插件。

`check_live.py` 只信号自己创建的 session/process group，finally 清理 worker，使用空闲 loopback 端口，不停止用户服务。GPU 内存不足应停止并记录 blocker。`results/{native-smoke.json,smoke.json,*.wav}` 和 `build/smoke-server.log` 是实跑后证据；文件缺失就不能称通过。性能记录不保证板端指标，用户听测未确认不能称主观音质已通过。

算法：参考文本每组最多5个，参考语音按累计比例 `floor(text_end * speech_length / text_length)` 分配，所有参考 token 保序且只输入一次。当前15文本/87语音为5/29、5/29、5/29；预填全部参考后，新内容仍按5/15，nextFill从15开始。参考语音非空但参考文字为空时明确报错。空参考仅用于无条件输入/预热。采样seed暂保持12345；自适应排列在个别句子/seed下曾出现起始笑声，不承诺任意参考音质。

`need_more_text` 是边沿事件：LLM 的文本缓存不足一个完整 5-token group、无法越过 FILL 边界时发出一次；补充文本后等待状态解除，下一次再次耗尽才会重新发出。事件包含 `cached_text_tokens`、`required_text_tokens`、`next_fill` 和 `reason`。`first_chunk_started` 在首个声学 chunk 真正进入 Flow/HiFT 推理前发出一次（warmup 不发），先于对应 `audio` 元数据；它包含 `index`、`token_start`、`new_tokens` 和 `lookahead`。上层 Qwen 调度器可以在 `first_chunk_started` 到达后暂停/让出 LLM GPU 推理，在收到 `need_more_text` 后继续生成文本；这两个事件不改变 PCM 序列，也不需要客户端回 ACK。

修复文本缓冲消费：每次 FILL 后持续处理缓冲中全部完整 5-token 组，不依赖下一条网络消息推动；不足 5 个时才等待，text_end 处理余量。相同文本 ID 在整段/5 个一组/逐 token 输入时已做 forward 及输出 ID 一致性验证（不等于任意字符串分块的 tokenizer 结果一致）。新增 `need_more_text` / `first_chunk_started` 协调事件，仍保持同 KV text/token 双流、4 步 cosine、首 20+3/后 25+3、完整参考与历史 Mel cond、HiFT cache 及取消复用。变更后已重编译并通过 check_live 文本/token/取消复用；无需重建 engine。

## 5. 离线导出与同步边界

`export_reference.py`、`export_hift.py` 和 `hift_export_support.py` 是开发专用工具，需显式 `COSYVOICE_DEV_REPO=/path/to/full/development/repo` 及实际模型 checkpoint/PyTorch；它们不参与在线路径或上述 ONNX→engine 重建。不要为了构建已有 HiFT ONNX 调用 exporter。

```bash
# 新顶层组件是唯一源，默认只预览，无 --delete：
bash ../scripts/sync_native_cosyvoice_to_speech_system.sh --dry-run
# 父会话复核 speech_system 测试期间新增用户修改后，才可明确执行：
# bash ../scripts/sync_native_cosyvoice_to_speech_system.sh --apply
```

同步源严格为 `jetson_cosyvoice_test/cosyvoice/`，目的为 `speech_system/cosyvoice/`，不套第二层目录。排除 build/deps/models/logs/tmp/results、本机 `*.local.json`/`env.local.sh`、所有模型/二进制/音频/缓存；不删除目的端文件。模型位置映射为 bundle 的 `models/cosyvoice/` 对应部署的 `speech_system/models/cosyvoice/`，模型不经此脚本复制。本轮只运行 dry-run，**没有实际同步**。没有 Git commit/push、依赖安装升级、用户服务停止，也没有 Jetson 实测结论。
