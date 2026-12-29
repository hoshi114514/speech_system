# Qwen 隔离暂存验证

本目录不是生产 `/home/liuheng/speech_system`。工作站完整命令、SDK 版本及验证范围见上级 `README.md` 与 `provenance.json`；当前 RTX 4090 SM89 构建不能作为 Jetson 验证或部署 engine。

`qwen/` 只放源码、脚本和 runtime 源码/编译产物；模型输入文件和最终 TensorRT engine 都放在仓库根目录 `models/qwen/llm/`。最终 engine 固定为 `models/qwen/llm/llm.engine`，不创建 `engine/` 子目录，也不把 runtime 移到 `models/`。

## 实验性 PredGen 线性草稿验证（独立 engine）

### 严格三函数 API 与可配置候选上限

在导入 `edge_llm` 前设置 `QWEN_MAX_DRAFT_TOKENS`，默认 **100**，只接受十进制整数 1–100。`prepare`、`draft`、`prepare_candidate` 可用 `max_draft_tokens` 进一步降低本次预算。EOS 可提前结束；最终 `max_new_tokens` 包括已准备的 IDs，不是额外生成数量。上限不改变普通 `generate()`。保持启动环境不变；Python 导入时读取，native 也会独立校验。

```bash
# 从 jetson_qwen_test 运行，沿用上级 README 的 Python/TRT/CUDA 环境；不要覆盖原模型。
export QWEN_PLATFORM=workstation QWEN_CUDA_ARCH=89 QWEN_MAX_DRAFT_TOKENS=100
source qwen/env.sh
# 从 models/qwen/llm/ 读取并把最终 engine 写回同一目录
export QWEN_ONNX_DIR="$PWD/models/qwen/llm"
export EDGELLM_MODEL_DIR="$PWD/models/qwen/llm"
export QWEN_PREDGEN_ENGINE_DIR="$EDGELLM_MODEL_DIR"
# 仅首次构建；已有 models/qwen/llm/llm.engine 时默认拒绝覆盖。
bash qwen/build_engine.sh
# runtime 编译产物仍在 qwen/build/，这里显式选择它
export QWEN_BINDING_DIR="$PWD/qwen/build/qwen-owned"
export EDGELLM_MODEL_DIR="$QWEN_PREDGEN_ENGINE_DIR"
"$PYTHON" qwen/tools/test_predgen_three_api.py
```

```python
from edge_llm import EdgeLLM
with EdgeLLM(history=False) as model:
    p = model.prepare(text)
    first = model.output_token(p, 15)  # 最多消费15个已准备token；不运行GPU推理
    send_text_to_tts(first.text)
    await_first_pcm_from_tts()  # 由调用方等待首个音频包/调度信号
    v = model.verify(latest, p.candidate, accept_top_k=3)  # 只验证，不续写、不发文本
    ready = model.prepare(latest, v)  # 显式补齐总预算，保留 active KV 租约
    with model.finalize(ready, max_new_tokens=256) as stream:
        for chunk in stream:
            send_text_to_tts(chunk.text)
```

### 状态机：部分 prepare 可取消后续跑

严格 PredGen API 的返回对象现在是同一个可变 `LLMState`。它保存当前输入文本/裁剪历史、native active-KV lease、draft IDs、已验证前缀、输出游标和状态（`prepared` / `partial` / `verified` / `outputting` / `finalizing` / `completed`）。所有严格操作都更新同一个 state。

```python
state = model.prepare(text_1, max_draft_tokens=100, cancel_event=stop)
# 如果被协作式取消，prepare 正常返回 state.status == 'partial'，不会清空 KV 或草稿。

state = model.verify(text_2, state, accept_top_k=3)  # 只验证旧 draft；同一个对象，status='verified'
state = model.prepare(text_2, verified=state, max_draft_tokens=100)  # 只补齐；同一个对象

first = model.output_token(state, 15)  # 只消费 draft，不做 GPU 推理
send_text_to_tts(first.text)
await_first_pcm_from_tts()
with model.finalize(state, max_new_tokens=256) as stream:
    for chunk in stream:
        send_text_to_tts(chunk.text)
```

取消的 prepare 会保留 native 返回的 `output_ids`、`written_kv`、lease 和 resumable 标记。新的 `text_2` 必须先经 `verify(text_2, state)` 更新 prompt 下的已接受前缀，再由 `prepare(text_2, verified=state)` 补齐；verify 不采样/续写，prepare 才负责 refill。同一模型的 native/GPU 操作仍然串行：调用方先设置取消事件并等待旧 `prepare()` 返回（worker 已 join），再对同一个 state 调用 verify/prepare，不能并发启动第二个操作。若对同一文本恢复被取消的 prepare，可传回同一个 partial state；它会从现有 KV 和 token 位置续跑，不从空候选重新生成。

`output_token()` 会单调推进 state 内的 cursor 与 UTF-8 pending bytes；finalize 从 cursor 后继续，取消后也会把 native 部分结果写回同一个 state。状态只有在 EOS 完整结束时提交 history。显式 `discard_prepared(state)` 仍可让调用方主动放弃 legacy prepared lease；不要把它用于正常取消恢复。

`finalize` 只消费当前租约，不重新验证或 prefill；支持 `cancel_event`、提前关闭，不提交被取消的历史。实测工作站 profile 0 的 `last_token_ids` min/opt/max 为 `[1,1] / [1,1] / [1,101]`（候选数加 bonus 行），profile 1 始终为 `[1,1]`。最大 FP32 logits 为 `101 × 35749 × 4 = 14,442,596` 字节（约 13.77 MiB，设备和主机各一份；访问 Python `.logits` 还会构造列表）。输入含候选须满足 3072，提示加总响应须满足 KV 4096。默认 100 时旧 9 位置引擎会明确报错；仅显式设置上限不超过 8 时可复用旧验证引擎。普通单位置引擎仍供普通推理使用。降低运行时上限不需重建；超出已有 profile 需重新构建。SM89 不能用于 Jetson。

实测 SM89 的 TensorRT 共享执行上下文为 346,621,440 字节；4090 在载入并热身、100 位置 verify 返回、取消并恢复三个采样点均为 2724 MiB（`nvidia-smi` 进程驻留快照，非瞬时峰值）。构建时 TRT 分配器峰值 6193 MiB，不是推理用量。`tools/test_predgen_three_api.py` 覆盖默认上限和取消恢复；其余短预算兼容测试默认显式选择 8。

### Turn 边沿 prepare / pause / resume（单 active-KV 租约）

`prepare_candidate(latest, candidate=None, history=session, max_draft_tokens=100, accept_top_k=3)` 验证旧原始 IDs（若有）并补齐**默认总计最多100个响应 token**，达到内部预算后是明确 `paused=True`，不是 LENGTH/EOS/cancel，不发任何 TTS/text_end，也不提交历史。`PreparedCandidate` 冻结封装 session/version、原输入/裁剪历史、实际写入 KV 长度、最后一个尚未写 KV 的采样 token（或全接受情况下保存的 bonus）及 native generation lease。实际 EOS 可以早于预算，仍等待 final release 才输出。

```python
# 应用拥有 Turn/VAD 调度；这里只示意边沿，不自动监听每次 ASR 文本变化。
prepared = None
# 每次 Turn incomplete -> complete 边沿才调用；同一模型一次只运行一项。
prepared = model.prepare_candidate(latest_asr, prepared, history=session)
# ASR delta 不自动重算。下一次新的 complete 边沿可显式 prepare 更新。
# 最终 Turn+VAD 确认时，只做CPU input/version/lease检查。
if not model.prepared_matches(prepared, final_asr, history=session):
    prepared = model.prepare_candidate(final_asr, prepared, history=session)
with model.resume_prepared(prepared, max_new_tokens=256) as stream:
    for chunk in stream:
        if chunk.text:
            tts_send_text(chunk.text)
final = stream.result
```

`resume_prepared` 首先释放已准备文本（增量 UTF-8，半字符保留），直接在同一 active KV 上续写，**不重新 prefill、不重新 verify**；`max_new_tokens` 计入已准备 token。prepared EOS 只输出一次终止。`prepared_matches` 仅CPU精确文本/session/version/lease检查，不调模型；文本不完全相同即返回 False，调用方可显式 prepare 一次，不追赶每次 ASR。普通请求、其他 preparation、verify、resume/discard 都会更新租约；旧 handle 不能恢复错误 KV。reset/提交历史 version 改变也拒绝。`discard_prepared(handle)` 显式丢弃当前租约，无后台任务。

只有一份 active KV，没有每会话 snapshot；其他会话请求会使旧 prepared handle 过期，原始 candidate IDs 仍可用于重新 prepare。API 同步串行并支持 `cancel_event`；调用方负责最多一个执行中任务/一个最新 pending 输入，supersede 时取消旧 prepare、等返回后再启动最新一次。这里没有隐式调度/后台追赶/Turn/VAD 集成。提前关闭 resume 不提交；仅完整消费 delivered EOS 且 commit=True 最终提交。

`tools/test_predgen_prepare_resume.py` 在 `QWEN_MAX_DRAFT_TOKENS=8` 下覆盖暂停8、无候选/旧候选、P1->P2->P3、无重算 final resume、EOS/全接受 bonus/半UTF8、lease/session/reset、取消/close/恢复。SM89 小样例 prepare约48ms、resume首块约0.62ms（非端到端语音延迟）。all-accepted batch 路径与普通 single-token decode 可能因 FP16 数值/tie导致后续贪心文本不同；与相同受约束 batched verify reference 逐文本一致，不能承诺任意输入对所有执行模式 bit-exact。

原 engine 的 `last_token_ids/logits` 只支持一个位置，不能仅靠 Python 实现真正批量验证。新增构建路径不覆盖它：

使用上面的独立构建命令。新 ONNX 只将既有 `GatherND` 选择维改为动态，AR decode 继续使用 CUDA Graph，mmap embedding 不变。暂存 ONNX 的大型权重是硬链接，禁止就地编辑。

```python
with EdgeLLM() as model:
    session = model.new_session()
    draft = model.draft('你今天', history=session, max_draft_tokens=100)
    result = model.verify_draft('你今天的直播', draft, history=session,
        accept_top_k=3, max_new_tokens=256, commit=False)
    # 真正链式更新：直接使用 P2 返回响应的前至多100个原始 IDs，不另起独立 draft。
    # 只有调用方确认这是最终文本后才接入 TTS；中间阶段仍用上面的 commit=False。
    with model.stream_verify_draft('你今天的直播怎么样', result.next_candidate,
            history=session, accept_top_k=3, max_new_tokens=256) as stream:
        for chunk in stream:
            if chunk.text:
                tts_send_text(chunk.text)  # 示例：由调用方提供；本项目未连接真实 TTS。
    final = stream.result  # 每次调用独立结果，可取 next_candidate / ranks / cache metrics。
```

`draft` 不提交历史；不可变 candidate 持有原始 full-vocabulary IDs 和 session version。reset/已提交新轮会使旧 candidate 失效，跨 session/model 拒绝。`verify_draft` 先按**最新 prompt** token 与实际已写 active KV 取最长完全相同前缀（可覆盖 persona/history/稳定 ASR），逻辑截断并仅 causal prefill `最新后缀 + candidate`；单次 engine 执行选取 `prompt[-1]` 至最后 candidate 的 logits，只接受连续 Top3/5 前缀；拒绝位置恢复 target greedy AR。LCP 不跨入 candidate 区域，至少保留 prompt 最后一个位置和两个 prefill 后缀 token；旧 prompt 的 candidate KV 从不复用。原始 candidate IDs 独立保留，新计算 KV 保留接受前缀，逻辑回滚拒绝后尾部，再由 AR 原位覆盖。不做完整响应字符串比较。结果 `next_candidate` 是当前更新响应前至多100个原始 IDs（EOS 若存在则在末尾），取消时为 None，可直接传给下一 ASR 阶段。

当前续写明确限定 temperature=1/top_p=1/top_k=1（greedy）；Top3/5 接受是启发式，**不是保持精确采样分布的 speculative sampling**。输入/输出/KV 预算、1–100 candidate、目标 reduced/full ID、EOS 最末位置均校验。支持 `cancel_event`，GPU prefill 不可中途抢占，prefill 后和每次 AR 间观察取消；取消不提交。只有 `commit=True` 且 EOS 完成才提交最新文本与最终输出。结果提供 `accepted_ids/text`、`output_ids/text`、逐位置 `ranks`、`top_ids`、诊断 logits、实际 `written_kv`、分阶段秒数和 `cancelled`。底层 forced-prefix/sequential 参数仅为诊断 oracle，不用于公共 API。

`stream_verify_draft` 在 native 验证结束后先发出接受前缀，再逐步输出真实 AR 续写，复用普通流式的 typed `StreamChunk` / 有界队列及同一个增量 UTF-8 decoder。跨 accepted/rejected 边界的半个 UTF-8 字符保留到后续 token，首块可能少于 accepted_text，拒绝的 token 永不发送，EOS 不产生文本且 terminal 只发一次。迭代器整个生命周期持 session/model 锁；提前退出必须使用 `with` 或 `close()`，取消会唤醒队列阻塞 producer 并 join worker，不提交历史。只有消费完 delivered EOS 后才按 commit=True 提交；长度终止不提交，但完整消费后仍可用 `stream.result.next_candidate` 继续下一阶段。`.result` 是每调用结果，不使用共享 last-result 状态。

`tools/test_predgen_stream.py` 实测接受首块在 native 续写完成前可见，Top3/5 与同步逐 ID/文本一致，真正目标生成的半 UTF-8 字符（龘）跨边界无替换/重复、零接受/全接受 EOS、提前关闭/取消和恢复均测试。首块延迟不是包含 ASR/VAD/TTS 的端到端延迟。

`tools/test_predgen_native.py` 在 SM89 实测单次批量 logits 与真正逐 token teacher-forced decode 的 Top1/ranks 一致，并对新 forced accepted-prefix KV 续写逐 ID 比较，另测 EOS/全接受、session、取消、预算。`tools/test_predgen_prefix.py` 测试返回响应 IDs 的真正三阶段链式更新、ASR 增长/替换/回撤、缓存与无复用 fresh 参考的逐位置 logits/ranks/Top1 和续写 IDs、跨会话及异常/取消恢复。脚本目前以 `build/predgen/engine-sm89` 为验证资产路径。2335-token persona 实测 P2/P3 分别复用2339/2341、计算15/14 token（含8候选），验证阶段约16.4ms；这是少量 SM89 运行的诊断，不能当作真实服务吞吐。结果 `reused_input_tokens + computed_input_tokens == prompt_tokens + verified_positions`；未连接 Turn/VAD/WebSocket，不代表端到端语音延迟改进。

## 临时 append-branch 语气决策（离线实验）

```python
# 必须先决策，再 prepare；不要在已经准备好后分类并继续使用旧 lease。
tone = model.decide_tone(latest_asr, history=session)
prepared = model.prepare_candidate(latest_asr, history=session)
with model.resume_prepared(prepared, max_new_tokens=256) as stream:
    for chunk in stream:
        pass  # 本实验不接 Turn/VAD/WS/TTS
```

`decide_tone(text, history=session/False, diagnostic_full_logits=False, cancel_event=None)` 保留原 persona/history/current-user，再加**独立 user 消息**，使用 AnyJev `readout.py` 的 `State:\n{text}\n\nQuestion: ...\nOptions:\nA. ...\nB. ...\nC. ...\nAnswer with the letter only.` 原始 choice 排版。语义固定 A=happy、B=calm、C=gentle；问题和三个中文选项见 `edge_llm.py::_tone_requests`。不替换 system、不伪造原问题的 assistant 答复、不增加 assistant prefill。原生 tokenizer 模板支持连续两个 user，原问题文本不是与决策问题拼在同一消息。该分支不是独立 AnyJev 默认 system 实验，人设/历史仍可能影响语义。

原生 `score_choices_branch(branch, base, choices, diagnostic_full_logits=False)` 验证 A/B/C 在实际回答位置恰为单 token，检查 reduced vocab 映射，仅一次最后位置 prefill、不采样。与当前**实际写入** KV 的完整 token metadata 取 LCP，只算后缀；结束按 branch/base 原生模板 token 的精确 LCP 逻辑回滚，无 snapshot/额外完整 KV。正式 prepare 原位覆盖尾部，当前模板仅补2 tokens。分支必定更新 active lease，旧 prepared 不可恢复；回滚只保证输入前缀，不保存旧暂停状态。原 `score_choices` 保留冷 prefill/清空 metadata 行为。

返回 `label/tone`、原始 `raw_logits`、A/B/C 相对 softmax（**非校准概率**）、同一次 logits 的 `full_output_vocab_probabilities` / `label_mass` / `full_output_vocab_ranks`、复用/计算/回滚 token 数、同步 native 和 wrapper wall 时间及 `native` 诊断对象。全词表分母是模型实际 **35749 reduced output vocab**，不是原始151936维模型；分支默认复制这一行到 CPU 计算质量/ranks，不调用第二次 forward。`diagnostic_full_logits=True` 另保留该行。取消仅在同步单 forward 前后检查，不能抢占正在运行的 GPU kernel；前取消不破坏已有 lease，执行中取消/原生异常清空 metadata，不提交历史。分支预算不足拒绝，不暗中改变正式历史裁剪。与后续 prepare 使用相同输出预算时才保证选到相同的历史窗口；当前决策按8-token prepare预算选择历史。

`tools/test_tone_branch.py` 默认用已有 `build/predgen/engine-sm89` 完成 prepare/resume 对比，输出 `build/tone_branch_results.json` 和调用者重定向的日志。实际2335-token persona、真实上一轮回复+当前问题、修改/回撤、旧 lease、取消/异常、冷 oracle、20条语义/格式样例均覆盖。单位置普通 engine 也支持 decide+generate；无需重建 engine，仅重建 owned runtime，沿用 `build_runtime.sh`，未修改共享 SDK/plugin。

2026-12-22 RTX4090/CUDA12.2 实测，7次/组，排除加载，计时为**同步主机 wall，不是 kernel time，也不是语音端到端**：

| 同一 warm 场景 | decide p50/p95 ms | prepare p50/p95 ms | decide+prepare p50/p95 ms |
| --- | --- | --- | --- |
| 无决策 | 0 / 0 | 48.65 / 50.53 | 48.70 / 50.70 |
| 原短分类，覆盖 active KV | 15.12 / 24.03 | 117.23 / 118.94 | 132.40 / 143.29 |
| append 分支+回滚 | 32.76 / 36.40 | 48.24 / 48.28 | 81.05 / 84.71 |

该场景分支复用2378/计算124，回滚2378；prepare复用2378/计算2；原短分类计算163、之后prepare计算2380。分支额外总耗时中位数约32.34ms，相对短分类恢复路径节省51.35ms；不表示分类本身比短提示更快。resume计算0，三组最终greedy回复逐ID一致，且与普通generate一致。`cudaMemGetInfo` warm前后额外已用GPU内存 **0 bytes**，额外snapshot **0 bytes**；不等于运行时零scratch峰值。没有Jetson延迟/显存结论。

**尚未解决**：FP16不同prefill分块的冷/热logits不bit-exact，此场景全词表最大差0.3046875，A/B/C ranks均为3/1/2、argmax一致；测试明确使用0.5绝对标签logit容差，不宣称数值全等。20条样例标签总质量最小约0.99994、top1均为A/B/C，解决不了语义偏B：明确喜讯仍选B，反讽被裁员选B，引用“我很难过”翻译选C。未做标注准确率评估，不应把高标签质量/softmax当作分类准确度。此处保留原始问题，不用校准、额外权重或第二模型掩盖问题。

## 首次构建（Jetson Orin）

先把仓库和完整模型目录放到 Jetson；`git pull` 不会下载模型权重。安装好 CUDA、TensorRT、CMake、C++ 编译器及与运行 Python ABI 匹配的 pybind11，并准备外部 SDK checkout（来源和精确 commit 见上级 `provenance.json`）。

```bash
cd /path/to/jetson_qwen_test
conda activate cosyvoice  # 若使用该环境
bash qwen/build_runtime.sh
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
- Qwen C++/CUDA runtime 或 Python ABI 改动：重新运行 `qwen/build_runtime.sh`。
- ONNX、模型权重或 engine 参数改动：重新运行 `qwen/build_engine.sh --overwrite`。

RTX 4090/x86 验证不代表 Jetson 构建或运行已验证；engine 必须在目标 Jetson 上生成。Qwen 与 CosyVoice 同时运行时，需监控 Jetson 共享内存和 swap。
