# 可修订 partial/final 协议（接入约定）

采用 streaming-sensevoice 的累计上下文重算策略，不使用encoder KV cache，不冻结旧token；每次partial是该语音段当前完整假设。

## 调用方处理

以 `(stream_instance, segment)` 标识同一语音段：

- `revision` 递增，用于丢弃异步传递的旧版本；它不是文本增量长度。
- `is_final=false`：用本次 `text` 替换该段旧假设，允许删除、换字、变短、空文本。
- `is_final=true`：确认本段最终结果；同段恰好一次final，之后不再发该段事件。
- **禁止把每次partial的全文直接append到历史。** LLM投机分支绑定segment/revision，新revision按实际token公共前缀更新缓存，不能假装旧草稿已看过新输入。
- ASR final只是端点分段结果，**不等同于Smart Turn确认用户轮次结束**。系统应区分语音段和对话轮次；本模块不调用LLM/TTS，也不执行外部动作。

默认final-only兼容模式不执行周期重算；partial模式额外消耗前端与GPU计算，需在Jetson与其他模块并发时测吞吐。

## 调度与前端

建议默认每240ms新增音频检查一次，调度基于内部固定分析帧，不依赖上游chunk大小。当前句段保留完整上下文，最大28秒强切避免超出T480 profile。partial只使用已具备右上下文的稳定LFR特征；final按既有离线规则补齐尾部。

重复识别前缀不意味着前缀字词稳定。窗口/段长强切会丢跨段上下文，属于当前离线encoder部署的边界，不宣称原生流式等价。

## 测试要求

- partial事件确实在final前产生，revision严格递增。
- chunk320/1600/5120的相同PCM产生相同事件序列（忽略耗时/id）。
- partial模式的final与final-only输出token/text/边界一致。
- 静音不产生语音事件；尾段Finish仅产生一次final，重复Finish不重复输出。
- 模型及engine不变，GPU argmax保持有效帧finite检查和tie规则。

本文为协议约定；实际已完成的运行验收以 `reports/native_partials_*/summary.json` 和NATIVE_STREAMING.md为准。
