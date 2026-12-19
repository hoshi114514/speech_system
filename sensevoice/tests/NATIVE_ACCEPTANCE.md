# Chunk 接入验收清单

本轮范围：上游降噪之后的16kHz mono PCM16 samples → C++ chunk API → 能量端点 → 前端 → TensorRT → CTC/查表 → 每段最终文本。不连接麦克风、不安装采集驱动、不重建模型。

验收时应分别记录，不混淆：

1. **离线模型一致性**：固定dev100每条整段输入，对照已验证TensorRT Python输出，检查token序列差异、CER和有限值。
2. **chunk划分无关性**：同一PCM以320/1600/5120 samples喂入，分段起止sample、token、text一致。
3. **文件与上游接口一致性**：同一WAV解码PCM后用stdin/直接AcceptChunk送入，结果一致；不是每次chunk独立识别。
4. **EOS**：尾段没有足够尾静音时Finish仍输出；重复Finish行为须明确。
5. **静音**：不输出虚假语音结果；缓冲受限。
6. **最大段长**：28秒强制切分，实际前端帧T不超过engine profile480，连续长音频无无界累积。
7. **错误边界**：拒绝非16k mono PCM16 WAV、奇数raw字节、非法chunk或异常frontend配置，错误写stderr并非成功JSON。
8. **依赖**：加载engine前先加载匹配插件，缺插件明确失败；运行时无Python/SentencePiece C++依赖。

文件按块尽快喂入只是流接口正确性测试，不代表实际时间节奏下的低延迟/吞吐或Jetson已验收。能量端点分段后的CER也不等同于离线逐句CER。
