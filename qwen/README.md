# Qwen2.5-3B：Jetson Orin 编译与推理

面向在 Jetson Orin Nano Super 上部署本项目的开发者。以下命令在 **Jetson 本机**执行，工作站生成的 RTX4090 engine / x86 动态库不能直接使用。

模型配置：AWQ W4A16 主体、FP16 LM head、35749 输出词表；输入 embedding 保持完整词表并通过 CPU mmap 查表。默认开启 CUDA Graph，默认使用本目录 `persona.md` 作为 system prompt。

## 1. 目录与传输内容

```text
speech_system/
├── qwen/                         # Git 管理：应用自有runtime、脚本、人设、SDK来源
│   ├── provenance/sdk_source.json
│   ├── runtime/
│   ├── provenance/owned_runtime_validation.json
│   └── ...
└── models/qwen/llm/               # 单独传输，不进Git
    ├── model.onnx
    ├── model.onnx.data
    ├── embedding.safetensors
    ├── external_int4_ffn_weights.safetensors
    ├── external_lm_head_weight.safetensors
    ├── vocab_map.safetensors
    ├── config.json
    └── tokenizer及chat template等文件
```

先在 Jetson clone / pull 代码仓库，再把服务器上的 `/home/liuheng/speech_system/models/qwen/llm/` **整个目录**复制到 Jetson 对应位置。模型不在 Git 中，只有 git pull 不会得到模型。不要只复制 `.onnx`。

下文假设仓库位于 `/home/jetson/liuheng/speech_system`；不同位置请修改：

```bash
export SPEECH_ROOT=/home/jetson/liuheng/speech_system
export QWEN_APP="$SPEECH_ROOT/qwen"
cd "$QWEN_APP"
```

## 2. 确认 Jetson 依赖

需要：Jetson aarch64、CUDA Toolkit/nvcc、TensorRT开发头文件及 ONNX parser 库、CMake、C++编译器、Python >=3.10 对应开发头文件与 pybind11。

```bash
uname -m
/usr/local/cuda/bin/nvcc --version
readlink -f /usr/lib/aarch64-linux-gnu/libnvinfer.so
readlink -f /usr/lib/aarch64-linux-gnu/libnvinfer.so.10
grep -E '^#define NV_TENSORRT_(MAJOR|MINOR|PATCH|BUILD)' \
  /usr/include/aarch64-linux-gnu/NvInferVersion.h
ls /usr/include/aarch64-linux-gnu/NvOnnxParser.h
readlink -f /usr/lib/aarch64-linux-gnu/libnvonnxparser.so
```

如果同时存在 TensorRT 10.3 / 10.7，确认默认链接库与头文件匹配，不要直接删除库或随意修改系统软链接。工作站验证使用 TensorRT10.3，不能据此保证其他版本或 ARM 平台兼容。

选择已有环境，不需要重装 PyTorch / TTS：

```bash
conda activate cosyvoice
export PYTHON="$(command -v python)"
export TRT_PACKAGE_DIR=/usr
export CUDA_DIR=/usr/local/cuda

# 如环境没有 pybind11，再安装；WebSocket需要 websockets。
"$PYTHON" -m pip install 'pybind11==2.13.6' -r requirements-ws.txt
"$PYTHON" -m pybind11 --cmakedir
```

若系统已有 pybind11 CMake package，可设置 `pybind11_DIR` 代替安装 Python 包。绑定必须使用与运行时相同的 Python ABI；不要拷贝服务器的 Python3.12 `.so` 到 Jetson Python3.10。

## 3. 在仓库外准备匹配的 Edge-LLM SDK

**Git仓库不含完整SDK快照。** 精确来源见 `provenance/sdk_source.json`。当前默认使用应用自有 `_qwen_runtime`，复用成熟推理循环，仅在应用层维护mmap/队列/生命周期；共享SDK无需Qwen修改。旧 `_edgellm_runtime` 仍可通过 `QWEN_RUNTIME_BACKEND=legacy` 回退。

推荐新建独立 checkout，避免破坏现有 CosyVoice SDK。以下路径必须尚不存在：

```bash
export EDGELLM_SDK_DIR=/home/jetson/liuheng/TensorRT-Edge-LLM-qwen

git clone https://github.com/suharvest/TensorRT-Edge-LLM.git "$EDGELLM_SDK_DIR"
git -C "$EDGELLM_SDK_DIR" checkout 873ca223a844509f93ec081095d98db2de57c470
git -C "$EDGELLM_SDK_DIR" submodule update --init --recursive

export QWEN_SDK_DIR="$EDGELLM_SDK_DIR"
```

**不要应用 sdk_dirty.patch 或 sdk_extra**：它们仅保留历史legacy用途，当前owned runtime不需要。离线设备可传输相同commit及子模块源码。不要修改CosyVoice共用SDK。

源码和补丁按各文件许可证使用；不要默认将完整SDK公开再分发。

## 4. 让构建脚本找到独立模型

当前 `build_engine.sh` 从 `qwen/model/onnx/llm` 读取 ONNX，而模型实际位于 `models/qwen/llm`。首次创建一个目录软链接，不复制2GB权重：

```bash
test -f "$SPEECH_ROOT/models/qwen/llm/model.onnx"
mkdir -p "$QWEN_APP/model/onnx"
ln -s "$SPEECH_ROOT/models/qwen/llm" "$QWEN_APP/model/onnx/llm"
```

若链接/目录已存在，不要重复执行 `ln`；先执行 `ls -ld "$QWEN_APP/model/onnx/llm"` 检查现有内容，不要直接删除。模型和这个本地入口不会进 Git。

## 5. 配置环境并编译 runtime

在同一个终端中：

```bash
cd "$QWEN_APP"
export EDGELLM_BUILD_DIR="$QWEN_APP/build/orin"
export EDGELLM_MODEL_DIR="$QWEN_APP/engines/orin"

"$PYTHON" tools/verify_package.py
export QWEN_SDK_DIR="$EDGELLM_SDK_DIR"
QWEN_CUDA_ARCH=87 JOBS=2 bash ./build_owned_runtime.sh
```

这一步编译 **llm_build、Edge-LLM插件、Python原生绑定**，不是重新量化。构建默认 SM87，owned binding输出到 `build/qwen-owned/`，pristine SDK plugin/builder输出到 `build/pristine-libs/`。Orin Nano建议先用2个编译任务；内存紧张时用1个。

`verify_package.py` 校验发布清单中的代码和来源记录，不校验单独传输的模型。若你主动修改已纳入清单的人设/代码，SHA256报错是预期的；应先核对差异并由源码维护端更新清单，不要随意忽略未知变化。

## 6. 构建 Orin 模型 engine

```bash
bash ./build_engine.sh
```

本步骤读取 ONNX 和外置权重，生成目标设备的 `engines/orin/llm.engine`，并准备运行资源。配置：batch1、最大输入3072 token、KV容量4096 token。

- 仅在首次部署或模型/构建参数变化时需要执行。
- 不重新做AWQ量化，不需要原始Hugging Face模型。
- engine目录已存在时脚本拒绝覆盖。确实要重建可用 `bash ./build_engine.sh --overwrite`，先重命名备份旧目录；备份也占磁盘空间。
- 构建峰值可能高于推理内存，尚不能保证所有 JetPack/TRT组合或6GB预算成功；失败保留日志排查。

## 7. 直接推理

```bash
bash ./run_chat.sh --max-new-tokens 64 '塔菲你好'
# 交互模式，加载一次后反复输入
bash ./run_chat.sh
```

检查启动日志有 `CPU mmap FP16 input embedding`，确认不是整表GPU加载。Graph默认开启。

Python调用（脚本放在qwen目录）：

```bash
source ./env.sh
"$PYTHON" your_script.py
```

```python
from edge_llm import EdgeLLM

with EdgeLLM() as model:
    text = model.generate('塔菲你好', max_new_tokens=64)
    print(text)
    # 保留同一个对象继续generate，不要每轮重新加载。
```

默认每轮只有 persona＋当前问题，无隐式聊天历史；人设在创建对象时读取，修改后重新创建对象即可，不用重建engine。同进程Qwen＋CosyVoice线程队列直连目前未交付，以下是已实现的WebSocket桥接模式。

## 8. WebSocket流式对接CosyVoice

先启动已有CosyVoice双流服务，使其监听 `ws://127.0.0.1:8767/tts`。再启动Qwen：

```bash
cd "$QWEN_APP"
bash ./run_ws.sh --port 8768 --tts-url ws://127.0.0.1:8767/tts
```

Qwen监听 `ws://127.0.0.1:8768/chat`，模型常驻。另一个终端：

```bash
conda activate cosyvoice
cd /home/jetson/liuheng/speech_system/qwen
python example_ws_client.py '塔菲，今天有点累。' \
  --url ws://127.0.0.1:8768/chat --timings --pcm response.pcm
```

客户端在Jetson且有扬声器时追加 `--play`；需要 `aplay`（系统包alsa-utils），可用 `--audio-device plughw:1,0` 选择实际设备。远程SSH执行会在远端播放，不会自动从本地电脑出声。

应用连接Qwen后发送：

```json
{"op":"start","request_id":"chat-001","text":"你好","max_new_tokens":128}
```

Qwen先向TTS发送start并等待ready，原生生成过程中持续发送text_delta，正常EOS发送text_end。客户端继续读音频JSON元信息及随后的二进制PCM，直到done。音频格式以元信息为准，当前为24kHz单声道pcm_s16le。长度截断/失败不冒充正常EOS；取消发送 `{"op":"cancel"}`。一次只处理一轮请求，忙时返回busy。

注意：127.0.0.1只代表当前机器。若两个服务不在同一机器，需配置正确地址及安全访问方式；默认绑定loopback，不直接暴露公网。

时间日志默认写 `logs/request_timings.jsonl`，含请求ID、文本生成/发送与音频接收的系统时间及单调时钟耗时。跨机器对日志前需要时钟同步；日志包含生成文本，应按隐私数据保管。

## 9. 以后每次启动

环境变量不会自动跨终端保留。可在仓库外建立本机专用环境脚本，内容例如：

```bash
# 先 conda activate cosyvoice，再 source 此文件
export PYTHON="$(command -v python)"
export TRT_PACKAGE_DIR=/usr
export CUDA_DIR=/usr/local/cuda
export EDGELLM_SDK_DIR=/home/jetson/liuheng/TensorRT-Edge-LLM-qwen
export QWEN_SDK_DIR="$EDGELLM_SDK_DIR"
export QWEN_RUNTIME_BACKEND=owned
export EDGELLM_MODEL_DIR=/home/jetson/liuheng/speech_system/qwen/engines/orin
```

不要在打开终端时固定到base Python后再切换conda，否则可能加载错ABI。直接调用/服务启动脚本均需继承正确环境。

## 10. 更新时需要重跑什么

| 更新内容 | 操作 |
|---|---|
| 仅Python/WebSocket/日志代码 | git pull后重启服务 |
| persona.md | 重建模型对象或重启服务 |
| SDK C++/CUDA/绑定或Python版本 | 核对pristine SDK版本后重新build_owned_runtime |
| 模型、输出词表、最大输入/KV配置 | 更新模型并重新build_engine |
| 普通服务重启 | 不用重新编译或构建engine |

不要在同一设备同时启动多套入口，各自加载重复模型。LLM与TTS同时运行需用 `tegrastats --interval 1000` 观察整机共享RAM、swap和延迟；服务器显存统计不能直接代替Jetson内存预算。

## 验证范围

已在RTX4090验证量化、导出、engine构建、mmap、Python多次调用、原生流式桥接及真实TTS链路日志。本文编译命令基于实际脚本；当前维护端无法据此保证你的Jetson已通过同一版本完整编译及推理，请以板端日志为准。公开仓库只包含代码/人设/必要补丁，不包含模型、SDK快照、桌面二进制或详细实验记录。


### 应用自有runtime验证范围

RTX4090/CUDA12.2/TensorRT10.3/Python3.12上，SDK源码和kernel/plugin均由精确base commit本地archive编译，无Qwen SDK patch。legacy runner缺少external AWQ绑定，故复用新EngineExecutor及成熟LLMInferenceRuntime，而非重写循环；不依赖CosyVoice inspector header修改。默认Graph启用，原tokenizer/template/persona和reduced vocab remap保留。

`tools/test_owned_runtime.py --model /path/to/engine --output /tmp/result.json`验证top_k1三提示两轮、单次加载、真实增量UTF8、取消/慢消费者关闭后复用、非法/超长输入；与legacy独立进程回复相同。`test_ws_bridge.py`真实GPU+mock TTS通过，不访问真实CosyVoice。mmap独立进程实测减少622854144 bytes GPU分配，非Jetson保证。未逐元素比较完整logits，未宣称随机质量一致。详见provenance/owned_runtime_validation.json。**尚未验证ARM/Jetson或真实TTS合成。**
