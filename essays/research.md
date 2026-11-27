# DuplexDraw 流式语音、语义触发与全双工调度研究记录

**研究日期：** 2026-11-27  
**对应系统：** DuplexDraw 2.4.0  
**输入资料：** `essays/duplex_draw.md` 的“流式语音识别与实时交互状态”和“语义触发、推测执行与全双工调度”部分  
**研究范围：** X2Streaming-ASR、X2-Turn、SoulX-Duplug、LTS-VoiceAgent、Voice-Light、Stream RAG 和工具意图稳定化

## 1. 结论

三项研究解决的是不同问题，不能作为同一种 ASR 替换件：

| 项目 | 核心输出 | 对 DuplexDraw 的价值 | 当前建议 |
|---|---|---|---|
| X2Streaming-ASR | 不回滚的 append-only 文本提交 | 将“显示文字”和“可驱动生图的稳定文字”统一成 hard commit | 借鉴事件协议；资源允许时作为可选 ASR 服务评测 |
| X2-Turn | ASR 文本 + 帧同步 turn state | 区分说话、未完整、回声式附和、结束和不确定 | 借鉴统一状态接口；4B 模型应独立进程/GPU |
| SoulX-Duplug | 内部联合预测文本与 `complete/incomplete/backchannel/idle` | 比纯 VAD 更好地区分“停顿”和“语义结束” | 适合作为可选语义门控器，但接入前需让服务暴露未折叠的内部状态 |

当前系统不应立即删除 Paraformer 的“流式首遍 + 离线二遍”链路。更稳妥的无训练集成顺序是：

1. 保留现有 Paraformer、VAD、ASR revision 和 SemanticLedger；
2. 先统一 `stable_text` 与 `turn_state` 事件接口；
3. 把 SoulX-Duplug 或 X2-Turn 作为独立可选服务，只影响候选提交时机；
4. 服务失败或超时时继续使用当前确定性规则；
5. 有独立大显存 GPU 后，再用回放集比较 X2Streaming-ASR 与 Paraformer 两遍链路。

## 2. 保存的资料

### 2.1 截图

截图均从论文 PDF 裁剪，保留论文原始图注，仅用于本项目研究记录。

| 文件 | 来源 | 说明 |
|---|---|---|
| `screenshoot/01_x2streaming_listen_emit_architecture.png` | X2Streaming-ASR Fig. 1 | 80 ms 音频 token 上的 Listen/Emit 状态机 |
| `screenshoot/02_x2streaming_accuracy_latency_tradeoff.png` | X2Streaming-ASR Fig. 2 | 提交等待时间与 CER 的权衡 |
| `screenshoot/03_x2turn_dual_head_architecture.png` | X2-Turn Fig. 1 | 共享音频编码器上的 ASR/turn-state 双头 |
| `screenshoot/04_soulx_duplug_architecture.png` | SoulX-Duplug Fig. 4 | 音频、文本、状态 token 交错预测架构 |
| `screenshoot/05_soulx_state_timeline.png` | SoulX-Duplug Fig. 5 | idle/non-idle/complete/incomplete/backchannel 状态时间线 |

![X2Streaming-ASR Listen/Emit](screenshoot/01_x2streaming_listen_emit_architecture.png)

![X2Streaming-ASR accuracy-latency](screenshoot/02_x2streaming_accuracy_latency_tradeoff.png)

![X2-Turn dual head](screenshoot/03_x2turn_dual_head_architecture.png)

![SoulX-Duplug architecture](screenshoot/04_soulx_duplug_architecture.png)

![SoulX-Duplug state timeline](screenshoot/05_soulx_state_timeline.png)

### 2.2 代码快照

`essays/code/` 保存三个官方仓库在 2026-11-27 的源码快照。已排除 `.git` 和大型 MP4 演示，保留 README、LICENSE/NOTICE、源码、测试和配置。

| 目录 | Commit | 许可证 |
|---|---|---|
| `code/X2Streaming-ASR/` | `8d671e91352830736043a16d55a006cef8808da0` | Apache-2.0；模型另见 `MODEL_LICENSE.md` |
| `code/X2-Turn/` | `67ec3fe49f1977ee3129f7eaed603c04d8ed23c5` | Apache-2.0 |
| `code/SoulX-Duplug/` | `a0b9063843df69619b087b95b74597b2176910b8` | Apache-2.0 |

这些目录不是当前生产依赖，DuplexDraw 不会自动 import 它们。需要试验时必须创建独立 Conda 环境，不要把三套仓库的依赖直接安装进现有 `duplexdraw` 环境。

## 3. X2Streaming-ASR

### 3.1 论文机制

论文：[arXiv:2609.08672](https://arxiv.org/abs/2609.08672)  
官方仓库：[X-Square-Robot/X2Streaming-ASR](https://github.com/X-Square-Robot/X2Streaming-ASR)

模型把流式识别拆成两个问题：

- **When to Commit**：每个约 80 ms 音频 token 判断 Wait 或 Emit；
- **What to Commit**：进入 Emit 后生成本段文本直到 EOS，再返回 Listen。

已输出内容是 hard commit，不再回滚。因此下游可以直接用 emit delta 驱动工具或场景候选，不必猜测累计假设是否稳定。论文的关键提醒是：在声学边界立即提交虽然延迟最低，但可能显著增加同音词错误；固定等待又会给所有词增加相同延迟。自适应 Wait/Emit 在二者之间做逐位置决策。

### 3.2 值得阅读的代码

- `code/X2Streaming-ASR/vllm_realtime/session.py`
  - `RealtimeSession._state_machine()`：Listen/Decode 状态机；
  - `_decode_to_eos()`：一次完整 emit block；
  - `_emit()`：把 emit delta 追加到最终文本并调用 `on_delta`；
  - `FrameRecord`：音频帧和其后 commit 的持久历史。
- `code/X2Streaming-ASR/data_pipeline/join_emit.py`
  - 合并多个 emit 文本，处理中文、英文空格和重叠边界。
- `code/X2Streaming-ASR/demo/engine_adaptive.py`
  - 实时 adaptive pass 与停止后的 offline pass；
  - 记录 emit frame、时间和 GPU 推理时间。
- `code/X2Streaming-ASR/configs/infer.yaml`
  - 流式/offline 模式和 listen chunk 配置。

### 3.3 上游运行方式

以下命令只在独立环境中运行：

```bash
cd /home/yaningtian/duplexdraw/duplexdraw-starter/essays/code/X2Streaming-ASR
conda create -n x2streamingasr python=3.11 -y
conda activate x2streamingasr
pip install -r requirements.txt

huggingface-cli download x-square-robot/X2Streaming-ASR-4B-1009 \
  --local-dir /disk/yaningtian/models/X2Streaming-ASR-4B-1009
export MODEL_PATH=/disk/yaningtian/models/X2Streaming-ASR-4B-1009

# 具体参数以保存的 README_zh.md 为准
python infer.py --config configs/infer.yaml --model_path "$MODEL_PATH"
```

vLLM 服务还需要 `requirements-vllm.txt`、模型文本部分导出和 `vllm_realtime/serve.sh`。上游说明显示该路径显存需求远高于当前 CPU Paraformer，不适合与 FLUX.2 无评估地放在同一 GPU。

### 3.4 在 DuplexDraw 中如何借鉴

不加载模型也可先采用其事件语义：

```json
{
  "segment_id": "...",
  "sequence": 12,
  "kind": "stable_delta",
  "text": "天空中飞着几只白鸽",
  "committed": true,
  "audio_end_ms": 2480
}
```

`stable_delta` 只能追加，直接进入候选语义；当前 Paraformer 的非 final 结果仍标为 hypothesis，离线二遍结果继续允许用更高 revision 修订事务。这样不会为了模仿 append-only 而丢掉现有二遍纠错能力。

## 4. X2-Turn

### 4.1 论文机制

论文：[arXiv:2608.10878](https://arxiv.org/abs/2608.10878)  
官方仓库：[X-Square-Robot/X2-Turn](https://github.com/X-Square-Robot/X2-Turn)

X2-Turn 在共享的因果音频编码器和 LLM 隐状态上并行输出 ASR token 与 turn state。状态预测不反馈到 ASR 解码循环，因此状态错误不会直接破坏后续转写。

论文图中的状态语义是 `idle`、`noidle`、`backchannel`、`incomplete` 和 `complete`。当前代码快照的 demo 暴露六类：

```text
idle / noidle / speaking / turn_end / backchannel / uncertain
```

接入时必须以实际服务事件为准，不要只根据论文名称硬编码。

### 4.2 值得阅读的代码

- `code/X2-Turn/turn-demo/demo_turn/predictions.py`
  - `FramePred`、`StreamUpdate` 和实际六类状态定义；
  - 适合直接参考 DuplexDraw 的适配器数据结构。
- `code/X2-Turn/turn-demo/demo_turn/online.py`
  - `OnlineTurnSession.push_pcm()`；
  - 默认 320 ms 提交一次、20 秒滚动窗口；
  - `finish()` 添加静音，排空延迟 ASR/turn 输出。
- `code/X2-Turn/turn-demo/demo_turn/online_vllm.py`
  - 从 vLLM realtime 接收帧级 `turn.delta`。
- `code/X2-Turn/full-duplex-demo/`
  - 更完整的 turn controller、barge-in 和状态消费示例。

### 4.3 上游运行方式

```bash
cd /home/yaningtian/duplexdraw/duplexdraw-starter/essays/code/X2-Turn
conda env create -f environments/environment-transformers.yml
conda activate x2-turn
python -m pip install -e ./turn-demo

huggingface-cli download x-square-robot/X2-Turn-4B-0812 \
  --local-dir /disk/yaningtian/models/X2-Turn-4B-0812

cd turn-demo
MODEL=/disk/yaningtian/models/X2-Turn-4B-0812 bash run.sh
```

该模型是 4B 级模型。完整 vLLM/full-duplex demo 使用另一套环境和 patched vLLM，具体见保存的 `README_zh.md` 与 `full-duplex-demo/README.md`。

### 4.4 DuplexDraw 状态映射

建议适配器只输出统一状态，不让外部模型直接修改 SceneState：

| X2-Turn demo 状态 | DuplexDraw 行为 |
|---|---|
| `speaking` | 收集 ASR 候选，不提交 |
| `noidle` | 已有语音但意义不足，保持 collecting |
| `uncertain` | 延后 max-wait 提交，等待更多上下文 |
| `backchannel` | 仅记录转写，不创建视觉语义事务 |
| `turn_end` | 调用 `commit_pending("turn_state")` 并启动二遍 ASR |
| `idle` | 不单独代表语义完成；与历史状态和 VAD 联合判断 |

## 5. SoulX-Duplug

### 5.1 论文机制

论文：[arXiv:2603.14877](https://arxiv.org/abs/2603.14877)  
官方仓库：[Soul-AILab/SoulX-Duplug](https://github.com/Soul-AILab/SoulX-Duplug)

SoulX-Duplug 将音频 token、流式 ASR 文本 token 和状态 token 交错建模。它重点解决传统声学 VAD 无法区分“用户停顿但还没说完”和“语义已经完成”的问题。

当前公开 WebSocket 服务只返回：

```text
blank / idle / nonidle / speak
```

内部 token 则包括：

```text
<|user_idle|>
<|user_nonidle|>
<|user_backchannel|>
<|user_complete|>
<|user_incomplete|>
```

需要注意：当前 `service/model.py` 会把内部 `backchannel` 和 `incomplete` 折叠到外部 `idle` 路径；`incomplete` 另外通过 `monitoring_wait_silence` 保存在服务内部。因此仅消费现成 WebSocket 的四类状态，不能直接区分“普通静音”和“语义未完成”。若要让 DuplexDraw 使用这两个细状态，应在独立服务中增加一个兼容字段（例如 `raw_state`），而不是把所有 `idle` 都当作可提交。

论文与源码表明其每 160 ms 处理一块音频，并可结合外部 Paraformer/SenseVoice 做 cascade ASR 修正。这与 DuplexDraw 当前“VAD + Paraformer + 二遍纠错”结构更容易并存。

### 5.2 值得阅读的代码

- `code/SoulX-Duplug/service/model.py`
  - `get_chunk()`：back/current/ahead 音频窗；
  - `process()` / `state_predict()`：流式状态输出；
  - `_asr()`：增量文本和 KV checkpoint 修正；
  - `_state_predict()`：complete 与 incomplete 比较。
- `code/SoulX-Duplug/model/asr.py`
  - Paraformer/SenseVoice cascade ASR 包装。
- `code/SoulX-Duplug/service/session.py`
  - 每个连接隔离模型运行状态。
- `code/SoulX-Duplug/example_client.py`
  - WebSocket 音频分块和状态事件消费。
- `code/SoulX-Duplug/config/config.yaml`
  - chunk、look-back/look-ahead、采样率和阈值配置。

### 5.3 上游运行方式

```bash
cd /home/yaningtian/duplexdraw/duplexdraw-starter/essays/code/SoulX-Duplug
conda create -n soulx-duplug python=3.10 -y
conda activate soulx-duplug
pip install -r requirements.txt

huggingface-cli download Soul-AILab/SoulX-Duplug-0.6B \
  --local-dir pretrained_models

bash run.sh
python example_client.py
```

`example_client.py` 的地址、音频文件和参数应按本机端口调整。不要在现有 DuplexDraw Uvicorn 进程中直接初始化该模型；建议保留它自己的服务，通过本机 WebSocket/HTTP 适配。

### 5.4 DuplexDraw 状态映射

| SoulX 状态 | DuplexDraw 行为 |
|---|---|
| `blank` | 不动作，继续缓存 |
| `idle` | 保持等待；它可能是静音、backchannel 或内部 incomplete，不能视为语义完成 |
| `nonidle` | 标记 speaking，收集候选 |
| `speak` | 提交候选并异步启动离线二遍 ASR |
| 可选扩展 `raw_state=user_incomplete` | 候选保持 wait，禁止 max-wait 生图 |
| 可选扩展 `raw_state=user_backchannel` | 只展示转写，不触发生图 |

## 6. 建议的无训练接入接口

当前系统可新增一个可选适配层，但必须保留确定性降级：

```python
@dataclass(frozen=True)
class SpeechControlEvent:
    segment_id: str
    sequence: int
    transcript_delta: str
    text_stable: bool
    turn_state: str  # speaking/incomplete/complete/backchannel/uncertain/idle
    confidence: float | None
    audio_end_ms: int
    source: str      # paraformer/x2turn/soulx/x2streaming
```

推荐决策规则：

```text
backchannel                → 不创建视觉事务
incomplete / uncertain     → 维持 candidate，禁止 timeout commit
complete / turn_end        → commit candidate + enqueue offline ASR
stable text + complete     → 可立即规划
状态服务超时/断开         → 回退现有 CommitPolicy + VAD
离线二遍发生 revision      → SemanticLedger revoke/replay
```

适配器只决定“何时提交”，不能绕过以下现有保护：

- `stream_epoch` 和连续音频 sequence；
- ASR `segment_id/revision`；
- `SemanticLedger` 的撤销与重放；
- scene revision 和 connection epoch；
- latest-wins 渲染取消；
- 语义队列、转写和账本上限。

## 7. 评测方法

在替换任何生产链路前，使用同一批语音回放比较：

1. 当前 Paraformer 两遍基线；
2. Paraformer + SoulX turn gate；
3. X2-Turn 文本和状态；
4. X2Streaming-ASR hard commit + 当前离线二遍。

至少记录：

- 首个稳定文字延迟；
- final 文本 CER；
- 错误提前提交率；
- 完整语义漏提交率；
- 停顿被误判为结束的比例；
- backchannel 误触发生图次数；
- ASR 修订导致的事务 revoke 次数；
- 从语音内容结束到正确预览/最终图的延迟；
- ASR/turn 服务显存、RTF 和断线降级行为。

建议回放用例：

- “天空中飞着……几只白鸽”；
- “把车改成……红色”；
- “北京街道……路上有老人和小孩”；
- “草地……不对，换成雪地”；
- 纯“嗯”“啊”与自然 backchannel；
- 讲话中插入 300–1200 ms 停顿；
- 图像生成期间继续补充和修正。

## 8. 来源与边界

- X2Streaming-ASR 论文和代码支持 append-only hard commit；这不表示它能判断视觉指令是否完整。
- X2-Turn 和 SoulX-Duplug 判断对话轮次/语义停顿；这不等价于 SceneState 操作参数一定齐全。
- 三个上游仓库均未实现 DuplexDraw 的场景事务、Prompt 编译和图像版本守卫。
- 本次只保存源码和论文截图，没有下载模型权重，也没有把外部代码接入生产应用。
- 代码运行命令来自对应快照的 README；依赖、权重许可和显存需求仍需在独立环境中验证。

官方来源：

- [X2Streaming-ASR paper](https://arxiv.org/abs/2609.08672) / [code](https://github.com/X-Square-Robot/X2Streaming-ASR)
- [X2-Turn paper](https://arxiv.org/abs/2608.10878) / [code](https://github.com/X-Square-Robot/X2-Turn)
- [SoulX-Duplug paper](https://arxiv.org/abs/2603.14877) / [code](https://github.com/Soul-AILab/SoulX-Duplug)

# 第二部分：语义触发、推测执行与全双工调度

## 9. 结论与选型

四项研究的共同方向不是“更早地对每个 ASR partial 生图”，而是把早期计算拆成**可撤销的准备**与**不可撤销的提交**：

| 工作 | 可直接借鉴的机制 | DuplexDraw 中的落点 | 是否需要训练 |
|---|---|---|---|
| LTS-VoiceAgent | 动态语义触发；后台 Thinker 维护状态，前台 Speaker/solver 处理当前输出 | 后台增量解析 `SceneOperation`，只在语义增量值得处理时唤醒规划 | 否；模型本身若复现则另论 |
| Voice-Light | transcript-revision 绑定的私有候选、release gate、失效原因、浏览器播放确认 | 候选场景/候选图先留在私有缓冲区，final 验证后才提交或展示 | 否，可直接借鉴状态机 |
| Stream RAG | fixed-interval 与 model-triggered 两种流式工具调用；查询与后续语音并行 | 将“工具查询”类比为 prompt 规划或预览渲染，但只对稳定场景签名启动 | 否 |
| Tool-intent stabilization | 找到工具查询在流式前缀上不再变化的 stabilization point | 以规范化 `SceneOperation` 签名取代原始文本相似度，连续稳定后推测执行 | 否 |

**建议采用的组合：** 工具意图稳定化作为触发器，LTS 的双通道思路作为调度框架，Voice-Light 的候选生命周期作为正确性边界，Stream RAG 只用于指导“什么时候并行启动昂贵工作”。这套组合不训练新模型，也不替换现有 ASR。

不建议直接照搬 Voice-Light 的完整语音栈，也不建议固定每 200/500 ms 启动一次 FLUX。前者依赖多模型、GPU 和音频播放协议，后者会产生大量过期渲染，反而争抢当前最终图所需的 GPU。

## 10. 保存的论文截图与代码

### 10.1 截图

| 文件 | 来源 | 对本项目的参考点 |
|---|---|---|
| `screenshoot/06_lts_semantic_trigger_orchestrator.png` | LTS-VoiceAgent Fig. 3 | 动态语义触发、双角色流式编排和 Delta-State Table |
| `screenshoot/07_lts_pause_and_repair_cases.png` | LTS-VoiceAgent Fig. 6 | 停顿、改口、上下文约束下的鲁棒增量推理 |
| `screenshoot/08_voice_light_runtime.png` | Voice-Light Fig. 1 | ASR、因果 turn adapter、LLM/tool、TTS、浏览器确认的生产流水线 |
| `screenshoot/09_voice_light_speculative_timeline.png` | Voice-Light Fig. 4 | 用户与助手声音可重叠的实际全双工时间线 |
| `screenshoot/10_stream_rag_architecture.png` | Stream RAG Fig. 2 | 传统“结束后检索”的串行瓶颈 |
| `screenshoot/11_stream_rag_fixed_vs_model_triggered.png` | Stream RAG Fig. 3 | 固定间隔与模型触发的流式查询差异 |
| `screenshoot/12_tool_intent_stabilization.png` | When Does Streaming Tool Use Help? Fig. 3 | 工具延迟、可提前调用比例与潜在隐藏延迟的关系 |

![LTS semantic trigger and orchestrator](screenshoot/06_lts_semantic_trigger_orchestrator.png)

![Voice-Light runtime](screenshoot/08_voice_light_runtime.png)

![Stream RAG fixed interval vs model trigger](screenshoot/11_stream_rag_fixed_vs_model_triggered.png)

![Tool intent stabilization](screenshoot/12_tool_intent_stabilization.png)

### 10.2 官方代码快照

本次只有 Voice-Light 找到了与论文作者和论文页面相互对应的官方仓库，已保存为：

```text
essays/code/Voice-Light/
upstream: https://github.com/BertilBraun/Voice-Light
commit: 40720d64cc6fda26857025e394edc42bc4fe68cb
```

快照排除了 `.git`，未下载模型权重和私有数据。上游仓库在该提交根目录未提供 `LICENSE` 文件，因此不能因为代码公开就推定其可再分发许可证；当前副本仅作项目内部研究参考。

截至研究日期，没有找到 LTS-VoiceAgent、Stream RAG 或 When Does Streaming Tool Use Help? 由论文作者发布且可核验的官方 GitHub 仓库，因此没有保存来源不明的第三方复现。三者的算法说明以论文为准。

## 11. LTS-VoiceAgent：选择性唤醒，而非逐块重算

论文：[arXiv:2601.19952](https://arxiv.org/abs/2601.19952) / [ACL Anthology](https://aclanthology.org/2026.emnlp-main.1712/)

LTS-VoiceAgent 的关键部件是：

- **Dynamic Semantic Trigger**：不是每收到一个声学块就启动完整推理，而是检测到有意义的语义更新时才触发；
- **Thinker**：后台维护用户目标、约束和历史的增量状态；
- **Speaker/solver**：面向当前交互快速产生输出，不反复重读整个转写；
- **Delta-State Table**：以增量形式保存新增、修正和仍未解决的槽位。

对 DuplexDraw 最有价值的并非复现论文模型，而是把当前“时间稳定”升级为“时间 + 语义稳定”。现有 `SEMANTIC_STABLE_MS`、标点和 `max_wait` 主要回答“等了多久”；新的触发器还应回答“场景操作是否已经形成，以及它是否仍在变化”。

建议后台 Thinker 只维护轻量、可审计的结构：

```python
SemanticDelta(
    operations=(SceneOperation(...), ...),
    unresolved_slots=("target?",),
    correction=False,
    signature="set_attr:style=anime|add_entity:白鸽",
    source_revision=17,
)
```

只有满足以下之一才唤醒规划器：出现新的可执行操作；已有操作的目标/值发生实质变化；出现否定、替换或删除；候选从参数不全变为完整。新增“嗯”“然后”“这个”等不改变签名的文字，只更新转写，不触发规划或渲染。

## 12. Voice-Light：推测结果必须私有、可撤销、可确认

论文：[arXiv:2609.20995](https://arxiv.org/abs/2609.20995)  
官方代码：[BertilBraun/Voice-Light](https://github.com/BertilBraun/Voice-Light)

### 12.1 最值得阅读的代码

- `code/Voice-Light/app/compute/voice/predictive.py`
  - `CandidateLifecycle`：created、streaming、committed、invalidated、cancelled 等状态；
  - `CandidateInvalidationReason`：稳定前缀修订、用户恢复说话、final 前缀变化、请求实质变化等明确原因；
  - `CandidateReleaseGate`：候选输出先缓冲，确认后整体 release，失效后 discard；
  - `TranscriptRevisionTracker`：每次 partial 都有递增 revision，并拆成 stable prefix 与 volatile suffix。
- `code/Voice-Light/app/compute/voice/session.py`
  - `_start_speculative_candidate()`：建立绑定到转写 revision 的推测候选；
  - `_promote_candidate()`：满足最终条件时提升；
  - `_release_candidate_outputs()`：提交后释放已缓冲内容；
  - `_invalidate_speculative_candidate()`：修订或抢话时使过期候选失效。
- `code/Voice-Light/app/compute/voice/playback.py`
  - `PlaybackFlowControl` 与 `PlaybackController`：限制服务端超前量；
  - 对 command acknowledgement 去重、拒绝陈旧确认，并以浏览器实际播放位置作为权威证据。
- `code/Voice-Light/app/compute/voice/conversation.py`
  - `PrivateModelContext` 与 staged/committed tool exchange：私有模型上下文和用户真正听到的持久历史分离。
- `code/Voice-Light/app/compute/voice/overlap.py`
  - 将短附和、附和后继续说、笑声、提问和真正抢话分开处理。

### 12.2 映射到图像生成

Voice-Light 的“音频是否已实际播放”不能机械等同于“图像已生成”。更合理的映射是：

| Voice-Light | DuplexDraw |
|---|---|
| transcript revision | ASR `segment_id/revision` + semantic transaction id |
| private response candidate | 未写入 `session.scene` 的候选 SceneState / RenderPlan |
| release gate | WebSocket 发布图像前的 revision/epoch/签名验证 |
| browser playback acknowledgement | 可选 `image_presented`：浏览器成功解码并绘制该 revision |
| durable audible history | 已提交并确实显示过的场景版本历史 |
| cancellation/invalidation | 设置 render cancel，丢弃候选缓存，禁止晚到结果发布 |

当前系统已有 `connection_epoch`、scene/render revision、latest-wins 和 `render_cancel`，能阻止多数过期图发布；缺少的是明确的**私有推测阶段**。目前语义一旦规划成功会先更新 `session.scene` 再进入渲染队列。下一步应让 `SpeculativeRenderCandidate` 持有候选 state 和 plan，final 验证成功后再原子提交，而不是让一次 partial 先污染正式场景。

### 12.3 独立阅读/运行方式

Voice-Light 要求 Python 3.12，并包含 NeMo、Qwen、Kyutai TTS、数据库与部署依赖，不能安装到现有 `duplexdraw` 环境中：

```bash
cd /home/yaningtian/duplexdraw/duplexdraw-starter/essays/code/Voice-Light
conda create -n voice-light-research python=3.12 -y
conda activate voice-light-research
pip install uv
uv sync --dev

# 只运行不依赖外部模型服务的状态机单测
uv run pytest tests/voice_agent/test_predictive.py \
  tests/voice_agent/test_playback.py
```

完整语音演示需要上游文档指定的模型、Modal/本地 compute 配置和密钥；本项目不需要启动整套服务即可借鉴其状态机。

## 13. Stream RAG：把昂贵工作藏在用户剩余讲话时间内

论文：[PMLR/ICML 2026](https://proceedings.mlr.press/v306/arora26a.html) / [arXiv:2510.02044](https://arxiv.org/abs/2510.02044)

Stream RAG 比较两种策略：

- **Fixed-Interval**：按固定输入块生成并行查询，容易产生重复和过期请求；
- **Model-Triggered**：模型在信息足够时自行发出查询，减少无效工作，但触发质量依赖模型判断。

DuplexDraw 的 FLUX 渲染比检索更昂贵，不能照搬“多个查询并发”。建议分层并行：

1. ASR 仍持续接收音频；
2. 本地增量解析和场景签名可随 partial 高频运行；
3. LLM prompt 规划在签名稳定后启动，最多保留一个最新任务；
4. 低分辨率/低步数 preview 仅在预计可隐藏的剩余讲话时间大于启动成本时运行；
5. 高质量 final 只对已提交 SceneState 运行。

因此 Stream RAG 的“tool call”在本项目中更适合对应**只读规划或可取消预览**，而不是直接对应最终生图。

## 14. 工具意图稳定化：最适合无训练落地的触发器

论文：[When Does Streaming Tool Use Help? arXiv:2606.20113](https://arxiv.org/abs/2606.20113)

论文把 stabilization point 定义为：对逐步增长的语音前缀生成工具查询，当查询结果开始与完整输入所需查询一致时，之后的工具延迟才可能被剩余讲话时间隐藏。它提供的是评测与触发思路，而非要求训练一个新模型。

对 DuplexDraw，应比较规范化场景操作，而不是直接比较 ASR 字符串：

```python
def scene_signature(operations):
    return tuple(sorted(
        (op.kind, normalize(op.target), normalize(op.key), normalize(op.value))
        for op in operations
    ))

stable = (
    signature == previous_signature
    and semantic_revision > previous_revision
    and stable_for_ms >= 250
    and not unresolved_slots
)
```

推荐三道门：

1. **完整性门**：存在主意图或明确编辑目标，必要参数不缺失；
2. **稳定性门**：同一操作签名跨至少两个新的 ASR revision 保持一致，并经过最短稳定时间；
3. **收益门**：预估规划/预览耗时足够大，且任务可取消、无外部副作用，才值得推测执行。

修正词（“不对”“改成”“不要”“换成”）立即使旧签名失效。只增加填充词、重复词或已存在约束时，不重启候选。

## 15. 面向 DuplexDraw 的无训练调度设计

### 15.1 三条并行通道

```text
音频通道：PCM → VAD/ASR partial → final/offline correction
                         │
语义通道：revision → SemanticDelta → signature stabilizer → candidate/commit/revoke
                                                        │
渲染通道：private RenderPlan → cancellable preview → validate → publish/commit
```

三条通道通过 ID 关联，不互相阻塞：

```python
SpeculativeKey(
    connection_epoch,
    stream_epoch,
    segment_ids,
    max_asr_revision,
    semantic_transaction_id,
    scene_base_version,
    operation_signature,
)
```

任何字段落后于 session 当前值，结果都只能 discard，不能发布。

### 15.2 候选生命周期

```text
COLLECTING
   └─ signature stable ─→ PLANNING_PRIVATE
                              ├─ revised ─→ INVALIDATED ─→ CANCELLED
                              └─ plan ready ─→ PREVIEW_PRIVATE
final / semantic commit ─────────────────────┘
                              ├─ signature mismatch ─→ DISCARD
                              └─ signature match ─→ PROMOTE → PUBLISH
```

关键原则：

- 推测任务只读 `base_scene`，不得提前修改 `session.scene`；
- promotion 必须在事件循环中原子检查 key、应用 scene、登记 ledger、发布版本；
- 取消令牌既传给 planner，也传给 renderer；后端无法立即中止时，发布守卫仍必须丢弃晚到结果；
- GPU 同时只跑一个渲染任务，final 的优先级高于 speculative preview；
- 同一签名的 final 可以复用 prompt、embedding 或已经完成的预览，签名不同则不能复用结果；
- 客户端 `image_presented` 只用于记录“用户看到了哪个版本”，不反向决定语义正确性。

### 15.3 推荐实施顺序

1. 增加 `SemanticDelta.signature`、`unresolved_slots` 和跨 revision 的稳定器；先只记录指标，不改变行为；
2. 让相同签名合并任务，让修正签名取消旧 planning/render；
3. 引入不修改正式 scene 的 `SpeculativeRenderCandidate` 与 release gate；
4. 先只推测执行 LLM prompt 规划，验证命中率后再开放低成本 preview；
5. 增加 final 优先队列和 GPU 单飞；
6. 可选增加浏览器 `image_presented` 确认，记录真实可见延迟；
7. 回放集达标后再默认开启，始终保留现有确定性路径作为降级。

## 16. 评测与上线阈值

必须同时优化延迟和错误代价，不能只看“更早启动了多少次”：

| 指标 | 含义 |
|---|---|
| trigger precision | 触发后 final 签名与候选签名一致的比例 |
| speculative hit rate | 候选规划/预览最终被复用或提升的比例 |
| invalidation rate | 因 ASR 修订、改口或新约束被撤销的比例 |
| wasted GPU ms | 被取消候选占用的 GPU 时间 |
| final queue delay | 推测任务是否拖慢最终图 |
| speech-content-end → visible preview | 用户说出关键信息到看到有效预览的延迟 |
| final semantic correctness | 与不启用推测执行的基线相比是否退化 |
| stale escape rate | 过期候选错误发布的比例，目标必须为 0 |

第一阶段建议只做 shadow mode：触发器照常产生候选和预计 key，但不真正调用 FLUX。记录至少一批包含停顿、重复、改口、否定、风格切换和连续补充的真实会话后，再选择稳定窗口和连续 revision 数。这样无需训练模型，也能用本项目数据校准阈值。

## 17. 来源与边界

- LTS-VoiceAgent 证明了动态语义触发和双角色编排的研究价值，但没有提供可直接嵌入 DuplexDraw 的官方实现。
- Voice-Light 是完整全双工语音代理，而 DuplexDraw 的主要输出是图像；播放确认只能作为“可见性确认”的设计参考。
- Stream RAG 的工具调用通常比 FLUX 渲染便宜，论文的并发数量不能直接套用。
- Tool-intent stabilization 的查询一致性需要在本项目中重新定义为场景操作签名一致性。
- 本次保存的是研究材料与官方源码快照，没有把外部代码加入生产 import 路径，也没有下载任何模型权重。

官方来源：

- [LTS-VoiceAgent paper](https://arxiv.org/abs/2601.19952) / [ACL record](https://aclanthology.org/2026.emnlp-main.1712/)
- [Voice-Light paper](https://arxiv.org/abs/2609.20995) / [official code](https://github.com/BertilBraun/Voice-Light)
- [Stream RAG paper](https://proceedings.mlr.press/v306/arora26a.html)
- [When Does Streaming Tool Use Help?](https://arxiv.org/abs/2606.20113)
