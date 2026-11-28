# DuplexDraw v2 — 全双工语音生图

当前本地版本：2.7.1。当前实现使用 VAD 前置门控、Paraformer 流式首遍、Paraformer/SenseVoice 多语言二遍纠错、候选/提交/撤销语义事务，以及 FLUX.2 渐进渲染，见 [CHANGELOG.md](CHANGELOG.md)。

## 增量语义链路

链路为：Paraformer 增量文本 → 带修订号的语音段 → 候选语义 → 稳定性判定 → Commit/Revoke 事务 → 场景操作 → Prompt → 最新版本渲染。原始识别仍完整展示；填充词和未提交候选不写入正式场景，也不触发生图。提交策略是确定性规则，不依赖新训练模型。

final、静音、显式 flush 和标点只构成声学边界；语法上未完整的候选在这些边界仍继续等待。连续讲话达到 `MAX_PENDING_MS` 时也只提交完整候选。“天空中飞着”会等待后续补全，不会因暂时静音触发生图。每项事务绑定 `transaction_id`、`segment_id`、`asr_revision` 和具体场景操作。

首遍 Paraformer 使用明确的 `ASR_OUTPUT_MODE=delta`，保留真实重复词；话语结束后，本地离线 Paraformer 加标点执行第二遍识别。当“白个”修订为“白鸽”时，服务端会替换同一语音段、撤销该段已经提交的旧事务，并重放其他有效事务。低于 `ASR_MIN_FINAL_CONFIDENCE` 的二遍结果不会覆盖首遍文本。

启用二遍识别时，首遍语义只在私有候选中提前规划，不会立即修改正式场景或启动 FLUX。二遍识别与私有规划并行：规范化场景操作签名一致时直接提升已完成规划，不一致时丢弃旧候选并按二遍结果规划。二遍超过 `ASR_FINALIZATION_TIMEOUT_MS` 或失败时回退首遍，避免无限等待。

流式 ASR、离线 ASR 和图像推理分别运行在单工执行器中。VAD 保持 20ms 响应，但 Paraformer 只在累计到完整 600ms 模型块或最终排空时跨线程执行，避免图片任务和大量空线程切换干扰实时识别。`/api/status` 的 metrics 包含各执行通道的调度次数与累计耗时。

“天空中飞着”会等待后续“几只白鸽”；再次描述同一白鸽更新已有对象的数量，明确“再加”才创建另一组。老人、小孩等已接受约束不会因旧图片被取消而丢失。云端返回场景操作，不再改写完整长 Prompt；新对象、数量和未知完整描述有本地兜底保留。语义不变时不增加场景版本。

场景状态区分属性、稳定对象与关系、用户约束和可选润色；默认不凭空添加树种、自行车、城楼。保守本地解析覆盖常见示例，复杂指代和任意编辑仍依赖云端；未知完整描述以原始约束保留，不能保证任意否定和修订都能准确解析。

页面“查看场景与处理记录”可刷新最近 200 条内存诊断。记录包含语音段 ID、原始/清洗文本、规划操作、接受/丢弃原因、场景版本和渲染版本；服务重启后清空，不保存录音，不写入 API 密钥。该界面包含原始转写内容，仅限本地使用。

WebSocket `semantic` 事件状态包括 `candidate`、`accepted`、`revoked` 和 `wait`；`transcript` 还包含 `pass_type`、置信度、时间戳和稳定前缀长度。客户端可发送 `{"type":"diagnostics"}` 获取处理记录与 `semantic_transactions`。云端仍只输出受校验的 `status/operations/pending` Patch。

停止/重置命令立即执行，普通讲话在确认有效场景变化后抢占；预览图不进入撤销历史，正式快照包含图片和场景。重连保留已接受语义并恢复尚未完成的画面。

实测首帧收益、最终图代价和复现命令见 [PERFORMANCE.md](PERFORMANCE.md)。

速度优化默认启用：新网页先接收 512 预览，再接收 768 最终图。预览不进入撤销历史；两阶段均保持 4 步，最终编辑使用同一张正式参考图。总 GPU 工作量会增加，可设置 `PROGRESSIVE_RENDER=0` 关闭预览。

`IMAGE_COMPILE=auto` 会在启动期间尝试编译 Transformer，预热并比较普通/编译路径耗时，无收益时回退。首次编译可能较慢；`IMAGE_COMPILE=off` 可禁用，`IMAGE_WARMUP=0` 可同时禁用普通预热。状态接口包含 `compile_status`。建议固定模型、尺寸和提示词长度以减少重新编译。

新网页通过 `?protocol=2` 协商 `stage`、`mime_type`、`image_base64` 图片字段，旧客户端仍使用 `png_base64`。指标新增 `encode_ms`；端到端时间包含编码，不含网络传输和浏览器解码。

在已有 Conda 环境中启动优化版（不覆盖现有 `.env`）：

```bash
conda activate duplexdraw
MOCK_MODE=0 IMAGE_DEVICE=cuda:1 FLUX_CPU_OFFLOAD=0 PORT=8768 \
  PROGRESSIVE_RENDER=1 IMAGE_COMPILE=auto \
  PYTHON_BIN="$(command -v python)" bash scripts/run_local.sh
```

运行真实 GPU 对照测试：`MOCK_MODE=0 IMAGE_DEVICE=cuda:1 IMAGE_COMPILE=off python -m scripts.benchmark_render --count 20`；编译对照增加 `IMAGE_COMPILE=auto` 与 `--prepare`。测试每种尺寸及生成/编辑各 20 次；先查看 GPU 使用情况再运行。

DuplexDraw 在持续收音的同时进行中文流式识别、场景理解和图片生成。确认新的有效场景修改后，正在执行的 FLUX.2 任务会在当前扩散步骤结束时取消；只有最新版本能够更新画布。

## 核心能力

- 浏览器以带 epoch、序号和样本数的 `ddpcm-v1` 帧上传原始采样率 PCM；断帧和背压后必须重新同步，服务端再有状态重采样到 16kHz。
- WebRTC VAD 在 ASR 前门控静音，保留 300ms 前滚音频，约 450ms 静音结束话语；停止录音会排空 Worklet、重采样器和 ASR 尾部。
- FunASR 流式首遍提供低延迟文本，离线 Paraformer + FSMN-VAD + CT-Punc 二遍确认；修订会取消旧规划/渲染并触发事务 Revoke。
- OpenAI 兼容 LLM 输出结构化场景计划；无密钥、超时或输出异常时自动使用本地控制器。
- FLUX.2-klein-4B 同时承担初次生成和参考图编辑，支持逐扩散步骤取消。
- latest-wins 调度、OOM 自动降为 512×512 重试、撤销、重置和 30 分钟内存会话恢复。
- `/healthz`、`/api/status` 和 WebSocket 图片事件提供运行状态及端到端耗时。

## 目录

- `app/audio.py`：重采样、VAD 和话语边界
- `app/incremental.py`、`app/scene.py`：云端场景操作、本地兜底、状态与 Prompt 编译
- `app/semantics.py`：候选稳定性策略、语义事务、来源追踪、撤销与状态重放
- `app/engines.py`：流式 ASR、假设去重和可取消图像推理
- `app/server.py`：全双工 WebSocket、会话、调度和指标
- `web/`：麦克风、重连恢复、状态与延迟界面
- `tests/`：音频、增量场景、语义事务、取消和恢复测试
- `VALIDATION.md`：当前版本的静态检查、回归测试与运行验证

## 1. Mock 模式验证

```bash
cd /home/yaningtian/duplexdraw/duplexdraw-starter
python3 -m venv .venv
.venv/bin/python -m pip install fastapi 'uvicorn[standard]' httpx pillow numpy soxr webrtcvad-wheels
cp .env.example .env
# 保持 MOCK_MODE=1
PYTHON_BIN=.venv/bin/python bash scripts/run_local.sh
```

打开 `http://127.0.0.1:8000`。Mock 模式可测试文本场景规划、排队、抢占、撤销、恢复和页面显示，但不会识别麦克风语音。

运行回归测试：

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m compileall -q app tests
```

## 2. 真实模型运行

服务器已有默认模型目录：

- `/disk/yaningtian/models/paraformer-zh-streaming`
- `/disk/yaningtian/models/paraformer-zh`
- `/disk/yaningtian/models/fsmn-vad`
- `/disk/yaningtian/models/ct-punc`
- `/disk/yaningtian/models/flux2-klein-4b`

如模型尚未下载，可前台执行 `bash scripts/download_models.sh`，或用 `bash scripts/start_download_tmux.sh` 在 tmux 中下载。该脚本下载流式/离线 Paraformer、VAD、标点、SenseVoiceSmall 与 FLUX.2 模型。

FLUX.2 所需的当前 Diffusers 版本要求 Python 3.11。先创建独立环境，并根据 NVIDIA 驱动安装兼容的 CUDA PyTorch，再安装项目依赖：

```bash
UV_PYTHON_INSTALL_DIR=/disk/yaningtian/uv-python uv python install 3.11
UV_PYTHON_INSTALL_DIR=/disk/yaningtian/uv-python uv venv --python 3.11 /disk/yaningtian/envs/duplexdraw-v2-py311
# 按 https://pytorch.org/get-started/locally/ 安装兼容的 CUDA torch
uv pip install --python /disk/yaningtian/envs/duplexdraw-v2-py311/bin/python torch
uv pip install --python /disk/yaningtian/envs/duplexdraw-v2-py311/bin/python -r requirements.txt
cp .env.example .env
```

将 `.env` 至少修改为：

```dotenv
MOCK_MODE=0
ASR_DEVICE=cpu
ASR_MODEL=/disk/yaningtian/models/paraformer-zh-streaming
ASR_2PASS=1
ASR_FINAL_MODEL=/disk/yaningtian/models/paraformer-zh
ASR_FINAL_VAD_MODEL=/disk/yaningtian/models/fsmn-vad
ASR_PUNC_MODEL=/disk/yaningtian/models/ct-punc
ASR_SENSEVOICE_MODEL=/disk/yaningtian/models/SenseVoiceSmall
IMAGE_BACKEND=flux2-klein
IMAGE_MODEL=/disk/yaningtian/models/flux2-klein-4b
IMAGE_DEVICE=cuda:0
FLUX_CPU_OFFLOAD=0
```

选择一张空闲 GPU，并启动：

```bash
PYTHON_BIN=/disk/yaningtian/envs/duplexdraw-v2-py311/bin/python bash scripts/run_local.sh
```

`FLUX_CPU_OFFLOAD=0` 适合 24GB RTX 4090，响应更快；显存不足时可改为 `1`，但推理速度会明显降低。

## 3. 云端场景规划

服务端使用 OpenAI 兼容的 `/chat/completions` 和 JSON Schema。密钥只通过环境变量读取：

```dotenv
SCENE_LLM_BASE_URL=https://your-provider.example/v1
SCENE_LLM_API_KEY=replace-me
SCENE_LLM_MODEL=your-model-name
SCENE_LLM_TIMEOUT_SECONDS=3
```

不要提交 `.env`。配置缺失或云端失败不会阻断系统，页面会提示已切换到本地规则控制器。

## 4. WebSocket 协议

连接：`/ws?session_id=<8-80位字母数字_-标识>`。浏览器将 session ID 保存到 `localStorage`，刷新后恢复最近画布和上下文。

客户端消息：

```json
{"type":"audio_config","audio_protocol":"ddpcm-v1","stream_epoch":1,"sample_rate":48000,"format":"s16le","channels":1,"language":"zh","capture_settings":{"echo_cancellation":true,"sample_rate":48000}}
{"type":"text","value":"把天空改成粉色"}
{"type":"flush"}
{"type":"undo"}
{"type":"reset"}
{"type":"ping"}
```

每次连接或重同步必须先发送 `audio_config`。随后每个二进制帧由 16 字节小端头（`DDV1`、`stream_epoch:uint32`、`sequence:uint32`、`sample_count:uint32`）和单声道 `s16le` 载荷组成。缺少配置、epoch 不符或序号断裂时，服务端发送 `audio_config_required` / `audio_resync_required`，不会静默拼接不连续音频。

`language` 可取 `zh/auto/en/yue/ja/ko`，省略时仍为 `zh`，所以旧客户端兼容。非中文和自动检测使用 SenseVoiceSmall；模型缺失时明确告警并回退 Paraformer。`ready` 和 `/api/status` 会返回后端能力表，避免误报置信度、时间戳或热词能力。

主要服务端事件：`ready`、`audio_configured`、`audio_resync_required`、`audio_quality`、`session_state`、`speech_start`、`speech_end`、`transcript`、`asr_finalizing`、`asr_finalized`、`utterance`、`planning`、`scheduled`、`working`、`cancelled`、`image`、`warning`、`error`。

`image` 包含 `planning_ms`、`queue_ms`、`render_ms` 和 `end_to_end_ms`。

## 5. 配置摘要

| 变量 | 默认值 | 作用 |
|---|---:|---|
| `SPEECH_END_MS` | `450` | 静音多久判定话语结束 |
| `AUDIO_PREROLL_MS` | `300` | VAD 触发前保留的语音头部 |
| `MAX_PENDING_MS` | `2000` | 连续讲话最长语义提交间隔 |
| `ASR_2PASS` | `1` | 启用本地离线第二遍识别与标点 |
| `ASR_MIN_FINAL_CONFIDENCE` | `0.45` | 二遍结果覆盖首遍所需最低置信度（模型返回置信度时） |
| `ASR_FINALIZATION_TIMEOUT_MS` | `1200` | 二遍确认预算；超时后提升首遍私有候选 |
| `ASR_SENSEVOICE_ENABLED` | `1` | 本地权重存在时启用多语言二遍识别 |
| `ASR_SENSEVOICE_WARMUP` | `1` | 启动时消化 SenseVoice 首次 CPU 图执行开销 |
| `ASR_FINAL_BACKEND` | `auto` | `auto` 保持中文 Paraformer；`paraformer` 强制中文二遍；`sensevoice` 严格要求并仅使用 SenseVoice |
| `TURN_STATE_URL` | 空 | 可选 JSON 轮次分类端点；异常时回退本地规则 |
| `SEMANTIC_QUEUE_MAX` | `8` | 语义队列上限；超限时合并相邻候选 |
| `RENDER_DEBOUNCE_MS` | `150` | 开始 GPU 任务前合并突发更新 |
| `SESSION_TTL_SECONDS` | `1800` | 断线会话内存保留时间 |
| `IMAGE_WIDTH/HEIGHT` | `768` | 默认输出尺寸 |
| `IMAGE_STEPS` | `4` | FLUX.2 推理步数 |
| `ASR_OUTPUT_MODE` | `delta` | Paraformer 流式模型使用 `delta`；其他累积后端可显式设为 `cumulative` |

## 当前边界

该版本面向单机单用户研究使用。会话仅保存在进程内存中，服务重启后清空；尚未提供公网鉴权、多人公平调度、数据库持久化或区域掩码级编辑。对外提供服务前必须增加 TLS、认证、限流和日志脱敏。
