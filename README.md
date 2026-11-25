# DuplexDraw v2 — 全双工语音生图

当前快照版本：2.1.1。包含生图加速及口语风格、noop、云端超时修复。版本能力与验证边界见 [CHANGELOG.md](CHANGELOG.md)。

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

DuplexDraw 在持续收音的同时进行中文流式识别、场景理解和图片生成。用户重新开口或发出新指令后，正在执行的 FLUX.2 任务会在当前扩散步骤结束时取消；只有最新版本能够更新画布。

## 核心能力

- 浏览器上传原始采样率的 `s16le` PCM，服务端有状态重采样到 16kHz。
- WebRTC VAD 自动检测讲话开始和约 600ms 静音，并在连续讲话约 2 秒时提交中间语义。
- FunASR 支持增量或重复累积假设，自动去重。
- OpenAI 兼容 LLM 输出结构化场景计划；无密钥、超时或输出异常时自动使用本地控制器。
- FLUX.2-klein-4B 同时承担初次生成和参考图编辑，支持逐扩散步骤取消。
- latest-wins 调度、OOM 自动降为 512×512 重试、撤销、重置和 30 分钟内存会话恢复。
- `/healthz`、`/api/status` 和 WebSocket 图片事件提供运行状态及端到端耗时。

## 目录

- `app/audio.py`：重采样、VAD 和话语边界
- `app/planner.py`：云端结构化场景规划与本地降级
- `app/engines.py`：流式 ASR、假设去重和可取消图像推理
- `app/server.py`：全双工 WebSocket、会话、调度和指标
- `web/`：麦克风、重连恢复、状态与延迟界面
- `tests/`：控制器、音频、规划器、取消和恢复测试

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
- `/disk/yaningtian/models/flux2-klein-4b`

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
IMAGE_BACKEND=flux2-klein
IMAGE_MODEL=/disk/yaningtian/models/flux2-klein-4b
IMAGE_DEVICE=cuda:0
EDIT_MODE=img2img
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
{"type":"audio_config","sample_rate":48000,"format":"s16le","channels":1}
{"type":"text","value":"把天空改成粉色"}
{"type":"flush"}
{"type":"undo"}
{"type":"reset"}
{"type":"ping"}
```

`audio_config` 后发送单声道原始 `s16le` 二进制帧；未发送配置的旧客户端默认按 16kHz 处理。

主要服务端事件：`ready`、`session_state`、`speech_start`、`speech_end`、`transcript`、`utterance`、`planning`、`scheduled`、`working`、`cancelled`、`image`、`warning`、`error`。

`image` 包含 `planning_ms`、`queue_ms`、`render_ms` 和 `end_to_end_ms`。

## 5. 配置摘要

| 变量 | 默认值 | 作用 |
|---|---:|---|
| `SPEECH_END_MS` | `600` | 静音多久判定话语结束 |
| `MAX_PENDING_MS` | `2000` | 连续讲话最长语义提交间隔 |
| `RENDER_DEBOUNCE_MS` | `150` | 开始 GPU 任务前合并突发更新 |
| `SESSION_TTL_SECONDS` | `1800` | 断线会话内存保留时间 |
| `IMAGE_WIDTH/HEIGHT` | `768` | 默认输出尺寸 |
| `IMAGE_STEPS` | `4` | FLUX.2 推理步数 |
| `ASR_OUTPUT_MODE` | `auto` | `auto`、`delta` 或 `cumulative` |

## 当前边界

该版本面向单机单用户研究使用。会话仅保存在进程内存中，服务重启后清空；尚未提供公网鉴权、多人公平调度、数据库持久化或区域掩码级编辑。对外提供服务前必须增加 TLS、认证、限流和日志脱敏。
