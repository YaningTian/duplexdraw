# 当前版本验证

版本：2.7.1
日期：2026-11-28（UTC）

## 当前生产链路

```text
浏览器 PCM
  → app/audio.py（重采样、VAD）
  → app/engines.py（Paraformer 流式首遍 + Paraformer/SenseVoice 二遍）
  → app/semantics.py（候选、提交、撤销、来源账本）
  → app/incremental.py + app/scene.py（增量 Patch、场景状态、Prompt）
  → app/server.py（latest-wins 调度、会话、WebSocket）
  → app/engines.py（FLUX.2 预览与最终图）
  → web/（显示与连续控制）
```

项目只保留这一条生产链路。旧整段 Prompt 规划器、旧规则控制器和 SD-Turbo 后端已经删除。

## 自动验证

执行内容：

- Ruff 检查 `app/`、`tests/`、`scripts/`
- Python AST 语法解析
- 57 项现行链路单元与 WebSocket 集成测试
- 浏览器内嵌 JavaScript `node --check`
- 全部 Shell 脚本 `bash -n`

结果全部通过。2.7.1 当前共有 57 项测试。

使用本地 Paraformer 流式模型自带 5.546 秒、16kHz 样例完成真实 CPU smoke test：模型加载约 22.3 秒（冷启动），首个结果约 977ms，整段流式推理约 1.59 秒，识别为“欢迎大家来体验达摩院推出的语音识别模型”。冷启动与会话推理分开记录，生产服务通过常驻模型避免每轮重复加载。

测试覆盖严格音频配置与序号断裂、静音前置门控、重采样与 VAD、delta/cumulative ASR、离线二遍修订、场景 Patch 校验、候选/提交/撤销事务、填充词、等待补全、渲染抢占、渐进图、撤销和会话恢复。

本地下载 `FunAudioLLM/SenseVoiceSmall`（936,291,369 字节权重），在现有 `duplexdraw` Conda Python 3.11 / FunASR 1.4.28 环境真实加载。冷启动与静音预热纳入服务启动；预热后的英文样例二遍推理约 299ms，正确输出完整英文句子，且情感、事件、语言控制标签未进入正式转写。能力接口正确声明 SenseVoice 不提供本实现可依赖的置信度、时间戳或热词能力。

2.7.1 额外验证：10ms 二遍预算下，首个慢识别仍运行时第二个话语不会进入离线执行器；它立即走首遍回退并增加 busy-fallback 指标。含 `NaN` 的客户端采集设置不会被回显。真实加载验证确认，配置 `ASR_FINAL_BACKEND=sensevoice` 后即使中文离线 Paraformer、VAD 和标点权重路径不存在，流式 Paraformer加 SenseVoiceSmall 仍可成功启动。

## 实际服务验证

使用 Conda Python 3.11 和 `MOCK_MODE=1` 启动 Uvicorn，通过真实 HTTP/WebSocket 网络完成：

- `/healthz` 返回 `200` 和 `ready=true`
- WebSocket 声明 `ddpcm-v1` 且要求音频配置；48kHz 严格握手返回 `audio_configured`
- 文本“画一只猫坐在雪地上”依次产生 candidate、accepted、preview、final
- 最终 Prompt 保留“猫”和“雪地”
- 临时服务验证后已正常停止

另以真实 `duplexdraw` Conda 环境加载流式 Paraformer、离线 Paraformer、FSMN-VAD 和 CT-Punc，四套本地权重均成功匹配；用模型自带 16kHz WAV 完成离线识别并输出带标点中文。此次未额外占用共享 GPU 运行 FLUX.2，图像调用路径保持此前真实 GPU 验证版本。

## 清理结果

- 删除旧生产代码与只覆盖旧代码的测试
- 删除重复模型下载入口和过期升级说明
- 删除两个过期版本验证副本，统一为本文件
- 删除项目内旧 Python 3.10 `.venv`、字节码、Ruff 缓存和旧下载日志
- `.env` 保留用户现有规划服务配置，并加入本地二遍 ASR 与有界队列参数

2.4.0、第一阶段 2.5.0 与第二阶段 2.6.0 已上传 GitHub 私有仓库并分别发布标签。2.7.0 增加可插拔 ASR 能力、多语言二遍、输入质量遥测和可选轮次状态服务。Voice-Light 无明确许可证源码保持本地且未上传。
