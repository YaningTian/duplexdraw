# 当前版本验证

版本：2.4.0  
日期：2026-11-26（UTC）

## 当前生产链路

```text
浏览器 PCM
  → app/audio.py（重采样、VAD）
  → app/engines.py（Paraformer 流式首遍 + 本地离线二遍）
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
- 46 项现行链路单元与 WebSocket 集成测试
- 浏览器内嵌 JavaScript `node --check`
- 全部 Shell 脚本 `bash -n`

结果全部通过。

测试覆盖严格音频配置与序号断裂、静音前置门控、重采样与 VAD、delta/cumulative ASR、离线二遍修订、场景 Patch 校验、候选/提交/撤销事务、填充词、等待补全、渲染抢占、渐进图、撤销和会话恢复。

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

项目目录不是 Git 工作树；本地 2.4.0 尚未上传 GitHub。
