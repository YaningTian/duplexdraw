# 2.1.0 性能验证 — 2026-11-25

优化前基线已保存到 GitHub private main：`c30cf1762b4fb56f8f5cd7d403f64d2db9f00906`（2.0.0）。2.1.0 优化保留在本地。

## 实测结果

同一 RTX 4090 GPU 1、现有 Conda duplexdraw 环境、BF16 FLUX.2-klein-4B、4 steps、GPU 常驻。每组 20 次热运行；无其他本任务进程同时使用 GPU 1。原始日志位于 `/tmp/duplexdraw-speed-baseline.log`、`/tmp/duplexdraw-speed-compiled.log`、`/tmp/duplexdraw-websocket-benchmark.log`。

### 单次管线 P50（毫秒）

|操作|普通执行|编译执行|变化|
|---|---:|---:|---:|
|512 生成|389.8|356.7|-8.5%|
|768 生成|746.9|664.5|-11.0%|
|512 编辑|657.1|582.5|-11.4%|
|768 编辑|1450.8|1232.4|-15.1%|

固定英文 Prompt、seed 42；编辑使用同一参考图。512 WebP 编码 P50 约 12ms、48–57KB；768 PNG 编码约 236–240ms、980KB。编码移到线程，不再占用 WebSocket 事件循环。PNG 编码本身没有显著加速。

### WebSocket 完整请求（毫秒）

使用进程内 FastAPI TestClient、真实 GPU 图片引擎、本地场景规划和 mock ASR。从发出文本到收到图片事件计时，包含规划、合并等待、GPU、编码、Base64、JSON 和客户端解析。每个会话 seed 固定，但本轮不同会话 seed 随机分配。新版复现脚本统一 seed=42。

|操作|基线 P50/P95|优化首帧 P50/P95|优化最终帧 P50/P95|
|---|---:|---:|---:|
|生成|1149 / 1247|432 / 447|1324 / 1445|
|编辑|1785 / 1871|656 / 659|2072 / 2088|

基线为 eager 768 单阶段、150ms 等待；优化为编译、512 WebP 预览 + 768 PNG 最终图、50ms 等待。首帧 P50 分别降低 62.4% 和 63.3%，达到首帧降低 20% 的目标；最终图 P50 分别增加 15.2% 和 16.1%。每次完整两阶段请求的 GPU 工作增加，不能将首帧收益理解为总算力减少。

## 边界与使用选择

- 不含麦克风采集、真实 ASR、云端 LLM、网络与浏览器图像解码，不是语音端到端 SLA。未测真实语音连续修订的 P95。
- 初次编译每个尺寸/编辑路径约 25 秒；需完成多个路径预热。该冷启动成本未混入热运行表格。auto 仅以短预热对比决定是否回退，不替代完整基准。
- 这轮未记录显存峰值、真实 GPU 抢占延迟分布或进行正式画质评分；原有取消逻辑保留，双阶段抢占由自动化测试覆盖。
- 需要最快首帧：保持 `PROGRESSIVE_RENDER=1`；需要更早收到最终图或节省 GPU 工作：设为 `0`，仍可使用编译、异步编码和 50ms 等待。
- 编译失败或热运行无收益时自动回退，也可 `IMAGE_COMPILE=off`。显存不足保留 512 重试。

## 复现

```bash
conda activate duplexdraw
MOCK_MODE=0 IMAGE_DEVICE=cuda:1 IMAGE_COMPILE=off \
  python -m scripts.benchmark_render --count 20
MOCK_MODE=0 IMAGE_DEVICE=cuda:1 IMAGE_COMPILE=auto \
  python -m scripts.benchmark_render --count 20 --prepare
MOCK_MODE=0 IMAGE_DEVICE=cuda:1 IMAGE_COMPILE=auto \
  python -m scripts.benchmark_interaction --count 20
```

管线原始日志的 p95 字段采用最大样本，是 P95 上界；本报告仅引用该日志 P50。复现脚本已改为 nearest-rank P95。WebSocket 表格 P95 采用第 19/20 个排序样本。

26 项单元/WebSocket 回归通过，覆盖旧协议、双阶段顺序、最终图历史、抢占、撤销、会话恢复与本地控制命令。Ruff、编译及 Shell 语法检查通过。
