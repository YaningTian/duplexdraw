# DuplexDraw: SceneController + FLUX.2-klein-4B 升级包

本包提供三个可替换文件、两个下载脚本和一个回归测试：

- `app/control.py`：保留完整中文描述；支持常见的场景替换、颜色修改和分块纠正；保留原 `SceneController.add_text()` 接口。
- `app/engines.py`（推荐一并替换）：在原 SD-Turbo 分支之外增加 FLUX.2-klein-4B Pipeline；支持 `EDIT_MODE=img2img`。
- `scripts/download_flux2_klein.sh`：检查 Hugging Face 是否可访问；无网络时等待，失败时重试。
- `scripts/start_flux2_klein_tmux.sh`：在独立 tmux 会话启动下载，下载过程写入日志。
- `tests/test_control_complex.py`：新增复杂场景/分块修订回归测试。

## 使用方式

以下命令在已有 DuplexDraw 工程的根目录执行，或直接使用另附的完整项目 ZIP。

```bash
# 将升级包的 app/、scripts/、tests/ 文件复制到现有项目的对应目录
conda activate duplexdraw
conda install -c conda-forge tmux  # 如果 tmux 尚未安装
python -m pip install -U huggingface_hub

# 后台下载（默认保存到 /disk/yaningtian/models/flux2-klein-4b）
bash scripts/start_flux2_klein_tmux.sh

# 查看：实时 tmux 输出 / 仅看日志
tmux attach -t duplexdraw-flux2
tail -f download_flux2_klein.log
# 从 tmux 退出不停止下载：Ctrl+B 然后 D
# tail -f 退出：Ctrl+C（不会中断 tmux 中的下载）

# 运行回归测试（mock 模式无需 GPU）
python -m unittest discover -s tests -v
```

## 下载完成后启动 FLUX.2

官方模型卡采用 `Flux2KleinPipeline`，通常需要较新的 Diffusers：

```bash
# 根据服务器的 CUDA / 驱动先安装兼容的 PyTorch；以下是模型 API 依赖
python -m pip install -U 'transformers' 'accelerate' 'huggingface_hub'
python -m pip install -U git+https://github.com/huggingface/diffusers.git

MOCK_MODE=0 \
ASR_MODEL=/disk/yaningtian/models/paraformer-zh-streaming \
ASR_DEVICE=cpu \
IMAGE_BACKEND=flux2-klein \
IMAGE_MODEL=/disk/yaningtian/models/flux2-klein-4b \
FLUX_CPU_OFFLOAD=1 \
EDIT_MODE=img2img \
IMAGE_WIDTH=768 IMAGE_HEIGHT=768 \
uvicorn app.server:app --host 127.0.0.1 --port 8000
```

`FLUX_CPU_OFFLOAD=1` 较省显存，但经常明显牺牲推理速度。如果显存允许，可使用 `FLUX_CPU_OFFLOAD=0` 让权重常驻 GPU。官方说明 FLUX.2-klein-4B 可在约 13 GB 显存设备上运行，实际显存还取决于分辨率、其他 GPU 进程和框架版本。

如果只想检查控制器，无需模型下载：

```bash
MOCK_MODE=1 uvicorn app.server:app --host 127.0.0.1 --port 8000
```

## SceneController 的设计限制

- 与旧版不同，不再将用户输入归约为 `猫/狗/汽车` 等少数词。未知对象、数量、动作、构图也会保留在完整 Prompt 中。
- “不对换成雪地”“天空改成粉色”“把红色汽车改成蓝色”等常见表达可进行简单修订，并允许修订词跨多个 ASR chunk 传入。
- 当前是**规则控制器**，不是大型语言模型，也不保证任意指代、复杂撤销、相互矛盾指令的正确处理。
- 输入必须是**增量 ASR 文本**。如果使用会重复输出历史完整句的 ASR，需要先做稳定前缀/去重处理。
- 服务端仍然采用 Latest-wins：旧图片可丢弃，但运行中的 GPU 采样不能被即时打断。
- 使用 `EDIT_MODE=img2img` 可以把上一帧作为参考输入，但不是像素级区域锁定，复杂编辑仍可能破坏图像一致性。
- `hf download --local-dir` 会自动使用 Hugging Face 的缓存元数据继续下载；遇到永久性错误（磁盘满、权限等）会持续重试，请查看日志。

模型文档：
- https://huggingface.co/black-forest-labs/FLUX.2-klein-4B
- https://huggingface.co/docs/huggingface_hub/guides/cli
