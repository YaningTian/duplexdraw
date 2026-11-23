# DuplexDraw Starter — Speech → Streaming ASR → Text → Image

A **modifiable research prototype**, not an end-to-end trained model or a production service.
Chinese speech (16-kHz PCM) enters a websocket. FunASR emits text every ~600ms of audio; a replaceable scene controller coalesces updates. A dedicated rendering task generates an image with SD-Turbo. Listening continues while GPU rendering happens. Old GPU render **results are dropped**, but **GPU execution is not interrupted**.

## Project layout

- `app/control.py`: scene state, semantic triggers, action labels
- `app/engines.py`: FunASR 600ms chunking + Diffusers renderer; mock mode
- `app/server.py`: FastAPI websocket, newest-revision-wins scheduler
- `web/`: browser UI, microphone AudioWorklet, 16k PCM streaming
- `tests/`: dependency-free controller tests
- `scripts/download_models.sh`: network-aware, retryable Hugging Face downloads
- `scripts/start_download_tmux.sh`: detached tmux launcher with logging

## 1. Smoke test without GPU (recommended first)

```bash
# Run in the project's root directory.
conda env create -f environment.yml
conda activate duplexdraw
python -m pip install fastapi 'uvicorn[standard]' pillow
MOCK_MODE=1 uvicorn app.server:app --host 127.0.0.1 --port 8000
```

Open `http://localhost:8000`. Use **文本注入测试** to send, separately:
`画一只猫` → `坐在草地上` → `不对换成雪地` → `天空改成粉色`.
Mock mode tests WebSocket, coalescing, state, and rendering/display flow only. **It does NOT recognize microphone audio**.

## 2. Install actual models (Linux + NVIDIA CUDA)

Activate the same Conda environment first (`conda activate duplexdraw`).
Install a CUDA-enabled PyTorch build compatible with your NVIDIA driver using the
[current official PyTorch selector](https://pytorch.org/get-started/locally/).
For example, the command on the PyTorch website may use pip *inside* this Conda environment.
Do not blindly install a fixed CUDA build: choose a build supported by your driver.

Then install the remaining dependencies:

```bash
conda activate duplexdraw
python -m pip install -r requirements.txt
# Install tmux once (choose an available option):
# conda install -c conda-forge tmux
# sudo apt-get install tmux
bash scripts/start_download_tmux.sh
# Observe: tmux attach -t duplexdraw-models
# Detach without stopping downloads: Ctrl+B, then D
# Logs: tail -f download_models.log
# ASR can use CPU to leave GPU RAM for text-to-image
MOCK_MODE=0 ASR_DEVICE=cpu EDIT_MODE=txt2img \
  uvicorn app.server:app --host 127.0.0.1 --port 8000
```

The above script downloads into `/disk/yaningtian/models/` by default, continuing automatically after network interruptions. It retries every 30 seconds, including if a download fails. You can override the directory by setting `MODELS_DIR`. **Permanent authorization or model access failures also cause retries**, so inspect the log if the same error repeats. Download completion is recorded in `download_models.log` after the tmux session exits. To force the application to load those files, set:

```bash
ASR_MODEL=/disk/yaningtian/models/paraformer-zh-streaming IMAGE_MODEL=/disk/yaningtian/models/sd-turbo \
  MOCK_MODE=0 ASR_DEVICE=cpu uvicorn app.server:app --host 127.0.0.1 --port 8000
```

Depending on FunASR model registration and installed release, direct local Hugging Face path can need `hub="hf"` adjustment. If this fails, use public model IDs and their standard cache instead. First startup performs model loading and may access network.

### Optional img2img

```bash
MOCK_MODE=0 EDIT_MODE=img2img ASR_DEVICE=cpu uvicorn app.server:app --host 127.0.0.1 --port 8000
```

This reuses the prior displayed image as an Img2Img starting point (`steps=2, strength=0.5`), which may improve visual persistence but is not true localized editing. It can also leave remnants of objects the user wanted removed.

### System interface

WebSocket: `/ws`; browser transmits raw `s16le` mono 16kHz binary buffers.
Text commands:

```json
{"type":"text","value":"画一只猫"}
{"type":"flush"}
{"type":"reset"}
```

Server events: `ready`, `transcript`, `scheduled`, `working`, `image`, `error`, `reset_done`. Image event contains base64 PNG and queue/render timing. ASR results are **incremental chunks**, not full transcript replacements.

## 3. Key limitations / research next steps

1. **Controller quality**: rule-based Chinese slots cover a small demo vocabulary. Replace `SceneController` with structured intent slots, scene graph, or trained WAIT/GENERATE/UPDATE/CANCEL policy. Current system can produce unnecessary updates and misses many corrections.
2. **Cancellation**: the latest-wins policy drops stale **finished results**, but Diffusers is already running on GPU. Add step-level cancellation (pipeline callback) or rapid latent reuse; measure actual saved GPU time.
3. **Visual consistency**: plain txt2img redraws; optional img2img keeps more structure but is not instruction-following object-level editing. Add SemanticDraw/region-aware editors.
4. **Resource contention**: `ASR_DEVICE=cpu` is preferred on a single GPU; on-device and distributed layouts need measurement.
5. **Latency**: 600ms refers to input *audio chunk size*, not guaranteed end-to-end word or image latency. Measure mic timestamp → stable text → instruction decision → rendered image.
6. **Single-user**: built for local development. Shared rendering lock, websocket authentication, throughput, request limits, persistent logging, and proper GPU-worker isolation are not production-ready.
7. **Audio**: browser uses simple linear interpolation resampling, not a production-grade DSP library. Add proper resampler, echo/VAD and timestamping for publication-quality results.
8. **No results guaranteed**: CUDA libraries, system versions and weights not downloaded or tested in this environment; test on your target machine.

## Conda environment management

```bash
conda activate duplexdraw                 # enter environment
conda deactivate                         # leave environment
conda env list                           # list environments
conda env remove -n duplexdraw          # remove environment when no longer needed
```

The bundled `environment.yml` installs Python 3.11 and pip only. This is deliberate:
CUDA-enabled PyTorch should be installed for the target driver/GPU before
`requirements.txt`, rather than relying on a potentially incompatible generic build.
For macOS/CPU-only development, use mock mode; GPU image generation instructions here
assume an NVIDIA Linux setup.

## 4. Testing

```bash
python -m unittest discover -s tests -v
python -m compileall -q app
```

## 5. Models and licensing

- ASR: https://huggingface.co/funasr/paraformer-zh-streaming ; code https://github.com/modelscope/FunASR
- T2I: https://huggingface.co/stabilityai/sd-turbo ; code https://github.com/huggingface/diffusers
- Alternative T2I: https://huggingface.co/Tongyi-MAI/Z-Image-Turbo (large; **requires a separate rendering adapter**, not a drop-in replacement of the SD-Turbo pipeline)
- Alternative image controller: https://github.com/ironjr/semantic-draw

Review third-party model licenses and acceptable-use policies before commercial distribution. In particular, SD-Turbo is under Stability AI license terms; do not assume Apache-2.0.
