"""WebSocket duplex pipeline: audio is ingested while the GPU is rendering.

Run with: uvicorn app.server:app --host 127.0.0.1 --port 8000
"""
from __future__ import annotations

import asyncio
import base64
import json
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .control import SceneController, SceneUpdate
from .engines import ImageRenderer, StreamingASR, image_to_png_bytes

WEB = Path(__file__).resolve().parent.parent / "web"


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load/download models once per server process. Set MOCK_MODE=1 for a no-GPU smoke test.
    app.state.asr = await asyncio.to_thread(StreamingASR)
    app.state.renderer = await asyncio.to_thread(ImageRenderer)
    yield


app = FastAPI(title="DuplexDraw Starter", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=WEB), name="static")


@app.get("/")
async def index():
    return FileResponse(WEB / "index.html")


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    asr = app.state.asr.create_session()
    ctrl = SceneController()
    renderer = app.state.renderer
    send_lock = asyncio.Lock()
    wake = asyncio.Event()
    latest: tuple[int, SceneUpdate, float] | None = None
    epoch = 0
    previous_img = None
    min_interval = float(os.getenv("GEN_INTERVAL_SECONDS", "0.7"))

    async def send(payload: dict):
        async with send_lock:
            await ws.send_json(payload)

    async def ingest_text(text: str):
        nonlocal latest
        update = ctrl.add_text(text)
        await send({"type": "transcript", "text": ctrl.transcript})
        if update is not None:
            latest = (epoch, update, time.monotonic())
            wake.set()
            await send({"type": "scheduled", "revision": update.revision,
                        "operation": update.operation, "prompt": update.prompt})

    async def render_loop():
        nonlocal previous_img
        try:
            while True:
                await wake.wait()
                wake.clear()
                # Coalesce bursts of ASR updates before starting a new expensive job.
                if min_interval > 0:
                    await asyncio.sleep(min_interval)
                item = latest
                if item is None:
                    continue
                job_epoch, update, enqueued_at = item
                started_at = time.monotonic()
                await send({"type": "working", "revision": update.revision,
                            "prompt": update.prompt})
                try:
                    img = await asyncio.to_thread(renderer.render, update.prompt, previous_img)
                except Exception as exc:
                    await send({"type": "error", "message": f"render error: {exc}"})
                    continue
                # Latest-wins: outdated output is NEVER displayed. GPU execution is
                # NOT preempted: true sampling cancellation is a future improvement.
                if latest is not None and (latest[0], latest[1].revision) == (job_epoch, update.revision):
                    previous_img = img
                    payload = base64.b64encode(image_to_png_bytes(img)).decode("ascii")
                    await send({"type": "image", "revision": update.revision,
                                "prompt": update.prompt, "png_base64": payload,
                                "queue_ms": round((started_at - enqueued_at) * 1000),
                                "render_ms": round((time.monotonic() - started_at) * 1000)})
        except asyncio.CancelledError:
            pass

    worker = asyncio.create_task(render_loop())
    await send({"type": "ready", "mock": os.getenv("MOCK_MODE", "0") == "1",
                "sample_rate": 16000})
    try:
        while True:
            incoming = await ws.receive()
            if incoming.get("type") == "websocket.disconnect":
                break
            if incoming.get("bytes") is not None:
                pcm = incoming["bytes"]
                if len(pcm) > 64000:
                    await send({"type": "error", "message": "audio frame too large"})
                    continue
                for text in await asyncio.to_thread(asr.feed, pcm):
                    await ingest_text(text)
            elif incoming.get("text") is not None:
                try:
                    msg = json.loads(incoming["text"])
                except (ValueError, TypeError):
                    continue
                if msg.get("type") == "text":
                    # Diagnostic: test controller and generator before enabling mic.
                    await ingest_text(str(msg.get("value", ""))[:1000])
                elif msg.get("type") == "flush":
                    for text in await asyncio.to_thread(asr.flush):
                        await ingest_text(text)
                elif msg.get("type") == "reset":
                    epoch += 1  # invalidates in-flight image updates
                    latest = None
                    previous_img = None
                    ctrl = SceneController()
                    asr = app.state.asr.create_session()
                    await send({"type": "reset_done"})
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        worker.cancel()
        await asyncio.gather(worker, return_exceptions=True)
