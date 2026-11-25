"""Full-duplex websocket pipeline for speech-driven image generation."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import re
import secrets
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .audio import AudioResampler, VoiceActivitySegmenter
from .control import SceneController
from .engines import (
    ASRResult,
    ImageRenderer,
    RenderCancelled,
    StreamingASR,
    image_to_bytes,
    image_to_png_bytes,
    is_oom_error,
)
from .planner import HybridScenePlanner, ScenePlan

WEB = Path(__file__).resolve().parent.parent / "web"
SESSION_RE = re.compile(r"^[A-Za-z0-9_-]{8,80}$")


async def _png_base64(image) -> str:
    data = await asyncio.to_thread(image_to_png_bytes, image)
    return base64.b64encode(data).decode("ascii")


@dataclass
class Snapshot:
    revision: int
    prompt: str
    image: Any


@dataclass
class SessionState:
    session_id: str
    planner: HybridScenePlanner = field(default_factory=HybridScenePlanner)
    transcript: str = ""
    current_prompt: str = ""
    revision: int = 0
    epoch: int = 0
    previous_img: Any = None
    snapshots: list[Snapshot] = field(default_factory=list)
    pending_revision: int | None = None
    connection_epoch: int = 0
    render_cancel: threading.Event | None = None
    last_seen: float = field(default_factory=time.monotonic)
    seed: int = field(default_factory=lambda: secrets.randbelow(2**31 - 1))

    def touch(self) -> None:
        self.last_seen = time.monotonic()

    def rebase_planner(self) -> None:
        self.planner = HybridScenePlanner(SceneController())
        if self.current_prompt:
            self.planner.local.add(self.current_prompt, self.revision)

    def reset(self) -> None:
        self.epoch += 1
        self.transcript = ""
        self.current_prompt = ""
        self.previous_img = None
        self.snapshots.clear()
        self.pending_revision = None
        self.revision += 1
        self.planner = HybridScenePlanner(SceneController())
        self.touch()

    def undo(self) -> Snapshot | None:
        self.epoch += 1
        if self.snapshots:
            self.snapshots.pop()
        restored = self.snapshots[-1] if self.snapshots else None
        self.previous_img = restored.image if restored else None
        self.current_prompt = restored.prompt if restored else ""
        self.revision += 1
        self.rebase_planner()
        self.touch()
        return restored

    def restore_published(self) -> Snapshot | None:
        """Discard an unpublished revision while retaining the displayed image."""
        self.epoch += 1
        self.pending_revision = None
        restored = self.snapshots[-1] if self.snapshots else None
        self.previous_img = restored.image if restored else None
        self.current_prompt = restored.prompt if restored else ""
        self.revision += 1
        self.rebase_planner()
        self.touch()
        return restored


def _new_metrics() -> dict[str, int]:
    return {
        "connections": 0,
        "generated": 0,
        "cancelled": 0,
        "failed": 0,
        "planner_fallbacks": 0,
        "audio_overruns": 0,
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.started_at = time.time()
    app.state.metrics = _new_metrics()
    app.state.sessions: dict[str, SessionState] = {}
    app.state.asr = await asyncio.to_thread(StreamingASR)
    app.state.renderer = await asyncio.to_thread(ImageRenderer)
    await asyncio.to_thread(app.state.renderer.prepare)
    ttl = float(os.getenv("SESSION_TTL_SECONDS", "1800"))

    async def reap_sessions() -> None:
        while True:
            await asyncio.sleep(60)
            cutoff = time.monotonic() - ttl
            expired = [
                key
                for key, value in app.state.sessions.items()
                if value.last_seen < cutoff
            ]
            for key in expired:
                app.state.sessions.pop(key, None)

    reaper = asyncio.create_task(reap_sessions())
    try:
        yield
    finally:
        reaper.cancel()
        await asyncio.gather(reaper, return_exceptions=True)


app = FastAPI(title="DuplexDraw", version="2.1.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=WEB), name="static")


@app.get("/")
async def index():
    return FileResponse(WEB / "index.html")


@app.get("/healthz")
async def healthz():
    ready = hasattr(app.state, "renderer") and hasattr(app.state, "asr")
    return JSONResponse(
        {"status": "ok" if ready else "starting", "ready": ready},
        status_code=200 if ready else 503,
    )


@app.get("/api/status")
async def status():
    renderer = app.state.renderer
    return {
        "ready": True,
        "mock": renderer.mock,
        "image_backend": renderer.backend,
        "image_device": renderer.device,
        "compile_status": renderer.compile_status,
        "active_sessions": len(app.state.sessions),
        "uptime_seconds": round(time.time() - app.state.started_at),
        "metrics": dict(app.state.metrics),
    }


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    requested_id = ws.query_params.get("session_id", "")
    session_id = (
        requested_id
        if SESSION_RE.fullmatch(requested_id)
        else secrets.token_urlsafe(18)
    )
    session = app.state.sessions.get(session_id)
    restored = session is not None
    if session is None:
        session = SessionState(session_id)
        app.state.sessions[session_id] = session
    else:
        # A reconnected tab takes over. It must not race old websocket tasks.
        if session.render_cancel is not None:
            session.render_cancel.set()
        # A disconnected owner cannot publish its in-flight candidate. Restore
        # the last displayed scene before transferring ownership.
        if session.pending_revision is not None:
            session.restore_published()
        else:
            session.rebase_planner()
    session.connection_epoch += 1
    connection_epoch = session.connection_epoch
    session.touch()
    app.state.metrics["connections"] += 1

    asr = app.state.asr.create_session()
    renderer = app.state.renderer
    resampler = AudioResampler()
    vad = VoiceActivitySegmenter(end_ms=int(os.getenv("SPEECH_END_MS", "600")))
    send_lock = asyncio.Lock()
    audio_queue: asyncio.Queue[tuple[str, bytes]] = asyncio.Queue(maxsize=40)
    semantic_queue: asyncio.Queue[tuple[str, float, int]] = asyncio.Queue()
    wake_render = asyncio.Event()
    pending_parts: list[str] = []
    first_pending_at: float | None = None
    last_pending_at: float | None = None
    latest: tuple[int, ScenePlan, float, float, int] | None = None
    current_cancel: threading.Event | None = None
    last_attempted_revision = -1
    closed = False
    warned_planner = False
    semantic_generation = 0
    audio_started = False
    speaking = False
    protocol_v2 = ws.query_params.get("protocol") == "2"
    progressive = protocol_v2 and os.getenv("PROGRESSIVE_RENDER", "1") == "1"
    max_pending = float(os.getenv("MAX_PENDING_MS", "2000")) / 1000
    render_debounce = float(os.getenv("RENDER_DEBOUNCE_MS", "50")) / 1000

    async def send(payload: dict) -> None:
        if closed or not owns_session():
            return
        async with send_lock:
            try:
                await ws.send_json(payload)
            except (RuntimeError, WebSocketDisconnect):
                pass

    def owns_session() -> bool:
        return session.connection_epoch == connection_epoch

    def cancel_render() -> bool:
        token = session.render_cancel
        if token is not None and not token.is_set():
            token.set()
            return True
        return False

    async def commit_pending(reason: str) -> None:
        nonlocal first_pending_at, last_pending_at, semantic_generation
        if not pending_parts:
            return
        utterance = "".join(pending_parts).strip()
        pending_parts.clear()
        started_at = first_pending_at or time.monotonic()
        first_pending_at = None
        last_pending_at = None
        if utterance:
            semantic_generation += 1
            await semantic_queue.put((utterance, started_at, semantic_generation))
            await send({"type": "utterance", "text": utterance, "reason": reason})

    async def accept_asr(results: list[ASRResult]) -> None:
        nonlocal first_pending_at, last_pending_at
        for result in results:
            if not result.text:
                continue
            now = time.monotonic()
            if first_pending_at is None:
                first_pending_at = now
            last_pending_at = now
            pending_parts.append(result.text)
            session.transcript += result.text
            session.touch()
            await send(
                {
                    "type": "transcript",
                    "text": session.transcript,
                    "final": result.is_final,
                }
            )
            if result.text.rstrip().endswith(("。", "！", "？", ".", "!", "?")):
                await commit_pending("punctuation")

    async def flush_asr(reason: str) -> None:
        results = await asyncio.to_thread(asr.flush)
        await accept_asr(results)
        await commit_pending(reason)

    async def audio_loop() -> None:
        nonlocal asr, speaking
        while True:
            kind, payload = await audio_queue.get()
            if kind == "stop":
                return
            if not owns_session():
                return
            if kind == "flush":
                await flush_asr("flush")
                speaking = False
                continue
            pcm16 = resampler.process(payload)
            if not pcm16:
                continue
            # Feed the entire packet before finalizing a VAD boundary. The old
            # ordering finalized first, moving the final 100ms packet into the
            # next utterance and truncating words at packet boundaries.
            results = await asyncio.to_thread(asr.feed, pcm16)
            await accept_asr(results)
            for signal in vad.feed(pcm16):
                if signal.kind == "speech_start":
                    speaking = True
                    interrupted = cancel_render()
                    await send(
                        {"type": "speech_start", "interrupted_render": interrupted}
                    )
                elif signal.kind == "speech_end":
                    speaking = False
                    await send({"type": "speech_end"})
                    await flush_asr("silence")

    async def commit_loop() -> None:
        while True:
            await asyncio.sleep(0.05)
            if not owns_session():
                return
            if (
                first_pending_at is not None
                and time.monotonic() - first_pending_at >= max_pending
            ):
                await commit_pending("max_wait")

    async def publish_restored(snapshot: Snapshot | None, reason: str) -> None:
        if snapshot is None:
            await send(
                {"type": "reset_done", "reason": reason, "revision": session.revision}
            )
            return
        await send(
            {
                "type": "image",
                "revision": snapshot.revision,
                "prompt": snapshot.prompt,
                "png_base64": await _png_base64(snapshot.image),
                "restored": True,
                "queue_ms": 0,
                "render_ms": 0,
                "planning_ms": 0,
                "end_to_end_ms": 0,
            }
        )

    async def apply_control(operation: str) -> None:
        nonlocal \
            latest, \
            asr, \
            current_cancel, \
            first_pending_at, \
            last_pending_at, \
            semantic_generation
        cancel_render()
        semantic_generation += 1
        latest = None
        wake_render.clear()
        if operation == "reset":
            session.reset()
            asr = app.state.asr.create_session()
            pending_parts.clear()
            first_pending_at = None
            last_pending_at = None
            while not semantic_queue.empty():
                try:
                    semantic_queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
            await publish_restored(None, "reset")
        elif operation == "undo":
            if session.pending_revision is not None:
                await publish_restored(session.restore_published(), "undo_pending")
            else:
                await publish_restored(session.undo(), "undo")

    async def semantic_loop() -> None:
        nonlocal latest, warned_planner
        while True:
            utterance, utterance_started, generation = await semantic_queue.get()
            if not owns_session():
                return
            planning_epoch = session.epoch
            prior_pending = session.pending_revision
            session.revision += 1
            revision = session.revision
            session.pending_revision = revision
            planning_started = time.monotonic()
            await send({"type": "planning", "revision": revision, "text": utterance})
            try:
                plan, warning = await session.planner.plan(
                    session.current_prompt,
                    [snapshot.prompt for snapshot in session.snapshots],
                    utterance,
                    revision,
                )
            except Exception as exc:  # noqa: BLE001 - keep planning worker alive
                if session.pending_revision == revision:
                    session.pending_revision = None
                await send(
                    {
                        "type": "error",
                        "revision": revision,
                        "message": f"场景理解失败，可继续输入：{type(exc).__name__}",
                    }
                )
                continue
            if not owns_session():
                return
            planning_ms = round((time.monotonic() - planning_started) * 1000)
            if warning:
                app.state.metrics["planner_fallbacks"] += 1
                if not warned_planner:
                    warned_planner = True
                    await send(
                        {"type": "warning", "message": warning, "fallback": "local"}
                    )
            if plan is None or plan.operation == "noop":
                if session.pending_revision == revision:
                    session.pending_revision = None
                await send(
                    {
                        "type": "noop",
                        "revision": revision,
                        "message": "本次指令未产生场景变化或尚未完整，请继续补充描述",
                    }
                )
                continue
            if planning_epoch != session.epoch:
                continue
            if plan.operation in {"reset", "undo"}:
                if session.pending_revision == revision:
                    session.pending_revision = prior_pending
                await apply_control(plan.operation)
                continue
            if generation != semantic_generation:
                if session.pending_revision == revision:
                    session.pending_revision = None
                await send(
                    {
                        "type": "cancelled",
                        "revision": revision,
                        "reason": "newer_utterance",
                    }
                )
                continue
            session.current_prompt = plan.prompt
            session.touch()
            cancel_render()
            latest = (
                session.epoch,
                plan,
                time.monotonic(),
                utterance_started,
                planning_ms,
            )
            wake_render.set()
            await send(
                {
                    "type": "scheduled",
                    "revision": plan.revision,
                    "operation": plan.operation,
                    "prompt": plan.prompt,
                    "source": plan.source,
                    "planning_ms": planning_ms,
                }
            )

    async def render_loop() -> None:
        nonlocal current_cancel, last_attempted_revision
        while True:
            await wake_render.wait()
            wake_render.clear()
            if render_debounce:
                await asyncio.sleep(render_debounce)
            item = latest
            if item is None or not owns_session():
                continue
            job_epoch, plan, enqueued_at, utterance_started, planning_ms = item
            if plan.revision == last_attempted_revision:
                continue
            last_attempted_revision = plan.revision
            token = threading.Event()
            current_cancel = token
            session.render_cancel = token
            # Capture the formal reference once for both stages.
            reference = session.previous_img if plan.operation == "edit" else None

            def valid(token=token, item=item, job_epoch=job_epoch) -> bool:
                return (
                    owns_session()
                    and not token.is_set()
                    and latest is item
                    and session.epoch == job_epoch
                )

            try:
                for stage in ["preview", "final"] if progressive else ["final"]:
                    if stage == "final" and progressive:
                        # No final rendering while speaking or while newer semantics
                        # are pending. A new utterance cancels this candidate.
                        while speaking or pending_parts or not semantic_queue.empty():
                            if not valid():
                                raise RenderCancelled("new speech or scene")
                            await asyncio.sleep(0.02)
                    if not valid():
                        raise RenderCancelled("superseded")
                    size = (
                        512
                        if stage == "preview"
                        else int(os.getenv("IMAGE_WIDTH", "768"))
                    )
                    height = (
                        512
                        if stage == "preview"
                        else int(os.getenv("IMAGE_HEIGHT", "768"))
                    )
                    started_at = time.monotonic()
                    await send(
                        {
                            "type": "working",
                            "revision": plan.revision,
                            "stage": stage,
                            "prompt": plan.prompt,
                        }
                    )
                    try:
                        image = await asyncio.to_thread(
                            renderer.render,
                            plan.render_prompt,
                            reference,
                            token,
                            size,
                            height,
                            session.seed,
                        )
                    except RenderCancelled:
                        raise
                    except Exception as exc:
                        if token.is_set():
                            raise RenderCancelled("superseded") from exc
                        if is_oom_error(exc):
                            renderer.recover_from_oom()
                            size = height = 512
                        elif not renderer.mock and renderer.disable_compile():
                            pass
                        else:
                            raise
                        image = await asyncio.to_thread(
                            renderer.render,
                            plan.render_prompt,
                            reference,
                            token,
                            size,
                            height,
                            session.seed,
                        )
                    render_ms = round((time.monotonic() - started_at) * 1000)
                    if not valid():
                        raise RenderCancelled("superseded before encoding")
                    encode_started = time.monotonic()
                    encoded = await asyncio.to_thread(
                        image_to_bytes, image, stage == "preview"
                    )
                    data = base64.b64encode(encoded).decode("ascii")
                    if not valid():
                        raise RenderCancelled("superseded during encoding")
                    payload = {
                        "type": "image",
                        "revision": plan.revision,
                        "stage": stage,
                        "prompt": plan.prompt,
                        "source": plan.source,
                        "queue_ms": round((started_at - enqueued_at) * 1000),
                        "planning_ms": planning_ms,
                        "render_ms": render_ms,
                        "encode_ms": round((time.monotonic() - encode_started) * 1000),
                        "end_to_end_ms": round(
                            (time.monotonic() - utterance_started) * 1000
                        ),
                    }
                    if protocol_v2:
                        payload.update(
                            image_base64=data,
                            mime_type=(
                                "image/webp" if stage == "preview" else "image/png"
                            ),
                        )
                    else:
                        payload["png_base64"] = data
                    if stage == "final":
                        session.previous_img = image
                        session.pending_revision = None
                        session.snapshots.append(
                            Snapshot(plan.revision, plan.prompt, image)
                        )
                        session.snapshots[:] = session.snapshots[-10:]
                        session.touch()
                        app.state.metrics["generated"] += 1
                    await send(payload)
            except RenderCancelled:
                app.state.metrics["cancelled"] += 1
                await send(
                    {
                        "type": "cancelled",
                        "revision": plan.revision,
                        "reason": "superseded",
                    }
                )
            except Exception as exc:  # noqa: BLE001 - model boundary
                app.state.metrics["failed"] += 1
                await send(
                    {
                        "type": "error",
                        "message": f"render error: {type(exc).__name__}: {exc}",
                    }
                )
            finally:
                if session.pending_revision == plan.revision:
                    session.pending_revision = None
                if current_cancel is token:
                    current_cancel = None
                if session.render_cancel is token:
                    session.render_cancel = None

    tasks = [
        asyncio.create_task(audio_loop()),
        asyncio.create_task(commit_loop()),
        asyncio.create_task(semantic_loop()),
        asyncio.create_task(render_loop()),
    ]
    await send(
        {
            "type": "ready",
            "mock": renderer.mock,
            "sample_rate": 16_000,
            "session_id": session_id,
            "restored": restored,
            "llm_configured": session.planner.cloud.enabled,
        }
    )
    state_payload = {
        "type": "session_state",
        "session_id": session_id,
        "restored": restored,
        "transcript": session.transcript,
        "prompt": session.current_prompt,
        "revision": session.revision,
    }
    if session.previous_img is not None:
        state_payload["png_base64"] = await _png_base64(session.previous_img)
    await send(state_payload)

    try:
        while True:
            incoming = await ws.receive()
            if not owns_session():
                await ws.close(
                    code=4001, reason="session taken over by a newer connection"
                )
                break
            if incoming.get("type") == "websocket.disconnect":
                break
            if incoming.get("bytes") is not None:
                pcm = incoming["bytes"]
                if len(pcm) > 128_000:
                    await send({"type": "error", "message": "audio frame too large"})
                    continue
                try:
                    audio_started = True
                    audio_queue.put_nowait(("audio", pcm))
                except asyncio.QueueFull:
                    app.state.metrics["audio_overruns"] += 1
                    await send({"type": "warning", "message": "audio queue overrun"})
            elif incoming.get("text") is not None:
                try:
                    message = json.loads(incoming["text"])
                except (ValueError, TypeError):
                    continue
                kind = message.get("type")
                if kind == "audio_config":
                    fmt = str(message.get("format", "s16le")).lower()
                    try:
                        channels = int(message.get("channels", 1))
                    except (TypeError, ValueError):
                        channels = 0
                    if fmt != "s16le" or channels != 1:
                        await send(
                            {
                                "type": "error",
                                "message": "audio_config requires mono s16le PCM",
                            }
                        )
                    elif audio_started or not audio_queue.empty():
                        await send(
                            {
                                "type": "warning",
                                "message": "audio_config ignored after audio has started",
                            }
                        )
                    else:
                        try:
                            resampler = AudioResampler(
                                int(message.get("sample_rate", 16_000))
                            )
                        except (TypeError, ValueError) as exc:
                            await send({"type": "error", "message": str(exc)})
                elif kind == "text":
                    value = str(message.get("value", ""))[:2000].strip()
                    if value:
                        semantic_generation += 1
                        cancel_render()
                        session.transcript += value
                        session.touch()
                        await send(
                            {
                                "type": "transcript",
                                "text": session.transcript,
                                "final": True,
                            }
                        )
                        await semantic_queue.put(
                            (value, time.monotonic(), semantic_generation)
                        )
                elif kind == "flush":
                    await audio_queue.put(("flush", b""))
                elif kind in {"reset", "undo"}:
                    await apply_control(kind)
                elif kind == "ping":
                    await send({"type": "pong", "time": time.time()})
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        closed = True
        owns = owns_session()
        if owns:
            session.touch()
            cancel_render()
        try:
            audio_queue.put_nowait(("stop", b""))
        except asyncio.QueueFull:
            pass
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
