"""Full-duplex websocket pipeline for speech-driven image generation."""

from __future__ import annotations

import asyncio
import base64
import inspect
import json
import math
import os
import re
import secrets
import struct
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .audio import AudioQualityTracker, AudioResampler, VoiceActivitySegmenter
from .engines import (
    CHUNK_SAMPLES,
    ASRResult,
    ASRSession,
    ImageRenderer,
    RenderCancelled,
    StreamingASR,
    image_to_bytes,
    image_to_png_bytes,
    is_oom_error,
)
from .incremental import IncrementalPlanner
from .scene import SceneState, clean_speech
from .semantics import (
    CommitPolicy,
    SemanticInput,
    SemanticLedger,
)
from .turn_state import TurnStateRouter

WEB = Path(__file__).resolve().parent.parent / "web"
SESSION_RE = re.compile(r"^[A-Za-z0-9_-]{8,80}$")
AUDIO_MAGIC = b"DDV1"
AUDIO_HEADER = struct.Struct("<4sIII")
CAPTURE_BOOLEAN_SETTINGS = {
    "echo_cancellation",
    "noise_suppression",
    "auto_gain_control",
}
CAPTURE_NUMERIC_SETTINGS = {"channel_count", "sample_rate"}
RENDER_PRESETS = {(512, 512), (768, 768), (1024, 1024)}


def default_render_dimensions() -> tuple[int, int]:
    try:
        dimensions = (
            int(os.getenv("IMAGE_WIDTH", "768")),
            int(os.getenv("IMAGE_HEIGHT", "768")),
        )
    except ValueError:
        return 768, 768
    return dimensions if dimensions in RENDER_PRESETS else (768, 768)


def pack_audio_frame(epoch: int, sequence: int, pcm: bytes) -> bytes:
    if len(pcm) % 2:
        raise ValueError("PCM payload must contain complete int16 samples")
    return AUDIO_HEADER.pack(AUDIO_MAGIC, epoch, sequence, len(pcm) // 2) + pcm


def unpack_audio_frame(frame: bytes) -> tuple[int, int, bytes]:
    if len(frame) < AUDIO_HEADER.size:
        raise ValueError("audio frame header is missing")
    magic, epoch, sequence, sample_count = AUDIO_HEADER.unpack_from(frame)
    pcm = frame[AUDIO_HEADER.size :]
    if magic != AUDIO_MAGIC or len(pcm) != sample_count * 2:
        raise ValueError("invalid ddpcm-v1 audio frame")
    return epoch, sequence, pcm


async def _run_in_executor(executor, function, *args):
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(executor, partial(function, *args))


def _feed_and_flush(asr: ASRSession, pcm: bytes) -> list[ASRResult]:
    results = asr.feed(pcm) if pcm else []
    results.extend(asr.flush())
    return results


async def _png_base64(image, executor=None) -> str:
    data = await _run_in_executor(executor, image_to_png_bytes, image)
    return base64.b64encode(data).decode("ascii")


def sanitize_capture_settings(raw: object) -> dict[str, bool | int | float]:
    """Keep diagnostic client settings JSON-safe and plausibly bounded."""
    if not isinstance(raw, dict):
        return {}
    sanitized: dict[str, bool | int | float] = {}
    for key in CAPTURE_BOOLEAN_SETTINGS:
        if isinstance(raw.get(key), bool):
            sanitized[key] = raw[key]
    for key in CAPTURE_NUMERIC_SETTINGS:
        value = raw.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        if not math.isfinite(value):
            continue
        if (key == "channel_count" and 1 <= value <= 8) or (
            key == "sample_rate" and 8_000 <= value <= 192_000
        ):
            sanitized[key] = int(value)
    return sanitized


class OfflineASRAdmission:
    """Prevent a timed-out native ASR call from building an executor backlog."""

    def __init__(self) -> None:
        self._lock = threading.Lock()

    def try_acquire(self) -> bool:
        return self._lock.acquire(blocking=False)

    def release(self) -> None:
        self._lock.release()


def _recognize_final_compatible(asr, pcm: bytes, language: str, context: tuple[str, ...]):
    """Keep test doubles and third-party backends using the v2.6 signature valid."""
    parameters = inspect.signature(asr.recognize_final).parameters
    if len(parameters) >= 3:
        return asr.recognize_final(pcm, language, context)
    return asr.recognize_final(pcm)


def _scene_context(scene: SceneState) -> tuple[str, ...]:
    """Bounded context for a future backend that explicitly supports hotwords."""
    values: list[str] = []

    def collect(value) -> None:
        if isinstance(value, str) and 1 < len(value) <= 24:
            values.append(value)
        elif isinstance(value, dict):
            for nested in value.values():
                collect(nested)
        elif isinstance(value, (list, tuple)):
            for nested in value:
                collect(nested)

    collect(scene.to_dict())
    return tuple(dict.fromkeys(values))[:20]


@dataclass
class Snapshot:
    revision: int
    prompt: str
    image: Any
    scene: SceneState


@dataclass(frozen=True)
class RenderPlan:
    revision: int
    operation: str
    prompt: str
    edit_instruction: str
    source: str = "local_fallback"
    width: int = 768
    height: int = 768

    @property
    def render_prompt(self) -> str:
        if self.operation == "edit" and self.edit_instruction:
            return f"{self.prompt}。本轮编辑：{self.edit_instruction}"
        return self.prompt


@dataclass(frozen=True)
class PrivatePlan:
    text: str
    signature: tuple[tuple[str, str, str, str], ...]
    base_version: int
    task: asyncio.Task


@dataclass
class SessionState:
    session_id: str
    planner: IncrementalPlanner = field(default_factory=IncrementalPlanner)
    scene: SceneState = field(default_factory=SceneState)
    semantic_ledger: SemanticLedger = field(default_factory=SemanticLedger)
    waiting_text: str = ""
    diagnostics: deque = field(default_factory=lambda: deque(maxlen=200))
    semantic_busy: bool = False
    resume_pending: bool = False
    transcript: str = ""
    transcript_segments: dict[str, str] = field(default_factory=dict)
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
    render_width: int = field(default_factory=lambda: default_render_dimensions()[0])
    render_height: int = field(default_factory=lambda: default_render_dimensions()[1])

    def touch(self) -> None:
        self.last_seen = time.monotonic()

    def rebase_planner(self) -> None:
        self.planner = IncrementalPlanner()

    def reset(self) -> None:
        self.epoch += 1
        self.transcript = ""
        self.transcript_segments.clear()
        self.current_prompt = ""
        self.previous_img = None
        self.snapshots.clear()
        self.scene = SceneState()
        self.semantic_ledger.rebase(self.scene)
        self.waiting_text = ""
        self.semantic_busy = False
        self.resume_pending = False
        self.pending_revision = None
        self.revision += 1
        self.planner = IncrementalPlanner()
        self.touch()

    def undo(self) -> Snapshot | None:
        self.epoch += 1
        if self.snapshots:
            self.snapshots.pop()
        restored = self.snapshots[-1] if self.snapshots else None
        self.previous_img = restored.image if restored else None
        self.current_prompt = restored.prompt if restored else ""
        self.scene = restored.scene.clone() if restored else SceneState()
        self.semantic_ledger.rebase(self.scene)
        self.waiting_text = ""
        self.pending_revision = None
        self.resume_pending = False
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
        self.scene = restored.scene.clone() if restored else SceneState()
        self.semantic_ledger.rebase(self.scene)
        self.waiting_text = ""
        self.resume_pending = False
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
        "audio_frames": 0,
        "audio_resyncs": 0,
        "asr_offline_corrections": 0,
        "asr_stream_dispatches": 0,
        "asr_stream_inference_ms": 0,
        "asr_offline_dispatches": 0,
        "asr_offline_inference_ms": 0,
        "asr_offline_busy_fallbacks": 0,
        "image_dispatches": 0,
        "semantic_speculations": 0,
        "semantic_speculation_hits": 0,
        "semantic_speculation_invalidations": 0,
        "asr_finalization_timeouts": 0,
        "stale_candidate_escapes": 0,
        "semantic_queue_compactions": 0,
        "ledger_compactions": 0,
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.started_at = time.time()
    app.state.metrics = _new_metrics()
    app.state.sessions: dict[str, SessionState] = {}
    app.state.streaming_asr_executor = ThreadPoolExecutor(
        max_workers=1, thread_name_prefix="duplexdraw-streaming-asr"
    )
    app.state.offline_asr_executor = ThreadPoolExecutor(
        max_workers=1, thread_name_prefix="duplexdraw-offline-asr"
    )
    app.state.offline_asr_admission = OfflineASRAdmission()
    app.state.image_executor = ThreadPoolExecutor(
        max_workers=1, thread_name_prefix="duplexdraw-image"
    )
    app.state.asr = await _run_in_executor(
        app.state.streaming_asr_executor, StreamingASR
    )
    app.state.renderer = await _run_in_executor(
        app.state.image_executor, ImageRenderer
    )
    await _run_in_executor(app.state.image_executor, app.state.renderer.prepare)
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
        for executor in (
            app.state.streaming_asr_executor,
            app.state.offline_asr_executor,
            app.state.image_executor,
        ):
            executor.shutdown(wait=True, cancel_futures=True)


app = FastAPI(title="DuplexDraw", version="2.7.0", lifespan=lifespan)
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
        "asr_capabilities": app.state.asr.public_capabilities()
        if hasattr(app.state.asr, "public_capabilities")
        else {},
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
        session.pending_revision = None
        session.semantic_busy = False
        session.rebase_planner()
    session.connection_epoch += 1
    connection_epoch = session.connection_epoch
    session.touch()
    app.state.metrics["connections"] += 1

    asr = app.state.asr.create_session()
    renderer = app.state.renderer
    resampler = AudioResampler()
    vad = VoiceActivitySegmenter(end_ms=int(os.getenv("SPEECH_END_MS", "450")))
    send_lock = asyncio.Lock()
    audio_queue: asyncio.Queue[tuple[int, str, bytes, int]] = asyncio.Queue(maxsize=40)
    offline_queue: asyncio.Queue[
        tuple[int, int, ASRSession, ASRResult, bytes, PrivatePlan | None, str]
    ] = (
        asyncio.Queue(maxsize=8)
    )
    semantic_queue: asyncio.Queue[SemanticInput] = asyncio.Queue(
        maxsize=int(os.getenv("SEMANTIC_QUEUE_MAX", "8"))
    )
    wake_render = asyncio.Event()
    pending_segments: dict[str, str] = {}
    pending_candidate_id: str | None = None
    pending_asr_revision = 0
    revised_segments: set[str] = set()
    first_pending_at: float | None = None
    latest: tuple[int, RenderPlan, float, float, int] | None = None
    last_attempted_revision = -1
    closed = False
    warned_planner = False
    planning_task: asyncio.Task | None = None
    audio_started = False
    audio_configured = False
    configured_epoch = -1
    expected_audio_sequence = 0
    input_generation = 0
    configured_rate = 16_000
    configured_language = "zh"
    capture_settings: dict[str, Any] = {}
    quality = AudioQualityTracker()
    turn_state = TurnStateRouter(
        os.getenv("TURN_STATE_URL", ""),
        int(os.getenv("TURN_STATE_TIMEOUT_MS", "250")),
    )
    speaking = False
    seen_asr_events: set[tuple[str, int]] = set()
    protocol_v2 = ws.query_params.get("protocol") == "2"
    max_pending = float(os.getenv("MAX_PENDING_MS", "2000")) / 1000
    semantic_stable = float(os.getenv("SEMANTIC_STABLE_MS", "250")) / 1000
    last_pending_at: float | None = None
    transcript_limit = int(os.getenv("TRANSCRIPT_MAX_CHARS", "20000"))
    ledger_limit = int(os.getenv("SEMANTIC_LEDGER_MAX", "200"))
    render_debounce = float(os.getenv("RENDER_DEBOUNCE_MS", "50")) / 1000

    async def send(payload: dict) -> None:
        if closed or not owns_session():
            return
        async with send_lock:
            try:
                await ws.send_json(payload)
            except (RuntimeError, WebSocketDisconnect):
                pass

    def trace(stage: str, **fields) -> None:
        session.diagnostics.append(
            {
                "stage": stage,
                "time": time.time(),
                "revision": session.revision,
                **fields,
            }
        )

    def owns_session() -> bool:
        return session.connection_epoch == connection_epoch

    def cancel_render() -> bool:
        token = session.render_cancel
        if token is not None and not token.is_set():
            token.set()
            return True
        return False

    def cancel_planning() -> bool:
        task = planning_task
        if task is not None and not task.done():
            task.cancel()
            return True
        return False

    async def require_audio_resync(reason: str) -> None:
        nonlocal audio_configured, input_generation, audio_started
        audio_configured = False
        audio_started = False
        input_generation += 1
        while not audio_queue.empty():
            try:
                audio_queue.get_nowait()
            except asyncio.QueueEmpty:
                break
        app.state.metrics["audio_resyncs"] += 1
        await send(
            {
                "type": "audio_resync_required",
                "reason": reason,
                "next_stream_epoch": configured_epoch + 1,
            }
        )

    def trim_transcript(active_segment: str = "") -> None:
        if active_segment and len(
            session.transcript_segments.get(active_segment, "")
        ) > transcript_limit:
            session.transcript_segments[active_segment] = (
                session.transcript_segments[active_segment][-transcript_limit:]
            )
        while (
            sum(len(value) for value in session.transcript_segments.values())
            > transcript_limit
            and len(session.transcript_segments) > 1
        ):
            removable = next(
                (
                    key
                    for key in session.transcript_segments
                    if key != active_segment
                ),
                None,
            )
            if removable is None:
                break
            session.transcript_segments.pop(removable)
        session.transcript = "".join(session.transcript_segments.values())[
            -transcript_limit:
        ]

    async def enqueue_semantic(item: SemanticInput) -> None:
        if not semantic_queue.full():
            semantic_queue.put_nowait(item)
            return
        tail = semantic_queue._queue.pop()  # type: ignore[attr-defined]
        session.semantic_ledger.discard(tail.transaction_id, "superseded")
        combined_text = tail.text + item.text
        combined_segments = tuple(dict.fromkeys(tail.segment_ids + item.segment_ids))
        combined_revised = tuple(
            dict.fromkeys(tail.revised_segments + item.revised_segments)
        )
        transaction = session.semantic_ledger.new_candidate(
            session.scene,
            (session.waiting_text + combined_text)[-4000:],
            combined_segments,
            max(tail.asr_revision, item.asr_revision),
            "queue_compacted",
            item.transaction_id,
        )
        semantic_queue.put_nowait(
            SemanticInput(
                combined_text[-4000:],
                min(tail.started_at, item.started_at),
                transaction.transaction_id,
                combined_segments,
                max(tail.asr_revision, item.asr_revision),
                "queue_compacted",
                combined_revised,
            )
        )
        app.state.metrics["semantic_queue_compactions"] += 1

    async def commit_pending(
        reason: str,
        preplanned_decision=None,
        preplanned_ms: int = 0,
    ) -> None:
        nonlocal \
            first_pending_at, \
            last_pending_at, \
            pending_candidate_id, \
            pending_asr_revision
        if not pending_segments:
            return
        utterance = "".join(pending_segments.values()).strip()
        started_at = first_pending_at or time.monotonic()
        if utterance:
            cleaned = clean_speech(utterance)
            combined = session.waiting_text + cleaned
            should_plan, stability = CommitPolicy.should_plan(combined, reason)
            if reason in {"silence", "final", "flush", "punctuation"}:
                turn = await turn_state.classify(combined)
                if turn.state in {"incomplete", "backchannel", "empty"}:
                    should_plan = False
                    stability = (
                        "incomplete_clause"
                        if turn.state == "incomplete"
                        else "non_semantic_turn"
                    )
                trace(
                    "turn_state",
                    state=turn.state,
                    source=turn.source,
                    confidence=turn.confidence,
                )
            transaction = session.semantic_ledger.new_candidate(
                session.scene,
                combined,
                tuple(pending_segments),
                pending_asr_revision,
                stability,
                pending_candidate_id,
            )
            pending_candidate_id = transaction.transaction_id
            trace(
                "semantic_candidate",
                raw=utterance,
                cleaned=cleaned,
                reason=reason,
                stability=stability,
                transaction_id=transaction.transaction_id,
                segment_ids=list(pending_segments),
                asr_revision=pending_asr_revision,
                operations=[vars(op) for op in transaction.operations],
            )
            if not cleaned:
                session.semantic_ledger.discard(transaction.transaction_id)
                pending_segments.clear()
                pending_candidate_id = None
                first_pending_at = None
                await send(
                    {
                        "type": "noop",
                        "revision": session.revision,
                        "message": "已忽略语气词，画面保持不变",
                    }
                )
                return
            if not should_plan:
                if reason == "max_wait":
                    first_pending_at = time.monotonic()
                await send(
                    {
                        "type": "semantic",
                        "status": "candidate",
                        "text": combined,
                        "stability": stability,
                        "transaction": transaction.to_dict(),
                        "scene_version": session.scene.version,
                    }
                )
                if stability == "incomplete_clause" and reason in {
                    "silence",
                    "final",
                    "flush",
                    "punctuation",
                }:
                    await send(
                        {
                            "type": "noop",
                            "revision": session.revision,
                            "message": "等待补全描述，请继续说",
                            "status": "wait",
                        }
                    )
                return
            if (
                reason == "max_wait"
                and last_pending_at is not None
                and time.monotonic() - last_pending_at < semantic_stable
            ):
                return
            commands = {
                "撤销": "undo",
                "撤销上一步": "undo",
                "重置": "reset",
                "清空画布": "reset",
                "停止": "stop",
                "停止生成": "stop",
            }
            if cleaned in commands:
                session.semantic_ledger.discard(transaction.transaction_id)
                pending_segments.clear()
                pending_candidate_id = None
                first_pending_at = None
                await apply_control(commands[cleaned])
                return
            item = SemanticInput(
                cleaned,
                started_at,
                transaction.transaction_id,
                tuple(pending_segments),
                pending_asr_revision,
                reason,
                tuple(revised_segments),
                preplanned_decision,
                preplanned_ms,
            )
            pending_segments.clear()
            revised_segments.clear()
            pending_candidate_id = None
            pending_asr_revision = 0
            first_pending_at = None
            last_pending_at = None
            await enqueue_semantic(item)
            await send(
                {
                    "type": "utterance",
                    "text": cleaned,
                    "reason": reason,
                    "transaction_id": transaction.transaction_id,
                }
            )

    async def accept_asr(results: list[ASRResult]) -> None:
        nonlocal \
            first_pending_at, \
            last_pending_at, \
            pending_asr_revision, \
            pending_candidate_id
        for result in results:
            if not owns_session():
                return
            event_key = (result.segment_id, result.sequence)
            if result.segment_id and event_key in seen_asr_events:
                continue
            if result.segment_id:
                seen_asr_events.add(event_key)
                if len(seen_asr_events) > 2000:
                    seen_asr_events.clear()
                    seen_asr_events.add(event_key)
            trace(
                "asr",
                segment_id=result.segment_id,
                sequence=result.sequence,
                raw=result.text,
                hypothesis=result.hypothesis,
                final=result.is_final,
                asr_revision=result.revision,
                revised=result.revised,
                start_sample=result.start_sample,
                end_sample=result.end_sample,
            )
            if not result.text:
                if result.is_final:
                    await send(
                        {
                            "type": "transcript",
                            "text": session.transcript,
                            "final": True,
                            "segment_id": result.segment_id,
                            "sequence": result.sequence,
                            "asr_revision": result.revision,
                            "revised": result.revised,
                            "pass_type": result.pass_type,
                            "confidence": result.confidence,
                            "timestamps": result.timestamps,
                            "stable_prefix_length": result.stable_prefix_length,
                            "audio_start_ms": result.start_sample * 1000 // 16000,
                            "audio_end_ms": result.end_sample * 1000 // 16000,
                        }
                    )
                continue
            if session.transcript and not session.transcript_segments:
                session.transcript_segments["legacy"] = session.transcript
            previous = session.transcript_segments.get(result.segment_id, "")
            segment_text = (
                result.hypothesis
                if result.hypothesis
                else result.text
                if result.revised
                else previous + result.text
            )
            session.transcript_segments[result.segment_id] = segment_text
            trim_transcript(result.segment_id)
            session.touch()
            await send(
                {
                    "type": "transcript",
                    "text": session.transcript,
                    "final": result.is_final,
                    "segment_id": result.segment_id,
                    "sequence": result.sequence,
                    "asr_revision": result.revision,
                    "revised": result.revised,
                    "pass_type": result.pass_type,
                    "confidence": result.confidence,
                    "timestamps": result.timestamps,
                    "stable_prefix_length": result.stable_prefix_length,
                    "audio_start_ms": result.start_sample * 1000 // 16000,
                    "audio_end_ms": result.end_sample * 1000 // 16000,
                }
            )
            semantic_piece = segment_text if result.revised else result.text
            if clean_speech(semantic_piece):
                now = time.monotonic()
                if first_pending_at is None:
                    first_pending_at = now
                last_pending_at = now
                if result.revised:
                    pending_segments[result.segment_id] = segment_text
                    revised_segments.add(result.segment_id)
                    cancel_render()
                    cancel_planning()
                else:
                    pending_segments[result.segment_id] = (
                        pending_segments.get(result.segment_id, "") + result.text
                    )
                pending_asr_revision = max(pending_asr_revision, result.revision)
                candidate_text = session.waiting_text + clean_speech(
                    "".join(pending_segments.values())
                )
                transaction = session.semantic_ledger.new_candidate(
                    session.scene,
                    candidate_text,
                    tuple(pending_segments),
                    pending_asr_revision,
                    "collecting",
                    pending_candidate_id,
                )
                # The helper may create the first candidate for this window.
                if pending_candidate_id is None:
                    pending_candidate_id = transaction.transaction_id
                await send(
                    {
                        "type": "semantic",
                        "status": "candidate",
                        "text": candidate_text,
                        "stability": "collecting",
                        "transaction": transaction.to_dict(),
                        "scene_version": session.scene.version,
                    }
                )
            elif not pending_segments and not session.semantic_busy:
                await send(
                    {
                        "type": "noop",
                        "revision": session.revision,
                        "message": "已忽略语气词，画面保持不变",
                    }
                )
            if segment_text.rstrip().endswith(("。", "！", "？", ".", "!", "?")):
                await commit_pending("punctuation")

    async def audio_loop() -> None:
        nonlocal asr, speaking, resampler, vad, audio_started, quality
        frame_bytes = 16_000 * 20 // 1000 * 2
        pre_roll_frames = max(1, int(os.getenv("AUDIO_PREROLL_MS", "300")) // 20)
        maximum_bytes = int(os.getenv("ASR_MAX_UTTERANCE_SECONDS", "120")) * 32_000
        pre_roll: deque[bytes] = deque(maxlen=pre_roll_frames)
        frame_buffer = bytearray()
        utterance = bytearray()
        asr_dispatch_buffer = bytearray()
        asr_active = False
        active_generation = -1

        async def feed_asr(data: bytes, generation: int) -> None:
            if not data:
                return
            asr_dispatch_buffer.extend(data)
            byte_count = CHUNK_SAMPLES * 2
            dispatch_bytes = len(asr_dispatch_buffer) // byte_count * byte_count
            if not dispatch_bytes:
                return
            payload = bytes(asr_dispatch_buffer[:dispatch_bytes])
            del asr_dispatch_buffer[:dispatch_bytes]
            owner_asr = asr
            owner_epoch = session.epoch
            started = time.monotonic()
            results = await _run_in_executor(
                app.state.streaming_asr_executor, owner_asr.feed, payload
            )
            app.state.metrics["asr_stream_dispatches"] += 1
            app.state.metrics["asr_stream_inference_ms"] += round(
                (time.monotonic() - started) * 1000
            )
            if (
                owner_asr is asr
                and owner_epoch == session.epoch
                and generation == active_generation
            ):
                await accept_asr(results)

        async def finalize(reason: str, generation: int) -> None:
            nonlocal asr_active, utterance
            owner_asr = asr
            owner_epoch = session.epoch
            pcm = bytes(utterance)
            residual = bytes(asr_dispatch_buffer)
            asr_dispatch_buffer.clear()
            started = time.monotonic()
            results = await _run_in_executor(
                app.state.streaming_asr_executor,
                _feed_and_flush,
                owner_asr,
                residual,
            )
            app.state.metrics["asr_stream_dispatches"] += 1
            app.state.metrics["asr_stream_inference_ms"] += round(
                (time.monotonic() - started) * 1000
            )
            if (
                owner_asr is not asr
                or owner_epoch != session.epoch
                or generation != active_generation
            ):
                return
            await accept_asr(results)
            final_result = next((value for value in reversed(results) if value.is_final), None)
            if (
                final_result is not None
                and pcm
                and getattr(app.state.asr, "two_pass_ready", False)
            ):
                private_plan = None
                transaction = session.semantic_ledger.find(pending_candidate_id)
                combined = session.waiting_text + clean_speech(
                    "".join(pending_segments.values())
                )
                should_plan, _ = CommitPolicy.should_plan(combined, "final")
                if (
                    should_plan
                    and transaction is not None
                    and not session.semantic_busy
                    and semantic_queue.empty()
                ):
                    base = session.scene.clone()

                    async def plan_private():
                        started = time.monotonic()
                        decision = await session.planner.plan(base, combined)
                        return decision, round(
                            (time.monotonic() - started) * 1000
                        )

                    private_plan = PrivatePlan(
                        combined,
                        transaction.operation_signature,
                        base.version,
                        asyncio.create_task(plan_private()),
                    )
                    app.state.metrics["semantic_speculations"] += 1
                await send(
                    {
                        "type": "asr_finalizing",
                        "segment_id": final_result.segment_id,
                    }
                )
                await offline_queue.put(
                    (
                        generation,
                        owner_epoch,
                        owner_asr,
                        final_result,
                        pcm,
                        private_plan,
                        configured_language,
                    )
                )
            else:
                await commit_pending(reason)
            await send({"type": "audio_quality", **quality.snapshot()})
            utterance = bytearray()
            asr_active = False

        async def reset_pipeline(generation: int, source_rate: int) -> None:
            nonlocal \
                asr, \
                resampler, \
                vad, \
                speaking, \
                audio_started, \
                asr_active, \
                utterance, \
                active_generation
            asr = app.state.asr.create_session()
            resampler = AudioResampler(source_rate)
            vad = VoiceActivitySegmenter(
                end_ms=int(os.getenv("SPEECH_END_MS", "450"))
            )
            pre_roll.clear()
            frame_buffer.clear()
            asr_dispatch_buffer.clear()
            utterance = bytearray()
            speaking = False
            audio_started = False
            asr_active = False
            active_generation = generation
            quality.reset()

        async def process_pcm(pcm16: bytes, generation: int) -> None:
            nonlocal asr, asr_active, speaking, utterance
            frame_buffer.extend(pcm16)
            while len(frame_buffer) >= frame_bytes:
                frame = bytes(frame_buffer[:frame_bytes])
                del frame_buffer[:frame_bytes]
                was_active = asr_active
                signals = vad.feed(frame)
                if not was_active:
                    pre_roll.append(frame)
                if any(signal.kind == "speech_start" for signal in signals):
                    speaking = True
                    asr_active = True
                    initial = b"".join(pre_roll)
                    pre_roll.clear()
                    quality.reset()
                    quality.add(initial)
                    utterance.extend(initial)
                    await feed_asr(initial, generation)
                    interrupted = cancel_render()
                    await send(
                        {"type": "speech_start", "interrupted_render": interrupted}
                    )
                elif was_active:
                    quality.add(frame)
                    utterance.extend(frame)
                    await feed_asr(frame, generation)
                if any(signal.kind == "speech_end" for signal in signals):
                    speaking = False
                    await send({"type": "speech_end"})
                    await finalize("silence", generation)
                    pre_roll.clear()
                elif asr_active and len(utterance) >= maximum_bytes:
                    overlap = bytes(utterance[-pre_roll_frames * frame_bytes :])
                    await finalize("max_duration", generation)
                    asr = app.state.asr.create_session()
                    asr_active = True
                    speaking = True
                    quality.reset()
                    quality.add(overlap)
                    utterance.extend(overlap)
                    await feed_asr(overlap, generation)

        while True:
            generation, kind, payload, source_rate = await audio_queue.get()
            if kind == "stop":
                return
            if not owns_session():
                return
            if generation != active_generation:
                await reset_pipeline(generation, source_rate)
            if kind == "reset":
                continue
            if kind == "flush":
                tail = resampler.process(b"", final=True)
                if tail:
                    await process_pcm(tail, generation)
                if frame_buffer and asr_active:
                    residual = bytes(frame_buffer)
                    frame_buffer.clear()
                    utterance.extend(residual)
                    await feed_asr(residual, generation)
                if asr_active:
                    await finalize("flush", generation)
                resampler = AudioResampler(source_rate)
                vad.force_end()
                pre_roll.clear()
                frame_buffer.clear()
                audio_started = False
                continue
            pcm16 = resampler.process(payload)
            if pcm16:
                await process_pcm(pcm16, generation)

    async def offline_loop() -> None:
        async def fallback_to_streaming(
            private_plan: PrivatePlan | None, warning: str
        ) -> None:
            decision, planning_ms = await reusable_plan(private_plan)
            await commit_pending("final", decision, planning_ms)
            await send({"type": "warning", "message": warning})

        async def reusable_plan(
            private_plan: PrivatePlan | None,
            required_signature=None,
        ):
            if private_plan is None:
                return None, 0
            if (
                private_plan.base_version != session.scene.version
                or (
                    required_signature is not None
                    and private_plan.signature != required_signature
                )
            ):
                app.state.metrics["semantic_speculation_invalidations"] += 1
                private_plan.task.cancel()
                return None, 0
            try:
                result = await private_plan.task
                app.state.metrics["semantic_speculation_hits"] += 1
                return result
            except asyncio.CancelledError:
                if asyncio.current_task().cancelling():
                    raise
                return None, 0
            except Exception:  # noqa: BLE001 - speculative planner is optional
                return None, 0

        while True:
            (
                generation,
                owner_epoch,
                owner_asr,
                streaming_final,
                pcm,
                private_plan,
                language,
            ) = await offline_queue.get()
            if not owns_session():
                return
            if generation != input_generation or owner_epoch != session.epoch:
                if private_plan is not None:
                    private_plan.task.cancel()
                continue
            started = time.monotonic()
            admission = app.state.offline_asr_admission
            if not admission.try_acquire():
                app.state.metrics["asr_offline_busy_fallbacks"] += 1
                await fallback_to_streaming(
                    private_plan,
                    "offline ASR still completing a prior turn; using streaming transcript",
                )
                continue
            final_future = None
            try:
                timeout = float(
                    os.getenv("ASR_FINALIZATION_TIMEOUT_MS", "1200")
                ) / 1000
                loop = asyncio.get_running_loop()
                final_future = loop.run_in_executor(
                    app.state.offline_asr_executor,
                    _recognize_final_compatible,
                    owner_asr.asr,
                    pcm,
                    language,
                    _scene_context(session.scene),
                )
                # A timeout must not cancel a native model call (threads cannot
                # be force-cancelled). Keep admission closed until it really
                # exits, and use streaming fallback rather than queueing turns.
                def release_admission(completed, admission=admission) -> None:
                    try:
                        completed.exception()
                    except asyncio.CancelledError:
                        pass
                    admission.release()

                final_future.add_done_callback(release_admission)
                hypothesis = await asyncio.wait_for(
                    asyncio.shield(final_future), timeout=timeout
                )
                app.state.metrics["asr_offline_dispatches"] += 1
                app.state.metrics["asr_offline_inference_ms"] += round(
                    (time.monotonic() - started) * 1000
                )
                if (
                    generation != input_generation
                    or owner_epoch != session.epoch
                    or not owns_session()
                ):
                    if private_plan is not None:
                        private_plan.task.cancel()
                    continue
                if not hypothesis.text:
                    decision, planning_ms = await reusable_plan(private_plan)
                    await commit_pending("final", decision, planning_ms)
                    continue
                minimum_confidence = float(
                    os.getenv("ASR_MIN_FINAL_CONFIDENCE", "0.45")
                )
                if (
                    hypothesis.confidence is not None
                    and hypothesis.confidence < minimum_confidence
                ):
                    await send(
                        {
                            "type": "asr_finalized",
                            "segment_id": streaming_final.segment_id,
                            "revision": streaming_final.revision,
                            "corrected": False,
                            "accepted": False,
                            "confidence": hypothesis.confidence,
                            "latency_ms": round(
                                (time.monotonic() - started) * 1000
                            ),
                        }
                    )
                    decision, planning_ms = await reusable_plan(private_plan)
                    await commit_pending("final", decision, planning_ms)
                    continue
                revision = owner_asr.revise_final(streaming_final, hypothesis)
                await accept_asr([revision])
                transaction = session.semantic_ledger.find(pending_candidate_id)
                final_signature = (
                    transaction.operation_signature if transaction is not None else ()
                )
                decision, planning_ms = await reusable_plan(
                    private_plan, final_signature
                )
                await commit_pending("final", decision, planning_ms)
                if clean_speech(hypothesis.text) != clean_speech(streaming_final.hypothesis):
                    app.state.metrics["asr_offline_corrections"] += 1
                await send(
                    {
                        "type": "asr_finalized",
                        "segment_id": revision.segment_id,
                        "revision": revision.revision,
                        "corrected": clean_speech(hypothesis.text)
                        != clean_speech(streaming_final.hypothesis),
                        "accepted": True,
                        "confidence": hypothesis.confidence,
                        "language": getattr(hypothesis, "language", "") or language,
                        "backend": getattr(hypothesis, "backend", "paraformer"),
                        "latency_ms": round((time.monotonic() - started) * 1000),
                    }
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - optional final ASR fallback
                trace("offline_asr_error", error=repr(exc))
                if final_future is None:
                    admission.release()
                if isinstance(exc, TimeoutError):
                    app.state.metrics["asr_finalization_timeouts"] += 1
                await fallback_to_streaming(
                    private_plan, f"offline ASR fallback: {type(exc).__name__}"
                )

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
                "png_base64": await _png_base64(
                    snapshot.image, app.state.image_executor
                ),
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
            first_pending_at, \
            last_pending_at, \
            pending_candidate_id, \
            pending_asr_revision
        cancel_render()
        cancel_planning()
        latest = None
        wake_render.clear()
        session.semantic_busy = False
        session.waiting_text = ""
        pending_segments.clear()
        revised_segments.clear()
        pending_candidate_id = None
        pending_asr_revision = 0
        first_pending_at = None
        last_pending_at = None
        while not semantic_queue.empty():
            try:
                semantic_queue.get_nowait()
            except asyncio.QueueEmpty:
                break
        if operation == "reset":
            session.reset()
            asr = app.state.asr.create_session()
            while not audio_queue.empty():
                try:
                    audio_queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
            pending_segments.clear()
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
        elif operation == "stop":
            session.epoch += 1
            session.pending_revision = None
            session.resume_pending = False
            await send(
                {
                    "type": "noop",
                    "revision": session.revision,
                    "message": "已停止生成，保留当前场景",
                }
            )

    async def semantic_loop() -> None:
        nonlocal latest, warned_planner, planning_task
        while True:
            item = await semantic_queue.get()
            if not owns_session():
                return
            planning_epoch = session.epoch
            live_version = session.scene.version
            revoked_ids: list[str] = []
            if item.revised_segments:
                base, revoked_ids = session.semantic_ledger.preview_revoke(
                    item.revised_segments
                )
            else:
                base = session.scene.clone()
            combined = session.waiting_text + item.text
            session.semantic_busy = True
            planning_started = time.monotonic()
            request_revision = session.revision + 1
            await send(
                {"type": "planning", "revision": request_revision, "text": combined}
            )
            try:
                if item.preplanned_decision is not None:
                    decision = item.preplanned_decision
                    planning_ms = item.preplanned_ms
                else:
                    owner_task = asyncio.create_task(
                        session.planner.plan(base, combined)
                    )
                    planning_task = owner_task
                    try:
                        decision = await owner_task
                    except asyncio.CancelledError:
                        if asyncio.current_task().cancelling():
                            raise
                        session.semantic_ledger.discard(
                            item.transaction_id, "superseded"
                        )
                        trace("planning_discarded", reason="newer ASR revision")
                        continue
                    finally:
                        if planning_task is owner_task:
                            planning_task = None
                    planning_ms = round(
                        (time.monotonic() - planning_started) * 1000
                    )
                if not owns_session():
                    return
                if (
                    session.epoch != planning_epoch
                    or session.scene.version != live_version
                ):
                    trace("planning_discarded", reason="scene changed during planning")
                    continue
                trace(
                    "planning",
                    cleaned=combined,
                    source=decision.source,
                    status=decision.status,
                    operations=[vars(op) for op in decision.operations],
                    base_version=base.version,
                    planning_ms=planning_ms,
                    warning=decision.warning,
                    transaction_id=item.transaction_id,
                    revoked_transactions=revoked_ids,
                )
                if decision.warning:
                    app.state.metrics["planner_fallbacks"] += 1
                    if not warned_planner:
                        warned_planner = True
                        await send(
                            {
                                "type": "warning",
                                "message": decision.warning,
                                "fallback": "local",
                            }
                        )
                if decision.status in {"undo", "reset", "stop"}:
                    session.semantic_ledger.discard(item.transaction_id)
                    await apply_control(decision.status)
                    continue
                if decision.status == "wait":
                    # Never trust a model to rewrite the user's pending clause.
                    session.semantic_ledger.discard(item.transaction_id, "waiting")
                    session.waiting_text = combined[-4000:]
                    await send(
                        {
                            "type": "semantic",
                            "status": "wait",
                            "text": combined,
                            "transaction_id": item.transaction_id,
                            "scene_version": session.scene.version,
                        }
                    )
                    await send(
                        {
                            "type": "noop",
                            "revision": session.revision,
                            "message": "等待补全描述，请继续说",
                            "status": "wait",
                        }
                    )
                    continue
                session.waiting_text = ""
                candidate = base.apply(decision.operations)
                if (
                    decision.status == "noop"
                    or candidate.semantic_dict() == base.semantic_dict()
                ):
                    session.semantic_ledger.discard(item.transaction_id)
                    if revoked_ids:
                        candidate = session.semantic_ledger.revoke(revoked_ids)
                        trace(
                            "semantic_revoked",
                            transaction_ids=revoked_ids,
                            replacement_transaction=item.transaction_id,
                        )
                    if candidate.semantic_dict() != session.scene.semantic_dict():
                        decision = type(decision)(
                            "apply",
                            (),
                            source="asr_revision",
                        )
                    else:
                        await send(
                            {
                                "type": "noop",
                                "revision": session.revision,
                                "message": "场景没有变化，已保留当前画面",
                            }
                        )
                        continue
                else:
                    if revoked_ids:
                        session.semantic_ledger.revoke(revoked_ids)
                        trace(
                            "semantic_revoked",
                            transaction_ids=revoked_ids,
                            replacement_transaction=item.transaction_id,
                        )
                    transaction = session.semantic_ledger.commit(
                        item.transaction_id,
                        decision.operations,
                        decision.source,
                        base,
                        candidate,
                    )
                    trace(
                        "semantic_committed",
                        transaction_id=transaction.transaction_id,
                        segment_ids=list(transaction.segment_ids),
                        asr_revision=transaction.asr_revision,
                    )
                    compacted = session.semantic_ledger.compact(ledger_limit, 50)
                    if compacted:
                        app.state.metrics["ledger_compactions"] += compacted
                if revoked_ids:
                    await send(
                        {
                            "type": "semantic",
                            "status": "revoked",
                            "text": combined,
                            "transaction_id": item.transaction_id,
                            "revoked_transactions": revoked_ids,
                            "scene_version": base.version,
                        }
                    )
                # Commit semantics in order, independent of GPU publication.
                # Newer queued utterances build on this accepted scene.
                session.scene = candidate
                session.revision += 1
                session.pending_revision = session.revision
                session.resume_pending = True
                session.current_prompt = candidate.compile()
                session.touch()
                cancel_render()
                plan = RenderPlan(
                    session.revision,
                    "edit" if session.previous_img is not None else "generate",
                    session.current_prompt,
                    combined,
                    source=decision.source,
                    width=session.render_width,
                    height=session.render_height,
                )
                latest = (
                    session.epoch,
                    plan,
                    time.monotonic(),
                    item.started_at,
                    planning_ms,
                )
                wake_render.set()
                trace(
                    "scene_accepted",
                    scene_version=candidate.version,
                    prompt=plan.prompt,
                    transaction_id=item.transaction_id,
                )
                await send(
                    {
                        "type": "semantic",
                        "status": "accepted",
                        "text": combined,
                        "transaction_id": item.transaction_id,
                        "revoked_transactions": revoked_ids,
                        "scene_version": candidate.version,
                        "scene": candidate.to_dict(),
                    }
                )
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
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - keep worker alive
                session.semantic_ledger.discard(item.transaction_id, "failed")
                trace("planning_error", error=type(exc).__name__)
                await send(
                    {
                        "type": "error",
                        "message": f"场景理解失败，可继续输入：{type(exc).__name__}",
                    }
                )
            finally:
                if owns_session() and session.epoch == planning_epoch:
                    session.semantic_busy = False

    async def render_loop() -> None:
        nonlocal last_attempted_revision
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
            session.render_cancel = token
            # Capture the formal reference once for both stages.
            reference = session.previous_img if plan.operation == "edit" else None
            job_scene = session.scene.clone()

            def valid(token=token, item=item, job_epoch=job_epoch) -> bool:
                return (
                    owns_session()
                    and not token.is_set()
                    and latest is item
                    and session.epoch == job_epoch
                )

            try:
                stage = "final"
                if not valid():
                    raise RenderCancelled("superseded")
                width, height = plan.width, plan.height
                started_at = time.monotonic()
                trace(
                    "render_started",
                    render_revision=plan.revision,
                    render_stage=stage,
                    scene_version=job_scene.version,
                )
                await send(
                    {
                        "type": "working",
                        "revision": plan.revision,
                        "stage": stage,
                        "prompt": plan.prompt,
                    }
                )
                try:
                    image = await _run_in_executor(
                        app.state.image_executor,
                        renderer.render,
                        plan.render_prompt,
                        reference,
                        token,
                        width,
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
                        width = height = 512
                    elif not renderer.mock and renderer.disable_compile():
                        pass
                    else:
                        raise
                    image = await _run_in_executor(
                        app.state.image_executor,
                        renderer.render,
                        plan.render_prompt,
                        reference,
                        token,
                        width,
                        height,
                        session.seed,
                    )
                render_ms = round((time.monotonic() - started_at) * 1000)
                if not valid():
                    raise RenderCancelled("superseded before encoding")
                encode_started = time.monotonic()
                app.state.metrics["image_dispatches"] += 1
                encoded = await _run_in_executor(
                    app.state.image_executor, image_to_bytes, image, False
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
                    "width": width,
                    "height": height,
                    "encode_ms": round((time.monotonic() - encode_started) * 1000),
                    "end_to_end_ms": round(
                        (time.monotonic() - utterance_started) * 1000
                    ),
                }
                if protocol_v2:
                    payload.update(image_base64=data, mime_type="image/png")
                else:
                    payload["png_base64"] = data
                session.previous_img = image
                session.pending_revision = None
                session.resume_pending = False
                session.snapshots.append(
                    Snapshot(plan.revision, plan.prompt, image, job_scene)
                )
                session.snapshots[:] = session.snapshots[-10:]
                session.touch()
                app.state.metrics["generated"] += 1
                trace(
                    "image_published",
                    render_revision=plan.revision,
                    render_stage=stage,
                    scene_version=job_scene.version,
                    render_ms=render_ms,
                    encode_ms=payload["encode_ms"],
                )
                await send(payload)
            except RenderCancelled:
                trace("render_cancelled", render_revision=plan.revision)
                app.state.metrics["cancelled"] += 1
                await send(
                    {
                        "type": "cancelled",
                        "revision": plan.revision,
                        "reason": "superseded",
                    }
                )
            except Exception as exc:  # noqa: BLE001 - model boundary
                trace(
                    "render_error",
                    render_revision=plan.revision,
                    error=type(exc).__name__,
                )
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
                if session.render_cancel is token:
                    session.render_cancel = None

    tasks = [
        asyncio.create_task(audio_loop()),
        asyncio.create_task(offline_loop()),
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
            "llm_configured": session.planner.enabled,
            "audio_config_required": True,
            "audio_protocol": "ddpcm-v1",
            "max_client_buffer_bytes": 524_288,
            "two_pass_ready": getattr(app.state.asr, "two_pass_ready", False),
            "render_presets": [list(size) for size in sorted(RENDER_PRESETS)],
            "render_width": session.render_width,
            "render_height": session.render_height,
            "asr_capabilities": app.state.asr.public_capabilities()
            if hasattr(app.state.asr, "public_capabilities")
            else {},
        }
    )
    state_payload = {
        "type": "session_state",
        "session_id": session_id,
        "restored": restored,
        "transcript": session.transcript,
        "prompt": session.current_prompt,
        "revision": session.revision,
        "scene": session.scene.to_dict(),
        "pending_text": session.waiting_text,
        "diagnostics": list(session.diagnostics),
        "semantic_transactions": session.semantic_ledger.recent(),
        "published_revision": session.snapshots[-1].revision
        if session.snapshots
        else -1,
        "render_width": session.render_width,
        "render_height": session.render_height,
    }
    if session.previous_img is not None:
        state_payload["png_base64"] = await _png_base64(session.previous_img)
    await send(state_payload)
    if (
        session.resume_pending
        and session.current_prompt
        and (
            not session.snapshots
            or session.scene.semantic_dict()
            != session.snapshots[-1].scene.semantic_dict()
        )
    ):
        plan = RenderPlan(
            session.revision,
            "edit" if session.previous_img is not None else "generate",
            session.current_prompt,
            "恢复尚未完成的场景",
            source="recovery",
            width=session.render_width,
            height=session.render_height,
        )
        session.pending_revision = session.revision
        latest = (session.epoch, plan, time.monotonic(), time.monotonic(), 0)
        wake_render.set()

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
                frame = incoming["bytes"]
                if len(frame) > 128_000:
                    await send({"type": "error", "message": "audio frame too large"})
                    continue
                if not audio_configured:
                    await send(
                        {
                            "type": "audio_config_required",
                            "audio_protocol": "ddpcm-v1",
                        }
                    )
                    continue
                try:
                    epoch, sequence, pcm = unpack_audio_frame(frame)
                except ValueError as exc:
                    await require_audio_resync(str(exc))
                    continue
                if epoch != configured_epoch or sequence != expected_audio_sequence:
                    await require_audio_resync("audio sequence discontinuity")
                    continue
                expected_audio_sequence += 1
                try:
                    audio_started = True
                    audio_queue.put_nowait(
                        (input_generation, "audio", pcm, configured_rate)
                    )
                    app.state.metrics["audio_frames"] += 1
                except asyncio.QueueFull:
                    app.state.metrics["audio_overruns"] += 1
                    await require_audio_resync("audio queue overrun")
            elif incoming.get("text") is not None:
                try:
                    message = json.loads(incoming["text"])
                except (ValueError, TypeError):
                    continue
                kind = message.get("type")
                if kind == "audio_config":
                    requested_language = str(message.get("language", "zh")).lower()
                    fmt = str(message.get("format", "s16le")).lower()
                    try:
                        channels = int(message.get("channels", 1))
                        stream_epoch = int(message.get("stream_epoch", -1))
                        source_rate = int(message.get("sample_rate", 0))
                    except (TypeError, ValueError):
                        channels = 0
                        stream_epoch = -1
                        source_rate = 0
                    if (
                        fmt != "s16le"
                        or channels != 1
                        or message.get("audio_protocol") != "ddpcm-v1"
                    ):
                        await send(
                            {
                                "type": "error",
                                "message": "audio_config requires ddpcm-v1 mono s16le PCM",
                            }
                        )
                    elif stream_epoch <= configured_epoch:
                        await send(
                            {
                                "type": "warning",
                                "message": "audio_config stream_epoch must increase",
                            }
                        )
                    else:
                        if requested_language not in {
                            "zh", "auto", "en", "yue", "ja", "ko"
                        }:
                            await send(
                                {
                                    "type": "error",
                                    "message": "unsupported ASR language",
                                }
                            )
                            continue
                        try:
                            AudioResampler(source_rate)
                        except (TypeError, ValueError) as exc:
                            await send({"type": "error", "message": str(exc)})
                        else:
                            input_generation += 1
                            configured_epoch = stream_epoch
                            configured_rate = source_rate
                            configured_language = requested_language
                            capture_settings = sanitize_capture_settings(
                                message.get("capture_settings", {})
                            )
                            expected_audio_sequence = 0
                            audio_configured = True
                            audio_started = False
                            while not audio_queue.empty():
                                try:
                                    audio_queue.get_nowait()
                                except asyncio.QueueEmpty:
                                    break
                            await audio_queue.put(
                                (input_generation, "reset", b"", configured_rate)
                            )
                            await send(
                                {
                                    "type": "audio_configured",
                                    "stream_epoch": configured_epoch,
                                    "sample_rate": configured_rate,
                                    "language": configured_language,
                                    "capture_settings": capture_settings,
                                }
                            )
                            capabilities = (
                                app.state.asr.capabilities
                                if hasattr(app.state.asr, "capabilities")
                                else {}
                            )
                            forced_sensevoice = (
                                getattr(app.state.asr, "final_backend", "auto")
                                == "sensevoice"
                            )
                            if (
                                (configured_language != "zh" or forced_sensevoice)
                                and "sensevoice" not in capabilities
                            ):
                                await send(
                                    {
                                        "type": "warning",
                                        "message": "SenseVoice unavailable; final ASR falls back to Chinese Paraformer",
                                    }
                                )
                elif kind == "render_config":
                    try:
                        width = int(message.get("width", 0))
                        height = int(message.get("height", 0))
                    except (TypeError, ValueError):
                        width = height = 0
                    if (width, height) not in RENDER_PRESETS:
                        await send(
                            {
                                "type": "error",
                                "message": "render resolution must be 512, 768, or 1024 square",
                            }
                        )
                    elif audio_started or speaking:
                        await send(
                            {
                                "type": "warning",
                                "message": "select render resolution before speaking",
                            }
                        )
                    else:
                        session.render_width = width
                        session.render_height = height
                        session.touch()
                        await send(
                            {
                                "type": "render_configured",
                                "width": width,
                                "height": height,
                            }
                        )
                elif kind == "text":
                    value = str(message.get("value", ""))[:2000].strip()
                    if value:
                        if session.transcript and not session.transcript_segments:
                            session.transcript_segments["legacy"] = session.transcript
                        text_key = f"text-{time.time_ns()}"
                        session.transcript_segments[text_key] = value
                        trim_transcript()
                        session.touch()
                        await send(
                            {
                                "type": "transcript",
                                "text": session.transcript,
                                "final": True,
                            }
                        )
                        cleaned = clean_speech(value)
                        trace("text", raw=value, cleaned=cleaned)
                        if cleaned:
                            if cleaned in {
                                "撤销",
                                "撤销上一步",
                                "重置",
                                "清空画布",
                                "停止",
                                "停止生成",
                            }:
                                await apply_control(
                                    "undo"
                                    if cleaned.startswith("撤销")
                                    else "reset"
                                    if cleaned in {"重置", "清空画布"}
                                    else "stop"
                                )
                            else:
                                combined = session.waiting_text + cleaned
                                transaction = session.semantic_ledger.new_candidate(
                                    session.scene,
                                    combined,
                                    reason="text",
                                )
                                await send(
                                    {
                                        "type": "semantic",
                                        "status": "candidate",
                                        "text": combined,
                                        "stability": "text",
                                        "transaction": transaction.to_dict(),
                                        "scene_version": session.scene.version,
                                    }
                                )
                                await enqueue_semantic(
                                    SemanticInput(
                                        cleaned,
                                        time.monotonic(),
                                        transaction.transaction_id,
                                        reason="text",
                                    )
                                )
                        else:
                            await send(
                                {
                                    "type": "noop",
                                    "revision": session.revision,
                                    "message": "已忽略语气词，画面保持不变",
                                }
                            )
                elif kind == "flush":
                    if audio_configured:
                        await audio_queue.put(
                            (input_generation, "flush", b"", configured_rate)
                        )
                elif kind in {"reset", "undo", "stop"}:
                    await apply_control(kind)
                elif kind == "diagnostics":
                    await send(
                        {
                            "type": "diagnostics",
                            "records": list(session.diagnostics),
                            "semantic_transactions": session.semantic_ledger.recent(),
                        }
                    )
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
            audio_queue.put_nowait((input_generation, "stop", b"", configured_rate))
        except asyncio.QueueFull:
            pass
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
