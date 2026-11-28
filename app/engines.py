"""ASR and image inference adapters with cancellation support."""

from __future__ import annotations

import io
import os
import re
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Any

from PIL import Image, ImageDraw

SAMPLE_RATE = 16_000
CHUNK_SAMPLES = 9_600


@dataclass(frozen=True)
class ASRResult:
    text: str
    is_final: bool = False
    segment_id: str = ""
    sequence: int = 0
    start_sample: int = 0
    end_sample: int = 0
    hypothesis: str = ""
    revision: int = 0
    revised: bool = False
    confidence: float | None = None
    timestamps: tuple[tuple[int, int], ...] = ()
    stable_prefix_length: int = 0
    pass_type: str = "streaming"


@dataclass(frozen=True)
class FinalASRHypothesis:
    text: str
    confidence: float | None = None
    timestamps: tuple[tuple[int, int], ...] = ()
    language: str = ""
    backend: str = "paraformer"
    raw_text: str = ""


@dataclass(frozen=True)
class ASRBackendCapabilities:
    """Machine-readable contract for a final-recognition backend."""

    name: str
    languages: tuple[str, ...]
    output_mode: str = "utterance"
    streaming: bool = False
    confidence: bool = False
    timestamps: bool = False
    hotwords: bool = False
    revisions: bool = True


class TranscriptNormalizer:
    """Convert delta or repeated cumulative hypotheses into new text only."""

    def __init__(self, mode: str = "auto") -> None:
        if mode not in {"auto", "delta", "cumulative"}:
            raise ValueError("ASR_OUTPUT_MODE must be auto, delta, or cumulative")
        self.mode = mode
        self.last_hypothesis = ""
        self.emitted = ""
        self.hypothesis = ""
        self.revised = False
        self.stable_prefix_length = 0

    @staticmethod
    def _overlap(left: str, right: str) -> int:
        maximum = min(len(left), len(right))
        for size in range(maximum, 1, -1):
            if left[-size:] == right[:size]:
                return size
        return 0

    def push(self, hypothesis: str) -> str:
        text = hypothesis.strip()
        self.revised = False
        previous = self.hypothesis
        if not text:
            return ""
        if self.mode == "delta":
            delta = text
            self.hypothesis += text
        elif text == self.last_hypothesis or text == self.hypothesis:
            delta = ""
        elif self.last_hypothesis and text.startswith(self.last_hypothesis):
            delta = text[len(self.last_hypothesis) :]
            self.hypothesis = text
        elif self.hypothesis and text.startswith(self.hypothesis):
            delta = text[len(self.hypothesis) :]
            self.hypothesis = text
        else:
            # A cumulative recognizer may revise an earlier token (for example
            # "白个" -> "白鸽").  Expose that replacement instead of turning
            # it into an append-only transcript.  Delta mode never enters here.
            looks_cumulative = bool(self.last_hypothesis) and (
                self.mode == "cumulative" or (
                self.mode == "auto"
                and len(text) >= max(2, len(self.last_hypothesis) // 2)
                and text[:1] == self.last_hypothesis[:1]
                )
            )
            if looks_cumulative:
                self.revised = True
                self.hypothesis = text
                delta = text
            else:
                overlap = self._overlap(self.emitted, text)
                delta = text[overlap:] if overlap else text
                self.hypothesis += delta
        self.last_hypothesis = text
        if delta:
            self.emitted = self.hypothesis if self.revised else self.emitted + delta
        if self.mode == "delta":
            self.stable_prefix_length = len(self.hypothesis)
        else:
            self.stable_prefix_length = 0
            for left, right in zip(previous, self.hypothesis):
                if left != right:
                    break
                self.stable_prefix_length += 1
        return delta

    def reset(self) -> None:
        self.last_hypothesis = ""
        self.emitted = ""
        self.hypothesis = ""
        self.revised = False
        self.stable_prefix_length = 0


class StreamingASR:
    def __init__(self) -> None:
        self.mock = os.getenv("MOCK_MODE", "0") == "1"
        self.final_backend = os.getenv("ASR_FINAL_BACKEND", "auto").lower()
        if self.final_backend not in {"auto", "paraformer", "sensevoice"}:
            raise ValueError(
                "ASR_FINAL_BACKEND must be auto, paraformer, or sensevoice"
            )
        self.lock = threading.Lock()
        self.final_lock = threading.Lock()
        self.final_model = None
        self.sensevoice_model = None
        if not self.mock:
            two_pass = os.getenv("ASR_2PASS", "1") == "1"
            force_sensevoice = self.final_backend == "sensevoice"
            if force_sensevoice and not two_pass:
                raise ValueError("ASR_FINAL_BACKEND=sensevoice requires ASR_2PASS=1")
            from funasr import AutoModel

            model_id = os.getenv("ASR_MODEL", "funasr/paraformer-zh-streaming")
            self.model = AutoModel(
                model=model_id,
                hub=os.getenv("ASR_HUB", "hf"),
                device=os.getenv("ASR_DEVICE", "cpu"),
                disable_update=True,
                disable_pbar=True,
            )
            if two_pass:
                final_model = os.getenv(
                    "ASR_FINAL_MODEL", "/disk/yaningtian/models/paraformer-zh"
                )
                vad_model = os.getenv(
                    "ASR_FINAL_VAD_MODEL", "/disk/yaningtian/models/fsmn-vad"
                )
                punc_model = os.getenv(
                    "ASR_PUNC_MODEL", "/disk/yaningtian/models/ct-punc"
                )
                required = os.getenv("ASR_2PASS_REQUIRED", "1") == "1"
                missing = []
                for path in (final_model, vad_model, punc_model):
                    if not path.startswith("/"):
                        continue
                    required_path = (
                        os.path.join(path, "model.pt")
                        if os.path.isdir(path)
                        else path
                    )
                    if not os.path.isfile(required_path):
                        missing.append(required_path)
                # A deliberately selected SenseVoice backend is a complete
                # final-pass backend, so it must not be blocked by optional
                # Paraformer assets.
                if missing and required and not force_sensevoice:
                    raise FileNotFoundError(
                        "2-pass ASR models missing: " + ", ".join(missing)
                    )
                if not missing:
                    self.final_model = AutoModel(
                        model=final_model,
                        vad_model=vad_model,
                        punc_model=punc_model,
                        hub=os.getenv("ASR_HUB", "hf"),
                        device=os.getenv("ASR_FINAL_DEVICE", "cpu"),
                        disable_update=True,
                        disable_pbar=True,
                        vad_kwargs={"max_single_segment_time": 30_000},
                    )
            sensevoice_path = os.getenv(
                "ASR_SENSEVOICE_MODEL", "/disk/yaningtian/models/SenseVoiceSmall"
            )
            sensevoice_enabled = (
                two_pass
                and os.getenv("ASR_SENSEVOICE_ENABLED", "1") == "1"
            )
            if force_sensevoice and not sensevoice_enabled:
                raise ValueError(
                    "ASR_FINAL_BACKEND=sensevoice requires ASR_SENSEVOICE_ENABLED=1"
                )
            if force_sensevoice and not self._model_exists(sensevoice_path):
                raise FileNotFoundError(
                    "SenseVoice model missing: " + os.path.join(sensevoice_path, "model.pt")
                )
            if sensevoice_enabled and self._model_exists(sensevoice_path):
                try:
                    self.sensevoice_model = AutoModel(
                        model=sensevoice_path,
                        hub=os.getenv("ASR_HUB", "hf"),
                        device=os.getenv("ASR_SENSEVOICE_DEVICE", "cpu"),
                        disable_update=True,
                        disable_pbar=True,
                    )
                    if os.getenv("ASR_SENSEVOICE_WARMUP", "1") == "1":
                        # FunASR's first CPU graph execution is much slower than
                        # steady state and would otherwise consume the first turn.
                        self._recognize_sensevoice(bytes(SAMPLE_RATE * 2), "zh")
                except Exception:  # optional backend must not block Chinese ASR
                    if force_sensevoice or os.getenv("ASR_SENSEVOICE_REQUIRED", "0") == "1":
                        raise
                    self.sensevoice_model = None

    @staticmethod
    def _model_exists(path: str) -> bool:
        if not os.path.isdir(path):
            return False
        return any(
            os.path.isfile(os.path.join(path, filename))
            for filename in ("model.pt", "model.safetensors", "model.py")
        )

    def create_session(self) -> ASRSession:
        return ASRSession(self)

    def recognize(self, pcm_chunk: bytes, cache: dict, is_final: bool) -> str:
        if self.mock:
            return ""
        import numpy as np

        speech = np.frombuffer(pcm_chunk, dtype="<i2").astype("float32") / 32768.0
        with self.lock:
            result = self.model.generate(
                input=speech,
                cache=cache,
                is_final=is_final,
                chunk_size=[0, 10, 5],
                encoder_chunk_look_back=4,
                decoder_chunk_look_back=1,
            )
        return (result[0].get("text", "") if result else "").strip()

    @property
    def two_pass_ready(self) -> bool:
        return self.final_model is not None or self.sensevoice_model is not None

    @property
    def capabilities(self) -> dict[str, ASRBackendCapabilities]:
        values = {
            "streaming_paraformer": ASRBackendCapabilities(
                "streaming_paraformer", ("zh",), "delta", True
            )
        }
        if self.final_model is not None:
            values["paraformer"] = ASRBackendCapabilities(
                "paraformer", ("zh",), confidence=True, timestamps=True
            )
        if self.sensevoice_model is not None:
            values["sensevoice"] = ASRBackendCapabilities(
                "sensevoice", ("auto", "zh", "en", "yue", "ja", "ko")
            )
        return values

    def public_capabilities(self) -> dict[str, dict[str, Any]]:
        return {
            name: {
                "languages": list(value.languages),
                "output_mode": value.output_mode,
                "streaming": value.streaming,
                "confidence": value.confidence,
                "timestamps": value.timestamps,
                "hotwords": value.hotwords,
                "revisions": value.revisions,
            }
            for name, value in self.capabilities.items()
        }

    @staticmethod
    def _timestamps(raw: Any) -> tuple[tuple[int, int], ...]:
        if not isinstance(raw, list):
            return ()
        values = []
        for item in raw:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                try:
                    values.append((int(item[0]), int(item[1])))
                except (TypeError, ValueError):
                    continue
        return tuple(values)

    @classmethod
    def _result_timestamps(cls, item: dict[str, Any]) -> tuple[tuple[int, int], ...]:
        timestamps = cls._timestamps(item.get("timestamp"))
        if timestamps:
            return timestamps
        sentence_info = item.get("sentence_info")
        if not isinstance(sentence_info, list):
            return ()
        values: list[tuple[int, int]] = []
        for sentence in sentence_info:
            if not isinstance(sentence, dict):
                continue
            try:
                values.append((int(sentence["start"]), int(sentence["end"])))
            except (KeyError, TypeError, ValueError):
                continue
        return tuple(values)

    def recognize_final(
        self, pcm: bytes, language: str = "zh", context: tuple[str, ...] = ()
    ) -> FinalASRHypothesis:
        del context  # Neither bundled decoder has a verified hotword interface.
        language = language if language in {"zh", "auto", "en", "yue", "ja", "ko"} else "zh"
        force_sensevoice = self.final_backend == "sensevoice"
        if self.sensevoice_model is not None and (
            force_sensevoice
            or (
                self.final_backend == "auto"
                and (language != "zh" or self.final_model is None)
            )
        ):
            return self._recognize_sensevoice(pcm, language)
        if self.final_model is None or not pcm:
            return FinalASRHypothesis("")
        import numpy as np

        speech = np.frombuffer(pcm, dtype="<i2").astype("float32") / 32768.0
        with self.final_lock:
            result = self.final_model.generate(
                input=speech,
                batch_size_s=60,
                batch_size_threshold_s=30,
                sentence_timestamp=True,
            )
        item = result[0] if result else {}
        confidence = item.get("confidence", item.get("score"))
        try:
            confidence = float(confidence) if confidence is not None else None
        except (TypeError, ValueError):
            confidence = None
        return FinalASRHypothesis(
            str(item.get("text", "")).strip(),
            confidence,
            self._result_timestamps(item),
            "zh",
            "paraformer",
            str(item.get("text", "")).strip(),
        )

    def _recognize_sensevoice(
        self, pcm: bytes, language: str
    ) -> FinalASRHypothesis:
        if self.sensevoice_model is None or not pcm:
            return FinalASRHypothesis("")
        import numpy as np
        from funasr.utils.postprocess_utils import rich_transcription_postprocess

        speech = np.frombuffer(pcm, dtype="<i2").astype("float32") / 32768.0
        with self.final_lock:
            result = self.sensevoice_model.generate(
                input=speech,
                cache={},
                language=language,
                use_itn=True,
                batch_size_s=60,
            )
        item = result[0] if result else {}
        raw = str(item.get("text", "")).strip()
        text = rich_transcription_postprocess(raw).strip()
        detected = language
        match = re.search(r"<\|([^|]+)\|>", raw)
        if language == "auto" and match:
            detected = match.group(1).lower()
        return FinalASRHypothesis(
            text=text,
            language=detected,
            backend="sensevoice",
            raw_text=raw,
        )


class ASRSession:
    def __init__(self, asr: StreamingASR) -> None:
        self.asr = asr
        self.cache: dict = {}
        self.buf = bytearray()
        self.normalizer = TranscriptNormalizer(os.getenv("ASR_OUTPUT_MODE", "delta"))
        self.stream_id = uuid.uuid4().hex[:12]
        self.segment = 1
        self.sequence = 0
        self.position = 0
        self.segment_start = 0
        self.active = False
        self.revision = 0

    def event(self, text: str, final: bool = False) -> ASRResult:
        self.sequence += 1
        self.revision += 1
        return ASRResult(
            text,
            final,
            f"{self.stream_id}-{self.segment}",
            self.sequence,
            self.segment_start,
            self.position,
            self.normalizer.hypothesis,
            self.revision,
            self.normalizer.revised,
            stable_prefix_length=self.normalizer.stable_prefix_length,
        )

    def revise_final(
        self, previous: ASRResult, hypothesis: FinalASRHypothesis
    ) -> ASRResult:
        self.sequence += 1
        return ASRResult(
            hypothesis.text,
            True,
            previous.segment_id,
            self.sequence,
            previous.start_sample,
            previous.end_sample,
            hypothesis.text,
            previous.revision + 1,
            True,
            hypothesis.confidence,
            hypothesis.timestamps,
            len(hypothesis.text),
            "offline",
        )

    def feed(self, pcm: bytes) -> list[ASRResult]:
        if pcm:
            self.active = True
        self.buf.extend(pcm)
        emissions: list[ASRResult] = []
        byte_count = CHUNK_SAMPLES * 2
        while len(self.buf) >= byte_count:
            data = bytes(self.buf[:byte_count])
            del self.buf[:byte_count]
            self.position += CHUNK_SAMPLES
            text = self.normalizer.push(
                self.asr.recognize(data, self.cache, is_final=False)
            )
            if text:
                emissions.append(self.event(text))
        return emissions

    def flush(self) -> list[ASRResult]:
        emissions: list[ASRResult] = []
        if self.active:
            data = bytes(self.buf[: len(self.buf) // 2 * 2])
            self.position += len(data) // 2
            # A whole number of chunks still leaves model look-ahead state.
            # Empty input + final=True flushes it instead of discarding it.
            text = self.normalizer.push(
                self.asr.recognize(data, self.cache, is_final=True)
            )
            emissions.append(self.event(text, final=True))
            self.segment += 1
            self.segment_start = self.position
            self.revision = 0
        self.buf.clear()
        self.cache = {}
        self.normalizer.reset()
        self.active = False
        return emissions


class RenderCancelled(RuntimeError):
    pass


def is_oom_error(exc: BaseException) -> bool:
    return "out of memory" in str(exc).lower()


class ImageRenderer:
    def __init__(self) -> None:
        self.mock = os.getenv("MOCK_MODE", "0") == "1"
        self.backend = os.getenv("IMAGE_BACKEND", "flux2-klein").lower()
        if self.backend != "flux2-klein":
            raise ValueError("IMAGE_BACKEND must be flux2-klein")
        self.device = os.getenv("IMAGE_DEVICE", "cuda:0")
        self.lock = threading.Lock()
        self.counter = 0
        self.compile_status = "disabled"
        self._eager_transformer = None
        if not self.mock:
            import torch

            default_model = "/disk/yaningtian/models/flux2-klein-4b"
            model_id = os.getenv("IMAGE_MODEL", default_model)
            from diffusers import Flux2KleinPipeline

            self.pipe = Flux2KleinPipeline.from_pretrained(
                model_id, torch_dtype=torch.bfloat16
            )
            if os.getenv("FLUX_CPU_OFFLOAD", "0") == "1":
                self.pipe.enable_model_cpu_offload()
            else:
                self.pipe.to(self.device)

    def prepare(self) -> None:
        """Compile only the transformer; callbacks remain outside the graph."""
        if self.mock:
            return
        import logging

        import torch

        mode = os.getenv("IMAGE_COMPILE", "auto")
        if mode not in {"auto", "on", "off"}:
            raise ValueError("IMAGE_COMPILE must be auto, on or off")
        eligible = mode != "off" and os.getenv("FLUX_CPU_OFFLOAD", "0") == "0"
        samples = [
            (512, None),
            (768, None),
            (512, Image.new("RGB", (512, 512))),
            (768, Image.new("RGB", (768, 768))),
        ]
        if eligible:
            eager = self.pipe.transformer
            self._eager_transformer = eager
            try:
                logging.getLogger("uvicorn.error").info("Measuring eager render warmup")
                for size, ref in samples:
                    self.render(
                        "A blue robot in a city", ref, width=size, height=size, seed=42
                    )
                start = time.monotonic()
                for size, ref in samples:
                    self.render(
                        "A blue robot in a city", ref, width=size, height=size, seed=42
                    )
                eager_seconds = time.monotonic() - start
                logging.getLogger("uvicorn.error").info(
                    "Compiling and warming transformer"
                )
                self.pipe.transformer = torch.compile(
                    eager, mode="reduce-overhead", fullgraph=False
                )
                for size, ref in samples:
                    self.render(
                        "A blue robot in a city", ref, width=size, height=size, seed=42
                    )
                start = time.monotonic()
                for size, ref in samples:
                    self.render(
                        "A blue robot in a city", ref, width=size, height=size, seed=42
                    )
                compiled_seconds = time.monotonic() - start
                if mode == "auto" and compiled_seconds >= eager_seconds:
                    self.pipe.transformer = eager
                    self.compile_status = "eager: compilation did not improve warmup"
                else:
                    self.compile_status = "compiled"
            except Exception as exc:  # noqa: BLE001 - optional compiler boundary
                self.pipe.transformer = eager
                self.compile_status = f"eager fallback: {type(exc).__name__}"
                self.recover_from_oom()
                logging.getLogger("uvicorn.error").warning(
                    "Compilation fallback: %s", self.compile_status
                )
        elif os.getenv("IMAGE_WARMUP", "1") == "1":
            for size, ref in samples:
                self.render(
                    "A blue robot in a city", ref, width=size, height=size, seed=42
                )

    def disable_compile(self) -> bool:
        if (
            self._eager_transformer is None
            or self.pipe.transformer is self._eager_transformer
        ):
            return False
        self.pipe.transformer = self._eager_transformer
        self.compile_status = "eager fallback: runtime error"
        return True

    def render(
        self,
        prompt: str,
        previous: Image.Image | None = None,
        cancel_event: threading.Event | None = None,
        width: int | None = None,
        height: int | None = None,
        seed: int | None = None,
    ) -> Image.Image:
        cancel_event = cancel_event or threading.Event()
        if cancel_event.is_set():
            raise RenderCancelled("render cancelled before start")
        with self.lock:
            if self.mock:
                steps = int(os.getenv("MOCK_RENDER_STEPS", "4"))
                delay = float(os.getenv("MOCK_RENDER_STEP_SECONDS", "0.02"))
                for _ in range(steps):
                    if cancel_event.is_set():
                        raise RenderCancelled("mock render cancelled")
                    time.sleep(delay)
                self.counter += 1
                img = Image.new("RGB", (width or 512, height or 512), (230, 238, 247))
                draw = ImageDraw.Draw(img)
                draw.rectangle(
                    (24, 24, img.width - 24, img.height - 24),
                    outline=(80, 120, 170),
                    width=3,
                )
                draw.text((46, 55), f"MOCK IMAGE #{self.counter}", fill=(30, 60, 100))
                safe = prompt.encode("ascii", "replace").decode()
                for i in range(0, min(len(safe), 240), 48):
                    draw.text(
                        (46, 120 + (i // 48) * 26), safe[i : i + 48], fill=(30, 50, 80)
                    )
                return img

            import torch

            render_seed = seed if seed is not None else int(os.getenv("SEED", "42"))
            generator = torch.Generator(device=self.device).manual_seed(render_seed)

            def cancel_callback(pipe, step, timestep, callback_kwargs):
                del pipe, step, timestep
                if cancel_event.is_set():
                    raise RenderCancelled("superseded at diffusion step boundary")
                return callback_kwargs

            try:
                with torch.inference_mode():
                    width = width or int(os.getenv("IMAGE_WIDTH", "768"))
                    height = height or int(os.getenv("IMAGE_HEIGHT", "768"))
                    arguments = {
                        "prompt": prompt,
                        "width": width,
                        "height": height,
                        "guidance_scale": float(
                            os.getenv("IMAGE_GUIDANCE_SCALE", "1.0")
                        ),
                        "num_inference_steps": int(os.getenv("IMAGE_STEPS", "4")),
                        "generator": generator,
                        "callback_on_step_end": cancel_callback,
                    }
                    if previous is not None:
                        arguments["image"] = previous.convert("RGB").resize(
                            (width, height)
                        )
                    result = self.pipe(**arguments).images[0]
                if cancel_event.is_set():
                    raise RenderCancelled("render cancelled before publish")
                return result
            finally:
                if hasattr(self.pipe, "_interrupt"):
                    self.pipe._interrupt = False

    def recover_from_oom(self) -> None:
        if self.mock:
            return
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def image_to_png_bytes(img: Image.Image) -> bytes:
    output = io.BytesIO()
    img.save(output, format="PNG")
    return output.getvalue()


def image_to_bytes(img: Image.Image, preview: bool = False) -> bytes:
    if not preview:
        return image_to_png_bytes(img)
    output = io.BytesIO()
    img.save(output, format="WEBP", quality=80, method=2)
    return output.getvalue()
