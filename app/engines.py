"""ASR and image inference adapters with cancellation support."""

from __future__ import annotations

import io
import os
import threading
import time
from dataclasses import dataclass

from PIL import Image, ImageDraw

SAMPLE_RATE = 16_000
CHUNK_SAMPLES = 9_600


@dataclass(frozen=True)
class ASRResult:
    text: str
    is_final: bool = False


class TranscriptNormalizer:
    """Convert delta or repeated cumulative hypotheses into new text only."""

    def __init__(self, mode: str = "auto") -> None:
        if mode not in {"auto", "delta", "cumulative"}:
            raise ValueError("ASR_OUTPUT_MODE must be auto, delta, or cumulative")
        self.mode = mode
        self.last_hypothesis = ""
        self.emitted = ""

    @staticmethod
    def _overlap(left: str, right: str) -> int:
        maximum = min(len(left), len(right))
        for size in range(maximum, 1, -1):
            if left[-size:] == right[:size]:
                return size
        return 0

    def push(self, hypothesis: str) -> str:
        text = hypothesis.strip()
        if not text:
            return ""
        if self.mode == "delta":
            delta = text
        elif text == self.last_hypothesis or text == self.emitted:
            delta = ""
        elif self.last_hypothesis and text.startswith(self.last_hypothesis):
            delta = text[len(self.last_hypothesis) :]
        elif self.emitted and text.startswith(self.emitted):
            delta = text[len(self.emitted) :]
        else:
            overlap = self._overlap(self.emitted, text)
            delta = text[overlap:] if overlap else text
        self.last_hypothesis = text
        if delta:
            self.emitted += delta
        return delta

    def reset(self) -> None:
        self.last_hypothesis = ""
        self.emitted = ""


class StreamingASR:
    def __init__(self) -> None:
        self.mock = os.getenv("MOCK_MODE", "0") == "1"
        self.lock = threading.Lock()
        if not self.mock:
            from funasr import AutoModel

            model_id = os.getenv("ASR_MODEL", "funasr/paraformer-zh-streaming")
            self.model = AutoModel(
                model=model_id,
                hub=os.getenv("ASR_HUB", "hf"),
                device=os.getenv("ASR_DEVICE", "cpu"),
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


class ASRSession:
    def __init__(self, asr: StreamingASR) -> None:
        self.asr = asr
        self.cache: dict = {}
        self.buf = bytearray()
        self.normalizer = TranscriptNormalizer(os.getenv("ASR_OUTPUT_MODE", "auto"))

    def feed(self, pcm: bytes) -> list[ASRResult]:
        self.buf.extend(pcm)
        emissions: list[ASRResult] = []
        byte_count = CHUNK_SAMPLES * 2
        while len(self.buf) >= byte_count:
            data = bytes(self.buf[:byte_count])
            del self.buf[:byte_count]
            text = self.normalizer.push(
                self.asr.recognize(data, self.cache, is_final=False)
            )
            if text:
                emissions.append(ASRResult(text))
        return emissions

    def flush(self) -> list[ASRResult]:
        emissions: list[ASRResult] = []
        if self.buf:
            data = bytes(self.buf)
            if len(data) % 2:
                data = data[:-1]
            if data:
                text = self.normalizer.push(
                    self.asr.recognize(data, self.cache, is_final=True)
                )
                if text:
                    emissions.append(ASRResult(text, is_final=True))
        self.buf.clear()
        self.cache = {}
        self.normalizer.reset()
        return emissions


class RenderCancelled(RuntimeError):
    pass


def is_oom_error(exc: BaseException) -> bool:
    return "out of memory" in str(exc).lower()


class ImageRenderer:
    def __init__(self) -> None:
        self.mock = os.getenv("MOCK_MODE", "0") == "1"
        self.edit_mode = os.getenv("EDIT_MODE", "img2img").lower()
        self.backend = os.getenv("IMAGE_BACKEND", "flux2-klein").lower()
        self.device = os.getenv("IMAGE_DEVICE", "cuda:0")
        self.lock = threading.Lock()
        self.counter = 0
        self.compile_status = "disabled"
        self._eager_transformer = None
        if not self.mock:
            import torch

            default_model = (
                "/disk/yaningtian/models/flux2-klein-4b"
                if self.backend == "flux2-klein"
                else "/disk/yaningtian/models/sd-turbo"
            )
            model_id = os.getenv("IMAGE_MODEL", default_model)
            self.edit_pipe = None
            if self.backend == "flux2-klein":
                from diffusers import Flux2KleinPipeline

                self.pipe = Flux2KleinPipeline.from_pretrained(
                    model_id, torch_dtype=torch.bfloat16
                )
                if os.getenv("FLUX_CPU_OFFLOAD", "0") == "1":
                    self.pipe.enable_model_cpu_offload()
                else:
                    self.pipe.to(self.device)
            elif self.backend == "sd-turbo":
                from diffusers import AutoPipelineForText2Image

                self.pipe = AutoPipelineForText2Image.from_pretrained(
                    model_id, torch_dtype=torch.float16, variant="fp16"
                ).to(self.device)
                if self.edit_mode == "img2img":
                    from diffusers import AutoPipelineForImage2Image

                    self.edit_pipe = AutoPipelineForImage2Image.from_pipe(self.pipe)
            else:
                raise ValueError(
                    f"Unknown IMAGE_BACKEND={self.backend!r}; use sd-turbo or flux2-klein"
                )

    def prepare(self) -> None:
        """Compile only the transformer; callbacks remain outside the graph."""
        if self.mock or self.backend != "flux2-klein":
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
                    if self.backend == "flux2-klein":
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
                        if self.edit_mode == "img2img" and previous is not None:
                            arguments["image"] = previous.convert("RGB").resize(
                                (width, height)
                            )
                        result = self.pipe(**arguments).images[0]
                    elif self.edit_pipe is not None and previous is not None:
                        result = self.edit_pipe(
                            prompt=prompt,
                            image=previous.resize((512, 512)),
                            num_inference_steps=2,
                            strength=0.5,
                            guidance_scale=0.0,
                            generator=generator,
                            callback_on_step_end=cancel_callback,
                        ).images[0]
                    else:
                        result = self.pipe(
                            prompt=prompt,
                            width=width or 512,
                            height=height or 512,
                            num_inference_steps=1,
                            guidance_scale=0.0,
                            generator=generator,
                            callback_on_step_end=cancel_callback,
                        ).images[0]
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
