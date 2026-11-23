"""Inference adapters. Models are lazy imports for a fast mock smoke test."""
from __future__ import annotations

import io
import os
import threading
from PIL import Image, ImageDraw

SAMPLE_RATE = 16000
CHUNK_SAMPLES = 9600  # FunASR: [0, 10, 5] with 60ms frames = 600ms chunk


class StreamingASR:
    def __init__(self) -> None:
        self.mock = os.getenv("MOCK_MODE", "0") == "1"
        self.lock = threading.Lock()  # shared model, per-session caches
        if not self.mock:
            from funasr import AutoModel
            model_id = os.getenv("ASR_MODEL", "funasr/paraformer-zh-streaming")
            self.model = AutoModel(model=model_id, hub="hf", device=os.getenv("ASR_DEVICE", "cpu"))

    def create_session(self) -> "ASRSession":
        return ASRSession(self)

    def recognize(self, pcm_chunk: bytes, cache: dict, is_final: bool) -> str:
        if self.mock:
            return ""  # text test input is available in mock mode; no fake speech recognition
        import numpy as np
        speech = np.frombuffer(pcm_chunk, dtype="<i2").astype("float32") / 32768.0
        with self.lock:
            result = self.model.generate(
                input=speech, cache=cache, is_final=is_final,
                chunk_size=[0, 10, 5], encoder_chunk_look_back=4,
                decoder_chunk_look_back=1,
            )
        return (result[0].get("text", "") if result else "").strip()


class ASRSession:
    def __init__(self, asr: StreamingASR) -> None:
        self.asr = asr
        self.cache: dict = {}
        self.buf = bytearray()

    def feed(self, pcm: bytes) -> list[str]:
        self.buf.extend(pcm)
        emissions: list[str] = []
        byte_count = CHUNK_SAMPLES * 2
        while len(self.buf) >= byte_count:
            data = bytes(self.buf[:byte_count])
            del self.buf[:byte_count]
            text = self.asr.recognize(data, self.cache, is_final=False)
            if text:
                emissions.append(text)
        return emissions

    def flush(self) -> list[str]:
        emissions = []
        if self.buf:
            data = bytes(self.buf)
            if len(data) % 2:
                data = data[:-1]
            if data:
                text = self.asr.recognize(data, self.cache, is_final=True)
                if text:
                    emissions.append(text)
        self.buf.clear()
        self.cache = {}  # do not leak acoustic context between mic sessions
        return emissions


class ImageRenderer:
    def __init__(self) -> None:
        self.mock = os.getenv("MOCK_MODE", "0") == "1"
        self.edit_mode = os.getenv("EDIT_MODE", "txt2img").lower()
        self.backend = os.getenv("IMAGE_BACKEND", "sd-turbo").lower()
        self.lock = threading.Lock()
        self.counter = 0
        if not self.mock:
            import torch
            model_id = os.getenv("IMAGE_MODEL", "black-forest-labs/FLUX.2-klein-4B" if self.backend == "flux2-klein" else "stabilityai/sd-turbo")
            self.edit_pipe = None
            if self.backend == "flux2-klein":
                # See the official model card. Flux2KleinPipeline handles T2I
                # and image-guided editing with the same weights.
                from diffusers import Flux2KleinPipeline
                self.pipe = Flux2KleinPipeline.from_pretrained(model_id, torch_dtype=torch.bfloat16)
                if os.getenv("FLUX_CPU_OFFLOAD", "1") == "1":
                    self.pipe.enable_model_cpu_offload()  # less VRAM, slower
                else:
                    self.pipe.to("cuda")
            elif self.backend == "sd-turbo":
                from diffusers import AutoPipelineForText2Image
                self.pipe = AutoPipelineForText2Image.from_pretrained(
                    model_id, torch_dtype=torch.float16, variant="fp16"
                ).to("cuda")
                if self.edit_mode == "img2img":
                    from diffusers import AutoPipelineForImage2Image
                    self.edit_pipe = AutoPipelineForImage2Image.from_pipe(self.pipe)
            else:
                raise ValueError(f"Unknown IMAGE_BACKEND={self.backend!r}; use 'sd-turbo' or 'flux2-klein'")

    def render(self, prompt: str, previous: Image.Image | None = None) -> Image.Image:
        with self.lock:
            if self.mock:
                self.counter += 1
                img = Image.new("RGB", (512, 512), (230, 238, 247))
                d = ImageDraw.Draw(img)
                d.rectangle((24, 24, 488, 488), outline=(80, 120, 170), width=3)
                d.text((46, 55), f"MOCK IMAGE #{self.counter}", fill=(30, 60, 100))
                # PIL's default font does not cover Chinese. Keep it ASCII-safe.
                for i in range(0, min(len(prompt), 200), 48):
                    d.text((46, 120 + (i // 48) * 26), prompt[i:i + 48].encode("ascii", "replace").decode(), fill=(30, 50, 80))
                return img
            import torch
            gen = torch.Generator(device="cuda").manual_seed(int(os.getenv("SEED", "42")))
            with torch.inference_mode():
                if self.backend == "flux2-klein":
                    width = int(os.getenv("IMAGE_WIDTH", "768"))
                    height = int(os.getenv("IMAGE_HEIGHT", "768"))
                    arguments = dict(
                        prompt=prompt, width=width, height=height,
                        guidance_scale=1.0, num_inference_steps=4,
                        generator=gen,
                    )
                    if self.edit_mode == "img2img" and previous is not None:
                        arguments["image"] = previous.convert("RGB").resize((width, height))
                    return self.pipe(**arguments).images[0]
                if self.edit_pipe is not None and previous is not None:
                    return self.edit_pipe(
                        prompt=prompt, image=previous.resize((512, 512)),
                        num_inference_steps=2, strength=0.5,
                        guidance_scale=0.0, generator=gen,
                    ).images[0]
                return self.pipe(
                    prompt=prompt, width=512, height=512,
                    num_inference_steps=1, guidance_scale=0.0,
                    generator=gen,
                ).images[0]


def image_to_png_bytes(img: Image.Image) -> bytes:
    out = io.BytesIO()
    img.save(out, format="PNG")
    return out.getvalue()
