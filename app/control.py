"""Replaceable incremental scene controller (rules baseline, no heavyweight dependencies)."""
from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class SceneUpdate:
    revision: int
    transcript: str
    prompt: str
    operation: str  # generate | edit


OBJECTS = {
    "机器人": "a robot", "汽车": "a car", "小狗": "a dog", "兔子": "a rabbit",
    "小猫": "a cat", "猫": "a cat", "狗": "a dog", "房子": "a house",
    "树": "a tree", "花": "a flower", "人": "a person", "山": "mountains",
}
SCENES = {
    "草地": "on a grassy meadow", "雪地": "on snowy ground", "森林": "in a forest",
    "沙漠": "in a desert", "海边": "by the sea", "沙滩": "on a beach",
    "城市": "in a city", "室内": "indoors", "天空": "under the sky",
}
COLORS = {"粉色": "pink", "粉红色": "pink", "红色": "red", "蓝色": "blue",
          "绿色": "green", "黄色": "yellow", "白色": "white", "黑色": "black",
          "紫色": "purple", "橙色": "orange"}
INCOMPLETE = ("换成", "改成", "变成", "一只", "把", "天空", "背景", "不对", "不要", "的", "再加", "再画")


def _last_mentioned(text: str, options: dict[str, str]) -> str | None:
    found = [(text.rfind(token), len(token), value) for token, value in options.items() if token in text]
    if not found:
        return None
    return max(found, key=lambda x: (x[0], x[1]))[2]


class SceneController:
    """Cheap baseline only. Replace with an incremental instruction parser later.

    The full transcript is preserved. Known semantic slots are resolved by latest mention.
    Unknown instructions fall back to raw text (which may be less effective on SD-Turbo).
    """
    def __init__(self) -> None:
        self.transcript = ""
        self.last_prompt: str | None = None
        self.revision = 0

    def add_text(self, chunk: str) -> SceneUpdate | None:
        chunk = chunk.strip()
        if not chunk:
            return None
        # ASR partial outputs are *incremental* chunks, not the full transcript.
        self.transcript += chunk
        text = re.sub(r"[，。！？、\s]", "", self.transcript)
        if len(text) < 2 or any(text.endswith(x) for x in INCOMPLETE):
            return None
        prompt = self._to_prompt(text)
        if prompt == self.last_prompt:
            return None
        operation = "generate" if self.last_prompt is None else "edit"
        self.last_prompt = prompt
        self.revision += 1
        return SceneUpdate(self.revision, self.transcript, prompt, operation)

    @staticmethod
    def _to_prompt(text: str) -> str:
        obj = _last_mentioned(text, OBJECTS)
        # Exclude '天空' when selecting the ground/background scene.
        scene = _last_mentioned(text, {k: v for k, v in SCENES.items() if k != "天空"})
        # Detect explicit sky color (e.g. 天空改成粉色 / 粉色天空).
        sky_color = None
        sky_at = text.rfind("天空")
        if sky_at >= 0:
            neighborhood = text[max(0, sky_at - 5):sky_at + 10]
            sky_color = _last_mentioned(neighborhood, COLORS)
        # Latest color of an object: restrict to examples with no explicit sky color.
        obj_color = None if sky_color else _last_mentioned(text, COLORS)
        if obj is None and scene is None:
            return text  # generic fallback; later use multilingual prompt optimizer
        elements: list[str] = []
        if obj:
            if obj_color:
                obj = re.sub(r"^a ", f"a {obj_color} ", obj)
            elements.append(obj)
        if scene:
            elements.append(scene)
        if sky_color:
            elements.append(f"{sky_color} sky")
        if not elements:
            elements.append(text)
        return ", ".join(elements) + ", detailed digital illustration, consistent composition"
