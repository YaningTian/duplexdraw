"""Incremental scene controller for DuplexDraw (rule-based baseline, Python stdlib only).

Drop-in replacement for app/control.py. Interface remains:
    SceneController.add_text(incremental_asr_chunk) -> SceneUpdate | None

Unlike the original fixed-object lookup, the FULL user description is retained.
Common Chinese corrections are applied to the current scene description, while
unknown descriptions and objects are passed through instead of being discarded.

LIMITATION: this is a transparent rule-based baseline, not a full semantic parser.
Ambiguous pronouns, long-distance references and arbitrary complex revisions
should eventually be handled by a trained/LLM scene-state parser.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class SceneUpdate:
    revision: int
    transcript: str
    prompt: str
    operation: str  # "generate" | "edit" -- unchanged server contract


# Only used to resolve common corrections and to add optional English hints.
# The description itself is never reduced to this vocabulary.
SCENES = (
    "草地",
    "雪地",
    "森林",
    "沙漠",
    "海边",
    "沙滩",
    "城市",
    "街道",
    "田野",
    "山谷",
    "室内",
    "房间",
    "公园",
    "广场",
    "海洋",
    "背景",
)
COLORS = (
    "粉红色",
    "粉色",
    "红色",
    "橙色",
    "黄色",
    "绿色",
    "蓝色",
    "紫色",
    "白色",
    "黑色",
    "银色",
    "金色",
    "灰色",
    "棕色",
    "青色",
)
COLOR_EN = {
    "粉红色": "pink",
    "粉色": "pink",
    "红色": "red",
    "橙色": "orange",
    "黄色": "yellow",
    "绿色": "green",
    "蓝色": "blue",
    "紫色": "purple",
    "白色": "white",
    "黑色": "black",
    "银色": "silver",
    "金色": "gold",
    "灰色": "gray",
    "棕色": "brown",
    "青色": "cyan",
}
OBJECT_EN = {
    "机器人": "robot",
    "机械狗": "robot dog",
    "小猫": "cat",
    "猫": "cat",
    "小狗": "dog",
    "狗": "dog",
    "汽车": "car",
    "悬浮汽车": "hover car",
    "飞船": "spaceship",
    "兔子": "rabbit",
    "房子": "house",
}
SCENE_EN = {
    "草地": "grassy meadow",
    "雪地": "snowy ground",
    "森林": "forest",
    "沙漠": "desert",
    "城市": "city",
}

# Longer matches first. Avoid confusing a prefix of a compound noun with another noun.
_COLOR_PAT = "|".join(map(re.escape, sorted(COLORS, key=len, reverse=True)))
_SCENE_PAT = "|".join(map(re.escape, sorted(SCENES, key=len, reverse=True)))

# Delimit explicit modifications. The '把XXX改成YYY' rule is intentionally
# conservative: it requires an explicit 把 rather than guessing arbitrary targets.
_EDIT_RE = re.compile(
    r"(?:(?:不对|等等|更正)[，,\s]*)?"
    r"(?:(?:把(?P<ba_target>[\u4e00-\u9fffA-Za-z0-9]{1,24}))|"
    r"(?P<target>天空|背景|场景|地面|草地|雪地|森林|沙漠|海边|汽车|小猫|猫|小狗|狗|机器人|飞船|车|衣服))?"
    r"(?P<verb>替换成|替换为|换成|改成|变成|改为|换为)"
)
_INCOMPLETE = (
    "把",
    "换成",
    "改成",
    "改为",
    "变成",
    "替换成",
    "替换为",
    "换为",
    "不对",
    "等等",
    "更正",
    "一只",
    "一个",
    "一辆",
    "一座",
    "几只",
    "再加",
    "再画",
    "再放",
    "颜色",
    "的",
    "的颜色",
)
_APPEND_VERBS = ("再加", "再画", "再放", "另外加", "添加", "加上", "增加")


def _replace_last(s: str, old: str, new: str) -> str:
    pos = s.rfind(old)
    return s[:pos] + new + s[pos + len(old) :] if pos >= 0 else s


def _latest_occurrence(s: str, candidates: tuple[str, ...]) -> str | None:
    matches = [(s.rfind(w), len(w), w) for w in candidates if w in s]
    return max(matches, default=(-1, 0, None))[2]


def _is_color(value: str) -> bool:
    return value.strip("，,。 .") in COLORS


def _simple_scene_value(value: str) -> bool:
    """Return true when a target-less correction only names a setting."""
    return value.strip("，,。 .在于里上中") in SCENES


def _split_addendum(value: str) -> tuple[str, str]:
    """Separate '换成雪地再加一栋房子' into correction and additional content."""
    positions = [(value.find(v), v) for v in _APPEND_VERBS if v in value]
    if not positions:
        return value, ""
    start, _ = min(positions, key=lambda p: p[0])
    if start == 0:
        return "", value
    return value[:start], value[start:]


def _apply_change(scene: str, target: str, value: str) -> str:
    value, trailing = _split_addendum(value.strip("，,。 ."))
    if not value:
        return scene + trailing
    target = target.strip("，,。 .")

    if target == "天空":
        # Retain any objects already in the sky; change only the sky attribute.
        sky_color = _latest_occurrence(value, COLORS)
        replacement = f"{sky_color}天空" if sky_color else f"{value}的天空"
        if "天空" in scene:
            scene = re.sub(rf"(?:{_COLOR_PAT})?天空", replacement, scene, count=1)
        else:
            scene += "，" + replacement
    elif (
        target in ("背景", "场景", "地面")
        or target in SCENES
        or (not target and _simple_scene_value(value))
    ):
        source = (
            target
            if target in SCENES and target in scene
            else _latest_occurrence(scene, SCENES)
        )
        if source and source != "背景":
            scene = _replace_last(scene, source, value)
        else:
            scene += "，" + (f"{target}：" if target else "场景：") + value
    elif target:
        # Example: '把红色汽车改成蓝色', '汽车改成蓝色'.
        if _is_color(value):
            if target in scene and any(target.startswith(c) for c in COLORS):
                old_color = next(c for c in COLORS if target.startswith(c))
                noun = target[len(old_color) :]
                scene = _replace_last(scene, target, value + noun)
            elif target in scene:
                # Replace the colour immediately adjacent to this object if present.
                old = re.search(rf"({_COLOR_PAT})({re.escape(target)})", scene)
                if old:
                    scene = scene[: old.start()] + value + target + scene[old.end() :]
                else:
                    scene += f"，{target}的颜色是{value}"
            else:
                scene += f"，{target}的颜色是{value}"
        elif target in scene:
            scene = _replace_last(scene, target, value)
        else:
            scene += f"，把{target}改成{value}"
    else:
        # No explicit target (e.g. '不对换成蓝色'): revise last known colour.
        previous = _latest_occurrence(scene, COLORS) if _is_color(value) else None
        if previous:
            scene = _replace_last(scene, previous, value)
        elif any(word in value for word in SCENES + tuple(OBJECT_EN)):
            # A complete replacement such as "改成一只黑色兔子在雪地里"
            # supersedes the old description instead of replacing only its setting.
            scene = value
        else:
            scene += "，改为" + value

    return scene + ("，" + trailing if trailing else "")


def _english_hints(description: str) -> str:
    """Small hints keep old SD-Turbo baseline tests compatible; full Chinese text stays."""
    hints: list[str] = []
    for cn, en in sorted(OBJECT_EN.items(), key=lambda kv: -len(kv[0])):
        if cn in description and en not in hints:
            hints.append(en)
    for cn, en in SCENE_EN.items():
        if cn in description:
            hints.append(en)
    if "天空" in description:
        color = _latest_occurrence(
            description[max(0, description.rfind("天空") - 5) :], COLORS
        )
        if color:
            hints.append(f"{COLOR_EN[color]} sky")
    return ", ".join(hints)


class SceneController:
    """Accumulate incremental ASR text, retain descriptions, apply simple corrections.

    Recompiles from the full transcript to handle corrections split across ASR chunks.
    Expected input: *new* ASR text chunks, not repeated full hypotheses.
    """

    def __init__(self) -> None:
        self.transcript = ""
        self.last_prompt: str | None = None
        self.revision = 0

    @staticmethod
    def _to_prompt(text: str) -> str:
        text = re.sub(r"\s+", " ", text).strip("，,。 .")
        matches = list(_EDIT_RE.finditer(text))
        if not matches:
            description = text
        else:
            description = text[: matches[0].start()].strip("，,。 .")
            for i, match in enumerate(matches):
                end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
                value = text[match.end() : end].strip("，,。 .")
                if not value:  # unfinished amendment: caller normally filters this
                    continue
                target = match.group("ba_target") or match.group("target") or ""
                description = _apply_change(description, target, value)
        description = description.strip("，,。 .")
        if not description:
            return ""
        hints = _english_hints(description)
        return description + (f"。 Visual keywords: {hints}." if hints else "")

    def add_text(self, chunk: str) -> SceneUpdate | None:
        chunk = chunk.strip()
        if not chunk:
            return None
        self.transcript += (
            chunk  # original speech record, kept without discarding objects
        )
        normalized = self.transcript.strip()
        compact = re.sub(r"[，。！？、,\s]", "", normalized)
        if len(compact) < 2 or any(compact.endswith(x) for x in _INCOMPLETE):
            return None
        # Avoid committing an incomplete edit, e.g. '天空改成' waiting for '粉色'.
        last = list(_EDIT_RE.finditer(normalized))
        if last and not normalized[last[-1].end() :].strip("，,。 ."):
            return None
        prompt = self._to_prompt(normalized)
        if not prompt or prompt == self.last_prompt:
            return None
        operation = "generate" if self.last_prompt is None else "edit"
        self.last_prompt = prompt
        self.revision += 1
        return SceneUpdate(self.revision, self.transcript, prompt, operation)
