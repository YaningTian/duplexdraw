"""Canonical scene state, deterministic compilation and conservative local patches."""

from __future__ import annotations

import copy
import re
from dataclasses import asdict, dataclass, field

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


def clean_speech(text: str) -> str:
    # Remove hesitation phrases only at a standalone boundary or a common
    # utterance edge. Embedded characters in names remain untouched.
    filler = r"(?:嗯+|呃+|额+)"
    text = re.sub(
        rf"(^|[，,。！？!?\s]){filler}(?=$|[，,。！？!?\s])", r"\1", text
    )
    text = re.sub(
        rf"^{filler}(?=(?:请|帮|给|生成|画|把|改|换|路上|天空|然后|再|我|这个|那个|不要))",
        "",
        text,
    )
    text = re.sub(rf"(?<=[\w\u4e00-\u9fff]){filler}$", "", text)
    text = re.sub(r"[，,；;]+", "，", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip("，,。！？!? \n")


def incomplete(text: str) -> bool:
    compact = text.rstrip("，,。！？!? ")
    pairs = (("（", "）"), ("(", ")"), ("“", "”"))
    if any(compact.count(left) != compact.count(right) for left, right in pairs) or (
        compact.count('"') % 2
    ):
        return True
    return bool(
        re.search(
            r"(?:天空中|路上|飞|飞着|有|改成|换成|改为|变成|一只|几只|一辆|一座|把|颜色是|的颜色|穿着|站在|坐在|放在|左边有|右边有|背景里有|背景中有|不要让|然后再|我想改|改一下|不是|不对|算了)$",
            compact,
        )
    )


@dataclass(frozen=True)
class SceneOperation:
    op: str
    target: str = ""
    field: str = ""
    value: str = ""


@dataclass
class SceneState:
    version: int = 0
    attributes: dict[str, str] = field(default_factory=dict)
    entities: dict[str, dict[str, str]] = field(default_factory=dict)
    constraints: list[str] = field(default_factory=list)
    embellishments: list[str] = field(default_factory=list)

    def clone(self) -> SceneState:
        return copy.deepcopy(self)

    def to_dict(self) -> dict:
        return asdict(self)

    def semantic_dict(self) -> dict:
        value = self.to_dict()
        value.pop("version")
        return value

    def compile(self) -> str:
        parts = [
            self.attributes[k]
            for k in ("location", "season", "setting")
            if self.attributes.get(k)
        ]
        parts += self.constraints
        for entity in self.entities.values():
            noun = entity.get("name", "")
            color = entity.get("color", "")
            count = entity.get("count", "")
            location = entity.get("location", "")
            action = entity.get("action", "")
            connector = action or ("有" if location else "")
            parts.append(f"{location}{connector}{count}{color}{noun}")
            parts += [
                v
                for k, v in entity.items()
                if k not in {"name", "color", "count", "location", "action"}
            ]
        for key in ("sky", "mood"):
            if self.attributes.get(key):
                parts.append(self.attributes[key])
        parts += self.embellishments
        if self.attributes.get("style"):
            pattern = r"(?:日式动漫|动漫|动画|水彩|油画|写实)(?:电影感|摄影)?(?:风格|质感)?|摄影质感|照片级质感"
            parts = [re.sub(pattern, "", part).strip("，,。：: ") for part in parts]
            parts.append(self.attributes["style"])
        return "，".join(
            dict.fromkeys(p.strip("，,。 ") for p in parts if p.strip("，,。 "))
        )

    def apply(self, operations: tuple[SceneOperation, ...]) -> SceneState:
        candidate = self.clone()
        for operation in operations:
            op, target, key, value = (
                operation.op,
                operation.target,
                operation.field,
                operation.value,
            )
            if op == "set":
                if key not in {"location", "season", "setting", "sky", "mood", "style"}:
                    raise ValueError("unsupported scene attribute")
                candidate.attributes[key] = value
                if key == "setting":
                    for old in ("草地", "雪地", "森林", "沙漠", "海边"):
                        if old != value:
                            candidate.constraints = [
                                s.replace(old, value) for s in candidate.constraints
                            ]
                            for entity in candidate.entities.values():
                                if old in entity.get("location", ""):
                                    entity["location"] = entity["location"].replace(
                                        old, value
                                    )
            elif op == "upsert":
                if not target or key not in {
                    "name",
                    "color",
                    "count",
                    "location",
                    "action",
                    "description",
                }:
                    raise ValueError("invalid entity operation")
                entity = candidate.entities.setdefault(target, {"name": target})
                entity[key] = value
            elif op == "remove":
                if target not in candidate.entities:
                    raise ValueError("cannot remove an unknown object")
                del candidate.entities[target]
            elif op == "constraint":
                if value and value not in candidate.constraints:
                    candidate.constraints.append(value)
            elif op == "relation":
                if target not in candidate.entities or key not in {
                    "location",
                    "action",
                }:
                    raise ValueError("relation requires a known entity")
                candidate.entities[target][key] = value
            else:
                raise ValueError("unsupported scene operation")
        if len(candidate.entities) > 100 or len(candidate.constraints) > 200:
            raise ValueError("scene limit exceeded")
        if candidate.semantic_dict() != self.semantic_dict():
            candidate.version = self.version + 1
        return candidate


@dataclass(frozen=True)
class SceneDecision:
    status: str
    operations: tuple[SceneOperation, ...] = ()
    pending: str = ""
    source: str = "local_fallback"
    warning: str | None = None


def local_decision(state: SceneState, text: str) -> SceneDecision:
    """Parse safe common edits; retain other full descriptions as constraints."""
    text = clean_speech(text)
    if not text:
        return SceneDecision("noop")
    if text in {"你好", "谢谢", "好的", "好"}:
        return SceneDecision("noop")
    commands = {
        "撤销": "undo",
        "撤销上一步": "undo",
        "重置": "reset",
        "清空画布": "reset",
        "停止": "stop",
        "停止生成": "stop",
    }
    if text in commands:
        return SceneDecision(commands[text], source="local_fast")
    if incomplete(text):
        return SceneDecision("wait", pending=text)

    style = re.fullmatch(
        r"(?:(?:请|帮我)?(?:改成|换成|改为|变成)(日式动漫|动漫|动画|水彩|油画|写实)(?:版本|版|风格)?(?:的|吧|呢)?)+",
        text.replace("，", ""),
    )
    if style:
        value = style.group(1)
        value = "日式动漫" if value in {"动漫", "动画", "日式动漫"} else value
        return SceneDecision(
            "apply",
            (SceneOperation("set", field="style", value=value + "风格"),),
            source="local_fast",
        )
    colors = "|".join(sorted(COLORS, key=len, reverse=True))
    color = re.fullmatch(
        rf"(?:把)?(天空|背景|汽车|机器人|白鸽|猫|小猫)(?:改成|换成)(?P<color>{colors})",
        text,
    )
    if color:
        target, value = color.group(1), color.group("color")
        if target in {"天空", "背景"}:
            return SceneDecision(
                "apply",
                (
                    SceneOperation(
                        "set",
                        field="sky" if target == "天空" else "setting",
                        value=value + target,
                    ),
                ),
                source="local_fast",
            )
        existing = next(
            (key for key, entity in state.entities.items() if entity["name"] == target),
            target,
        )
        return SceneDecision(
            "apply",
            (SceneOperation("upsert", existing, "color", value),),
            source="local_fast",
        )
    setting = re.fullmatch(r"(?:不对)?(?:换成|改成|改为)(.+)", text)
    if setting and setting.group(1) in SCENES:
        return SceneDecision(
            "apply",
            (SceneOperation("set", field="setting", value=setting.group(1)),),
            source="local_fast",
        )

    operations: list[SceneOperation] = []
    # Split only explicit clauses; don't strip "那个" or an arbitrary trailing 的.
    for clause in re.split(r"[，,。；;]+|(?=路上有|天空中飞着|天空中有)", text):
        clause = re.sub(r"^(?:请)?(?:帮我)?(?:生成|画)(?:一张|一幅)?", "", clause)
        clause = re.sub(r"(?:的)?(?:图像|图片|画面)$", "", clause)
        if not clause:
            continue
        if clause in state.constraints:
            continue
        if re.search(r"(?:不要|别)(?:删除|去掉|移除|改变|修改|添加|增加|再加)", clause):
            operations.append(SceneOperation("constraint", value=clause))
            continue
        found = False
        # Local entity handling covers demo vocabulary; unseen descriptions are
        # retained verbatim below and are available to the cloud on later turns.
        for noun in ("老人", "小孩", "白鸽", "机器人", "小猫", "猫", "兔子", "汽车"):
            if noun not in clause or (noun == "猫" and "小猫" in clause):
                continue
            target = next(
                (k for k, e in state.entities.items() if e.get("name") == noun), noun
            )
            negative = re.search(
                rf"(?:不要|去掉|删除|移除)(?:.*?){re.escape(noun)}", clause
            )
            if negative and target in state.entities:
                operations.append(SceneOperation("remove", target))
                found = True
                continue
            if negative:
                operations.append(SceneOperation("constraint", value=clause))
                found = True
                continue
            count = re.search(
                rf"([几一二两三四五六七八九十\d]+[只个人辆]?)(?:{colors})?{re.escape(noun)}",
                clause,
            )
            if count:
                # Explicit additions remain separate from a quantity correction.
                if re.search(r"再加|另外加|增加", clause):
                    target = f"{noun}_{state.version + 1}_{len(operations)}"
                operations.append(
                    SceneOperation("upsert", target, "count", count.group(1))
                )
            operations.append(SceneOperation("upsert", target, "name", noun))
            adjacent_color = re.search(rf"({colors}){re.escape(noun)}", clause)
            if adjacent_color:
                operations.append(
                    SceneOperation("upsert", target, "color", adjacent_color.group(1))
                )
            for location in ("天空中", "路上", "街道上", "草地上", "雪地上"):
                if location in clause:
                    operations.append(
                        SceneOperation("upsert", target, "location", location)
                    )
            if "飞着" in clause:
                operations.append(SceneOperation("upsert", target, "action", "飞着"))
            found = True
        # A local parser must not discard modifiers it hasn't understood.
        # Keep the original description unless it is one of the exact supported
        # entity clauses, whose quantities need to remain updateable.
        if not found or not re.fullmatch(
            r"(?:路上有老人和小孩|天空中飞着(?:[几一二两三四五六七八九十\d]+只)?白鸽|(?:再加|另外加|增加)(?:[几一二两三四五六七八九十\d]+只)?白鸽|(?:一只)?猫(?:坐在(?:草地|雪地)上)?)",
            clause,
        ):
            operations.append(SceneOperation("constraint", value=clause))
    if not operations:
        return SceneDecision("noop")
    candidate = state.apply(tuple(operations))
    return SceneDecision(
        "apply" if candidate.version != state.version else "noop", tuple(operations)
    )
