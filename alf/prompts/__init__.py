"""提示词文件读取与人设卡片默认配置（零业务层依赖）。

约定：
- 用户自己的覆盖版本放在 `<data_dir>/prompts/<name>.md`，存在时优先于仓库内置的 `alf/prompts/<name>.md`。
- 文件里的 `<!-- ... -->` 为给人看的说明，读取时自动剥离。
- 按 `mtime_ns` 缓存，改动文件下一句立即生效；临时读取失败时回退至缓存。
"""
from __future__ import annotations

import logging
import os
import re
from pathlib import Path

from alf.text import clean as clean_text

log = logging.getLogger("alf.prompts")

DIR = Path(__file__).parent
_COMMENT = re.compile(r"<!--.*?-->\s*", re.S)
_HEADING = re.compile(r"^## +(.+?)\s*$", re.M)
_cache: dict[str, tuple[str, int, str]] = {}

PERSONA_LABEL = "Alf"
PERSONA_NAME_CHARS, PERSONA_PART_CHARS = 12, 300
PERSONA_PARTS = {
    "persona.name": "名字",
    "persona.identity": "身份",
    "persona.traits": "性格",
    "persona.voice": "说话习惯",
    "persona.likes": "喜好和雷点",
    "persona.bond": "和你的关系",
}
_PERSONA_TITLES = {**{label: key for key, label in PERSONA_PARTS.items()}, "和他的关系": "persona.bond"}


def own_dir(data_dir: Path | None = None) -> Path:
    """用户自定义提示词目录（数据目录下的 prompts/）。"""
    base = data_dir or Path(os.getenv("ALF_DATA_DIR") or DIR.parent.parent / "data")
    return base / "prompts"


def source(name: str, data_dir: Path | None = None) -> Path:
    mine = (data_dir / "prompts" if data_dir is not None else own_dir()) / f"{name}.md"
    return mine if mine.is_file() else DIR / f"{name}.md"


def optional_text(name: str, data_dir: Path | None = None) -> str:
    """读取可选提示词文件（如 style_examples.md），不存在时返回空串，按修改时间缓存。"""
    path = source(name, data_dir)
    if not path.is_file():
        return ""
    return text(name, data_dir=data_dir)


def text(name: str, data_dir: Path | None = None) -> str:
    """一份提示词的正文：去掉注释和首尾空白。"""
    path = source(name, data_dir)
    key = f"{data_dir or ''}:{name}"
    try:
        stamp = path.stat().st_mtime_ns
        if key in _cache and _cache[key][:2] == (str(path), stamp):
            return _cache[key][2]
        body = _COMMENT.sub("", path.read_text(encoding="utf-8")).strip()
    except OSError as e:
        if key in _cache:
            log.warning("提示词 %s.md 这会儿读不了（%s），接着用上一次读到的", name, e)
            return _cache[key][2]
        raise
    _cache[key] = (str(path), stamp, body)
    return body


def sections(name: str, data_dir: Path | None = None) -> dict[str, str]:
    """按二级标题切开：{标题: 那一节的正文}。"""
    body = text(name, data_dir=data_dir)
    marks = list(_HEADING.finditer(body))
    return {m.group(1): body[m.end():(marks[i + 1].start() if i + 1 < len(marks) else len(body))].strip()
            for i, m in enumerate(marks)}


def persona_defaults() -> dict[str, str]:
    """从 persona.md 读取人设卡片的六项默认值。"""
    card = {key: "" for key in PERSONA_PARTS}
    for title, body in sections("persona").items():
        if title in _PERSONA_TITLES:
            card[_PERSONA_TITLES[title]] = clean_text(body)
    card["persona.name"] = card["persona.name"] or PERSONA_LABEL
    return card


def clean_persona_part(key: str, value: object) -> str:
    """校验并规整人设卡片单项文本。"""
    if not isinstance(value, str):
        raise ValueError(f"{PERSONA_PARTS[key]}要填文字")
    val = clean_text(value)
    limit = PERSONA_NAME_CHARS if key == "persona.name" else PERSONA_PART_CHARS
    if len(val) > limit:
        raise ValueError(f"{PERSONA_PARTS[key]}最多 {limit} 个字")
    if key == "persona.name" and not val:
        raise ValueError("名字不能是空的")
    return val
