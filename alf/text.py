"""无业务依赖的公共文本、分词、哈希、JSON 与消息气泡工具。"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

_SQUASH = re.compile(r"[\W_]+")
_RUN = re.compile(r"[㐀-䶿一-鿿豈-﫿]+|[a-z0-9]+")

# 程序附在回复后面的回执行开头符号。模型说的话到第一行回执为止。
RECEIPT_MARKS = ("⏰", "🗑", "📝", "📅", "☑️", "✉️", "📤", "⚙️", "📍", "🎭", "🤝", "🔎", "🎧", "❓", "⚠️ 核对")
MAX_BUBBLES = 3


def clean(value: object, limit: int | None = None) -> str:
    """折叠空白字符，可选截断到指定长度。"""
    text = " ".join(str(value or "").split())
    return text[:limit] if limit is not None else text


def cut(value: object, limit: int) -> str:
    """折叠空白并在超长时附省略号。"""
    text = clean(value)
    return text[:limit] + ("…" if len(text) > limit else "")


def clean_sentence(value: object, limit: int) -> str:
    """折叠空白并在超长时按完整句号/分句边界安全截断，绝不留半句话。"""
    text = clean(value)
    if len(text) <= limit:
        return text
    window = text[:limit]
    best_end = max((window.rfind(ch) for ch in ("。", "！", "？", "；", "!", "?", "\n")), default=-1)
    if best_end >= limit // 3:
        return window[: best_end + 1].rstrip()
    clause_end = max((window.rfind(ch) for ch in ("，", ",", "、")), default=-1)
    if clause_end >= limit // 2:
        return window[:clause_end].rstrip("，,、 ") + "。"
    return window.rstrip() + "…"


def squash(text: str | None) -> str:
    """去掉标点、空白与下划线并转小写，用于忽略格式比对。"""
    return _SQUASH.sub("", text or "").lower()


def same_wording(a: str | None, b: str | None) -> bool:
    """两句话去掉标点和空白后是否逐字相同。"""
    sa = squash(a)
    return bool(sa) and sa == squash(b)


def has_content(text: str | None, min_chars: int = 4) -> bool:
    """去掉标点与空白后是否有足够多的有效字符。"""
    return len(squash(text)) >= min_chars


def tokens(text: str | None) -> list[str]:
    """中文切重叠二元组（单字成段保留单字），拉丁字母与数字整词保留。"""
    out: list[str] = []
    for run in _RUN.findall((text or "").lower()):
        if run.isascii() or len(run) == 1:
            out.append(run)
        else:
            out.extend(run[i : i + 2] for i in range(len(run) - 1))
    return out


def token_overlap(a: str | None, b: str | None, ratio: float) -> bool:
    """两段文本切词后，较短一方是否有至少 ratio 比例的词出现在另一方。"""
    ta, tb = set(tokens(a)), set(tokens(b))
    return bool(ta and tb) and len(ta & tb) >= ratio * min(len(ta), len(tb))


def json_dict(raw: str | None) -> dict:
    """安全解析 JSON 对象；空值、坏格式或非字典一律返回空字典。"""
    try:
        data = json.loads(raw or "{}")
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def sha256_file(path: Path | str) -> str:
    """分块计算文件 SHA-256，避免一次性将大音频读入内存。"""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def strip_fake_receipts(text: str) -> str:
    """删掉模型模仿程序回执写的行（真回执只来自 Changes，在回复核对完之后再附）。"""
    kept = [line for line in text.splitlines() if not line.lstrip().startswith(RECEIPT_MARKS)]
    return "\n".join(kept).strip()


def chat_body(text: str) -> str:
    """只取程序回执前面的正文，避免把草稿正文或操作结果引用为 Alf 的话。"""
    lines = []
    for line in text.splitlines():
        if line.lstrip().startswith(RECEIPT_MARKS):
            break
        lines.append(line)
    return "\n".join(lines).strip()


def bubbles(kind: str, text: str) -> list[str]:
    """一条消息实际分几条气泡发出：聊天正文按行拆（不超过 MAX_BUBBLES 行），程序回执合并成最后一条。"""
    if kind != "chat":
        return [text]
    rows = text.split("\n")
    cut_at = next((i for i, row in enumerate(rows) if row.lstrip().startswith(RECEIPT_MARKS)), len(rows))
    said = [row.strip() for row in rows[:cut_at] if row.strip()]
    receipts = "\n".join(rows[cut_at:]).strip()
    if len(said) > MAX_BUBBLES:
        said = ["\n".join(rows[:cut_at]).strip()]
    return [*said, *([receipts] if receipts else [])] or [text]


def typing_pause(part: str) -> float:
    """发下一条气泡前停顿的秒数：字越多停得越久。"""
    return min(2.5, max(0.8, 0.3 + 0.07 * len(part)))
