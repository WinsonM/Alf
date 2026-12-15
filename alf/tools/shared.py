"""工具共用的上下文协议、阈值、日期到期计算与记忆回执格式。"""
from __future__ import annotations

import re
import sqlite3
from datetime import datetime
from typing import Any, Protocol

from alf.agenda import timeparse
from alf.config import Settings
from alf.memory import lessons, store
from alf.memory.store import FEEDBACK, Memory, restates
from alf.models import decide
from alf.models.llm import LLM

LOOP_FLOOR = 0.5
TARGET_FLOOR = 0.3
SETTING_FLOOR = 0.68
HARD_FLOOR = 0.7
PACT_FLOOR = 0.3
DISPUTE_FLOOR = 0.5
TIME_SAID_FLOOR = 0.6
MOVE_FLOOR = 0.77

_ON = {"on", "true", "yes", "1", "开", "开启", "打开", "是", "要"}
_OFF = {"off", "false", "no", "0", "关", "关闭", "关掉", "否", "不要"}

AGREE = re.compile(
    r"^(?:好+的?|行|可以|嗯+|要|对|是的?|没问题|就这样|ok(?:ay)?|yes|sure)[吧啊呀哦啦]*"
    r"(?:$|[，,。.!！～~\s]|(?=建|设|定|提醒|就|弄|加|来))",
    re.I,
)


def chat_categories() -> dict[str, str]:
    """聊天可记的类别和模型所见的说明始终来自同一份定义。"""
    keys = (*decide.FACT_CATEGORIES, FEEDBACK, store.MOMENT)
    return {key: store.CATEGORY_LABELS.get(key, decide.FACT_CATEGORIES.get(key, key)) for key in keys}


class ToolContext(Protocol):
    """工具处理器所依赖的公开运行时接口，避免直接穿透 ChatAgent 私有字段。"""
    conn: sqlite3.Connection
    cfg: Settings
    prefs: dict
    llm: LLM
    memory: Memory
    reminders: Any
    apple: Any
    recent_history: list[str]

    @property
    def outbox(self) -> Any: ...
    def save_prefs(self, changes: dict) -> None: ...
    def previous_reply(self, episode: int) -> str: ...
    def embedder(self) -> Any: ...


def until_timestamp(said: object, now: datetime, default_hour: int) -> tuple[int | None, str | None]:
    """"这件事到哪天为止"：统一由程序读日期。读不懂或已过去则不设到期并返回说明。"""
    raw = str(said or "").strip()
    if not raw:
        return None, None
    times = timeparse.parse(timeparse.english_dates(raw, now.date()), now, default_hour).times
    if len(times) != 1:
        return None, "until 里的日期没看懂，这条没有设到期"
    end = times[0].when.replace(hour=23, minute=59, second=59, microsecond=0)
    if end <= now:
        return None, "until 的日期已经过去了，这条没有设到期"
    return int(end.timestamp()), None


def memory_notes(res, lead: str, *, unsure: bool = False) -> list[tuple[str, bool]]:
    """一次写入记忆：办成了什么（每项一行），以及这一行要不要给用户看。"""
    if res.status == "duplicate":
        return [(f"📝 这条已经记着：{res.fact.text}", False)]
    if res.fact.category == FEEDBACK and not res.superseded:
        where = f"（{lessons.SCOPES[res.fact.scope]}）" if res.fact.scope else ""
        lines = [(f"📝 记成了你对我的要求{where}：{res.fact.text}（不是这个意思就跟我说）", True)]
    elif res.superseded:
        reworded = all(restates(f.text, res.fact.text) for f in res.superseded)
        lines = [(f"📝 把原来记的「{'；'.join(f.text for f in res.superseded)}」换成了：{res.fact.text}", not reworded)]
    else:
        lines = [(f"📝 {lead}：{res.fact.text}" + ("（语音听来的，可能有错字）" if unsure else ""), unsure)]
    for f in res.maybe_same:
        lines.append((
            f"❓ 「{res.fact.text}」和原来记的「{f.text}」是同一件事吗？"
            "是的话回我「替换」，我就只留新的；不是就不用管，两条都留着。",
            True,
        ))
    return lines
