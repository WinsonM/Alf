"""回复发出后的后台记忆抽取：只记有原话出处、本轮对话未处理过的事实与经历。"""
from __future__ import annotations

import logging
import sqlite3
from datetime import datetime

from alf import prompts
from alf.agenda import place, timeparse
from alf.models import judgement
from alf.config import Settings
from alf.models.decide import DecisionError, FACT_CATEGORIES
from alf.models.llm import LLM, LLMError
from alf.text import clean, has_content, same_wording, tokens
from alf.types import Turn
from . import lessons
from .store import FEEDBACK, MOMENT, Fact, Memory, restates, same_matter, was_said

log = logging.getLogger("alf.memory.extract")

EXTRACT_CATEGORIES = (*FACT_CATEGORIES, FEEDBACK, MOMENT)


def covered_by_pact(text: str, receipts: list[str]) -> bool:
    """这条要记的事是不是本轮某条约定回执（🤝）说的同一件事：一半以上的词对得上。"""
    words = set(tokens(text))
    return bool(words) and any(len(words & set(tokens(line))) * 2 >= len(words) for line in receipts if line.startswith("🤝"))


def _expiry(said: object, now: datetime, default_hour: int) -> int | None:
    raw = str(said or "").strip()
    if not raw:
        return None
    times = timeparse.parse(timeparse.english_dates(raw, now.date()), now, default_hour).times
    if len(times) != 1:
        return None
    end = times[0].when.replace(hour=23, minute=59, second=59, microsecond=0)
    return int(end.timestamp()) if end > now else None


def _told_lines(res, *, unsure: bool) -> list[str]:
    """后台补记只当场告知：换掉了实质不同的旧记忆、拿不准新旧是否同一件、或语音没听清。"""
    lines: list[str] = []
    if res.status == "duplicate":
        return lines
    if res.superseded:
        if not all(restates(f.text, res.fact.text) for f in res.superseded):
            lines.append(f"📝 把原来记的「{'；'.join(f.text for f in res.superseded)}」换成了：{res.fact.text}")
    elif unsure:
        lines.append(f"📝 顺手记下了：{res.fact.text}（语音听来的，可能有错字）")
    for f in res.maybe_same:
        lines.append(
            f"❓ 「{res.fact.text}」和原来记的「{f.text}」是同一件事吗？"
            "是的话回我「替换」，我就只留新的；不是就不用管，两条都留着。"
        )
    return lines


def extract_from_turn(
    conn: sqlite3.Connection,
    llm: LLM,
    memory: Memory,
    cfg: Settings,
    turn: Turn,
    now: datetime,
    episode: int,
    receipts: list[str],
    recent_lines: list[str],
    default_hour: int,
    *,
    side_out: dict | None = None,
) -> list[str]:
    """从用户刚发的一条消息里抽取长期记忆，返回需要单独补发给用户的回执行。"""
    told: list[str] = []
    if not has_content(turn.text, min_chars=4):
        return told
    settled = [Fact.from_row(r) for r in conn.execute("SELECT * FROM facts WHERE source_episode = ?", (episode,))]
    try:
        context = "\n".join(recent_lines[-4:]) or "（无）"
        data = llm.json(
            "memory.extract",
            [
                {"role": "system", "content": prompts.text("memory_extract")},
                {
                    "role": "user",
                    "content": (
                        f"{place.date_header(now)}\n\n"
                        f"已有的主题：{'、'.join(name for name, _, _ in memory.topics()) or '（还没有）'}\n\n"
                        f"之前的对话（只用来理解指代，不要从这里提取）：\n{context}\n\n"
                        f"助理本轮已经办的事：\n{chr(10).join(receipts) or '（无）'}\n\n要分析的消息：\n{turn.text}"
                    ),
                },
            ],
            max_tokens=500,
            temperature=0,
        )
        if side_out is not None and isinstance(data, dict):
            if isinstance(data.get("threads"), list):
                side_out["threads"] = data["threads"]
            if isinstance(data.get("relations"), list):
                side_out["relations"] = data["relations"]
        unsure = turn.source == "voice" and (turn.asr_confidence or 0) < cfg.asr_low_confidence
        facts = data.get("facts")
        for item in (facts if isinstance(facts, list) else [])[:5]:
            text = clean(item.get("text")) if isinstance(item, dict) else ""
            if not text or len(text) > 200:
                continue
            quote = clean(item.get("quote"), 120)
            if not was_said(quote, turn.text):
                log.info("没有记（在他的话里找不到出处）：%s", text)
                continue
            if covered_by_pact(text, receipts):
                log.info("没有记（约定已经管着这件事）：%s", text)
                continue
            topic, slot = (clean(item.get(k)) or None for k in ("topic", "slot"))
            if any(
                same_matter(f.text, text)
                or (slot and f.slot and f.topic and topic and same_wording(f.slot, slot) and same_wording(f.topic, topic))
                for f in settled
            ):
                log.info("没有记（这一轮对话里已经记过）：%s", text)
                continue
            if item.get("category") == FEEDBACK:
                log.info("没有记（对 Alf 的要求不在后台记）：%s", text)
                continue
            category = item.get("category") if item.get("category") in EXTRACT_CATEGORIES else "other"
            if category == "preference":
                quote = judgement.evidence(llm, text, [turn.text], mode="preference").quote
                if not quote:
                    continue
            happened = category == MOMENT
            feeling = clean(item.get("feeling"), 40)
            result = memory.write(
                text, category, now=int(now.timestamp()), source=turn.source,
                attachment_id=turn.attachment_id, episode_id=episode,
                confidence=turn.asr_confidence, needs_confirmation=unsure,
                topic=None if happened else topic, slot=None if happened else slot,
                expires_at=None if happened else _expiry(item.get("until"), now, default_hour),
                quote=quote, follow_up=item.get("follow_up") is True, importance=item.get("importance"),
                ours=happened and item.get("ours") is True, alf_quote=item.get("alf_quote"),
                feeling=feeling if happened and was_said(feeling, turn.text) else None,
                scope=lessons.scope_of(item.get("scope")) if category == FEEDBACK else None,
                settled=frozenset(f.id for f in settled),
            )
            log.info("记忆 %s：%s", result.status, result.fact.text)
            told += _told_lines(result, unsure=unsure)
            if result.status != "duplicate":
                settled.append(result.fact)
    except (LLMError, DecisionError) as e:
        log.warning("这句话的记忆没整理成：%s", e)
    except Exception:
        log.exception("整理记忆时出错")
    return told
