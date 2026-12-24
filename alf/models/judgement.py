"""独立、无工具的语义判断。只采纳限定字段，引用必须能回到原文。"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass

from alf import prompts
from alf.types import Turn
from .llm import LLM, LLMError

log = logging.getLogger("alf.judgement")


def _ask(llm: LLM, task: str, **state) -> dict:
    try:
        return llm.json("judge." + task, [
            {"role": "system", "content": prompts.text("judge_" + task)},
            {"role": "user", "content": json.dumps(state, ensure_ascii=False)},
        ], temperature=0, max_tokens=256)
    except LLMError as exc:
        log.warning("判断 %s 失败：%s", task, exc)
        return {}


@dataclass(frozen=True)
class Plan:
    rules: frozenset[str]
    lookup: str | None = None
    dispute: bool = False
    about_alf: bool = False
    failed: bool = False


def plan(llm: LLM, turn: Turn, recent: list[str], allowed: set[str]) -> Plan:
    data = _ask(llm, "route", recent=[line[:240] for line in recent[-10:]],
                quoted=turn.reply_to.text[:400] if turn.reply_to else None, latest=turn.text)
    rules, topic = data.get("rules"), data.get("lookup")
    scope = data.get("scope")
    if not (scope in ("public", "statement", "history", "other")
            and isinstance(rules, list) and all(isinstance(x, str) and x in allowed for x in rules)
            and "lookup" in data and (topic is None or isinstance(topic, str))
            and isinstance(data.get("dispute"), bool) and isinstance(data.get("about_alf"), bool)):
        return Plan(frozenset(allowed), failed=True)
    selected = set(rules)
    if scope == "public":
        selected.add("search")
    dispute = data["dispute"] and scope not in ("public", "statement")
    if scope == "history" or (dispute and "memory" in selected):
        selected.add("memory")
        topic = (topic or "").strip()[:80] or turn.text[:120]
    else:
        topic = None
    about_alf = data["about_alf"] and not dispute and scope == "other"
    return Plan(frozenset(selected), topic, dispute, about_alf)


def sharing_topic(llm: LLM, message: str) -> str | None:
    """None 表示没有把喜好归给用户；空字符串表示判断失败。"""
    topic = _ask(llm, "sharing", message=message).get("topic", "")
    if topic is None:
        return None
    return topic.strip()[:80] if isinstance(topic, str) else ""


@dataclass(frozen=True)
class Evidence:
    accepted: bool
    quote: str | None = None


def evidence(llm: LLM, candidate: str, words: list[str], *, mode: str, challenge: str = "") -> Evidence:
    if not words and mode != "reply":
        return Evidence(False)
    data = _ask(llm, "evidence", mode=mode, candidate=candidate, user_words=words, challenge=challenge)
    if mode == "reply" and data.get("verdict") == "withdrawn" and data.get("quote") == "":
        return Evidence(True)
    quote = data.get("quote")
    if (data.get("act") == "statement" and data.get("verdict") == "supported"
            and isinstance(quote, str) and quote.strip() and any(quote in word for word in words)):
        return Evidence(True, quote)
    return Evidence(False)


def self_quote(llm: LLM, user: str, candidate: str, *, tool: bool = False) -> str | None:
    data = _ask(llm, "self", user=user, candidate=candidate, self_note_tool=tool)
    if data.get("kind") != "self":
        return None
    quote = data.get("quote")
    if not isinstance(quote, str) or not quote.strip() or quote not in candidate or (tool and quote != candidate):
        return None
    return quote
