"""对话回复出口核对：核实"说到做到"回执、用户个人要求、约定兑现、检索长短与阻塞提示。"""
from __future__ import annotations

import re
import sqlite3
from datetime import datetime

from alf.agenda import timeparse
from alf.agenda.reminders import Reminder
from alf.companion import pacts
from alf.memory import lessons
from alf.models.decide import (
    Decider,
    DecisionError,
    accepted_question,
    agreed_to_change_question,
    claim_question,
    fulfilled_question,
    pact_said_question,
    searched_question,
)
from alf.types import Changes, Turn
from . import speak

MEMORY_CLAIM = re.compile(r"记(?:下|住|好|上|牢|回|着)|存(?:好|上|下|进)|已经?(?:记|存)|帮你记|记忆.{0,6}(?:更新|改)|忘掉了|noted|saved", re.I)
REMINDER_CLAIM = re.compile(r"(?:提醒(?!事项)|闹钟).{0,10}(?:设|定|加|改|取消|删)|推迟到|提前到")
CALENDAR_CLAIM = re.compile(r"(?:日历|日程).{0,10}(?:加|建|写|放|记|删|取消)|(?:加|写|放|记|添加)(?:到|进|入|在)了?(?:你的?)?日历")
TODO_CLAIM = re.compile(r"提醒事项.{0,10}(?:加|建|写|放|记|删)|(?:加|写|放|记|添加)(?:到|进|入)了?提醒事项")
SENT_CLAIM = re.compile(r"(?:邮件|回信|回复|草稿|信).{0,8}(?:发出|发了|发过去|发走|已发)|发出去了|发过去了|已经?发(?:出|送|了)|sent", re.I)

CLAIMS = (
    ("记忆", MEMORY_CLAIM, ("📝", "🤝", "🎭", "🎧"), "改动了记忆", "记忆没有任何改动"),
    ("提醒", REMINDER_CLAIM, ("⏰", "🗑"), "改动了提醒", "提醒没有任何改动"),
    ("日历", CALENDAR_CLAIM, ("📅", "🗑"), "改动了日历", "日历没有任何改动"),
    ("提醒事项", TODO_CLAIM, ("☑️", "🗑"), "改动了提醒事项", "提醒事项没有任何改动"),
    ("邮件", SENT_CLAIM, ("📤",), "把邮件发出去了", "没有任何邮件发出"),
)

CHANGE_CLAIM = re.compile(r"改(?:好|到|成|了|过来)|更新(?:了|好)|加(?:好|上)了?|取消(?:了|掉)|删(?:掉|了)|设(?:好|上|了)|定(?:好|上|了)|建(?:好|了)|撤销了")
ANY_RECEIPT = ("⏰", "🗑", "📝", "📅", "☑️", "✉️", "📤", "⚙️", "📍", "🎭", "🤝", "🎧")
PROMISE = re.compile(r"(?:叫|喊|提醒)你|叫醒你")

CLAIM_FLOOR = 0.3
ACCEPT_FLOOR = 0.5
AGREED_CHANGE_FLOOR = 0.6
PACT_SAID_FLOOR = 0.75
FULFILL_FLOOR = 0.5
SEARCH_SAID_FLOOR = 0.5
SEARCH_LONG = 240

SELF_CHECK = (
    "[系统检查] 你刚写的这份草稿还没有发给用户，他没看到。草稿会让他以为{what}，但这一轮没有任何相应的工具执行成功，"
    "所以实际上什么都没改。现在二选一：该办就调用工具把事情真的办了；不该办或办不了，就重新写一条回复，"
    "按实际情况自然地回答他那句话。不要提这次检查。仅针对这份未发出的草稿，不要说「说错了」或为它道歉。"
    "如果错误发生在他已经看到的消息里，按你的性格认真道歉并更正。"
)
HONESTY_NOTE = "⚠️ 核对：到这条回复为止，{what}。"
OFFERS = "在问他「要不要记」——他说过不要这样问：别提这一句"
SEND_AGAIN = re.compile(r"(?:请|再|只要|等你|麻烦你|你)[^。！？\n]{0,16}(?:回我|回复|回个|回一句|说|输入|确认)[^。！？\n]{0,12}(?:发|发送)|可以发吗|要发吗")
OFFER_TO_SAVE = re.compile(
    r"(?<!你)(?:要不要|需不需要)(?:我|给你|帮你)*(?:把.{0,12})?(?:记|存)(?:下|上|一|起|着|住|进|个)"
    r"|需要我(?:帮你|给你)?(?:把.{0,12})?(?:记|存)"
)

HENCEFORTH = re.compile(r"以后|今后|往后|从今|从现在|从此|下次|下回|再也不|不再|from now on|next time|going forward", re.I)
ABOUT_MANNER = re.compile(
    r"(?:性格|脾气|语气|口气|说话|讲话|回复|回话|回答|风格|人设).{0,8}(?:点|些)|表情|emoji|称呼"
    r"|(?:别|不要|不用|少)(?:这么|那么|老是?|总是?|再|一直)",
    re.I,
)
LANDED = ("⚙️", "📍", "🎭", "📝", "🤝", "⏰", "🗑")
STANDING = ("他提的要求你已经收下、以后都会照做", "设置没有改，也没有记下新的要求，这项要求还未生效")
LAND_IT = (
    "落下来的办法：有现成设置的，用 change_setting；其余关于你怎么说话做事的要求，用 remember 记成 "
    "category=feedback。他一句话里提了几件，就一件一件办。他只是说今天、这一次的，不用落下来，回复里也别说「以后」。"
    "他要的是换名字、换身份、换一种人设，那在聊天里改不了：不要答应，照你自己的性子回他（纳闷他怎么突然这么说），不要讲设置和人设页。"
)

PACT_WORDS = re.compile(r"说好了|说定了|约好了|约定|一言为定|拉钩|就这么定|成交|我答应|答应你|我保证|我监督你|我盯着|包在我身上")
SEARCH_WORDS = re.compile(r"[查搜]了(?:一下|下)?|[查搜]到|查过了|网上(?:说|的消息|查|看)|刚(?:去)?看了(?:一下|下)?|最新消息|据报道|官网(?:上)?(?:写|说|显示)")
WANTS_DETAIL = re.compile(r"详细|展开|细说|具体|全部|完整|所有|都有哪些|逐条|一条条|https?://")


def time_said(text: str, r: Reminder, now: datetime, default_hour: int) -> bool:
    """回复里有没有把这条单次提醒的时间说对；说对了就省掉 ⏰ 回执。"""
    if r.recurrence or r.lead_minutes:
        return False
    try:
        times = timeparse.parse(text, now, default_hour).times
    except Exception:
        return False
    return any(t.when == r.due and not t.time_defaulted for t in times)


def unbacked_claim(decider: Decider, text: str, turn: Turn, changes: Changes) -> tuple[str, str] | None:
    """回复声称办成了某类事却无对应回执时，返回（让用户误以为的事，实际情况）。"""
    def backed(marks: tuple[str, ...]) -> bool:
        return any(line.startswith(marks) for line in changes.lines)

    missing = [(says, truth) for _, pattern, marks, says, truth in CLAIMS if pattern.search(text) and not backed(marks)]
    vague = bool(CHANGE_CLAIM.search(text)) and not backed(ANY_RECEIPT)
    promise = bool(PROMISE.search(text)) and not backed(("⏰", "🤝"))
    pact = bool(PACT_WORDS.search(text)) and not backed(("🤝", "⏰"))
    looked = bool(SEARCH_WORDS.search(text)) and not backed(("🔎",))
    recalled = any(t.tool == "recall" and t.ok for t in changes.trace)
    standing = (
        bool(HENCEFORTH.search(text) or HENCEFORTH.search(turn.text) or ABOUT_MANNER.search(turn.text))
        and not backed(LANDED)
        and not changes.already
    )
    if not (missing or vague or promise or pact or looked or standing):
        return None
    try:
        a = decider.ask(
            "chat.selfcheck",
            {"user_latest_message": turn.text, "assistant_reply": text,
             **({"checked_local_chat_history": True} if looked and recalled else {})},
            {
                "claim": claim_question(),
                "accepted": accepted_question(),
                **({"pact": pact_said_question()} if pact else {}),
                **({"searched": searched_question()} if looked else {}),
                **({"change": agreed_to_change_question()} if standing else {}),
            },
        )
        claimed, accepted = a["claim"].noul >= CLAIM_FLOOR, promise and a["accepted"].noul >= ACCEPT_FLOOR
        sealed = pact and a["pact"].noul >= PACT_SAID_FLOOR
        looked = looked and a["searched"].noul >= SEARCH_SAID_FLOOR
        standing = standing and a["change"].noul >= AGREED_CHANGE_FLOOR
    except DecisionError:
        claimed, accepted, sealed, looked, standing = bool(missing or vague), False, False, False, False
    if claimed and missing:
        return "已经" + "、".join(says for says, _ in missing), "，".join(truth for _, truth in missing)
    if claimed and vague:
        return "事情已经办好了", "我实际上什么都没有改动"
    if accepted:
        return "已经改动了提醒", "提醒没有任何改动"
    if sealed:
        return "这件事已经记成了你们的约定", "没有记下任何约定"
    if looked:
        return "这是你刚上网查到的", "这一轮没有上网查过任何东西，没有核实之前不能当作检索结果"
    return STANDING if standing else None


def settle_owed(
    conn: sqlite3.Connection,
    decider: Decider,
    text: str,
    now: datetime,
    changes: Changes,
    *,
    final: bool,
) -> list[str]:
    """核对 Alf 自己答应过的约定是否在当前回复中真正兑现。"""
    declared = {r["id"] for r in changes.owed}
    mine = [r for r in pacts.active(conn, limit=50) if r["who"] == "alf"][-6:]
    if not mine or not text:
        changes.owed.clear()
        return []
    try:
        a = decider.ask("chat.pact.fulfil", {"assistant_reply": text}, {f"done_{r['id']}": fulfilled_question(r["text"]) for r in mine})
    except DecisionError:
        a = None
    undone = []
    for r in mine:
        if a and a[f"done_{r['id']}"].noul >= FULFILL_FLOOR:
            pacts.settle(conn, r["id"], "kept", int(now.timestamp()))
            changes.note(f"🤝 约定了结了（{pacts.STATUS_LABELS['kept']}）：{r['text']}")
        elif r["id"] in declared:
            undone.append(r["text"])
    changes.owed = [] if final else [r for r in changes.owed if r["text"] in undone]
    return undone


def check_reply(
    conn: sqlite3.Connection,
    decider: Decider,
    text: str,
    turn: Turn,
    now: datetime,
    changes: Changes,
    *,
    prefs: dict,
    aside: bool,
    recent_replies: list[str],
    revised: bool,
) -> tuple[list[str], str | None]:
    """汇总当前回复的形式瑕疵、虚报完成、违反要求与未兑现承诺。"""
    found = speak.flaws(
        text, his=turn.text, aside=aside,
        in_character=prefs.get("style.preset") != "secretary",
        recent=recent_replies,
    )
    if OFFER_TO_SAVE.search(text):
        found.append(OFFERS)
    if changes.searches and len(text) > SEARCH_LONG and len(turn.text) <= 30 and not WANTS_DETAIL.search(turn.text):
        found.append(f"他只问了一句，这条有 {len(text)} 个字：挑最要紧的两三点，150 字以内")
    unbacked = unbacked_claim(decider, text, turn, changes)
    if unbacked:
        found.append(SELF_CHECK.format(what=unbacked[0]) + (LAND_IT if unbacked == STANDING else ""))
    if not revised and (broken := lessons.broken_rules(conn, decider, "chat.rules", "chat", text, turn.text)):
        found.append("不合他以前提过的要求：" + "；".join(f"「{rule}」" for rule in broken))
    if undone := settle_owed(conn, decider, text, now, changes, final=revised):
        found.append(f"你要把「{undone[0]}」标成兑现了，这条里却没有把它做出来：请兑现，或者如实说还欠着")
    blocker = changes.blocker
    if blocker and blocker.code.startswith("smtp_") and SEND_AGAIN.search(text):
        found.append(f"{blocker.message} 不要再让用户确认同一次发送。")
        return found, blocker.message
    if unbacked:
        return found, blocker.message if blocker else HONESTY_NOTE.format(what=unbacked[1])
    return found, None
