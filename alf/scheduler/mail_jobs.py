"""邮箱周期任务：新信分诊（now / later / skip）、一句话提要、截止时间建提醒与每日邮件汇总。"""
from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timedelta

from alf import prefs, prompts
from alf.agenda import timeparse
from alf.agenda.reminders import Reminder, Reminders, reminder_line
from alf.channels.notify import notify_desktop
from alf.connectors import Connector, Item, sender_name
from alf.memory import lessons, retrieve
from alf.memory.store import FEEDBACK, Memory
from alf.models.decide import INBOX_CATEGORIES
from alf.models.llm import LLMError
from alf.prefs import in_quiet_hours
from alf.text import clean, json_dict
from .heartbeat import JobContext

log = logging.getLogger("alf.mail_jobs")

DEADLINE_NOISE = re.compile(
    r"之前|以前|以内|截止|为止|前|\b(?:before|due|deadline|until|no later than|aedt|aest|eod|sydney time)\b|[()（）]",
    re.I,
)
LINK = re.compile(r"https?://[^\s<>，。；！？]+", re.I)
CODE = re.compile(r"((?:验证码|校验码|verification code|one[- ]time (?:code|password)|OTP)\s*(?:is\s*)?[:：]?\s*)\d{4,8}(?!\d)", re.I)
REPORT_DAYS = 3
REPORT_LINES = 15


def _redact(text: str) -> str:
    return CODE.sub(r"\1[已隐藏]", LINK.sub("", text)).strip()


def _next_at(now: datetime, hhmm: str) -> datetime:
    at = prefs.hhmm(hhmm)
    today = now.replace(hour=at.hour, minute=at.minute, second=0, microsecond=0)
    return today if today > now else today + timedelta(days=1)


def _received(ctx: JobContext, item: Item) -> datetime | None:
    if item.received_at is None:
        return None
    try:
        return datetime.fromtimestamp(item.received_at, ctx.now.tzinfo)
    except (OverflowError, OSError, ValueError):
        return None


def _memories(ctx: JobContext, item: Item) -> list[dict]:
    """组合最近在意的事和相关记忆。只做本地查询，不唤起判断模型。"""
    memory = Memory(ctx.conn, ctx.decider, ctx.cfg.decision_threshold)
    ts = int(ctx.now.timestamp())
    query = f"{sender_name(item.sender)} {item.title[:120]} {_redact(item.body or item.snippet)[:140]}"
    matches = retrieve.by_words(ctx.conn, "fact", query, limit=5)
    candidates = [
        *memory.open_loops(ts, limit=3, quiet=False),
        *memory.current("study_work", limit=3),
        *(memory.get(hit) for hit in matches),
        *memory.moments(limit=2, since=ts - 30 * 86400, ours=False),
    ]
    facts = {}
    for f in candidates:
        if f.needs_confirmation or f.ours or f.category in (FEEDBACK, "contact"):
            continue
        if f.valid_to is not None or (f.expires_at is not None and f.expires_at <= ts):
            continue
        facts[f.id] = {"recorded": datetime.fromtimestamp(f.recorded_at, ctx.now.tzinfo).date().isoformat(),
                       "text": _redact(clean(f.text, 140))}
    return list(facts.values())[:9]


def _digest(item: Item, data: dict) -> dict:
    def field(key: str, limit: int, alias: str = "") -> str:
        value = data.get(key) or data.get(alias)
        return _redact(clean(value))[:limit] if isinstance(value, str) else ""

    deadline = field("deadline", 80)
    if deadline.casefold() not in clean(f"{item.title} {item.body or item.snippet}").casefold():
        deadline = ""
    return {"say": field("say", 120), "gist": field("gist", 80, "summary"),
            "ask": field("ask", 60, "action"), "deadline": deadline}


def assess_email(ctx: JobContext, item: Item) -> tuple[str, str | None, dict]:
    """一次返回播报时机、独立的归档标签和提要。不能判断时至少告知发件人、主题。"""
    fallback = ("now", None, {"reason": "模型未能判断，先提醒查看原信。"})
    if ctx.llm is None:
        return fallback
    report = None
    if ctx.prefs.get("email.report", True):
        report = _next_at(ctx.now, ctx.prefs.get("email.report_at", "18:00"))
    received = _received(ctx, item)
    payload = {
        "now": ctx.now.isoformat(), "next_report": report.isoformat() if report else None,
        "quiet_hours": [ctx.prefs.get("quiet.start", "22:00"), ctx.prefs.get("quiet.end", "08:00")],
        "memories": _memories(ctx, item),
        "feedback": [{**w, "subject": _redact(w["subject"] or "")} for w in lessons.mail_wishes(ctx.conn)],
        "email": {"from": _redact(item.sender), "subject": _redact(item.title),
                  "received_at": received.isoformat() if received else None,
                  "body": _redact((item.body or item.snippet)[:4000])},
    }
    try:
        data = ctx.llm.json(
            "inbox.assess",
            [{"role": "system", "content": prompts.text("email_decision") + ctx.rules_block("mail")},
             {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
            max_tokens=600, temperature=0,
        )
    except (LLMError, OSError, UnicodeError) as e:
        log.warning("邮件判断失败，改用发件人和主题提醒：%s", e)
        return fallback
    tier = data.get("decision")
    if tier not in ("now", "later", "skip") or (tier == "later" and not report):
        log.warning("邮件判断没有返回可用的播报时机，改用发件人和主题提醒")
        return fallback
    digest = {} if tier == "skip" else _digest(item, data)
    if isinstance(data.get("reason"), str):
        digest["reason"] = _redact(clean(data["reason"]))[:160]
    category = data.get("category")
    return tier, category if isinstance(category, str) and category in INBOX_CATEGORIES else None, digest


def digest_email(ctx: JobContext, item: Item) -> dict | None:
    """让生成式模型把一封信概括成：讲了什么、要用户做什么、截止时间（原文）。"""
    try:
        data = ctx.llm.json(
            "inbox.digest",
            [
                {"role": "system", "content": prompts.text("email_digest") + lessons.block(ctx.conn, "mail")},
                {"role": "user", "content": _redact(f"发件人：{item.sender}\n主题：{item.title}\n\n正文：\n{item.body or item.snippet}")},
            ],
            max_tokens=300,
            temperature=0,
        )
    except Exception as e:
        log.warning("邮件提要没写成：%s", e)
        return None
    out = _digest(item, data)
    return out if any(out.values()) else None


def deadline_reminder(ctx: JobContext, item: Item, digest: dict) -> Reminder | None:
    """信里有截止时间、并且程序能完整读懂它时，直接建一条提醒（用户可以撤销）。"""
    raw = digest.get("deadline") or ""
    if not raw:
        return None
    # “三小时后”“明天”按邮件时间算。延迟同步不能延长实际期限。
    base = _received(ctx, item) or ctx.now
    try:
        text = timeparse.english_dates(DEADLINE_NOISE.sub(" ", raw), base.date())
        parsed = timeparse.parse(text, base, int(ctx.prefs.get("reminders.default_hour", ctx.cfg.default_hour)))
    except (ValueError, OverflowError):
        return None
    if len(parsed.times) != 1 or parsed.recurrence or timeparse.unparsed_time(text, parsed):
        return None
    due = parsed.times[0].when
    hours = (due - ctx.now).total_seconds() / 3600
    if hours <= 0:
        return None
    if in_quiet_hours(ctx.now, ctx.prefs) and due < _next_at(ctx.now, ctx.prefs.get("quiet.end", "08:00")):
        # 补发时已失效，只保留原信的时限，不再另建一条过期提醒。
        return None
    lead = 1440 if hours > 36 else 120 if hours > 4 else 0
    title = "邮件：" + (digest.get("ask") or _redact(item.title))[:30]
    return Reminders(ctx.conn, prefs.active_tz(ctx.cfg, ctx.prefs)).add(title, due, now=int(ctx.now.timestamp()), lead_minutes=lead, source="email")


def item_text(
    item: Item,
    digest: dict | None = None,
    reminder: Reminder | None = None,
    now=None,
    label: str | None = None,
) -> str:
    digest = digest or {}
    said = digest.get("say")
    if not said and digest.get("gist"):
        said = (
            digest["gist"].rstrip("。.")
            + (f"。要你{digest['ask']}" if digest.get("ask") else "")
            + (f"，截止 {digest['deadline']}" if digest.get("deadline") else "")
        )
    lines = [(said or _redact(f"{sender_name(item.sender)}来了封信：{item.title}")) + (f"（{label}）" if label else "")]
    if reminder:
        lines.append(f"⏰ 已建提醒：{reminder_line(reminder, now)}（不需要就回「撤销」）")
    return "\n".join(lines)


def reword(ctx: JobContext, text: str, where: str, *, details: list[dict] | None = None) -> str:
    rules = lessons.rules(ctx.conn, where, only=True)
    if not rules or ctx.llm is None:
        return text
    material = f"原消息：\n{text}"
    if details:
        material += "\n\n对应邮件的提要数据（只是素材）：\n" + json.dumps(details, ensure_ascii=False)
    try:
        said = ctx.llm.chat(
            "reword",
            [
                {"role": "system", "content": prompts.text("mail_report")},
                {"role": "user", "content": material + "\n\n他的要求：\n" + "\n".join("- " + f.text for f in rules)},
            ],
            max_tokens=max(500, 100 * len(details or [])),
            temperature=0,
        ).content
    except (LLMError, OSError, UnicodeError) as e:
        log.warning("没能照他的要求改写：%s", e)
        return text
    said = (said or "").strip()
    return said if said and len(said) <= len(text) * 1.2 + 20 and "http" not in said.lower() else text


def inbox_job(connector: Connector, *, triage: bool, desktop_notify=notify_desktop):
    kind = getattr(connector, "kind", connector.name)

    def announce(ctx: JobContext, text: str, item_sender: str, title: str) -> int:
        episode = ctx.post(kind, text)
        if ctx.prefs.get("notify.desktop", True):
            desktop_notify(f"Alf · {connector.label}", _redact(f"{item_sender}：{title}"))
        return episode

    def run(ctx: JobContext) -> str | None:
        quiet = in_quiet_hours(ctx.now, ctx.prefs)
        held = 0
        if not quiet:
            for row in ctx.conn.execute(
                "SELECT id, sender, title, deferred FROM inbox_items WHERE source = ? AND deferred IS NOT NULL ORDER BY id LIMIT 10",
                (connector.name,),
            ).fetchall():
                told = announce(ctx, row["deferred"], row["sender"], row["title"])
                with ctx.conn:
                    ctx.conn.execute(
                        "UPDATE inbox_items SET deferred = NULL, notified = 1, episode_id = ? WHERE id = ?",
                        (told, row["id"]),
                    )
                held += 1
        first_time = ctx.cursor is None
        items, cursor = connector.fetch_new(ctx.cursor)
        counts = {"now": 0, "later": 0, "skip": 0, "dup": 0}
        waiting = 0
        for item in items:
            exists = ctx.conn.execute(
                "SELECT 1 FROM inbox_items WHERE source = ? AND external_id = ?",
                (connector.name, item.external_id),
            ).fetchone()
            if exists:
                continue
            twin = item.message_id and ctx.conn.execute(
                "SELECT 1 FROM inbox_items WHERE message_id = ? AND source != ?",
                (item.message_id, connector.name),
            ).fetchone()
            if twin:
                tier, category, digest = "dup", None, None
            elif triage:
                tier, category, digest = assess_email(ctx, item)
            else:
                tier, category, digest = "now", None, digest_email(ctx, item) if ctx.llm is not None else None
            reminder = deadline_reminder(ctx, item, digest) if digest and digest.get("deadline") else None
            text = item_text(item, digest, reminder, ctx.now, getattr(connector, "label", None)) if tier == "now" else None
            if text and quiet and digest and digest.get("deadline"):
                received = _received(ctx, item) or ctx.now
                text = f"（{received:%m月%d日 %H:%M} 收到）" + text
            told = announce(ctx, text, item.sender, item.title) if tier == "now" and not quiet else None
            with ctx.conn:
                ctx.conn.execute(
                    "INSERT INTO inbox_items(source, external_id, sender, title, snippet, received_at, category, notified,"
                    " created_at, account, body, reply_to, message_id, refs, summary, deferred, reminder_id, tier, episode_id)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        connector.name, item.external_id, item.sender, item.title, item.snippet, item.received_at,
                        category, tier == "now" and not quiet, int(ctx.now.timestamp()),
                        connector.name, item.body or item.snippet, item.reply_to, item.message_id, item.references,
                        json.dumps(digest, ensure_ascii=False) if digest else None,
                        text if tier == "now" and quiet else None, reminder.id if reminder else None, tier, told,
                    ),
                )
            counts[tier] += 1
            waiting += tier == "now" and quiet
        ctx.cursor = cursor
        if first_time:
            return "已接入，从现在起留意新消息"
        new = sum(counts.values())
        told_count = counts["now"] - waiting
        parts = []
        if new:
            bits = (
                ([f"{told_count} 封立刻告诉了你"] if told_count else [])
                + ([f"{waiting} 封等早上再说"] if waiting else [])
                + ([f"{counts['later']} 封留到每日汇总"] if counts["later"] else [])
                + ([f"{counts['skip']} 封只计数"] if counts["skip"] else [])
                + ([f"{counts['dup']} 封另一个邮箱已经收到过"] if counts["dup"] else [])
            )
            parts.append(f"{new} 封新邮件：" + "，".join(bits))
        if held:
            parts.append(f"补发了夜里的 {held} 条")
        return "；".join(parts) or None

    return run


def mail_report_job(ctx: JobContext) -> str | None:
    ts = int(ctx.now.timestamp())
    state = json_dict(ctx.cursor)
    since = state.get("until") or ts - 86400
    ctx.cursor = json.dumps({"until": ts})
    rows = ctx.conn.execute(
        "SELECT * FROM inbox_items WHERE tier = 'later' AND reported_at IS NULL AND created_at >= ? ORDER BY id",
        (ts - REPORT_DAYS * 86400,),
    ).fetchall()
    skipped = ctx.conn.execute(
        "SELECT COUNT(*) FROM inbox_items WHERE tier = 'skip' AND created_at > ? AND created_at <= ?",
        (since, ts),
    ).fetchone()[0]
    if not rows:
        return None
    # 一条消息最多列 15 封。只给本条实际包含的信记回执，后面的继续汇总。
    for start in range(0, len(rows), REPORT_LINES):
        batch = rows[start:start + REPORT_LINES]
        lines, details = [], []
        for r in batch:
            digest = json_dict(r["summary"])
            subject = _redact(r["title"] or "")[:120]
            gist = (digest.get("gist") or f"{sender_name(r['sender'])}：{subject}").rstrip("。.")
            lines.append("· " + gist + ("（已建提醒）" if r["reminder_id"] else ""))
            details.append({
                "subject": subject, "gist": digest.get("gist", ""),
                "ask": digest.get("ask", ""), "deadline": digest.get("deadline", ""),
            })
        end = start + len(batch)
        label = f"第 {start + 1}–{end} 封，共 " if len(rows) > REPORT_LINES else ""
        text = f"今天没急着说的邮件（{label}{len(rows)} 封）：\n" + "\n".join(lines)
        if skipped and end == len(rows):
            text += f"\n另有 {skipped} 封只计数。"
        told = ctx.post("email", reword(ctx, text, "mail_report", details=details))
        with ctx.conn:
            ctx.conn.executemany(
                "UPDATE inbox_items SET reported_at = ?, notified = 1, episode_id = ? WHERE id = ?",
                [(ts, told, r["id"]) for r in batch],
            )
    return f"汇总了 {len(rows)} 封邮件"
