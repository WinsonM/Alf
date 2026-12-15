"""邮箱周期任务：新信分诊（now / later / skip）、一句话提要、截止时间建提醒与每日邮件汇总。"""
from __future__ import annotations

import json
import logging
import re

from alf import prefs, prompts
from alf.agenda import timeparse
from alf.agenda.reminders import Reminder, Reminders, reminder_line
from alf.channels.notify import notify_desktop
from alf.connectors import Connector, Item, sender_name
from alf.memory import lessons
from alf.models.decide import inbox_questions
from alf.models.llm import LLMError
from alf.prefs import in_quiet_hours
from alf.text import clean, json_dict
from .heartbeat import JobContext

log = logging.getLogger("alf.mail_jobs")

DEADLINE_NOISE = re.compile(
    r"之前|以前|以内|截止|为止|前|\b(?:before|due|deadline|until|no later than|aedt|aest|eod|sydney time)\b|[()（）]",
    re.I,
)
LATER_FLOOR = 0.25
KIND_FLOOR = 0.6
UNWANTED_FLOOR = 0.6
SKIP_NET = 0.5
NEVER_LISTED = ("promotion", "account_security")
REPORT_DAYS = 3
REPORT_LINES = 15


def digest_email(ctx: JobContext, item: Item) -> dict | None:
    """让生成式模型把一封信概括成：讲了什么、要用户做什么、截止时间（原文）。"""
    try:
        data = ctx.llm.json(
            "inbox.digest",
            [
                {"role": "system", "content": prompts.text("email_digest") + lessons.block(ctx.conn, "mail")},
                {"role": "user", "content": f"发件人：{item.sender}\n主题：{item.title}\n\n正文：\n{item.body or item.snippet}"},
            ],
            max_tokens=300,
            temperature=0,
        )
    except Exception as e:
        log.warning("邮件提要没写成：%s", e)
        return None
    out = {key: clean(data.get(key), limit) for key, limit in (("say", 120), ("gist", 80), ("ask", 60), ("deadline", 60))}
    out["say"] = re.sub(r"https?://\S+", "", out["say"]).strip()
    return out if any(out.values()) else None


def deadline_reminder(ctx: JobContext, item: Item, digest: dict) -> Reminder | None:
    """信里有截止时间、并且程序能完整读懂它时，直接建一条提醒（用户可以撤销）。"""
    raw = digest.get("deadline") or ""
    if not raw:
        return None
    text = timeparse.english_dates(DEADLINE_NOISE.sub(" ", raw), ctx.now.date())
    parsed = timeparse.parse(text, ctx.now, int(ctx.prefs.get("reminders.default_hour", ctx.cfg.default_hour)))
    if len(parsed.times) != 1 or parsed.recurrence or timeparse.unparsed_time(text, parsed):
        return None
    due = parsed.times[0].when
    hours = (due - ctx.now).total_seconds() / 3600
    if hours <= 0:
        return None
    lead = 1440 if hours > 36 else 120 if hours > 4 else 0
    title = "邮件：" + (digest.get("ask") or item.title)[:30]
    return Reminders(ctx.conn, prefs.active_tz(ctx.cfg, ctx.prefs)).add(title, due, now=int(ctx.now.timestamp()), lead_minutes=lead, source="email")


def tier_of(
    urgency: float | None,
    attention: float | None,
    category: str | None,
    threshold: float,
    wish: str | None = None,
) -> str:
    if wish in lessons.WISHES and not (wish == "skip" and (attention or 0) >= SKIP_NET):
        return wish
    if attention is None or (urgency is not None and urgency >= threshold):
        return "now"
    if category == "personal" or (attention >= LATER_FLOOR and category not in NEVER_LISTED):
        return "later"
    return "skip"


def judge(ctx: JobContext, item: Item) -> tuple[float, str, float, str | None]:
    state: dict = {"from": item.sender, "subject": item.title, "body_start": item.snippet}
    wishes = lessons.mail_wishes(ctx.conn)
    rules = [f.text for f in lessons.rules(ctx.conn, "mail", only=True)]
    if rules:
        state["user_instructions_about_email"] = rules
    answers = ctx.decider.ask(
        "inbox.triage",
        state,
        inbox_questions(bool(rules), {str(w["id"]): (w["from"], w["subject"]) for w in wishes}),
    )
    wish = next((w["wish"] for w in wishes if answers[f"kind_{w['id']}"].noul >= KIND_FLOOR), None)
    if wish is None and rules and answers["unwanted"].noul >= UNWANTED_FLOOR:
        wish = "skip"
    if wish:
        log.info("这封信照他说过的办（%s）：%s", lessons.WISHES[wish], item.title[:40])
    return answers["needs_attention"].noul, answers["category"].choice, answers["needs_now"].noul, wish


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
    lines = [(said or f"{sender_name(item.sender)}来了封信：{item.title}") + (f"（{label}）" if label else "")]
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
            max_tokens=500,
            temperature=0,
        ).content
    except (LLMError, OSError, UnicodeError) as e:
        log.warning("没能照他的要求改写：%s", e)
        return text
    said = (said or "").strip()
    return said if said and len(said) <= len(text) * 1.2 + 20 and "http" not in said.lower() else text


def inbox_job(connector: Connector, *, triage: bool, threshold: float, desktop_notify=notify_desktop):
    default_threshold = threshold
    kind = getattr(connector, "kind", connector.name)

    def announce(ctx: JobContext, text: str, item_sender: str, title: str) -> int:
        episode = ctx.post(kind, text)
        if ctx.prefs.get("notify.desktop", True):
            desktop_notify(f"Alf · {connector.label}", f"{item_sender}：{title}")
        return episode

    def run(ctx: JobContext) -> str | None:
        cur_threshold = ctx.prefs.get("email.threshold", default_threshold)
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
            attention, category, urgency, wish = (None, None, None, None) if twin or not triage else judge(ctx, item)
            tier = "dup" if twin else tier_of(urgency, attention, category, cur_threshold, wish)
            digest = digest_email(ctx, item) if tier in ("now", "later") and ctx.llm is not None else None
            reminder = deadline_reminder(ctx, item, digest) if digest else None
            text = item_text(item, digest, reminder, ctx.now, getattr(connector, "label", None)) if tier == "now" else None
            told = announce(ctx, text, item.sender, item.title) if tier == "now" and not quiet else None
            with ctx.conn:
                ctx.conn.execute(
                    "INSERT INTO inbox_items(source, external_id, sender, title, snippet, received_at, attention, category, notified,"
                    " created_at, account, body, reply_to, message_id, refs, summary, deferred, reminder_id, tier, urgency, episode_id)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        connector.name, item.external_id, item.sender, item.title, item.snippet, item.received_at,
                        attention, category, tier == "now" and not quiet, int(ctx.now.timestamp()),
                        connector.name, item.body or item.snippet, item.reply_to, item.message_id, item.references,
                        json.dumps(digest, ensure_ascii=False) if digest else None,
                        text if tier == "now" and quiet else None, reminder.id if reminder else None, tier, urgency, told,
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
                + ([f"{counts['skip']} 封广告和通知只计数"] if counts["skip"] else [])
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
    lines, details = [], []
    for r in rows[:REPORT_LINES]:
        digest = json_dict(r["summary"])
        gist = (digest.get("gist") or f"{sender_name(r['sender'])}：{r['title']}").rstrip("。.")
        lines.append("· " + gist + ("（已建提醒）" if r["reminder_id"] else ""))
        details.append({
            "subject": r["title"], "gist": digest.get("gist", ""),
            "ask": digest.get("ask", ""), "deadline": digest.get("deadline", ""),
        })
    more = len(rows) - len(lines)
    tail = ([f"还有 {more} 封没列。"] if more > 0 else []) + ([f"另有 {skipped} 封广告和通知，没列。"] if skipped else [])
    text = f"今天没急着说的邮件（{len(rows)} 封）：\n" + "\n".join(lines) + ("\n" + "".join(tail) if tail else "")
    told = ctx.post("email", reword(ctx, text, "mail_report", details=details))
    with ctx.conn:
        ctx.conn.executemany(
            "UPDATE inbox_items SET reported_at = ?, notified = 1, episode_id = ? WHERE id = ?",
            [(ts, told, r["id"]) for r in rows],
        )
    return f"汇总了 {len(rows)} 封邮件"
