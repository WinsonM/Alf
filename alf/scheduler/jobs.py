"""心跳周期任务编排：到点提醒、早报、检索索引、MCP 快照、每日经历/汇总与任务表装配。"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta

from alf import prefs, prompts
from alf.agent.speak import persona_style_block
from alf.agenda import followup, place
from alf.agenda.calendar_sync import calendar_alerts_job, calendar_job
from alf.agenda.reminders import Reminder, Reminders, duration, format_reminders
from alf.channels.notify import notify_desktop
from alf.companion import impressions, persona
from alf.config import Settings
from alf.connectors import Connector
from alf.mcp import client as sources
from alf.media import heard_days, hearing, voice
from alf.memory import compaction, embed, lessons, retrieve
from alf.memory.store import MOMENT, Memory, was_said
from alf.storage.state import load_snapshot as _load_snapshot
from alf.text import chat_body, clean, json_dict
from . import mail_jobs, proactive
from .heartbeat import Job, JobContext
from .mail_jobs import (
    KIND_FLOOR as KIND_FLOOR,
    LATER_FLOOR as LATER_FLOOR,
    REPORT_DAYS as REPORT_DAYS,
    REPORT_LINES as REPORT_LINES,
    SKIP_NET as SKIP_NET,
    UNWANTED_FLOOR as UNWANTED_FLOOR,
    deadline_reminder as deadline_reminder,
    digest_email as digest_email,
    item_text as item_text,
    judge as judge,
    mail_report_job as mail_report_job,
    reword as reword,
)

log = logging.getLogger("alf.jobs")

LATE_SECONDS = 600
FAST_JOBS = {"reminders", "followups", "calendar_alerts"}
HEAVY_JOBS = {"hearing"}
MOMENTS_MIN_MESSAGES = 3
MOMENTS_MAX_MESSAGES = 80


def inbox_job(connector: Connector, *, triage: bool, threshold: float):
    # 通过本模块的 notify_desktop 转发，兼容测试中的 monkeypatch.setattr(jobs, "notify_desktop", ...)。
    return mail_jobs.inbox_job(connector, triage=triage, threshold=threshold, desktop_notify=lambda *a: notify_desktop(*a))


def tier_of(urgency: float | None, attention: float | None, category: str | None, threshold: float, wish: str | None = None) -> str:
    return mail_jobs.tier_of(urgency, attention, category, threshold, wish)


def reminder_text(r: Reminder, late: bool) -> str:
    when = f"{duration(r.lead_minutes)}后 {r.due:%H:%M}" if r.lead_minutes else f"{r.due:%H:%M}"
    return f"{r.title}（{when}{'，补发' if late else ''}）"


def reminders_job(ctx: JobContext) -> str | None:
    reminders = Reminders(ctx.conn, prefs.active_tz(ctx.cfg, ctx.prefs))
    fired = 0
    for r in reminders.due_for_notification(ctx.now):
        late = (ctx.now - r.notify).total_seconds() > LATE_SECONDS
        if not reminders.claim(r, ctx.now):
            continue
        followup.track(ctx.conn, ctx.post("reminder", reminder_text(r, late)), r, ctx.now)
        if ctx.prefs.get("notify.desktop", True):
            notify_desktop("Alf 提醒", r.title)
        fired += 1
    return f"发出 {fired} 条提醒" if fired else None


def load_snapshot(ctx: JobContext) -> dict:
    return _load_snapshot(ctx.conn)


def briefing_job(ctx: JobContext) -> str | None:
    """每天一次的早报：一段梳理（有生成式模型时）+ 今天剩下的安排。两样都没有就不出声。"""
    tz = prefs.active_tz(ctx.cfg, ctx.prefs)
    midnight = (ctx.now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    items = Reminders(ctx.conn, tz).pending(ctx.now, midnight)
    snapshot = load_snapshot(ctx)
    note = ""
    if ctx.llm is not None:
        style = persona_style_block(ctx.prefs)
        try:
            data = ctx.llm.json(
                "briefing",
                [
                    {
                        "role": "system",
                        "content": prompts.text("briefing").format(name=persona.name(ctx.prefs), style=style) + lessons.block(ctx.conn, "briefing"),
                    },
                    {
                        "role": "user",
                        "content": "\n".join(
                            [
                                *place.lines(
                                    ctx.now, tz,
                                    place_name=ctx.prefs.get("location.place", ""),
                                    notes=ctx.prefs.get("location.notes", ""),
                                ),
                                "",
                            ]
                            + proactive.describe_snapshot(snapshot, ctx.now)
                            + ["[今天的提醒]"]
                            + ([f"{r.due:%H:%M} {r.title}" for r in items] or ["（没有）"])
                        ),
                    },
                ],
                max_tokens=300,
            )
            note = clean(data.get("note"), 400)
        except Exception as e:
            log.warning("早报的开场白没写成：%s", e)
    events = today_events(snapshot, ctx.now)
    todos = today_todos(snapshot, ctx.now)
    waiting = followup.for_briefing(ctx.conn, ctx.now)
    if not items and not events and not note and not todos and not waiting:
        return None
    parts = [note] if note else []
    if items:
        parts.append(f"今天还有 {len(items)} 个安排：\n{format_reminders(items, ctx.now)}")
    if events:
        parts.append("日历上：\n" + "\n".join(f"  {e}" for e in events))
    if todos:
        parts.append("提醒事项里今天到期：\n" + "\n".join(f"  {t}" for t in todos))
    if waiting:
        parts.append("之前提醒过、还没回音的：" + "、".join(waiting) + "。做了的话跟我说一声～")
    ctx.post("briefing", "\n".join(parts))
    if ctx.prefs.get("notify.desktop", True) and (items or events):
        first = f"{items[0].due:%H:%M} {items[0].title}" if items else events[0]
        notify_desktop("Alf · 今日安排", f"{len(items) + len(events)} 个安排，最早 {first}")
    return f"播报了 {len(items) + len(events)} 个安排" + ("，带一段梳理" if note else "")


def today_events(snapshot: dict, now: datetime) -> list[str]:
    data = snapshot.get("sources", {}).get("calendar", {}).get("calendar_events")
    out = []
    for e in (data.get("events", []) if isinstance(data, dict) else []):
        try:
            start = datetime.fromisoformat(e["start"]).astimezone(now.tzinfo)
            end = datetime.fromisoformat(e["end"]).astimezone(now.tzinfo)
        except (KeyError, ValueError):
            continue
        if start.date() == now.date() and end > now:
            when = "全天" if e.get("all_day") else f"{start:%H:%M}–{end:%H:%M}"
            out.append(f"{when} {e.get('title', '')}" + (f" @ {e['location']}" if e.get("location") else ""))
    return out


def today_todos(snapshot: dict, now: datetime) -> list[str]:
    data = snapshot.get("sources", {}).get("reminders", {})
    data = data.get("apple_reminders") if isinstance(data, dict) else None
    out = []
    for r in (data.get("reminders", []) if isinstance(data, dict) else []):
        try:
            due = datetime.fromisoformat(r["due"]).astimezone(now.tzinfo)
        except (KeyError, ValueError, TypeError):
            continue
        if due.date() <= now.date():
            when = f"{due:%H:%M} " if r.get("has_time") and due.date() == now.date() else ""
            out.append(f"{when}{r.get('title', '')}" + ("（已过期）" if due.date() < now.date() else ""))
    return out[:8]


def index_job(ctx: JobContext) -> str | None:
    embedder = embed.default() if ctx.prefs.get("memory.semantic", True) else None
    done = retrieve.sync(ctx.conn, embedder, int(ctx.now.timestamp()))
    if embedder is not None and not done["left"]:
        embedder.release_if_idle()
    if not done["embedded"]:
        return None
    return f"算了 {done['embedded']} 条向量" + (f"，还剩 {done['left']} 条" if done["left"] else "")


def sources_job(ctx: JobContext) -> str | None:
    snapshot = sources.gather(ctx.cfg, ctx.prefs)
    ctx.cursor = json.dumps(snapshot, ensure_ascii=False)
    problems = [f"{sources.LABELS.get(name, name)}：{err}" for name, err in source_errors(snapshot).items()]
    done = f"汇总了 {len(snapshot['sources']) - len(problems)} 个来源"
    return done + ("；" + "；".join(problems) if problems else "")


def source_errors(snapshot: dict) -> dict[str, str]:
    out = {}
    for name, tools in snapshot.get("sources", {}).items():
        if not isinstance(tools, dict):
            continue
        errors = [tools["error"]] if "error" in tools else [v["error"] for v in tools.values() if isinstance(v, dict) and "error" in v]
        if errors:
            out[name] = str(errors[0])[:160]
    return out


def digest_job(ctx: JobContext) -> str | None:
    state = json_dict(ctx.cursor)
    midnight = ctx.now.replace(hour=0, minute=0, second=0, microsecond=0)
    since = state.get("until") or int(midnight.timestamp())
    facts = Memory(ctx.conn, ctx.decider, ctx.cfg.decision_threshold).recorded_since(since)
    ask = propose_rule(ctx, state)
    seen = impressions.digest_lines(ctx.conn, int(ctx.now.timestamp()))
    heard = heard_days.digest_lines(ctx.conn, ctx.now) if ctx.prefs.get("hearing.enabled", True) else None
    ctx.cursor = json.dumps(state)
    if not facts and not ask and not seen and not heard:
        return None
    parts = []
    if facts:
        lines = []
        for i, f in enumerate(facts, 1):
            replaced = [r["text"] for r in ctx.conn.execute("SELECT text FROM facts WHERE superseded_by = ? ORDER BY id", (f.id,))]
            lines.append(f"{i}. {f.text}" + (f"（换掉了：{'；'.join(replaced)}）" if replaced else ""))
        parts.append("今天记了这些，有不对的跟我说：\n" + "\n".join(lines))
        state.update(until=int(ctx.now.timestamp()), ids=[f.id for f in facts])
        ctx.cursor = json.dumps(state)
    if heard:
        parts.append(heard)
    if seen:
        parts.append(seen)
    if ask:
        parts.append(("另外，" if facts or seen or heard else "") + ask)
    ctx.post("digest", "\n\n".join(parts))
    done = (
        ([f"汇总了 {len(facts)} 条新记忆"] if facts else [])
        + (["说了今天听到的事"] if heard else [])
        + (["说了新形成的印象"] if seen else [])
        + (["提议了一条规矩"] if ask else [])
    )
    return "，".join(done)


def propose_rule(ctx: JobContext, state: dict) -> str | None:
    ts = int(ctx.now.timestamp())
    if ctx.llm is None or lessons.open_proposals(ctx.conn, ts):
        return None
    for area in ("mail", "proactive", "chat"):
        rows = lessons.unproposed(ctx.conn, area)
        if len(rows) < lessons.ENOUGH or rows[-1]["id"] <= state.get("lessons_seen", {}).get(area, 0):
            continue
        state.setdefault("lessons_seen", {})[area] = rows[-1]["id"]
        rows = rows[-12:]
        if area == "mail":
            listing = [
                f"{i}. 邮件「{r['about']}」——他说：{r['said']}（意思是这类信以后{lessons.WISHES.get(r['verdict'], '')}）"
                for i, r in enumerate(rows, 1)
            ]
        else:
            listing = [f"{i}. Alf 发的「{r['about']}」——他说：{r['said']}" for i, r in enumerate(rows, 1)]
        try:
            data = ctx.llm.json(
                "lessons.propose",
                [{"role": "system", "content": prompts.text("lesson_proposal")}, {"role": "user", "content": "\n".join(listing)}],
                max_tokens=300,
                temperature=0,
            )
        except Exception as e:
            log.warning("规矩的提议没写成：%s", e)
            continue
        rule = clean(data.get("rule"))
        cited = sorted({
            n for n in (data.get("from") if isinstance(data.get("from"), list) else [])
            if isinstance(n, int) and not isinstance(n, bool) and 1 <= n <= len(rows)
        })
        if not rule or len(rule) > 100 or len(cited) < lessons.ENOUGH:
            continue
        used = [rows[n - 1] for n in cited]
        lessons.add_proposal(ctx.conn, rule, area, [r["id"] for r in used], ts)
        said = "".join(f"「{r['said']}」" for r in used[:3])
        return f"你这几次说过：{said}。要不要定成一条规矩：「{rule}」？回「好」我以后就照这个办。"
    return None


def moments_job(ctx: JobContext) -> str | None:
    if ctx.llm is None or not ctx.prefs.get("memory.auto", True):
        return None
    state = json_dict(ctx.cursor)
    midnight = ctx.now.replace(hour=0, minute=0, second=0, microsecond=0)
    since = state.get("until") or int(midnight.timestamp())
    ts = int(ctx.now.timestamp())
    ctx.cursor = json.dumps({"until": ts})
    spoken = ctx.conn.execute(
        "SELECT id, role, text, created_at FROM episodes WHERE created_at > ? AND created_at <= ? AND (role = 'user' OR kind = 'chat') ORDER BY id",
        (since, ts),
    ).fetchall()
    rows = [r for r in spoken if r["role"] == "user" and len(r["text"].strip()) >= 4][:MOMENTS_MAX_MESSAGES]
    if len(rows) < MOMENTS_MIN_MESSAGES:
        return None
    memory = Memory(ctx.conn, ctx.decider, ctx.cfg.decision_threshold)
    known = list(dict.fromkeys(
        [f.text for f in memory.moments(limit=10, since=ts - 3 * 86400)]
        + [f.text for f in memory.recorded_since(since)][-20:]
    ))
    number = {r["id"]: i for i, r in enumerate(rows, 1)}
    lines = []
    for r in spoken:
        if r["id"] in number:
            lines.append(f"{number[r['id']]}. [{datetime.fromtimestamp(r['created_at'], ctx.now.tzinfo):%H:%M}] 他：{r['text'][:300]}")
        elif r["role"] == "alf" and lines and (body := chat_body(r["text"])):
            lines.append(f"   Alf：{body[:120]}")
    listing = "\n".join(lines[: 3 * MOMENTS_MAX_MESSAGES])
    data = ctx.llm.json(
        "memory.moments",
        [
            {"role": "system", "content": prompts.text("daily_moments")},
            {
                "role": "user",
                "content": (
                    f"{place.date_header(ctx.now)}\n\n"
                    "已经记过的经历（包括今天聊天时记下的事，这些不要再写）：\n"
                    + ("\n".join(known) or "（没有）")
                    + f"\n\n他今天说的话：\n{listing}"
                ),
            },
        ],
        max_tokens=600,
        temperature=0,
    )
    added = 0
    proposals = data.get("moments") if isinstance(data.get("moments"), list) else []
    for item in proposals[:3]:
        text = clean(item.get("text", "")) if isinstance(item, dict) else ""
        cited = [
            n for n in (item.get("from") if isinstance(item, dict) and isinstance(item.get("from"), list) else [])
            if isinstance(n, int) and not isinstance(n, bool) and 1 <= n <= len(rows)
        ]
        if not text or len(text) > 200 or not cited:
            continue
        sources = [rows[n - 1] for n in cited]
        ours = item.get("ours") is True
        if ours:
            # 同一次互动可能引用多句。聊天时已记过就不再建一条，忘掉的也不重新归纳。
            existing = ctx.conn.execute(
                "SELECT 1 FROM facts WHERE category=? AND ours=1"
                f" AND source_episode IN ({','.join('?' for _ in sources)}) LIMIT 1",
                (MOMENT, *(r["id"] for r in sources)),
            ).fetchone()
            if existing:
                continue
        quote = clean(item.get("quote"), 120)
        source = next((r for r in sources if quote and quote in clean(r["text"])), sources[0])
        if not quote or quote not in clean(source["text"]):
            quote = clean(source["text"], 120)
        feeling = clean(item.get("feeling"), 40)
        felt = feeling if was_said(feeling, *(r["text"] for r in sources)) else None
        result = memory.write(
            text, MOMENT, now=ts, episode_id=source["id"],
            quote=quote, ours=ours, alf_quote=item.get("alf_quote"),
            feeling=felt, importance=item.get("importance"),
        )
        added += result.status != "duplicate"
    return f"归纳了 {added} 条经历" if added else None


def build_jobs(cfg: Settings, connectors: list[Connector], current: dict | None = None) -> list[Job]:
    p = current if current is not None else prefs.defaults(cfg)
    jobs = [Job("reminders", "到期提醒", reminders_job, every=p["reminders.check_every"])]
    if p.get("followup.enabled", True):
        jobs.append(Job("followups", "提醒后的追问", followup.followup_job, every=60))
    if p.get("sources.calendar", True):
        jobs.append(Job("calendar", "日历同步", calendar_job, every=300))
        if p.get("calendar.alerts", True):
            jobs.append(Job("calendar_alerts", "日程开始前提醒", calendar_alerts_job, every=30))
    if p["briefing.enabled"]:
        jobs.append(Job("briefing", "今日安排播报", briefing_job, daily_at=prefs.hhmm(p["briefing.at"])))
    if cfg.llm is not None and p.get("memory.auto", True):
        at = prefs.hhmm(p["digest.at"])
        early = (datetime.combine(datetime(2000, 1, 2), at) - timedelta(minutes=10)).time()
        jobs.append(Job("moments", "把当天的对话归纳成经历", moments_job, daily_at=early))
        if p.get("impressions.enabled", True):
            middle = (datetime.combine(datetime(2000, 1, 2), at) - timedelta(minutes=5)).time()
            jobs.append(Job("impressions", "从当天的话里形成印象", impressions.impressions_job, daily_at=middle))
    if cfg.llm is not None and p["digest.enabled"]:
        jobs.append(Job("digest", "今日记忆汇总", digest_job, daily_at=prefs.hhmm(p["digest.at"])))
    if cfg.llm is not None and p.get("memory.auto", True):
        jobs.append(Job("compaction", "类人记忆衰减压缩", compaction.compaction_job, daily_at=prefs.hhmm("03:30")))
    jobs.append(Job("index", "给记忆建检索索引", index_job, every=120))
    if p.get("hearing.enabled", True) and voice.files() is not None:
        jobs.append(Job("hearing", "听手表传来的录音", hearing.hearing_job, every=20))
        if cfg.llm is not None:
            jobs.append(Job("days", "把听到的话整理成每天的事", heard_days.days_job, every=600))
    if any(p.get(f"sources.{name}") for name in sources.BUILTIN) or p.get("mcp.servers"):
        jobs.append(Job("sources", "信息汇总（MCP）", sources_job, every=1800))
    if cfg.llm is not None and p.get("proactive.enabled"):
        level = proactive.LEVELS.get(p.get("proactive.level"), proactive.LEVELS["active"])
        jobs.append(Job("proactive", f"主动找你（{level.label}）", proactive.proactive_job, every=level.wake * 60))
    for c in connectors:
        triage = getattr(getattr(c, "cfg", None), "triage", True)
        jobs.append(Job(c.name, c.label, inbox_job(c, triage=triage, threshold=p["email.threshold"]), every=p["email.every"]))
    if connectors and p.get("email.report", True):
        jobs.append(Job("mail_report", "每天的邮件汇总", mail_report_job, daily_at=prefs.hhmm(p.get("email.report_at", "18:00"))))
    return jobs
