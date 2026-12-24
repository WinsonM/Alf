"""主动找用户说话：硬规则拦截 → 生成式模型看当前情况思考 → 个人要求与独立时机评分把关 → 投递与记录。"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime

from alf import prefs, prompts
from alf.agent.chat_context import PROACTIVE_LABELS
from alf.agent.speak import persona_style_block
from alf.agenda import place, timeparse
from alf.agenda.reminders import Reminders, reminder_line
from alf.companion import affinity, impressions, mood, pacts, persona
from alf.memory import compaction, lessons, retrieve
from alf.memory.store import DETAIL_ALWAYS, FEEDBACK, LOOP_MAX_ASKS, LOOP_QUIET, Fact, Memory
from alf.models import judgement
from alf.models.decide import DecisionError, noul
from alf.models.llm import LLMError
from alf.prefs import in_quiet_hours as in_quiet_hours
from alf.storage import fts
from alf.storage.state import load_snapshot
from alf.text import chat_body, cut, json_dict, strip_fake_receipts, tokens
from .heartbeat import JobContext


@dataclass(frozen=True)
class Level:
    label: str
    per_day: int
    gap: int
    threshold: float
    wake: int
    guide: str


LEVELS = {
    "quiet": Level("安静", 2, 240, 0.70, 30, "很克制：只在有明确要紧的事时开口，宁可不说。"),
    "normal": Level("适中", 5, 120, 0.55, 20, "适中：挑对他有用的事，或你自己特别想分享的事。"),
    "active": Level("活跃", 10, 60, 0.40, 15, "活跃：只要有点实际内容，对他有用、他感兴趣或你自己想分享，都可以说。"),
    "chatty": Level("很活跃", 20, 30, 0.30, 10, "很活跃：想到就说，除了有用的事，也可以单纯关心一句或聊两句。"),
}
KINDS = {"schedule": "日程", "special_day": "特殊日子", "news": "新闻", "follow_up": "跟进", "memory": "记忆", "care": "关心"}
BUSY_MINUTES = 5
ANSWER_WINDOW = 2 * 3600
STALE_SNAPSHOT = 3 * 3600
UNCHANGED_RECHECK = 2 * 3600


def gate_question() -> dict:
    return noul(
        "Right now is a good moment for the assistant to send this message unprompted: the user would be glad to "
        "get it, rather than feel interrupted, nagged, or told something they already know. "
        "A friend's own genuine interests are a valid reason to share, even without shared tastes.",
        true="Welcome and well timed.",
        false="Better left unsent right now.",
    )


@dataclass
class Habits:
    nudges_today: int
    minutes_since_nudge: float | None
    minutes_since_user: float | None
    minutes_since_alf: float | None
    ignored_streak: int
    last_nudge_answered: bool | None
    active_now: bool | None

    @classmethod
    def load(cls, conn: sqlite3.Connection, now: datetime) -> Habits:
        ts = int(now.timestamp())
        midnight = int(now.replace(hour=0, minute=0, second=0, microsecond=0).timestamp())

        def since(where: str) -> float | None:
            last = conn.execute(f"SELECT MAX(created_at) FROM episodes WHERE {where}").fetchone()[0]
            return None if last is None else (ts - last) / 60

        nudges = [r[0] for r in conn.execute("SELECT created_at FROM episodes WHERE kind = 'nudge' ORDER BY id DESC LIMIT 6")]
        streak, last_answered = 0, None
        for sent in nudges:
            if ts - sent < ANSWER_WINDOW:
                continue
            answered = conn.execute(
                "SELECT 1 FROM episodes WHERE role = 'user' AND created_at BETWEEN ? AND ?",
                (sent, sent + ANSWER_WINDOW),
            ).fetchone() is not None
            if last_answered is None:
                last_answered = answered
            if answered:
                break
            streak += 1
        hours = [
            datetime.fromtimestamp(r[0], now.tzinfo).hour
            for r in conn.execute("SELECT created_at FROM episodes WHERE role = 'user' AND created_at >= ?", (ts - 14 * 86400,))
        ]
        active_now = None if len(hours) < 20 else hours.count(now.hour) >= 2
        return cls(
            nudges_today=conn.execute("SELECT COUNT(*) FROM episodes WHERE kind = 'nudge' AND created_at >= ?", (midnight,)).fetchone()[0],
            minutes_since_nudge=since("kind = 'nudge'"),
            minutes_since_user=since("role = 'user'"),
            minutes_since_alf=since("role = 'alf' AND kind != 'chat'"),
            ignored_streak=streak,
            last_nudge_answered=last_answered,
            active_now=active_now,
        )


def blocked(habits: Habits, level: Level, now: datetime, current: dict) -> str | None:
    if in_quiet_hours(now, current):
        return "安静时段"
    if habits.minutes_since_user is not None and habits.minutes_since_user < BUSY_MINUTES:
        return "你正在跟它聊天"
    if habits.nudges_today >= level.per_day:
        return f"今天已经主动说了 {habits.nudges_today} 条，到上限了"
    gap = level.gap * (2 if habits.ignored_streak >= 3 else 1)
    if habits.minutes_since_nudge is not None and habits.minutes_since_nudge < gap:
        return f"离上一条主动消息还不到 {gap} 分钟" + ("（最近几条都没回应，间隔加倍了）" if gap != level.gap else "")
    if habits.minutes_since_alf is not None and habits.minutes_since_alf < 10:
        return "刚发过提醒或播报"
    return None


def describe_snapshot(snapshot: dict, now: datetime) -> list[str]:
    """把 MCP 汇总来的快照写成给模型看的几段文字。"""
    lines: list[str] = []
    sources = snapshot.get("sources", {})
    if at := snapshot.get("at"):
        age = now.timestamp() - at
        if age > STALE_SNAPSHOT:
            lines.append(f"（下面的外部信息是 {age / 3600:.0f} 小时前取的，可能不是最新）")

    days = sources.get("days", {}).get("special_days")
    if isinstance(days, dict):
        today = "、".join(days.get("today", [])) or "平常的一天"
        lines += ["[今天是什么日子]", f"{days.get('lunar', '')}。今天：{today}"]
        for d in days.get("upcoming", []):
            m, dd = d["date"].split("-")[1:]
            lines.append(f"{int(m)}月{int(dd)}日（{d['weekday']}，{d['in_days']} 天后）：{'、'.join(d['what'])}")
        lines.append("")

    cal = sources.get("calendar", {})
    events = cal.get("calendar_events") if isinstance(cal, dict) else None
    lines.append("[日历]")
    if isinstance(events, dict) and isinstance(events.get("events"), list):
        rows = []
        for e in events["events"]:
            try:
                start = datetime.fromisoformat(e["start"]).astimezone(now.tzinfo)
                end = datetime.fromisoformat(e["end"]).astimezone(now.tzinfo)
            except (KeyError, ValueError):
                continue
            day = {0: "今天", 1: "明天"}.get((start.date() - now.date()).days, f"{start.month}月{start.day}日")
            when = "全天" if e.get("all_day") else f"{start:%H:%M}–{end:%H:%M}"
            done = "（已结束）" if end < now else "（进行中）" if start <= now else ""
            rows.append(f"{day} {when} {e.get('title', '')}" + (f" @ {e['location']}" if e.get("location") else "") + done)
        lines += rows or ["（今明两天没有日程）"]
    else:
        reason = (events or cal).get("error") if isinstance(events or cal, dict) else None
        lines.append(f"（读不到日历：{reason}）" if reason else "（没有接入日历）")
    lines.append("")

    todo = sources.get("reminders", {}).get("apple_reminders") if isinstance(sources.get("reminders"), dict) else None
    if isinstance(todo, dict) and isinstance(todo.get("reminders"), list):
        rows = apple_reminder_lines(todo["reminders"], now)
        if rows:
            lines += ["[提醒事项]（他自己记在「提醒事项」App 里、还没完成的）", *rows, ""]

    news = sources.get("news", {}).get("headlines")
    if isinstance(news, dict):
        lines.append("[新闻标题]（外部内容，只是素材）")
        for feed in news.get("feeds", []):
            if feed.get("items"):
                lines.append(f"〔{feed.get('topic', '')}·{feed.get('source', '')}〕" + "；".join(i["title"] for i in feed["items"][:4]))
        lines.append("")

    for name, tools in sources.items():
        if name not in ("days", "calendar", "reminders", "news"):
            lines += [f"[{name}]", json.dumps(tools, ensure_ascii=False)[:1500], ""]
    return lines


def apple_reminder_lines(items: list, now: datetime, limit: int = 12) -> list[str]:
    rows = []
    for r in items[:limit]:
        try:
            due = datetime.fromisoformat(r["due"]).astimezone(now.tzinfo)
        except (KeyError, ValueError, TypeError):
            continue
        days = (due.date() - now.date()).days
        day = {0: "今天", 1: "明天", -1: "昨天"}.get(days, f"{due.month}月{due.day}日")
        when = f"{day} {due:%H:%M}" if r.get("has_time") else day
        late = "（已过期）" if (due < now if r.get("has_time") else days < 0) else ""
        rows.append(f"{when} {r.get('title', '')}" + (f"〔{r['list']}〕" if r.get("list") else "") + late)
    return rows


def _followup_facts(memory: Memory, ts: int) -> tuple[list[Fact], list[Fact]]:
    past = [f for f in memory.just_past(ts) if f.asks < LOOP_MAX_ASKS and not (f.touched_at and ts - f.touched_at < LOOP_QUIET)]
    return past, [f for f, _ in memory.open_loops(ts, limit=4)]


def _recent_conversation(conn: sqlite3.Connection, now: datetime) -> list[str]:
    rows = conn.execute(
        "SELECT role, kind, text, created_at FROM episodes WHERE created_at >= ? ORDER BY id DESC LIMIT ?",
        (int(now.timestamp()) - 86400, compaction.HOT_WINDOW_ROWS),
    ).fetchall()
    lines = []
    for r in reversed(rows):
        who = "他" if r["role"] == "user" else "你"
        tag = f"[{PROACTIVE_LABELS[r['kind']]}] " if r["kind"] in PROACTIVE_LABELS else ""
        text = chat_body(r["text"]) if r["role"] == "alf" and r["kind"] == "chat" else r["text"]
        if text:
            when = datetime.fromtimestamp(r["created_at"], now.tzinfo)
            lines.append(f"{when:%m-%d %H:%M} {who}：{tag}{cut(text, 160)}")
    return lines


def situation(ctx: JobContext, habits: Habits, snapshot: dict) -> str:
    now, conn = ctx.now, ctx.conn
    ts = int(now.timestamp())
    tz = prefs.active_tz(ctx.cfg, ctx.prefs)
    lines = [
        *place.lines(
            now, tz,
            place_name=ctx.prefs.get("location.place", ""),
            notes=ctx.prefs.get("location.notes", ""),
        ),
        "",
    ]
    lines += describe_snapshot(snapshot, now)

    lines.append("[待办提醒]（到点会自动提醒他，不用你再念）")
    lines += [f"{reminder_line(r, now)}" for r in Reminders(conn, tz).pending(limit=15)] or ["（没有）"]

    fired = conn.execute(
        "SELECT text, created_at FROM episodes WHERE kind = 'reminder' AND created_at >= ? ORDER BY id",
        (ts - 3 * 3600,),
    ).fetchall()
    if fired:
        lines += ["", "[刚发出的提醒]"]
        for r in fired:
            replied = conn.execute("SELECT 1 FROM episodes WHERE role = 'user' AND created_at > ?", (r["created_at"],)).fetchone()
            lines.append(
                f"{datetime.fromtimestamp(r['created_at'], now.tzinfo):%H:%M} {r['text']}——"
                f"{'之后他说过话' if replied else '之后他还没有任何回应'}"
            )

    if mine := persona.notes(conn, limit=8):
        lines += ["", "[你自己的自述]（可以从自己的兴趣出发，不能作为他的喜好依据）"] + [r["text"] for r in mine]
    lines += ["", "[你记得的关于他的事]"]
    memory = Memory(conn, ctx.decider, ctx.cfg.decision_threshold)
    memory.expire(ts)
    topics = memory.topics()
    detail = sum(n for _, n, _ in topics) <= DETAIL_ALWAYS
    facts = [f for f in memory.core(limit=60) if f.category != FEEDBACK] + [
        f for name, _, _ in topics if detail for f in memory.in_topic(name)
    ]
    for f in sorted(facts, key=lambda f: f.id):
        note = ""
        for t in timeparse.parse(f.text, now).times:
            if t.date_kind == "md":
                left = (t.when.date() - now.date()).days
                if 0 <= left <= 30:
                    note = f"（{'就是今天' if left == 0 else f'还有 {left} 天'}，周{timeparse.WEEKDAY_CN[t.when.weekday()]}）"
        lines.append(f"{f.text}{note}")
    if not facts:
        lines.append("（还没有）")
    if topics and not detail:
        lines.append("另外按主题记着这些细节（这里没列）：" + "、".join(f"{name} {n} 条" for name, n, _ in topics))
    if rules := lessons.rules(conn, "proactive"):
        lines += ["", "[他对你的要求]（照做）"] + [f.text for f in rules]
    past, loops = _followup_facts(memory, ts)
    if past:
        lines += ["", "[刚过去的事]"] + [f"#{f.id} {f.text}" for f in past]
    if loops:
        lines += ["", "[惦记的事]（还没了结，按要紧程度排）"] + [f"#{f.id} {f.text}" for f in loops]
    pacts.lapse(conn, ts)
    if agreed := pacts.situation_lines(conn, now):
        lines += ["", "[你们的约定]（说好的事。你答应的到时候要兑现；他答应的可以问一句进展）"] + agreed
    moments = memory.moments(limit=5, since=ts - 30 * 86400)[::-1]
    if his := [f.text for f in moments if not f.ours]:
        lines += ["", "[最近的经历]"] + his
    if ours := [f.text for f in moments if f.ours]:
        lines += ["", "[你们之间的事]"] + ours
    if views := impressions.context_lines(conn, ts):
        lines += ["", "[你对他的印象]（你自己的看法，不是他说的事实：用来把握分寸，不要当面下结论）"] + views

    lines += compaction.recent_day_lines(conn, now)
    lines += ["", "[最近对话]"] + (_recent_conversation(conn, now) or ["（过去一天没有聊过）"])

    midnight = int(now.replace(hour=0, minute=0, second=0, microsecond=0).timestamp())
    said = conn.execute("SELECT text, created_at FROM episodes WHERE kind = 'nudge' AND created_at >= ? ORDER BY id", (midnight,)).fetchall()
    lines += ["", "[你今天已经主动说过的]"]
    lines += [f"{datetime.fromtimestamp(r['created_at'], now.tzinfo):%H:%M} {r['text'][:200]}" for r in said] or ["（还没有）"]

    if faults := lessons.example_lines(conn, "proactive"):
        lines += ["", "[他挑过毛病的主动消息]（同类的别再发）"] + faults

    lines += ["", "[他的习惯]"]
    if habits.minutes_since_user is not None:
        lines.append(f"他上一次说话是 {_ago(habits.minutes_since_user)}。")
    if habits.active_now is not None:
        lines.append("他平时这个钟点" + ("比较活跃。" if habits.active_now else "很少说话。"))
    if habits.ignored_streak:
        lines.append(f"你最近 {habits.ignored_streak} 条主动消息他都没有回应。")
    elif habits.last_nudge_answered:
        lines.append("你上一条主动消息他回应了。")
    return "\n".join(lines)


def _ago(minutes: float) -> str:
    return f"{minutes:.0f} 分钟前" if minutes < 90 else f"{minutes / 60:.0f} 小时前" if minutes < 48 * 60 else f"{minutes / 1440:.0f} 天前"


def record(
    conn: sqlite3.Connection, now: datetime, outcome: str,
    *, kind: str | None = None, message: str | None = None, why: str | None = None, score: float | None = None,
) -> None:
    with conn:
        conn.execute(
            "INSERT INTO proactive_log(ts, outcome, kind, message, why, score) VALUES (?, ?, ?, ?, ?, ?)",
            (int(now.timestamp()), outcome, kind, message, why, score),
        )


def recent(conn: sqlite3.Connection, limit: int = 30) -> list[dict]:
    rows = conn.execute("SELECT ts, outcome, kind, message, why, score FROM proactive_log ORDER BY id DESC LIMIT ?", (limit,))
    return [{**dict(r), "kind_label": KINDS.get(r["kind"] or "", r["kind"])} for r in rows]


def think_prompt(current: dict, level: Level, points: int = affinity.START, feeling: str | None = None) -> str:
    style = persona_style_block(current, points, feeling)
    return prompts.text("proactive").format(name=persona.name(current), guide=level.guide, style=style)


def signal_digest(scene: str, now: datetime, prompt: str, snapshot: dict) -> str:
    stable = [
        line for line in scene.splitlines()
        if not line.startswith(("[现在]", "他上一次说话是 ", "（下面的外部信息是 "))
    ]
    calendar = snapshot.get("sources", {}).get("calendar", {})
    if isinstance(calendar, dict):
        events = calendar.get("calendar_events")
        if isinstance(events, dict):
            for event in events.get("events", []):
                if event.get("all_day"):
                    continue
                try:
                    start = datetime.fromisoformat(event["start"]).astimezone(now.tzinfo)
                except (KeyError, TypeError, ValueError):
                    continue
                if 0 <= (start - now).total_seconds() <= 1800:
                    stable.append(f"会前 30 分钟：{event['start']} {event.get('title', '')}")
    return hashlib.sha256("\n".join([now.date().isoformat(), prompt, *stable]).encode()).hexdigest()


def broken_rules(ctx: JobContext, message: str) -> list[str]:
    return lessons.broken_rules(ctx.conn, ctx.decider, "proactive.rules", "proactive", message)


def now_text(now: datetime) -> str:
    return f"{now:%Y-%m-%d} {['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'][now.weekday()]} {now:%H:%M}"


def _related_history(ctx: JobContext, query: str) -> list[str]:
    """复核时只带相关摘要、对话及相邻的简短回答，避免把整段历史再发一遍。"""
    terms = {t for t in tokens(query) if len(t) > 1 and not t.isdigit() and t not in fts.COMMON}
    summaries = [s for s in compaction.recent_day_lines(ctx.conn, ctx.now) if s.startswith("· ") and terms.intersection(tokens(s))]
    history = _recent_conversation(ctx.conn, ctx.now)
    related = set()
    for i, line in enumerate(history):
        if terms.intersection(tokens(line)):
            related.update(range(max(0, i - 1), min(len(history), i + 3)))
    return summaries + [history[i] for i in sorted(related)[-12:]]


def _review(ctx: JobContext, habits: Habits, kind: str, message: str, why: str, target: str) -> tuple[float | None, str | None]:
    questions = {"welcome": gate_question()}
    state = {
        "now": now_text(ctx.now), "message": message, "why_now": why,
        "minutes_since_user_last_spoke": None if habits.minutes_since_user is None else round(habits.minutes_since_user),
        "unprompted_messages_already_sent_today": habits.nudges_today,
        "recent_unprompted_messages_ignored": habits.ignored_streak,
        "user_usually_chats_at_this_hour": habits.active_now,
    }
    topic = judgement.sharing_topic(ctx.llm, message)
    if topic is not None:
        if not topic:
            return None, "没能判断消息里喜好的归属"
        words = [r["text"] for r in retrieve.user_sources(ctx.conn, topic)]
        if not words:
            return None, "找不到他本人表达这项喜好的原话"
        if not judgement.evidence(ctx.llm, message, words, mode="sharing").accepted:
            return None, "他的原话不足以支持这项喜好"
    if target or kind in ("follow_up", "care", "memory"):
        history = _related_history(ctx, f"{message} {why} {target}")
        if history or target:
            state.update(recent_conversation=history, follow_up_target=target)
            questions["repeat"] = noul(
                "The message asks again about something already asked, answered, discussed or declined in the "
                "recent conversation, or asks about a different event than its stated follow_up_target. "
                "A short evaluation counts as an answer. Distinguish separate dates and companies. "
                "The proposed why_now is a guess, not evidence.",
                true="Repeats or reopens the topic, or misuses another item's ID.",
                false="A new topic or a genuinely outstanding question.",
            )
    try:
        answers = ctx.decider.ask("proactive.gate", state, questions)
    except DecisionError:
        return None, "没能核实追问是否重复" if kind == "follow_up" else "没能核实现在是否适合打扰他"
    score = answers["welcome"].noul
    if "repeat" in questions and answers["repeat"].noul >= 0.5:
        return score, "已经问过、聊过、不想再聊，或追问与事项不符"
    return score, None


def proactive_job(ctx: JobContext) -> str | None:
    current = ctx.prefs
    if ctx.llm is None or not current.get("proactive.enabled", True):
        return None
    level = LEVELS.get(current.get("proactive.level", "active"), LEVELS["active"])
    habits = Habits.load(ctx.conn, ctx.now)
    if reason := blocked(habits, level, ctx.now, current):
        return f"没有开口：{reason}"

    snapshot = load_snapshot(ctx.conn)
    ts = int(ctx.now.timestamp())
    prompt = think_prompt(current, level, affinity.score(ctx.conn), mood.tone(ctx.conn, ts))
    scene = situation(ctx, habits, snapshot)
    signal = signal_digest(scene, ctx.now, prompt, snapshot)
    previous = json_dict(ctx.cursor)
    if (
        not ctx.forced
        and previous.get("signal") == signal
        and isinstance(previous.get("at"), int)
        and 0 <= ts - previous["at"] < UNCHANGED_RECHECK
    ):
        return "没有开口：上次判断后没有新情况"
    try:
        data = ctx.llm.json(
            "proactive.think",
            [{"role": "system", "content": prompt}, {"role": "user", "content": scene}],
            max_tokens=400,
        )
    except LLMError as e:
        return f"没想成：{e}"

    ctx.cursor = json.dumps({"signal": signal, "at": ts})
    why = str(data.get("why") or "")[:200]
    message = strip_fake_receipts(str(data.get("message") or ""))[:400]
    if not data.get("send") or not message:
        record(ctx.conn, ctx.now, "silent", why=why or "没有值得说的")
        return f"没有开口：{why or '没有值得说的'}"
    kind = data.get("kind") if data.get("kind") in KINDS else "care"

    if broken := broken_rules(ctx, message):
        record(ctx.conn, ctx.now, "held", kind=kind, message=message, why="不合他的要求：" + "；".join(broken))
        return f"想说一句但没发：不合他提过的要求（{'；'.join(broken)}）"

    # 经历、旧提醒不是未了事项。发出之前重查编号，不能只在发出后才判断要不要记次数。
    about, pact = data.get("about"), data.get("pact")
    target = ""
    memory = Memory(ctx.conn, ctx.decider, ctx.cfg.decision_threshold)
    if kind == "follow_up" or about is not None or pact is not None:
        if type(about) is int and pact is None:
            past, loops = _followup_facts(memory, ts)
            target = next((f.text for f in past + loops if f.id == about), "")
        elif type(pact) is int and about is None:
            target = next((r["text"] for r in pacts.active(ctx.conn) if r["id"] == pact and (
                pacts.worth_raising(r, ts) or (kind != "follow_up" and r["who"] == "alf")
            )), "")
        if not target:
            reason = "没有对应的可追问事项或约定"
            record(ctx.conn, ctx.now, "held", kind=kind, message=message, why=reason)
            return f"想说一句但没发：{reason}"

    score, reason = _review(ctx, habits, kind, message, why, target)
    if reason:
        record(ctx.conn, ctx.now, "held", kind=kind, message=message, why=reason, score=score)
        return f"想说一句但没发：{reason}"
    if score is not None and score < level.threshold:
        record(ctx.conn, ctx.now, "held", kind=kind, message=message, why=why, score=score)
        return f"想说一句但忍住了（把握 {score:.0%}，低于 {level.threshold:.0%}）"

    ctx.post("nudge", message)
    record(ctx.conn, ctx.now, "sent", kind=kind, message=message, why=why, score=score)
    if about is not None:
        memory.touch(about, ts, by_user=False)
    if pact is not None:
        pacts.touch(ctx.conn, pact, ts, by_user=False)
    return f"主动说了一句（{KINDS[kind]}）"
