"""Alf 本地提醒：创建、改期、取消与时间出处校验。"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone

from alf.agenda import calendar_sync, timeparse
from alf.agenda.reminders import Reminder, duration, reminder_line
from alf.companion import pacts
from alf.media import heard_days
from alf.models.decide import time_said_question
from alf.types import Changes, Turn
from . import search
from .guards import ask_guard, asked_to_change, guard_unavailable_reply, is_target, spoken_lines
from .shared import AGREE, TIME_SAID_FLOOR, ToolContext

log = logging.getLogger("alf.tools.reminders")


def create_reminder(ctx: ToolContext, args: dict, now: datetime, turn: Turn, episode: int, changes: Changes) -> dict:
    title, time_text = str(args["title"]).strip(), str(args["time_text"]).strip()
    if not title:
        return {"error": "没说要提醒什么", "hint": "先问用户要提醒的是什么事"}
    parsed = timeparse.parse(time_text, now, ctx.prefs["reminders.default_hour"])
    if problem := time_problem(time_text, parsed):
        return problem
    t = parsed.times[0]
    if t.when <= now:
        return {"error": f"{timeparse.describe(t.when, now)} 已经过去了", "hint": "请用户换一个将来的时间"}
    if not time_has_a_source(ctx, t.when, title, turn, now):
        if unavailable := guard_unavailable_reply(ctx, "确认提醒时间"):
            return unavailable
        return {"error": f"{timeparse.describe(t.when, now)} 这个时间用户没有说过，也没有答应过，所以没有建提醒",
                "hint": "不要替他定时间。他只是在说自己的打算，就正常聊；想帮他，就问一句要不要提醒、几点，等他回答了再建"}
    if parsed.recurrence and not repeat_was_said(ctx, parsed.recurrence, turn, now):
        return {"error": f"「{timeparse.describe_recurrence(parsed.recurrence)}」重复这一条用户没有说过，所以没有建提醒",
                "hint": "time_text 只照抄他说的时间。他没说每天、每周，就建成只提醒一次的，再调用一次"}
    if twin := ctx.reminders.twin(title, t.when, parsed.recurrence):
        if twin.lead_minutes != parsed.lead_minutes:
            return {"error": f"「{twin.title}」在 {timeparse.describe(twin.due, now)} 已经有一条提醒了（编号 {twin.id}），没有再建",
                    "hint": "他是要改提前多久提醒的话，用 update_reminder 改这一条的 lead_minutes"}
        changes.note(f"⏰ 这条提醒本来就有：{reminder_line(twin, now)}", show=False, reminder=twin)
        return {"ok": True, "status": "duplicate", "id": twin.id, "title": twin.title, **times(twin, now),
                "note": "这条提醒本来就有，没有重复建。照常应一声就行，不用特意说「已经有了」。"}
    r = ctx.reminders.add(
        title, t.when, now=int(now.timestamp()), lead_minutes=parsed.lead_minutes,
        recurrence=parsed.recurrence, source=turn.source,
        attachment_id=turn.attachment_id, episode_id=episode,
    )
    changes.note(f"⏰ {reminder_line(r, now)}", reminder=r)
    return {"ok": True, "id": r.id, "title": r.title, **times(r, now), **time_notes(t, r)}


def update_reminder(ctx: ToolContext, args: dict, now: datetime, turn: Turn, episode: int, changes: Changes) -> dict:
    r = ctx.reminders.get(int(args["id"]))
    if not r or r.status != "pending":
        return {"error": f"没有编号 {args['id']} 的待办提醒", "hint": "从[待办提醒]里选；对不上就问用户是哪一条"}
    title = str(args.get("title") or "").strip() or None
    due, lead, recurrence = None, None, None
    if time_text := str(args.get("time_text") or "").strip():
        moved = timeparse.reschedule(r.due, time_text, now, ctx.prefs["reminders.default_hour"])
        if moved is None:
            return {"error": "没看懂新的时间", "hint": "请用户把时间说具体些，比如「下午四点」或「后天」"}
        when, parsed = moved
        if parsed.times and (problem := time_problem(time_text, parsed)):
            return problem
        due = when if parsed.times else None
        lead, recurrence = parsed.lead_minutes or None, parsed.recurrence
    if args.get("lead_minutes") is not None:
        lead = int(args["lead_minutes"])
        if not 0 <= lead <= 7 * 1440:
            return {"error": "提前量要在 0 分钟到 7 天之间"}
    if shift := int(args.get("shift_minutes") or 0):
        due = ((due or r.due).astimezone(timezone.utc) + timedelta(minutes=shift)).astimezone(r.due.tzinfo)
    if due is None and title is None and lead is None:
        return {"error": "没说要改成什么", "hint": "问用户要改事情的时间、提前多久提醒，还是改内容"}
    if due is not None and due <= now:
        return {"error": f"{timeparse.describe(due, now)} 已经过去了", "hint": "请用户换一个将来的时间"}
    notify = (due or r.due) - timedelta(minutes=r.lead_minutes if lead is None else lead)
    if notify <= now:
        return {"error": f"按这个提前量，提醒时间 {timeparse.describe(notify, now)} 已经过去了", "hint": "请用户换一个提前量"}
    change = "；".join(p for p in (
        f"时间改成{timeparse.describe(due, now)}" if due is not None else "",
        f"重复改成{timeparse.describe_recurrence(recurrence)}" if recurrence and recurrence != r.recurrence else "",
        f"改成提前{duration(lead)}提醒" if lead else "改成准点提醒" if lead == 0 and r.lead_minutes else "",
        f"内容改成：{title}" if title else "",
    ) if p)
    if not asked_to_change(ctx, turn, reminder_line(r, now), change):
        if unavailable := guard_unavailable_reply(ctx, f"修改「{r.title}」这条提醒"):
            return unavailable
        return {"error": f"用户这句话看起来不是要这样改「{r.title}」这条提醒，没有改",
                "hint": "他只是提到一个钟点、在讲自己的打算，不等于要挪提醒。真觉得该改，先问他一句，他答应了再改"}
    was = times(r, now)
    updated = ctx.reminders.update(r.id, title=title, due=due, lead_minutes=lead, recurrence=recurrence)
    changes.note(f"⏰ 已改：{reminder_line(updated, now)}", reminder=updated)
    return {"ok": True, "id": r.id, "title": updated.title, **times(updated, now), "was": was}


def cancel_reminder(ctx: ToolContext, args: dict, now: datetime, turn: Turn, episode: int, changes: Changes) -> dict:
    missing = {"error": f"没有编号 {args['id']} 的待办提醒", "hint": "从[待办提醒]里选；对不上就问用户是哪一条"}
    target = ctx.reminders.get(int(args["id"]))
    if not target or target.status != "pending":
        return missing
    if not is_target(ctx, turn, f"提醒：{reminder_line(target, now)}"):
        if unavailable := guard_unavailable_reply(ctx, f"取消「{target.title}」这条提醒"):
            return unavailable
        return {"error": f"用户这句话看起来不是要取消「{target.title}」这条提醒，没有取消",
                "hint": "先跟用户确认他要取消的是哪一条，得到明确答复后再取消"}
    r = ctx.reminders.cancel(target.id)
    if not r:
        return missing
    changes.note(f"🗑 已取消：{r.title}（{timeparse.describe(r.due, now)}）")
    return {"ok": True, "title": r.title, "when": timeparse.describe(r.due, now)}


def time_has_a_source(ctx: ToolContext, when: datetime, title: str, turn: Turn, now: datetime) -> bool:
    if turn.images:
        return True
    said = said_by_him(ctx, turn)
    said += [r["title"] + " " + calendar_sync.row_line(r, now) for r in calendar_sync.upcoming(ctx.conn, now)] + ctx.outbox.mail_lines(now)
    said += [r["digest"] for r in search.recent(ctx.conn, int(now.timestamp()))]
    said += [f"{r['text']} {r['quote'] or ''}" for r in heard_days.recent(ctx.conn, now.timestamp() - 3 * 86400, "promise")]
    hour = ctx.prefs["reminders.default_hour"]
    try:
        if any(t.when == when for text in said for t in timeparse.parse(text, now, hour).times):
            return True
    except Exception:
        log.exception("解析提醒时间的出处时出错，继续核对用户原话")
    return ask_guard(
        ctx, "chat.time_said",
        {"now": timeparse.describe(now, now), "recent_conversation": ctx.recent_history,
         "user_latest_message": turn.text, "reminder": {"what": title, "when": timeparse.describe(when, now)}},
        "said", time_said_question(), TIME_SAID_FLOOR, default=False,
    )


def said_by_him(ctx: ToolContext, turn: Turn) -> list[str]:
    said = spoken_lines(ctx, turn)
    if len(turn.text) <= 20 and AGREE.match(turn.text.strip()):
        said += [line[4:] for line in ctx.recent_history if line.startswith("Alf：")][-1:]
    return said + pacts.invoked_cues(ctx.conn, turn.text)


def repeat_was_said(ctx: ToolContext, recurrence: str, turn: Turn, now: datetime) -> bool:
    try:
        return any(timeparse.parse(text, now, ctx.prefs["reminders.default_hour"]).recurrence == recurrence
                   for text in said_by_him(ctx, turn))
    except Exception:
        log.exception("核对提醒的重复规则时出错")
        return True


def times(r: Reminder, now: datetime) -> dict:
    return {
        "when": timeparse.describe(r.due, now),
        "will_notify_at": timeparse.describe(r.notify, now) + (f"（提前{duration(r.lead_minutes)}）" if r.lead_minutes else "（准点）"),
    }


def time_problem(time_text: str, parsed: timeparse.Parsed) -> dict | None:
    if not parsed.times:
        return {"error": "没看懂这个时间", "hint": "请用户把时间说具体些，比如「明天下午3点」或「半小时后」"}
    if len(parsed.times) > 1:
        return {"error": "time_text 里有好几个时间：" + "、".join(t.span for t in parsed.times),
                "hint": "只传提醒时间那一段原话，再调用一次"}
    if rest := timeparse.unparsed_time(time_text, parsed):
        return {"error": f"时间里有一部分程序没看懂：{rest}",
                "hint": "把用户说时间的原话原样传过来，不要自己换算；还不行就请用户换个说法"}
    return None


def time_notes(t: timeparse.TimeExpr, r: Reminder | None, when: datetime | None = None) -> dict:
    notes, when = [], when or r.due
    if t.time_defaulted:
        notes.append(f"用户没说几点，先定在了 {when:%H:%M}")
    if t.ampm_guessed:
        notes.append(f"用户没说上午还是下午，按 {when:%H:%M} 算的")
    return {"notes": notes} if notes else {}
