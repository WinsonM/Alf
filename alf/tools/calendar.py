"""Apple 日历和提醒事项工具。"""
from __future__ import annotations

from datetime import datetime, timedelta

from alf.agenda import apple, calendar_sync, timeparse
from alf.text import clean
from alf.types import Changes, Turn
from .guards import guard_unavailable_reply, is_target
from .reminders import time_notes, time_problem
from .shared import ToolContext


def add_calendar_event(ctx: ToolContext, args: dict, now: datetime, turn: Turn, episode: int, changes: Changes) -> dict:
    title, time_text = clean(args["title"]), str(args["time_text"]).strip()
    if not title:
        return {"error": "没说日程叫什么", "hint": "先问用户"}
    parsed = timeparse.parse(time_text, now, ctx.prefs["reminders.default_hour"])
    if problem := time_problem(time_text, parsed):
        return problem
    if parsed.recurrence:
        return {"error": "重复的日程现在还加不了，只能加单次的", "hint": "照实告诉用户；可以问他要不要先加最近的一次"}
    t = parsed.times[0]
    all_day = t.time_defaulted
    if all_day:
        start = t.when.replace(hour=0, minute=0, second=0, microsecond=0)
        end = start + timedelta(hours=23, minutes=59)
        if start.date() < now.date():
            return {"error": f"{start.month}月{start.day}日 已经过去了", "hint": "请用户换一个将来的日期"}
    else:
        minutes = int(args.get("duration_minutes") or 60)
        if not 5 <= minutes <= 7 * 1440:
            return {"error": "时长要在 5 分钟到 7 天之间"}
        start, end = t.when, t.when + timedelta(minutes=minutes)
        if start <= now:
            return {"error": f"{timeparse.describe(start, now)} 已经过去了", "hint": "请用户换一个将来的时间"}
    location = clean(args.get("location"))
    res = ctx.apple.add_event(title, start, end, all_day=all_day, location=location)
    if "error" in res:
        return {"error": res["error"], "hint": "没有写进日历。照实告诉用户原因，不要说加好了"}
    calendar_sync.remember_own(ctx.conn, str(res.get("id") or ""), title, start, end, all_day, location)
    item = apple.record_item(ctx.conn, "event", str(res.get("id") or ""), title, start, end, all_day, episode, int(now.timestamp()))
    line = f"{title}｜{apple.span_text(start, end, all_day, now)}" + (f"｜{location}" if location else "")
    changes.note(f"📅 已加到日历：{line}")
    notes = ["用户没说几点，建成了全天日程"] if all_day else list(time_notes(t, None, start).get("notes", []))
    return {"ok": True, "id": item, "added": line, "calendar": res.get("calendar"), **({"notes": notes} if notes else {})}


def add_apple_reminder(ctx: ToolContext, args: dict, now: datetime, turn: Turn, episode: int, changes: Changes) -> dict:
    title, time_text = clean(args["title"]), str(args.get("time_text") or "").strip()
    if not title:
        return {"error": "没说要加什么", "hint": "先问用户"}
    due, timed = None, False
    if time_text:
        parsed = timeparse.parse(time_text, now, ctx.prefs["reminders.default_hour"])
        if problem := time_problem(time_text, parsed):
            return problem
        t = parsed.times[0]
        due, timed = t.when, not t.time_defaulted
        if (due <= now) if timed else (due.date() < now.date()):
            return {"error": f"{timeparse.describe(due, now)} 已经过去了", "hint": "请用户换一个将来的时间"}
    res = ctx.apple.add_reminder(title, due, has_time=timed)
    if "error" in res:
        return {"error": res["error"], "hint": "没有写进提醒事项。照实告诉用户原因，不要说加好了"}
    item = apple.record_item(ctx.conn, "reminder", str(res.get("id") or ""), title, due, None, bool(due) and not timed, episode, int(now.timestamp()))
    when = "" if due is None else f"｜{timeparse.describe(due, now)}" if timed else f"｜{due.month}月{due.day}日（周{timeparse.WEEKDAY_CN[due.weekday()]}）"
    changes.note(f"☑️ 已加到提醒事项：{title}{when}")
    return {"ok": True, "id": item, "added": f"{title}{when}", "list": res.get("list")}


def undo_apple_item(ctx: ToolContext, args: dict, now: datetime, turn: Turn, episode: int, changes: Changes) -> dict:
    row = apple.active_item(ctx.conn, int(args["id"]))
    if not row:
        return {"error": f"没有编号 {args['id']} 的条目",
                "hint": "只能撤销[你写进日历和提醒事项的]里列出的；用户自己建的日程你删不了，照实告诉他"}
    where = apple.LABELS[row["kind"]]
    if not is_target(ctx, turn, f"{where}里的：{apple.apple_item_line(row, now)}"):
        if unavailable := guard_unavailable_reply(ctx, f"撤销「{row['title']}」"):
            return unavailable
        return {"error": f"用户这句话看起来不是要删掉「{row['title']}」，没有删", "hint": "先跟用户确认他要撤销的是哪一条"}
    res = ctx.apple.delete_event(row["external_id"]) if row["kind"] == "event" else ctx.apple.delete_reminder(row["external_id"])
    gone = "找不到" in res.get("error", "")
    if "error" in res and not gone:
        return {"error": res["error"], "hint": "没有删成，照实告诉用户"}
    apple.mark_removed(ctx.conn, row["id"])
    if row["kind"] == "event":
        calendar_sync.forget_own(ctx.conn, row["external_id"])
    changes.note(f"🗑 已从{where}删除：{apple.apple_item_line(row, now)}" + ("（它之前已经不在了）" if gone else ""))
    return {"ok": True, "removed": row["title"]}
