"""录音说话人和听到的事件工具。"""
from __future__ import annotations

import re
from datetime import datetime

from alf.media import heard_days, hearing, people
from alf.memory.store import was_said
from alf.types import Changes, ToolIssue, Turn
from .guards import spoken_lines
from .shared import ToolContext


def name_voice(ctx: ToolContext, args: dict, now: datetime, turn: Turn, episode: int, changes: Changes) -> dict:
    vid = args["voice_id"] if isinstance(args.get("voice_id"), int) and not isinstance(args.get("voice_id"), bool) else None
    row = people.get(ctx.conn, vid)
    if row is None:
        return {"error": f"没有编号 {args.get('voice_id')} 的声音", "hint": "只能用[录音里的人]里列着的编号"}
    ts, spoken = int(now.timestamp()), spoken_lines(ctx, turn)
    if args.get("ignore") is True:
        if not people.ignore(ctx.conn, row["id"]):
            return {"error": "这个人已经有名字了，没有标成不用记"}
        changes.note("🎧 这个声音不用记，以后不问了")
        return {"ok": True, "note": "标成不用记了，以后不会再问他这是谁。"}
    if args.get("is_me") is True:
        if not any(re.search(r"我|本人|\b(?:me|myself)\b", text, re.I) for text in spoken):
            return {"error": "他这句话里没说这是他自己，没有改", "hint": "他明确说了那是他本人，再传 is_me"}
        hearing.name_voice(ctx.conn, row["id"], None, ts, is_me=True)
        changes.note("🎧 记住了：这个声音是你本人")
        return {"ok": True, "note": "记下了，以后这个声音说的话都算他本人说的。"}
    name = people.clean_name(args.get("name"))
    if not name:
        return {"error": "没说这是谁", "hint": "name 填他说的名字；是他本人就传 is_me，不用记就传 ignore"}
    if not was_said(name, *spoken):
        return {"error": f"他这句话里没有「{name}」这个名字，没有记", "hint": "名字得是他自己说的，照他的原话填；拿不准就问他"}
    kept = hearing.name_voice(ctx.conn, row["id"], name, ts)
    merged = kept is not None and kept["id"] != row["id"]
    changes.note(f"🎧 记住了：这个声音是 {name}" + ("（和之前的 " + name + " 是同一个人）" if merged else ""))
    return {"ok": True, "name": name, "note": "记下了，这个声音以前和以后说的话都归到这个名字下。回执已经写明，应一句就行。"}


def drop_heard(ctx: ToolContext, args: dict, now: datetime, turn: Turn, episode: int, changes: Changes) -> dict:
    row = heard_days.remove(ctx.conn, int(args["event_id"]), int(now.timestamp()))
    if row is None:
        return {"error": f"没有编号 {args['event_id']} 的事", "hint": "只能删[最近听到的事]里列着的"}
    text = people.render(row["text"], people.labels(ctx.conn))
    changes.note(f"🎧 这条删了：{text}")
    return {"ok": True, "dropped": text, "note": "删掉了。是机器听错了或者认错了人，应一句就行，不用辩解。"}


def availability(ctx: ToolContext) -> ToolIssue | None:
    if not ctx.prefs.get("hearing.enabled", True) or not ctx.conn.execute("SELECT 1 FROM people LIMIT 1").fetchone():
        return ToolIssue("blocked", "hearing_unavailable", "目前没有可处理的录音说话人记录。")
    return None
