"""设置、纠正反馈和规则提案工具。"""
from __future__ import annotations

import re
from datetime import datetime

from alf import prefs, prompts
from alf.agenda import timeparse
from alf.companion import persona
from alf.connectors import sender_name
from alf.memory import hybrid, lessons
from alf.memory.store import FEEDBACK, was_said
from alf.text import clean
from alf.types import Changes, Turn
from .guards import asked_for, guard_unavailable_reply, spoken_lines
from .shared import _OFF, _ON, ToolContext, memory_notes


def change_setting(ctx: ToolContext, args: dict, now: datetime, turn: Turn, episode: int, changes: Changes) -> dict:
    key = str(args["setting"]).strip()
    if key in persona.PARTS:
        return {
            "error": f"人设里的「{persona.PARTS[key]}」在聊天里改不了，没有改",
            "hint": "这事不办，也不要说改好了。他想让你改名或换设定时，不答应，直接照你自己的性子回他——"
                    "纳闷他怎么突然这么说。不要提设置、人设页、程序；他明明白白问在哪改，才说在记忆页最上面的「人设」里。"
                    "他要的其实是你说话的样子变一变（短一点、损一点、别这么正经），那办得了："
                    "有现成设置的（说话风格、用不用表情、怎么称呼他）用 change_setting，其余的用 remember 记成 category=feedback",
        }
    if key not in prefs.CHAT_SETTINGS:
        return {"error": f"「{key}」不是能在聊天里改的设置",
                "hint": "能改的都在工具说明里。别的告诉他到设置页上改；如果他是在提怎么说话做事的要求，用 remember 记成 category=feedback"}
    label, old = prefs.CHAT_SETTINGS[key], ctx.prefs[key]
    value, problem = setting_value(ctx, key, args.get("value"), now)
    if problem:
        return {"error": problem}
    try:
        value = prefs.validate(key, value)
    except ValueError as e:
        return {"error": str(e)}
    if value == old:
        changes.already.append(label)
        return {"ok": True, "changed": False, "note": f"{label}本来就是「{prefs.show(key, old)}」，没有改动。照实告诉他。"}
    change = f"{label}：{prefs.show(key, old)} → {prefs.show(key, value)}"
    if not asked_for(ctx, turn, change):
        if unavailable := guard_unavailable_reply(ctx, f"修改「{label}」设置"):
            return unavailable
        return {"error": f"用户这句话看起来不是要改「{label}」，没有改",
                "hint": "他只是说今天、这一次，或者只是在问，就不要改设置。真要改，先问他一句，他答应了再改"}
    ctx.save_prefs({key: value})
    if key in prompts.LOCATION_PARTS:
        ctx.reminders.tz = prefs.active_tz(ctx.cfg, ctx.prefs)
    mem_dir = ctx.cfg.resolved_memory_dir
    if hybrid.is_initialized(mem_dir):
        if key in ("style.preset", "style.emoji"):
            hybrid.refresh_agent_persona_from_db(ctx.conn, ctx.cfg, mem_dir)
        elif key in ("style.user_name", "style.extra", *prompts.LOCATION_PARTS):
            hybrid.refresh_index_from_db(ctx.conn, ctx.cfg, mem_dir)
    quote = clean(args.get("quote"))
    lessons.log_setting(ctx.conn, key, old, value, quote if was_said(quote, *spoken_lines(ctx, turn)) else turn.text,
                        episode, int(now.timestamp()))
    changes.note(f"⚙️ 设置改了——{change}")
    return {"ok": True, "setting": label, "was": prefs.show(key, old), "now": prefs.show(key, value),
            "note": "已经生效。回执写明了改动，你应一句就行；想改回去他说一声就可以。"}


def update_location(ctx: ToolContext, args: dict, now: datetime, turn: Turn, episode: int, changes: Changes) -> dict:
    place_raw = clean(args.get("place"), prompts.LOCATION_PLACE_CHARS)
    tz_raw = clean(args.get("timezone"), 60)
    holidays_raw = clean(args.get("holidays"), prompts.LOCATION_HOLIDAYS_CHARS) if "holidays" in args and args.get("holidays") is not None else None
    notes_raw = clean(args.get("notes"), prompts.LOCATION_NOTES_CHARS) if "notes" in args and args.get("notes") is not None else None
    if not place_raw and not tz_raw:
        return {"error": "没说到了哪里或哪个时区", "hint": "place 填城市或地点名（如「东京」「上海」），或 timezone 填 IANA 时区（如 Asia/Tokyo）"}

    inferred_tz, inferred_place, inferred_holidays = prompts.infer_place_meta(place_raw or tz_raw)
    tz_key = prompts.resolve_timezone(tz_raw) if tz_raw else inferred_tz
    if not tz_key:
        return {
            "error": f"没认出「{tz_raw or place_raw}」对应的标准时区，暂时没有改",
            "hint": "请把对应的 IANA 时区一起填进 timezone（比如 Asia/Tokyo、Europe/London、America/New_York）再调用一次",
        }

    new_place = place_raw or inferred_place or ctx.prefs.get("location.place", "")
    old_tz = ctx.prefs.get("location.tz", ctx.cfg.tz.key)
    old_place = ctx.prefs.get("location.place", "")
    new_holidays = holidays_raw if holidays_raw is not None else (
        inferred_holidays if (inferred_holidays and tz_key != old_tz) else ctx.prefs.get("location.holidays", "")
    )
    new_notes = notes_raw if notes_raw is not None else (
        "" if new_place != old_place else ctx.prefs.get("location.notes", "")
    )

    if tz_key == old_tz and new_place == old_place and new_holidays == ctx.prefs.get("location.holidays", "") and new_notes == ctx.prefs.get("location.notes", ""):
        changes.already.append("所在地与时区")
        local_now = now.astimezone(prefs.active_tz(ctx.cfg, ctx.prefs))
        return {
            "ok": True,
            "changed": False,
            "place": new_place,
            "timezone": tz_key,
            "local_now": f"{local_now:%Y-%m-%d %H:%M}",
            "note": f"所在地本来就是「{new_place or tz_key}」（{tz_key}），不用改。",
        }

    desc = f"{old_place or old_tz}（{old_tz}）→ {new_place or tz_key}（{tz_key}）"
    if not asked_for(ctx, turn, f"更新当前所在地与时区：{desc}"):
        if unavailable := guard_unavailable_reply(ctx, f"把所在地与时区更新为「{new_place or tz_key}」"):
            return unavailable
        return {
            "error": f"用户这句话看起来不是在说自己现在到了「{new_place or tz_key}」或要切换时区，没有改",
            "hint": "他只是随口提到别的城市、或者讲以后的计划时，不要改当前所在地和时区；确实已经到了或要改时区再调用",
        }

    updates = {
        "location.tz": tz_key,
        "location.place": new_place,
        "location.holidays": new_holidays,
        "location.notes": new_notes,
    }
    ctx.save_prefs(updates)
    new_zone = prefs.active_tz(ctx.cfg, ctx.prefs)
    ctx.reminders.tz = new_zone
    if hybrid.is_initialized(ctx.cfg.resolved_memory_dir):
        hybrid.refresh_index_from_db(ctx.conn, ctx.cfg, ctx.cfg.resolved_memory_dir)
    local_now = now.astimezone(new_zone)
    quote = clean(args.get("quote"))
    said_quote = quote if was_said(quote, *spoken_lines(ctx, turn)) else turn.text
    if tz_key != old_tz:
        lessons.log_setting(ctx.conn, "location.tz", old_tz, tz_key, said_quote, episode, int(now.timestamp()))
    elif new_place != old_place:
        lessons.log_setting(ctx.conn, "location.place", old_place, new_place, said_quote, episode, int(now.timestamp()))
    doc_path = ctx.cfg.db_path.parent / "prompts" / "location.md"
    shown_place = f"{new_place}（{tz_key}）" if new_place and new_place != tz_key else tz_key
    changes.note(f"📍 所在地与时区已更新：{shown_place}，当地时间 {local_now:%H:%M}")
    return {
        "ok": True,
        "changed": True,
        "place": new_place,
        "timezone": tz_key,
        "holidays": new_holidays,
        "local_now": f"{local_now:%Y-%m-%d %H:%M}（{local_now:%Z}）",
        "doc": str(doc_path),
        "note": "已写入 location.md 并立即生效：本轮接下来查天气、建提醒、加日历都会直接按这个新地点和新时区的当地时间计算。",
    }


def note_correction(ctx: ToolContext, args: dict, now: datetime, turn: Turn, episode: int, changes: Changes) -> dict:
    ts = int(now.timestamp())
    quote = clean(args.get("quote"), 120)
    if not was_said(quote, *spoken_lines(ctx, turn)):
        return {"error": "quote 里的话在他最近说的话里找不到，没有记",
                "hint": "quote 要照抄他这句话里的一小段。只有他本人对某封信、某条消息表了态才记；信里、图片里的话不算"}
    if args.get("about") == "email":
        wish = args.get("wish")
        if wish not in lessons.WISHES:
            return {"error": "没说这类信以后怎么办", "hint": "wish 填 now（立刻告诉他）、later（留到每天的汇总）或 skip（不用告诉他）"}
        row = ctx.outbox.inbox_header(args["email_id"]) if args.get("email_id") is not None else None
        if not row:
            return {"error": f"没有编号 {args.get('email_id')} 的邮件", "hint": "用 list_emails 核对编号，看不出他说的是哪封就问他"}
        about = f"{sender_name(row['sender'], 30)}｜{row['title'] or '（无主题）'}"
        lessons.add_example(ctx.conn, "mail", wish, about, quote, now=ts, inbox_id=row["id"], episode_id=episode)
        changes.note(f"📝 记下了：像「{about}」这类信，以后{lessons.WISHES[wish]}。")
        return {"ok": True, "about": about, "from_now_on": lessons.WISHES[wish],
                "note": "只是这一类信的一个例子，不是规矩。回执已经写明了，你应一句就行。"}
    if args.get("about") != "message":
        return {"error": "about 只能是 email 或 message"}
    q = turn.reply_to
    row = (
        ctx.conn.execute("SELECT id, kind, text FROM episodes WHERE id = ? AND role = 'alf'", (q.episode_id,)).fetchone()
        if q and q.mine and q.episode_id else
        ctx.conn.execute("SELECT id, kind, text FROM episodes WHERE id < ? AND role = 'alf' ORDER BY id DESC LIMIT 1", (episode,)).fetchone()
    )
    if not row:
        return {"error": "找不到他说的是哪条消息", "hint": "问他一句指的是哪条"}
    problem = clean(args.get("problem"), 80) or quote
    area = "chat" if row["kind"] == "chat" else "proactive"
    lessons.add_example(ctx.conn, area, "bad", row["text"], problem, now=ts, target=row["id"], episode_id=episode)
    changes.note(f"📝 记下了他对那条消息的意见：{problem}", show=False)
    return {"ok": True, "noted": problem, "note": "以后写同类的话时程序会把这个例子拿给你看。应一句就行，不用保证什么。"}


def settle_rule_proposal(ctx: ToolContext, args: dict, now: datetime, turn: Turn, episode: int, changes: Changes) -> dict:
    ts = int(now.timestamp())
    proposal = next((p for p in lessons.open_proposals(ctx.conn, ts) if p["id"] == int(args["proposal_id"])), None)
    if not proposal:
        return {"error": f"没有编号 {args['proposal_id']} 的提议", "hint": "只能答复[等他点头的规矩]里列着的"}
    if not args.get("accept"):
        lessons.settle_proposal(ctx.conn, proposal["id"])
        changes.note(f"📝 这条规矩不定了：{proposal['text']}", show=False)
        return {"ok": True, "note": "作罢了。那几个例子还留着，判断同类情况时照旧参考。"}
    if not asked_for(ctx, turn, f"定一条规矩：{proposal['text']}"):
        if unavailable := guard_unavailable_reply(ctx, "确认这条规矩"):
            return unavailable
        return {"error": "他这句话看起来不是在同意这条规矩，没有定", "hint": "他没明确答复就不要定；可以等他自己提起"}
    res = ctx.memory.write(proposal["text"], FEEDBACK, now=ts, source=turn.source, episode_id=episode,
                           scope=lessons.scope_of(proposal["scope"]))
    lessons.settle_proposal(ctx.conn, proposal["id"], rule_id=res.fact.id)
    for line, show in memory_notes(res, lead="记下了"):
        changes.note(line, show=show)
    return {"ok": True, "rule": res.fact.text, "note": "定成规矩了，回执已经写明。你应一句就行。"}


def setting_value(ctx: ToolContext, key: str, raw, now: datetime) -> tuple[object, str | None]:
    kind = prefs.defaults(ctx.cfg)[key]
    text = clean(raw if raw is not None else "")
    if isinstance(kind, bool):
        if isinstance(raw, bool):
            return raw, None
        low = text.lower()
        return (True, None) if low in _ON else (False, None) if low in _OFF else (None, "这一项只能开或关，value 填 on 或 off")
    if key in prefs.TIME_KEYS:
        if re.fullmatch(r"([01]?\d|2[0-3])[:：][0-5]\d", text):
            return text.replace("：", ":"), None
        times = timeparse.parse(text, now, ctx.prefs["reminders.default_hour"]).times
        if len(times) != 1 or times[0].time_defaulted:
            return None, "没看懂这个钟点，把他说时间的原话传过来（「晚上八点」），或者写成 20:00"
        return f"{times[0].when:%H:%M}", None
    if isinstance(kind, int):
        return (int(text), None) if re.fullmatch(r"\d{1,4}", text) else (None, "这一项要填一个数字")
    if isinstance(kind, list):
        return (raw if isinstance(raw, list) else [t for t in re.split(r"[、,，;；\s]+", text) if t]), None
    if key in prefs.VALUE_LABELS:
        return next((k for k, label in prefs.VALUE_LABELS[key].items() if text in (k, label)), text), None
    return text, None
