"""运行时可调的设置：存在数据库的 settings 表里，改了立刻生效，不用重启。"""
from __future__ import annotations

import json
import re
import sqlite3
import time
from datetime import datetime, time as clock_time
from zoneinfo import ZoneInfo

from alf import prompts
from alf.config import Settings

NEWS_TOPICS = ("科技与 AI", "财经与市场", "国内要闻", "澳洲本地")
_HHMM = re.compile(r"([01]?\d|2[0-3]):([0-5]\d)")

CHAT_SETTINGS = {
    "style.preset": "说话风格", "style.user_name": "怎么称呼你", "style.emoji": "表情符号",
    "briefing.enabled": "早上的今日安排播报", "briefing.at": "今日安排播报的时间",
    "digest.enabled": "每晚的记忆汇总", "digest.at": "记忆汇总的时间",
    "email.report": "每天的邮件汇总", "email.report_at": "邮件汇总的时间",
    "quiet.start": "安静时段从几点开始", "quiet.end": "安静时段到几点结束",
    "proactive.enabled": "主动找你说话", "proactive.level": "主动找你的程度",
    "followup.enabled": "提醒之后的追问", "followup.after_minutes": "提醒之后过多久追问（分钟）",
    "calendar.alerts": "日程开始前的提醒", "calendar.lead_minutes": "日程提前多久提醒（分钟）",
    "reminders.default_hour": "没说几点的提醒默认定在几点", "notify.desktop": "Mac 上的系统通知",
    "sources.news": "新闻", "news.topics": "关心的新闻主题",
    "impressions.enabled": "对你形成印象", "search.enabled": "上网查资料",
    "hearing.enabled": "听手表录音", "hearing.keep_days": "录音的原声留几天",
    "location.tz": "所在时区", "location.place": "当前所在城市或地点",
    "location.holidays": "参考的公共假期地区", "location.notes": "所在地备注",
}
TIME_KEYS = ("briefing.at", "digest.at", "quiet.start", "quiet.end", "email.report_at")
VALUE_LABELS = {
    "style.preset": {"friend": "像朋友", "brief": "简短直接", "secretary": "像秘书"},
    "proactive.level": {"quiet": "安静", "normal": "适中", "active": "活跃", "chatty": "很活跃"},
}
INTEGER_RANGES = {
    "reminders.default_hour": (0, 23), "reminders.check_every": (5, 300), "email.every": (60, 86400),
    "calendar.lead_minutes": (0, 240), "followup.after_minutes": (5, 720), "hearing.keep_days": (1, 90),
}


def show(key: str, value) -> str:
    if isinstance(value, bool):
        return "开" if value else "关"
    if isinstance(value, list):
        return "、".join(str(v) for v in value) or "（无）"
    if key in VALUE_LABELS:
        return VALUE_LABELS[key].get(value, str(value))
    return str(value) if value != "" else "（无）"


def defaults(cfg: Settings) -> dict:
    loc = prompts.location_defaults(data_dir=cfg.db_path.parent, fallback_tz=cfg.tz.key)
    return {
        "style.preset": "friend",
        "style.user_name": "",
        "style.emoji": True,
        "style.review": False,
        "style.extra": "",
        "briefing.enabled": cfg.briefing_at is not None,
        "briefing.at": f"{cfg.briefing_at:%H:%M}" if cfg.briefing_at else "08:00",
        "digest.enabled": cfg.digest_at is not None,
        "digest.at": f"{cfg.digest_at:%H:%M}" if cfg.digest_at else "21:30",
        "notify.desktop": True,
        "memory.auto": True,
        "memory.semantic": True,
        "reminders.default_hour": cfg.default_hour,
        "reminders.check_every": int(cfg.reminder_every),
        "email.every": int(cfg.mailboxes[0].every) if cfg.mailboxes else 300,
        "email.threshold": cfg.mailboxes[0].notify_threshold if cfg.mailboxes else 0.6,
        "email.report": True,
        "email.report_at": "18:00",
        "calendar.alerts": True,
        "calendar.lead_minutes": 15,
        "followup.enabled": True,
        "followup.after_minutes": 30,
        "proactive.enabled": True,
        "proactive.level": "active",
        "quiet.start": "22:00",
        "quiet.end": "08:00",
        "sources.days": True,
        "sources.calendar": True,
        "sources.reminders": True,
        "sources.news": True,
        "news.topics": ["科技与 AI", "财经与市场", "国内要闻"],
        "mcp.servers": [],
        "impressions.enabled": True,
        "search.enabled": True,
        "hearing.enabled": True,
        "hearing.keep_days": 7,
        "hearing.intake": False,
        **prompts.persona_defaults(),
        **loc,
    }


def load(conn: sqlite3.Connection, cfg: Settings) -> dict:
    data_dir = cfg.db_path.parent
    own_loc_file = (data_dir / "prompts" / "location.md").is_file()
    current = defaults(cfg)
    for row in conn.execute("SELECT key, value FROM settings"):
        key = row["key"]
        if key in prompts.LOCATION_PARTS and own_loc_file:
            # 用户数据目录下已有 location.md 时，以这份 Markdown 文档为实时单一真源，直接改文件即可生效
            continue
        if key in current:
            try:
                current[key] = json.loads(row["value"])
            except ValueError:
                pass
    return current


def active_tz(cfg: Settings, current: dict | None = None) -> ZoneInfo:
    """取当前生效的时区：优先读取偏好 / location.md 中的 location.tz，回退至 cfg.tz。"""
    raw = (current or {}).get("location.tz")
    if raw:
        resolved = prompts.resolve_timezone(raw)
        if resolved:
            return ZoneInfo(resolved)
    loc = prompts.location_defaults(data_dir=cfg.db_path.parent, fallback_tz=cfg.tz.key)
    return ZoneInfo(loc["location.tz"])


def now_in(conn: sqlite3.Connection, cfg: Settings) -> datetime:
    """按当前生效的动态时区（location.md / settings）取此刻本地时间。"""
    return datetime.now(active_tz(cfg, load(conn, cfg)))


def save(conn: sqlite3.Connection, cfg: Settings, changes: dict) -> dict:
    base = defaults(cfg)
    current = load(conn, cfg)
    merged_changes = dict(changes)
    # 只传了城市或只传了时区时，自动联动推断配套时区 / 假期地区，保持 location.md 自洽
    if "location.place" in merged_changes and "location.tz" not in merged_changes:
        inferred_tz, _, inferred_hol = prompts.infer_place_meta(str(merged_changes["location.place"]))
        if inferred_tz:
            merged_changes["location.tz"] = inferred_tz
            if "location.holidays" not in merged_changes and inferred_hol:
                merged_changes["location.holidays"] = inferred_hol
    elif "location.tz" in merged_changes and "location.place" not in merged_changes:
        resolved_tz = prompts.resolve_timezone(merged_changes["location.tz"])
        if resolved_tz and resolved_tz != current.get("location.tz"):
            _, city_label, inferred_hol = prompts.infer_place_meta(resolved_tz)
            if city_label:
                merged_changes["location.place"] = city_label
            if "location.holidays" not in merged_changes and inferred_hol:
                merged_changes["location.holidays"] = inferred_hol

    clean = {}
    for key, value in merged_changes.items():
        if key not in base:
            raise ValueError(f"没有 {key} 这项设置")
        clean[key] = validate(key, value)
    if any(k in prompts.LOCATION_PARTS for k in clean):
        loc_values = {k: str(clean.get(k, current.get(k, base[k]))) for k in prompts.LOCATION_PARTS}
        prompts.write_location_doc(loc_values, data_dir=cfg.db_path.parent)
    with conn:
        for key, value in clean.items():
            if key in prompts.PERSONA_PARTS and value == base[key]:
                conn.execute("DELETE FROM settings WHERE key = ?", (key,))
                continue
            conn.execute(
                "INSERT INTO settings(key, value, updated_at) VALUES (?, ?, ?)"
                " ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at",
                (key, json.dumps(value, ensure_ascii=False), int(time.time())),
            )
    return load(conn, cfg)


def validate(key: str, value):
    def fail(why: str):
        raise ValueError(f"{key}：{why}")

    if key in (
        "style.emoji", "style.review", "briefing.enabled", "digest.enabled", "notify.desktop",
        "memory.auto", "memory.semantic", "calendar.alerts", "followup.enabled", "email.report",
        "impressions.enabled", "search.enabled", "hearing.enabled", "hearing.intake",
        "proactive.enabled", "sources.days", "sources.calendar", "sources.reminders", "sources.news",
    ):
        if not isinstance(value, bool):
            fail("要填开或关")
        return value
    if key in prompts.PERSONA_PARTS:
        try:
            return prompts.clean_persona_part(key, value)
        except ValueError as e:
            fail(str(e))
    if key in prompts.LOCATION_PARTS:
        try:
            return prompts.clean_location_part(key, value)
        except ValueError as e:
            fail(str(e))
    if key in VALUE_LABELS:
        options = list(VALUE_LABELS[key])
        if not options:
            fail("当前没有可选值")
        if value not in options:
            allowed = "、".join(options[:-1]) + " 或 " + options[-1] if len(options) > 1 else options[0]
            fail("只能是 " + allowed)
        return value
    if key in ("style.user_name", "style.extra"):
        limit = 20 if key == "style.user_name" else 500
        if not isinstance(value, str) or len(value.strip()) > limit:
            fail(f"最多 {limit} 个字")
        return value.strip()
    if key == "news.topics":
        if not isinstance(value, list) or any(v not in NEWS_TOPICS for v in value):
            fail("只能从 " + "、".join(NEWS_TOPICS) + " 里选")
        return [t for t in NEWS_TOPICS if t in value]
    if key == "mcp.servers":
        if not isinstance(value, list):
            fail("要是一个列表")
        for item in value:
            ok = (isinstance(item, dict) and isinstance(item.get("name"), str) and item["name"].strip()
                  and isinstance(item.get("command"), str) and item["command"].strip()
                  and isinstance(item.get("args", []), list) and all(isinstance(a, str) for a in item.get("args", []))
                  and isinstance(item.get("env", {}), dict))
            if not ok:
                fail("每一项都要有 name 和 command；args 是字符串列表，env 是键值对")
            if item["name"] in ("days", "calendar", "reminders", "news"):
                fail(f"{item['name']} 是自带服务器的名字，换一个")
        return value
    if key in TIME_KEYS:
        m = _HHMM.fullmatch(str(value).strip())
        if not m:
            fail("时间写成 08:00 这种格式")
        return f"{int(m.group(1)):02d}:{m.group(2)}"
    if key == "email.threshold":
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
            fail("要在 0 和 1 之间")
        return float(value)
    low, high = INTEGER_RANGES[key]
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        fail(f"要在 {low} 和 {high} 之间")
    return value


def in_quiet_hours(now, current: dict) -> bool:
    """现在是不是安静时段（跨午夜也正确）。"""
    start, end = current.get("quiet.start", "22:00"), current.get("quiet.end", "08:00")
    t = f"{now:%H:%M}"
    return (start <= t < end) if start <= end else (t >= start or t < end)


def hhmm(value: str) -> clock_time:
    hour, minute = value.split(":")
    return clock_time(int(hour), int(minute))
