"""Apple「日历」和「提醒事项」的读写与本地登记表（apple_items）管理。

实际干活的是一个用系统 EventKit 接口写的小 App（app/alf-calendar.swift，编译后是 dist/AlfCalendar.app）。
写入有两条保护：Alf 建的条目在备注里带一个记号，小 App 删除前会核对它，所以删不到用户自己的东西；
本地另有一张 apple_items 表记着 Alf 建过什么，撤销只能从那张表里选。
"""
from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import tempfile
import time
from datetime import datetime
from pathlib import Path

from alf.config import ROOT
from .timeparse import WEEKDAY_CN, describe

LABELS = {"event": "日历", "reminder": "提醒事项"}
NEEDS_PERMISSION = {
    "event": "还没授权读日历：在 Alf 的设置里点「授权日历和提醒事项」",
    "reminder": "还没授权读提醒事项：在 Alf 的设置里点「授权日历和提醒事项」",
}
SETTLE = 3.0   # open 偶尔会在小 App 写完结果之前就返回，所以最多再等这么久


def helper_path() -> Path:
    return Path(os.getenv("ALF_CALENDAR_HELPER") or ROOT / "dist" / "AlfCalendar.app")


def launch(helper: Path, output: Path, command: str, *args: str) -> None:
    """经由系统启动小 App 并等它跑完。-g 不抢前台，-n 每次新开一个，-W 等它退出。"""
    subprocess.run(
        ["open", "-W", "-n", "-g", "-a", str(helper), "--args", str(output), command, *args],
        capture_output=True, text=True, timeout=100, check=False,
    )


def call(command: str, *args, payload: dict | None = None, helper: Path | None = None, run=None) -> dict:
    entity = "reminder" if "reminder" in command else "event"
    what, verb = LABELS[entity], ("读" if command in ("events", "reminders") else "写")
    helper, real = helper or helper_path(), run is None
    run = run or launch
    if not helper.exists():
        return {"error": f"{verb}{what}的小 App 还没编译：在项目目录运行 ./app/build.sh"}
    with tempfile.TemporaryDirectory() as tmp:
        output, extra = Path(tmp) / "out.json", [str(a) for a in args]
        if payload is not None:
            source = Path(tmp) / "in.json"
            source.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            extra = [str(source), *extra]
        try:
            run(helper, output, command, *extra)
        except subprocess.TimeoutExpired:
            return {"error": f"{verb}{what}超时：可能在等你允许访问{what}（看看有没有弹窗）"}
        data = _result(output, SETTLE if real else 0)
    if data is None:
        return {"error": f"{verb}{what}失败：小 App 没有给出结果"}
    error = data.get("error")
    if not error:
        return data
    if error == "not_determined":
        return {"error": NEEDS_PERMISSION[entity]}
    if error == "timeout":
        return {"error": f"等了一分多钟没有等到授权。看看有没有「Alf 日历助手想要访问{what}」的弹窗，点允许后再试"}
    if error == "denied":
        return {"error": f"没有访问{what}的权限：系统设置 → 隐私与安全性 → {what}，给 Alf（或 python）打开"}
    if error == "not_found":
        return {"error": f"在{what}里找不到这一条，可能已经被删掉了"}
    if error == "not_by_alf":
        return {"error": "这一条不是 Alf 建的，不能由 Alf 删除"}
    if error == "no_calendar":
        return {"error": f"「{what}」里没有可以写入的默认列表"}
    return {"error": f"{verb}{what}失败：{error}"}


def _result(output: Path, wait: float) -> dict | None:
    deadline = time.monotonic() + wait
    while True:
        try:
            data = json.loads(output.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
        except (OSError, ValueError):
            if time.monotonic() >= deadline:
                return None
            time.sleep(0.1)


def read_events(days: int = 2, ask: bool = False, **kw) -> dict:
    """ask=False（后台读取）：没权限就直接说没权限，不弹窗。ask=True（用户点了授权按钮）：向用户申请。"""
    return call("events", max(1, min(int(days), 31)), *(["ask"] if ask else []), **kw)


def read_reminders(days: int = 7, ask: bool = False, **kw) -> dict:
    return call("reminders", max(1, min(int(days), 31)), *(["ask"] if ask else []), **kw)


def add_event(title: str, start: datetime, end: datetime, *, all_day: bool = False, location: str = "", **kw) -> dict:
    return call(
        "add-event",
        payload={
            "title": title, "start": start.isoformat(timespec="seconds"),
            "end": end.isoformat(timespec="seconds"), "all_day": all_day, "location": location,
        },
        **kw,
    )


def delete_event(event_id: str, **kw) -> dict:
    return call("delete-event", event_id, **kw)


def add_reminder(title: str, due: datetime | None = None, *, has_time: bool = True, **kw) -> dict:
    payload: dict = {"title": title}
    if due is not None:
        payload.update(due=due.isoformat(timespec="seconds"), has_time=has_time)
    return call("add-reminder", payload=payload, **kw)


def delete_reminder(item_id: str, **kw) -> dict:
    return call("delete-reminder", item_id, **kw)


# --- 本地登记表（apple_items）展示与状态管理 ------------------------------------------

def span_text(start: datetime, end: datetime, all_day: bool, now: datetime) -> str:
    if all_day:
        return f"{describe(start, now)[:-5]}全天"
    tail = f"{end:%H:%M}" if end.date() == start.date() else describe(end, now)
    return f"{describe(start, now)}–{tail}"


def apple_item_line(r: sqlite3.Row, now: datetime) -> str:
    if r["start_at"] is None:
        return r["title"]
    start = datetime.fromtimestamp(r["start_at"], now.tzinfo)
    if r["kind"] == "event" and r["end_at"] is not None:
        end = datetime.fromtimestamp(r["end_at"], now.tzinfo)
        return f"{r['title']}｜{span_text(start, end, bool(r['all_day']), now)}"
    if r["all_day"]:
        return f"{r['title']}｜{start.month}月{start.day}日（周{WEEKDAY_CN[start.weekday()]}）"
    return f"{r['title']}｜{describe(start, now)}"


def record_item(
    conn: sqlite3.Connection,
    kind: str,
    external_id: str,
    title: str,
    start: datetime | None,
    end: datetime | None,
    all_day: bool,
    episode_id: int | None,
    now: int,
) -> int:
    with conn:
        cur = conn.execute(
            "INSERT INTO apple_items(kind, external_id, title, start_at, end_at, all_day, source_episode, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                kind, external_id, title,
                int(start.timestamp()) if start else None,
                int(end.timestamp()) if end else None,
                int(bool(all_day)), episode_id, now,
            ),
        )
    return int(cur.lastrowid)


def active_item(conn: sqlite3.Connection, item_id: int) -> sqlite3.Row | None:
    return conn.execute("SELECT * FROM apple_items WHERE id = ? AND status = 'active'", (item_id,)).fetchone()


def mark_removed(conn: sqlite3.Connection, item_id: int) -> None:
    with conn:
        conn.execute("UPDATE apple_items SET status = 'removed' WHERE id = ?", (item_id,))


def context_lines(conn: sqlite3.Connection, now: datetime) -> list[str]:
    """对话上下文里展示 Alf 自己写进日历和提醒事项的活跃条目。"""
    ts = int(now.timestamp())
    rows = conn.execute(
        "SELECT * FROM apple_items WHERE status = 'active'"
        " AND (COALESCE(end_at, start_at) IS NULL OR COALESCE(end_at, start_at) > ? OR created_at > ?)"
        " ORDER BY id DESC LIMIT 15",
        (ts, ts - 7 * 86400),
    ).fetchall()[::-1]
    return [f"#{r['id']}（{LABELS[r['kind']]}）{apple_item_line(r, now)}" for r in rows]
