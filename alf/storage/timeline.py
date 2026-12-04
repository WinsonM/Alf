"""时间线：episodes 表的读写。对话和 Alf 主动发的消息排在同一条线上，前端只需要盯着 id 往后读。"""
from __future__ import annotations

import sqlite3

from alf.text import bubbles
from alf.types import Turn
from . import fts

SYSTEM_SESSION = "system"   # 心跳任务发的消息不属于任何一次对话


def post(conn: sqlite3.Connection, kind: str, text: str, now: int, channel: str | None = None) -> int:
    """Alf 主动发一条消息（提醒到点、新邮件、每日播报）。带 channel 的会由那个渠道的线程送出去。"""
    with conn:
        cur = conn.execute(
            "INSERT INTO episodes(session_id, role, kind, text, created_at, channel) VALUES (?, 'alf', ?, ?, ?, ?)",
            (SYSTEM_SESSION, kind, text, now, channel))
    return cur.lastrowid


def log_turn(conn: sqlite3.Connection, session_id: str, role: str, turn: Turn, now: int) -> int:
    """写入一条对话轮次（用户消息同步建全文索引）。"""
    text = f"[图片×{len(turn.images)}] {turn.text}".strip() if turn.images else turn.text
    q = turn.reply_to if role == "user" else None
    with conn:
        cur = conn.execute(
            "INSERT INTO episodes(session_id, role, text, source, attachment_id, created_at, channel, reply_to, quoted)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (session_id, role, text, turn.source, turn.attachment_id, now, turn.channel,
             q.episode_id if q else None, q.text if q else None),
        )
        if role == "user":
            fts.index(conn, "episodes_fts", cur.lastrowid, text)
    return cur.lastrowid


def previous_reply(conn: sqlite3.Connection, before_id: int, max_chars: int = 300) -> str:
    """取某条消息之前最近一条 Alf 回复文本（截断）。"""
    row = conn.execute(
        "SELECT text FROM episodes WHERE id < ? AND role = 'alf' ORDER BY id DESC LIMIT 1",
        (before_id,),
    ).fetchone()
    return row["text"][:max_chars] if row else ""


def fetch(conn: sqlite3.Connection, after: int = 0, limit: int = 50) -> list[dict]:
    """after=0 取最近 limit 条（刚打开页面）；否则取 id 大于 after 的（轮询新消息）。都按时间正序返回。"""
    if after:
        rows = conn.execute(
            "SELECT id, role, kind, text, source, created_at FROM episodes WHERE id > ? ORDER BY id LIMIT ?",
            (after, limit)).fetchall()
    else:
        rows = conn.execute(
            "SELECT id, role, kind, text, source, created_at FROM episodes ORDER BY id DESC LIMIT ?",
            (limit,)).fetchall()[::-1]
    return [{"id": r["id"], "role": r["role"], "kind": r["kind"], "text": r["text"],
             "source": r["source"], "ts": r["created_at"],
             "parts": bubbles(r["kind"], r["text"]) if r["role"] == "alf" else [r["text"]]} for r in rows]
