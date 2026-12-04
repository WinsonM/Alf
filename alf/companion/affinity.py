"""好感度：Alf 对用户有多亲近。从 50 开始，聊到有意思的内容加 1，满分 100，只升不降。"""
from __future__ import annotations

import logging
import sqlite3

from alf.text import cut, has_content
from . import mood

log = logging.getLogger("alf.affinity")

START, MAX = 50, 100
INTEREST_FLOOR = 0.5
COOLDOWN = 3600
NOTE_CHARS = 60

TIERS = (
    (90, "死党", "你们是死党：有默契，话可以很短，可以用你们之间的梗，损他两句也没关系；但他认真的时候你也认真。"),
    (75, "好朋友", "你们是好朋友：很放松，说话直接，不用客套，可以互相调侃、吐槽，会惦记他最近提过的事。"),
    (60, "朋友", "你们已经是朋友：说话随意，可以开玩笑，会关心一句他最近提过的事。"),
    (0, "刚熟悉", "你们刚熟悉起来：友好、自然，稍微客气一点；玩笑点到为止，不调侃他。"),
)


def score(conn: sqlite3.Connection) -> int:
    return min(MAX, START + conn.execute("SELECT COUNT(*) FROM affinity").fetchone()[0])


def tier(points: int) -> tuple[str, str]:
    """（这一档的名字，这一档的说话方式）"""
    return next((name, tone) for floor, name, tone in TIERS if points >= floor)


def recent(conn: sqlite3.Connection, limit: int = 5) -> list[dict]:
    """最近几次加分是因为哪句话。"""
    rows = conn.execute("SELECT note, created_at FROM affinity ORDER BY id DESC LIMIT ?", (limit,))
    return [{"note": r["note"], "at": r["created_at"]} for r in rows]


def view(conn: sqlite3.Connection, now: int | None = None) -> dict:
    points = score(conn)
    out = {"score": points, "max": MAX, "start": START, "tier": tier(points)[0], "recent": recent(conn)}
    if now is not None:
        out["mood"] = mood.view(conn, now)
    return out


def worth_asking(text: str) -> bool:
    """"好""嗯嗯""ok"这种不用去判断有没有意思。"""
    return has_content(text, min_chars=4)


def add(conn: sqlite3.Connection, text: str, p: float, episode_id: int, now: int) -> bool:
    """这句话"有意思"的把握是 p：过了门槛、没满分、也不在冷却期，就加一分。"""
    if p < INTEREST_FLOOR or score(conn) >= MAX:
        return False
    last = conn.execute("SELECT MAX(created_at) FROM affinity").fetchone()[0]
    if last is not None and now - last < COOLDOWN:
        return False
    note = cut(text, NOTE_CHARS)
    with conn:
        conn.execute(
            "INSERT OR IGNORE INTO affinity(episode_id, note, score, created_at) VALUES (?, ?, ?, ?)",
            (episode_id, note, p, now),
        )
    log.info("好感度 +1（现在 %d）：%s", score(conn), note[:40])
    return True
