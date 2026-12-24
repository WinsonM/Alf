"""类人记忆衰减的会话压缩机制（Human-Like Memory Decay Compaction）。

参照人脑遗忘曲线分四层管理对话短期与中期记忆：
1. 瞬时记忆（热区 · 24 小时内最近 64 条时间线记录）：保留近期对话的语气与指代；
2. 近期记忆（温区 · 1–3 天详细日摘要）：保留具体细节、人名、情绪与未完话题，常驻上下文；
3. 中期记忆（周摘要）：保留事件主干与有情感价值的互动，由 recall 按需唤醒；
4. 远期自然遗忘（冷区 · 超过 30 天）+ 重大事件永久落盘文件：
   - 普通周摘要超过 30 天（含反复提及带来的抗遗忘顺延）自动淡出；
   - 重要程度 >= 8 分的重大事件永久追加写入 data/memory/milestones.md（人类可直接打开阅读和修改），永不遗忘。
"""
from __future__ import annotations

import json
import logging
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

from alf.storage import fts
from alf.text import chat_body, clean, clean_sentence
from .store import was_said

log = logging.getLogger("alf.compaction")

HOT_WINDOW_ROWS = 64             # 近期对话和日摘要共用这一界线，避免过早压缩
COMPACT_STEP_ROWS = 8            # 滑出热区的新消息攒够这么多条再增量压缩，避免每轮阻塞调模型
RECENT_DAYS = 3                  # 近期详细日摘要保留几天常驻上下文
FORGET_DAYS = 30                 # 普通中期周摘要超过多少天自然淡出
RECALL_BONUS_DAYS = 7            # 每被重新提及/唤醒一次，延长多少天保鲜期（抗遗忘）
MILESTONE_IMPORTANCE = 8         # 达到该重要度（1–10）的重大事件永久写入 milestones.md
MILESTONES_REL = Path("memory") / "milestones.md"

DAY_COMPACT_PROMPT = """你负责把用户和私人助理 Alf 这一天的对话压缩成一份「近期详细日摘要」，输出 JSON。

要求（模拟人脑对近几天的记忆：细节清晰）：
- summary：200–300 字的中文摘要。合并早些时候的摘要和新增对话，保留具体的人、事、数字、计划、明确的情绪和未完话题。区分过去和现在、计划和结果，用户纠正过的错误别再当事实。
- 如果有值得记住的互动，保留一个具体片段，如共同梗的来由、Alf 说了什么、用户怎样接话，或用户明确表示喜欢或介意的分寸。日常小事也可以有意义。用户没回应的玩笑不能算共同梗。
- 只写材料中有依据的内容。分清说话人，直接引用须逐字对应原话。不能把通知、回执或 Alf 的猜测当成用户的经历，不推断感情或关系变化。没有这样的片段就不写，不要编造。
- importance：这一天整体有多重要（1–10）。日常闲聊 3–5，考试/面试/旅行/生病 6–7，人生大事（毕业、搬家、换工作、重要关系变化、重大决定）8–10。
- milestones：如果当天发生了真正重大的事（importance >= 8，以后过半年一年也该记住的大事），列出来；普通日子输出空数组 []。每项格式：{"event": "一句话写清重大事件", "quote": "用户原话一小段", "feeling": "用户当时的感受（没有就留空）", "importance": 8}。

只输出 JSON：{"summary": "……", "importance": 5, "milestones": []}"""

WEEK_COMPACT_PROMPT = """你负责把几天的「详细日摘要」进一步压缩成一份「中期粗粒度周摘要」，输出 JSON。

要求：
- summary：200 字以内的中文摘要。合并已有周摘要与新增日摘要，保留主要进展、结果和未完话题。分清真实变化与记错后更正，后者只留正确内容。
- 琐事可略。有情感价值的日常细节要保留一两处，例如共同梗的来由、用户明确说出的感受、彼此如何回应、哪些玩笑可以开或需要收住。更新时别仅因有新材料就丢掉已有的关键片段。
- 只依据输入摘要，不编造对话、情绪、亲密程度或共同经历。不把 Alf 的话当成用户说的，也不把一句玩笑推断为长期偏好。证据不足就省略。
- importance：这周整体重要程度（1–10）。
- milestones：仅补录新增日摘要中漏掉的重大人生事件（importance >= 8），每项填写来源日摘要的 day（YYYY-MM-DD）、event 和 importance。日常互动留在 summary 中，没有重大事件就输出 []。

只输出 JSON：{"summary": "……", "importance": 5, "milestones": []}"""


def milestones_path(data_dir: Path) -> Path:
    path = data_dir / MILESTONES_REL
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def append_milestone(data_dir: Path, *, day: str, event: str, quote: str = "", feeling: str = "", importance: int = 8) -> bool:
    """将重大事件永久追加写入 data/memory/milestones.md（按年月分节，自动去重）。"""
    event = " ".join(str(event).split())[:200]
    if not event:
        return False
    path = milestones_path(data_dir)
    existing = path.read_text(encoding="utf-8") if path.exists() else "# 重大事件档案（永久记忆）\n"
    if event in existing:
        return False
    month_head = f"## {day[:7]}"
    bits = [f"- **{day}**（重要度 {importance}/10）：{event}"]
    if feeling:
        bits.append(f"  - 当时感受：{feeling}")
    if quote:
        bits.append(f"  - 原话：「{quote[:120]}」")
    entry = "\n".join(bits) + "\n"
    if month_head in existing:
        parts = existing.split(month_head, 1)
        updated = parts[0] + month_head + "\n" + entry + parts[1].lstrip("\n")
    else:
        updated = existing.rstrip() + f"\n\n{month_head}\n\n{entry}"
    path.write_text(updated, encoding="utf-8")
    return True


def read_milestones(data_dir: Path, limit: int = 12) -> list[str]:
    """读取永久重大事件文件中的条目（最新的在前），供上下文常驻。"""
    path = milestones_path(data_dir)
    if not path.exists():
        return []
    items = [line.lstrip("- ").strip() for line in path.read_text(encoding="utf-8").splitlines()
             if line.startswith("- **")]
    return items[-limit:]


def _save_compaction(conn: sqlite3.Connection, *, level: str, period: str, summary: str,
                     importance: int, start_at: int, end_at: int, now: int,
                     last_episode_id: int | None = None) -> int:
    with conn:
        conn.execute(
            "INSERT INTO memory_compactions(level, period, summary, importance, start_at, end_at,"
            " last_episode_id, created_at, updated_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)"
            " ON CONFLICT(level, period) DO UPDATE SET summary=excluded.summary, importance=MAX(importance, excluded.importance),"
            " end_at=excluded.end_at, last_episode_id=excluded.last_episode_id, updated_at=excluded.updated_at",
            (level, period, summary, importance, start_at, end_at, last_episode_id, now, now))
        row = conn.execute("SELECT id FROM memory_compactions WHERE level = ? AND period = ?", (level, period)).fetchone()
        cid = int(row["id"])
        fts.reindex(conn, "compactions_fts", cid, f"{period} {summary}")
    return cid


def compact_day(conn: sqlite3.Connection, llm, day_str: str, now: datetime, data_dir: Path,
                *, before_episode: int | None = None, min_rows: int = 2) -> dict | None:
    """将指定日期的对话压缩为「详细日摘要」，重大事件（>=8分）同步落盘 milestones.md。"""
    if llm is None:
        return None
    day_start = datetime.strptime(day_str, "%Y-%m-%d").replace(tzinfo=now.tzinfo)
    day_end = day_start + timedelta(days=1)
    start_ts, end_ts = int(day_start.timestamp()), int(day_end.timestamp())
    existing = conn.execute("SELECT last_episode_id, summary FROM memory_compactions WHERE level = 'day' AND period = ?",
                            (day_str,)).fetchone()
    after_id = existing["last_episode_id"] or 0 if existing else 0
    sql = "SELECT id, role, kind, text, created_at FROM episodes WHERE created_at >= ? AND created_at < ? AND id > ?"
    params: list = [start_ts, end_ts, after_id]
    if before_episode is not None:
        sql += " AND id < ?"
        params.append(before_episode)
    sql += " ORDER BY id LIMIT 120"
    rows = conn.execute(sql, params).fetchall()
    if len(rows) < min_rows:
        return None
    # 晚报与回执照常显示，但不把系统对记忆的复述压成用户新说的话。
    lines = []
    for r in rows:
        who, text = "用户", r["text"]
        if r["role"] == "alf":
            if r["kind"] == "digest":
                continue
            if r["kind"] == "chat":
                who = "Alf"
                text = chat_body(text)
                if not text:
                    continue
            else:
                who = "Alf 通知"
        t = datetime.fromtimestamp(r["created_at"], now.tzinfo).strftime("%H:%M")
        lines.append(f"[{t}] {who}：{text[:240]}")
    if not lines:
        return None
    lines.insert(0, "[新增对话]")
    if existing and existing["summary"]:
        lines.insert(0, f"[当天早些时候的摘要]\n{existing['summary']}\n")
    try:
        data = llm.json("memory.compact", [
            {"role": "system", "content": DAY_COMPACT_PROMPT},
            {"role": "user", "content": f"日期：{day_str}\n\n" + "\n".join(lines)},
        ], max_tokens=500, temperature=0)
    except Exception as e:
        log.warning("日摘要压缩失败（%s）：%s", day_str, e)
        return None
    summary = clean_sentence(data.get("summary"), 480)
    if not summary:
        return None
    importance = max(1, min(10, int(data.get("importance") or 5)))
    user_texts = [r["text"] for r in rows if r["role"] == "user"]
    saved_milestones = 0
    for m in (data.get("milestones") if isinstance(data.get("milestones"), list) else [])[:3]:
        if isinstance(m, dict) and int(m.get("importance") or 0) >= MILESTONE_IMPORTANCE:
            raw_quote = clean(m.get("quote"), 120)
            raw_feeling = clean(m.get("feeling"), 60)
            quote = raw_quote if raw_quote and was_said(raw_quote, *user_texts) else ""
            feeling = raw_feeling if raw_feeling and was_said(raw_feeling, *user_texts) else ""
            if append_milestone(data_dir, day=day_str, event=m.get("event", ""),
                                quote=quote, feeling=feeling,
                                importance=int(m.get("importance") or MILESTONE_IMPORTANCE)):
                saved_milestones += 1
    _save_compaction(conn, level="day", period=day_str, summary=summary, importance=importance,
                     start_at=start_ts, end_at=end_ts, now=int(now.timestamp()), last_episode_id=rows[-1]["id"])
    return {"day": day_str, "summary": summary, "importance": importance, "milestones": saved_milestones}


def compact_older_to_weeks(conn: sqlite3.Connection, llm, now: datetime, data_dir: Path) -> int:
    """合并达到 RECENT_DAYS 的日摘要，保留事件脉络与有意义的互动，成功后折叠日摘要。"""
    if llm is None:
        return 0
    cutoff_day = (now.date() - timedelta(days=RECENT_DAYS)).isoformat()
    rows = conn.execute(
        "SELECT * FROM memory_compactions WHERE level = 'day' AND period <= ? AND faded_at IS NULL ORDER BY period",
        (cutoff_day,)).fetchall()
    if not rows:
        return 0
    by_week: dict[str, list[sqlite3.Row]] = {}
    for r in rows:
        d = datetime.strptime(r["period"], "%Y-%m-%d").date()
        iso = d.isocalendar()
        week_key = f"{iso.year}-W{iso.week:02d}"
        by_week.setdefault(week_key, []).append(r)
    created = 0
    ts = int(now.timestamp())
    for week_key, items in by_week.items():
        existing = conn.execute("SELECT summary FROM memory_compactions WHERE level = 'week' AND period = ?",
                                (week_key,)).fetchone()
        parts = ([f"[已有周摘要]\n{existing['summary']}\n"] if existing else []) + [
            f"- {r['period']}（重要度 {r['importance']}）：{r['summary']}" for r in items
        ]
        try:
            data = llm.json("memory.compact", [
                {"role": "system", "content": WEEK_COMPACT_PROMPT},
                {"role": "user", "content": f"周次：{week_key}\n\n" + "\n".join(parts)},
            ], max_tokens=500, temperature=0)
        except Exception as e:
            log.warning("周摘要压缩失败（%s）：%s", week_key, e)
            continue
        summary = clean_sentence(data.get("summary"), 240)
        if not summary:
            continue
        importance = max([int(data.get("importance") or 5), *(int(r["importance"] or 5) for r in items)])
        # 周压缩只读摘要，无法从中核验用户原话或感受，不能将转述当成原话永久保存。
        source_days = {r["period"] for r in items}
        for m in (data.get("milestones") if isinstance(data.get("milestones"), list) else [])[:2]:
            if isinstance(m, dict) and int(m.get("importance") or 0) >= MILESTONE_IMPORTANCE:
                day = clean(m.get("day"))
                if day in source_days:
                    append_milestone(data_dir, day=day, event=m.get("event", ""), importance=int(m["importance"]))
        _save_compaction(conn, level="week", period=week_key, summary=summary, importance=importance,
                         start_at=min(r["start_at"] for r in items), end_at=max(r["end_at"] for r in items), now=ts)
        with conn:
            conn.executemany("UPDATE memory_compactions SET faded_at = ? WHERE id = ?", [(ts, r["id"]) for r in items])
        created += 1
    return created


def forget_old_weeks(conn: sqlite3.Connection, now: datetime) -> int:
    """超过 30 天（含抗遗忘顺延）的普通周摘要自然淡出（faded_at 置值，不再参与日常上下文与常规唤醒）。"""
    ts = int(now.timestamp())
    rows = conn.execute(
        "SELECT id, end_at, importance, recalled_count FROM memory_compactions"
        " WHERE level = 'week' AND faded_at IS NULL").fetchall()
    faded = 0
    for r in rows:
        if (r["importance"] or 0) >= MILESTONE_IMPORTANCE:
            continue
        ttl_days = FORGET_DAYS + int(r["recalled_count"] or 0) * RECALL_BONUS_DAYS
        if ts - r["end_at"] > ttl_days * 86400:
            with conn:
                conn.execute("UPDATE memory_compactions SET faded_at = ? WHERE id = ?", (ts, r["id"]))
                fts.unindex(conn, "compactions_fts", r["id"])
            faded += 1
    return faded


def maybe_compact_today(conn: sqlite3.Connection, llm, now: datetime, data_dir: Path, before_episode: int) -> None:
    """当天对话超出热区窗口（HOT_WINDOW_ROWS）时，把滑出热区的部分增量压缩进当天日摘要，避免短期断片。"""
    if llm is None:
        return
    day_str = now.date().isoformat()
    day_start = int(now.replace(hour=0, minute=0, second=0, microsecond=0).timestamp())
    count = conn.execute("SELECT COUNT(*) FROM episodes WHERE created_at >= ? AND id <= ?",
                         (day_start, before_episode)).fetchone()[0]
    if count <= HOT_WINDOW_ROWS:
        return
    # 找到热区起点（倒数第 HOT_WINDOW_ROWS 条），它之前的都滚入当天日摘要
    hot_first = conn.execute(
        "SELECT id FROM episodes WHERE created_at >= ? AND id <= ? ORDER BY id DESC LIMIT 1 OFFSET ?",
        (day_start, before_episode, HOT_WINDOW_ROWS - 1)).fetchone()
    if hot_first:
        compact_day(conn, llm, day_str, now, data_dir, before_episode=hot_first["id"], min_rows=COMPACT_STEP_ROWS)


def recent_day_lines(conn: sqlite3.Connection, now: datetime) -> list[str]:
    """聊天和主动搭话共用近期摘要，避免只记得旧安排，漏掉后来的结果。"""
    lines: list[str] = []
    cutoff_day = (now.date() - timedelta(days=RECENT_DAYS)).isoformat()
    recent_days = conn.execute(
        "SELECT period, summary FROM memory_compactions"
        " WHERE level = 'day' AND period BETWEEN ? AND ? AND faded_at IS NULL ORDER BY period",
        (cutoff_day, now.date().isoformat())).fetchall()
    if recent_days:
        lines += ["", "[近几天的对话摘要]（越近记得越细，用来接住前几天聊过的事）"]
        for r in recent_days:
            label = "今天早些时候" if r["period"] == now.date().isoformat() else r["period"]
            lines.append(f"· {label}：{r['summary']}")
    return lines


def context_lines(conn: sqlite3.Connection, now: datetime, data_dir: Path) -> list[str]:
    """拼出当前给模型看的短期/近期记忆（近 3 天详细日摘要 + 永久重大事件档案）。"""
    lines = recent_day_lines(conn, now)
    milestones = read_milestones(data_dir, limit=8)
    if milestones:
        lines += ["", "[永久记住的重大事件]（来自 milestones.md，一直记得）"] + [f"· {m}" for m in milestones]
    return lines


def recall_weeks(conn: sqlite3.Connection, query: str, now: datetime, limit: int = 3) -> list[dict]:
    """在中期记忆（4–30 天粗粒度周摘要）中按需唤醒相关内容，并增加 recalled_count 延长保鲜期。"""
    terms = fts.query(query, content_only=True)
    if terms is None:
        return []
    rows = conn.execute(
        "SELECT c.* FROM compactions_fts JOIN memory_compactions c ON c.id = compactions_fts.rowid"
        " WHERE compactions_fts MATCH ? AND c.level = 'week' AND c.faded_at IS NULL"
        " ORDER BY bm25(compactions_fts) LIMIT ?", (terms, limit)
    ).fetchall()
    out = []
    with conn:
        for r in rows:
            conn.execute("UPDATE memory_compactions SET recalled_count = recalled_count + 1, updated_at = ? WHERE id = ?",
                         (int(now.timestamp()), r["id"]))
            out.append({"period": r["period"], "summary": r["summary"], "importance": r["importance"]})
    return out


def compaction_job(ctx) -> str | None:
    """后台心跳任务：每天把昨天的对话压成详细日摘要、把超过 3 天的压成粗粒度周摘要、超过 30 天的普通记忆自然淡出。"""
    if ctx.llm is None or not ctx.prefs.get("memory.auto", True):
        return None
    data_dir = ctx.cfg.db_path.parent
    yesterday = (ctx.now.date() - timedelta(days=1)).isoformat()
    d = compact_day(ctx.conn, ctx.llm, yesterday, ctx.now, data_dir)
    weeks = compact_older_to_weeks(ctx.conn, ctx.llm, ctx.now, data_dir)
    faded = forget_old_weeks(ctx.conn, ctx.now)
    bits = ([f"压缩了 {yesterday} 的日摘要"] if d else []) \
        + ([f"合并了 {weeks} 周中期摘要"] if weeks else []) \
        + ([f"自然淡出 {faded} 周旧记忆"] if faded else [])
    return "，".join(bits) or None
