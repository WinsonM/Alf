"""提醒存取与文本展示。时间戳按 UTC 秒存储，重复规则按本地墙上钟点推进。"""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime
from zoneinfo import ZoneInfo

from alf.text import token_overlap
from .timeparse import describe, describe_recurrence, next_occurrence

# 两条提醒的标题有这么大一部分对得上（按较短的那条算），又在同一个时间，就是同一件事。
# 「练腿」和「去练腿」1.0，「交作业」和「交 COMP5999 作业」0.5；「给妈妈打电话」和「给爸爸打电话」0.4，「练腿」和「练胸」0。
SAME_TITLE = 0.5


def same_title(a: str, b: str) -> bool:
    return token_overlap(a, b, SAME_TITLE)


def duration(minutes: int) -> str:
    """提前量的人类可读写法（半小时、1个半小时、1天……）。"""
    if minutes == 30:
        return "半小时"
    if minutes % 1440 == 0:
        return f"{minutes // 1440}天"
    if minutes > 60 and minutes % 60 == 30:
        return f"{minutes // 60}个半小时"
    if minutes % 60 == 0:
        return f"{minutes // 60}小时"
    if minutes < 60:
        return f"{minutes}分钟"
    return f"{minutes // 60}小时{minutes % 60}分钟"


@dataclass
class Reminder:
    id: int
    title: str
    due: datetime       # local, tz-aware
    notify: datetime    # due - lead
    lead_minutes: int
    recurrence: str | None
    status: str
    source: str

    @classmethod
    def from_row(cls, r: sqlite3.Row) -> Reminder:
        tz = ZoneInfo(r["tz"])
        return cls(
            r["id"], r["title"],
            datetime.fromtimestamp(r["due_at"], tz),
            datetime.fromtimestamp(r["notify_at"], tz),
            r["lead_minutes"], r["recurrence"],
            r["status"], r["source"],
        )


def reminder_line(r: Reminder, now: datetime) -> str:
    """单条提醒的标准行格式：「看牙医｜后天 9月24日（周四）10:00｜提前1天（9月23日 10:00）提醒」。"""
    parts = [r.title, describe(r.due, now)]
    if r.recurrence:
        parts.append(describe_recurrence(r.recurrence))
    if r.lead_minutes:
        when = f"{r.notify:%H:%M}" if r.notify.date() == r.due.date() else f"{r.notify.month}月{r.notify.day}日 {r.notify:%H:%M}"
        parts.append(f"提前{duration(r.lead_minutes)}（{when}）提醒")
    return "｜".join(parts)


def format_reminders(items: list[Reminder], now: datetime) -> str:
    """多条提醒列表展示（用于早报、离线模式与命令行 /list）。"""
    lines = []
    for r in items:
        extra = []
        if r.recurrence:
            extra.append(describe_recurrence(r.recurrence))
        if r.lead_minutes:
            extra.append(f"提前{duration(r.lead_minutes)}")
        note = f"（{'，'.join(extra)}）" if extra else ""
        lines.append(f"  #{r.id}  {describe(r.due, now)}  {r.title}{note}")
    return "\n".join(lines)


class Reminders:
    def __init__(self, conn: sqlite3.Connection, tz: ZoneInfo):
        self.conn = conn
        self.tz = tz

    def add(
        self, title: str, due: datetime, *, now: int, lead_minutes: int = 0,
        recurrence: str | None = None, source: str = "text",
        attachment_id: str | None = None, episode_id: int | None = None,
    ) -> Reminder:
        due_at = int(due.timestamp())
        with self.conn:
            cur = self.conn.execute(
                "INSERT INTO reminders(title, due_at, lead_minutes, notify_at, tz, recurrence, source,"
                " source_attachment, source_episode, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (title, due_at, lead_minutes, due_at - lead_minutes * 60, self.tz.key, recurrence, source,
                 attachment_id, episode_id, now),
            )
        return self.get(cur.lastrowid)

    def twin(self, title: str, due: datetime, recurrence: str | None = None) -> Reminder | None:
        """还没响的提醒里，和这一条是同一件事的那条：时间一样、重复规则一样、标题对得上。没有就是 None。"""
        rows = self.conn.execute("SELECT * FROM reminders WHERE status = 'pending' AND due_at = ? ORDER BY id", (int(due.timestamp()),))
        return next(
            (r for r in map(Reminder.from_row, rows)
             if (r.recurrence or None) == (recurrence or None) and same_title(r.title, title)),
            None,
        )

    def get(self, reminder_id: int) -> Reminder | None:
        row = self.conn.execute("SELECT * FROM reminders WHERE id = ?", (reminder_id,)).fetchone()
        return Reminder.from_row(row) if row else None

    def pending(self, start: datetime | None = None, end: datetime | None = None, limit: int = 50) -> list[Reminder]:
        s = int(start.timestamp()) if start else None
        e = int(end.timestamp()) if end else None
        rows = self.conn.execute(
            "SELECT * FROM reminders WHERE status = 'pending'"
            " AND (? IS NULL OR due_at >= ?) AND (? IS NULL OR due_at < ?) ORDER BY due_at LIMIT ?",
            (s, s, e, e, limit),
        )
        return [Reminder.from_row(r) for r in rows]

    def update(
        self, reminder_id: int, *, title: str | None = None, due: datetime | None = None,
        lead_minutes: int | None = None, recurrence: str | None = None,
    ) -> Reminder | None:
        """改一条待办提醒；没给的字段保持原样。改了时间就重新算通知时间，并让它可以再次触发。"""
        r = self.get(reminder_id)
        if not r or r.status != "pending":
            return None
        due_at = int((due or r.due).timestamp())
        lead = r.lead_minutes if lead_minutes is None else lead_minutes
        with self.conn:
            self.conn.execute(
                "UPDATE reminders SET title = ?, due_at = ?, lead_minutes = ?, notify_at = ?, recurrence = ?,"
                " notified_at = NULL WHERE id = ?",
                (title or r.title, due_at, lead, due_at - lead * 60, recurrence or r.recurrence, reminder_id),
            )
        return self.get(reminder_id)

    def cancel(self, reminder_id: int) -> Reminder | None:
        with self.conn:
            cur = self.conn.execute(
                "UPDATE reminders SET status = 'cancelled' WHERE id = ? AND status = 'pending'", (reminder_id,),
            )
        return self.get(reminder_id) if cur.rowcount else None

    def due_for_notification(self, now: datetime) -> list[Reminder]:
        rows = self.conn.execute(
            "SELECT * FROM reminders WHERE status = 'pending' AND notified_at IS NULL AND notify_at <= ?"
            " ORDER BY notify_at", (int(now.timestamp()),),
        )
        return [Reminder.from_row(r) for r in rows]

    def claim(self, r: Reminder, now: datetime) -> bool:
        """认领一条到期提醒：返回 True 的调用方负责把它发出去。"""
        with self.conn:
            if r.recurrence:
                after = max(r.due, now.astimezone(r.due.tzinfo))
                nxt = int(next_occurrence(r.recurrence, r.due.hour, r.due.minute, after=after).timestamp())
                cur = self.conn.execute(
                    "UPDATE reminders SET due_at = ?, notify_at = ? WHERE id = ? AND status = 'pending' AND due_at = ?",
                    (nxt, nxt - r.lead_minutes * 60, r.id, int(r.due.timestamp())),
                )
            else:
                cur = self.conn.execute(
                    "UPDATE reminders SET notified_at = ?, status = 'done'"
                    " WHERE id = ? AND status = 'pending' AND notified_at IS NULL",
                    (int(now.timestamp()), r.id),
                )
        return cur.rowcount == 1
