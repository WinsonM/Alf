"""持久化任务与游标状态（job_state 表）。放在存储层，避免渠道、对话与调度器相互反向依赖。"""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass

from alf.text import json_dict


@dataclass
class JobState:
    name: str
    last_run_at: int | None = None
    ok: bool | None = None
    error: str | None = None
    result: str | None = None
    runs: int = 0
    cursor: str | None = None


def load_state(conn: sqlite3.Connection, name: str) -> JobState:
    r = conn.execute("SELECT * FROM job_state WHERE name = ?", (name,)).fetchone()
    if not r:
        return JobState(name)
    return JobState(name, r["last_run_at"], None if r["ok"] is None else bool(r["ok"]),
                    r["error"], r["result"], r["runs"], r["cursor"])


def save_state(conn: sqlite3.Connection, s: JobState) -> None:
    with conn:
        conn.execute(
            "INSERT INTO job_state(name, last_run_at, ok, error, result, runs, cursor) VALUES (?, ?, ?, ?, ?, ?, ?)"
            " ON CONFLICT(name) DO UPDATE SET last_run_at = excluded.last_run_at, ok = excluded.ok,"
            " error = excluded.error, result = excluded.result, runs = excluded.runs, cursor = excluded.cursor",
            (s.name, s.last_run_at, s.ok, s.error, s.result, s.runs, s.cursor),
        )


def load_snapshot(conn: sqlite3.Connection) -> dict:
    """读取 MCP 信息汇总任务保存在 job_state.cursor 中的最新快照。"""
    return json_dict(load_state(conn, "sources").cursor)
