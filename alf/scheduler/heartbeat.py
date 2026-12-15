"""心跳：一个常驻线程，每隔几秒醒一次，看哪些任务到点了就跑。"""
from __future__ import annotations

import logging
import sqlite3
import threading
from dataclasses import dataclass, field
from datetime import datetime, time, timedelta
from typing import Any, Callable

from alf import prefs
from alf.config import Settings
from alf.connectors import ConnectorError
from alf.memory import lessons
from alf.models.decide import Decider, DecisionError
from alf.storage import db, timeline
from alf.storage.state import JobState as JobState, load_state as load_state, save_state as save_state

log = logging.getLogger("alf.heartbeat")

MAX_BACKOFF = 12   # 连续失败时，重试间隔最多拉长到原来的 12 倍（5 分钟的任务 → 1 小时）


@dataclass
class Job:
    """一个周期任务。every（每隔几秒）和 daily_at（每天几点）二选一。"""

    name: str
    label: str
    run: Callable[[JobContext], str | None]
    every: float | None = None
    daily_at: time | None = None

    def schedule_text(self) -> str:
        if self.daily_at is not None:
            return f"每天 {self.daily_at:%H:%M}"
        if self.every >= 3600:
            return f"每 {self.every / 3600:g} 小时"
        if self.every >= 60:
            return f"每 {self.every / 60:g} 分钟"
        return f"每 {self.every:g} 秒"


@dataclass
class JobContext:
    """任务运行时拿到的上下文。conn 和 decider 属于心跳线程，不要跨线程保存。"""

    conn: sqlite3.Connection
    cfg: Settings
    now: datetime
    decider: Decider
    cursor: str | None
    on_post: Callable[[str, str], None] | None = None
    prefs: dict = field(default_factory=dict)
    llm: Any = None
    forced: bool = False

    def post(self, kind: str, text: str) -> int:
        row = timeline.post(self.conn, kind, text, int(self.now.timestamp()), self.cfg.push_channel)
        if self.on_post:
            self.on_post(kind, text)
        return row

    def rules_block(self, where: str) -> str:
        """拼接作用于 where 的用户个人要求后缀。"""
        return lessons.block(self.conn, where)


def is_due(job: Job, last_run: datetime | None, now: datetime) -> bool:
    if job.daily_at is None:
        return last_run is None or (now - last_run).total_seconds() >= job.every
    at = now.replace(hour=job.daily_at.hour, minute=job.daily_at.minute, second=0, microsecond=0)
    return now >= at and (last_run is None or last_run < at)


def next_run(job: Job, last_run: datetime | None, now: datetime) -> datetime:
    if job.daily_at is None:
        return now if last_run is None else last_run + timedelta(seconds=job.every)
    at = now.replace(hour=job.daily_at.hour, minute=job.daily_at.minute, second=0, microsecond=0)
    if is_due(job, last_run, now):
        return now
    return at if now < at else at + timedelta(days=1)


def job_status(conn: sqlite3.Connection, jobs: list[Job], now: datetime) -> list[dict]:
    """给状态面板用：每个任务上次什么时候跑的、成没成、下次什么时候跑。"""
    out = []
    for job in jobs:
        s = load_state(conn, job.name)
        last = datetime.fromtimestamp(s.last_run_at, now.tzinfo) if s.last_run_at else None
        out.append({
            "name": job.name, "label": job.label, "schedule": job.schedule_text(),
            "last_run": s.last_run_at, "ok": s.ok, "error": s.error, "result": s.result,
            "runs": s.runs, "next_run": int(next_run(job, last, now).timestamp()),
        })
    return out


class Heartbeat(threading.Thread):
    def __init__(
        self,
        cfg: Settings,
        jobs: list[Job] | Callable[[dict], list[Job]],
        make_decider: Callable[[sqlite3.Connection], Decider],
        on_post: Callable[[str, str], None] | None = None,
        make_llm: Callable[[sqlite3.Connection], Any] | None = None,
        name: str = "alf-heartbeat",
    ):
        super().__init__(daemon=True, name=name)
        self.cfg, self.make_decider, self.on_post, self.make_llm = cfg, make_decider, on_post, make_llm
        self._llm = None
        self._jobs_for = jobs if callable(jobs) else None
        self.jobs: list[Job] = jobs(prefs.defaults(cfg)) if callable(jobs) else jobs
        self.last_tick: datetime | None = None
        self._halt = threading.Event()
        self._lock = threading.Lock()
        self._requested: set[str] = set()
        self._failures: dict[str, int] = {}
        self._conn: sqlite3.Connection | None = None
        self._decider: Decider | None = None

    def run(self) -> None:
        while not self._halt.is_set():
            try:
                if self._conn is None:
                    self._conn = db.connect(self.cfg.db_path)
                    self._decider = self.make_decider(self._conn)
                    self._llm = self.make_llm(self._conn) if self.make_llm else None
                self.tick(prefs.now_in(self._conn, self.cfg))
            except Exception:
                log.exception("这一轮心跳失败，下一轮继续")
            self._halt.wait(self.cfg.heartbeat_tick)

    def stop(self) -> None:
        self._halt.set()

    def request(self, name: str) -> bool:
        if not any(j.name == name for j in self.jobs):
            return False
        with self._lock:
            self._requested.add(name)
        return True

    def tick(self, now: datetime) -> None:
        if self._conn is None:
            self._conn = db.connect(self.cfg.db_path)
            self._decider = self.make_decider(self._conn)
            self._llm = self.make_llm(self._conn) if self.make_llm else None
        with self._lock:
            forced, self._requested = self._requested, set()
        current = prefs.load(self._conn, self.cfg)
        if self._jobs_for:
            self.jobs = self._jobs_for(current)
        for job in self.jobs:
            state = load_state(self._conn, job.name)
            last = datetime.fromtimestamp(state.last_run_at, now.tzinfo) if state.last_run_at else None
            if job.name not in forced:
                if not is_due(job, last, now):
                    continue
                wait = job.every * min(2 ** self._failures.get(job.name, 0), MAX_BACKOFF) if job.every else 0
                if last and (now - last).total_seconds() < wait:
                    continue
            ctx = JobContext(
                self._conn, self.cfg, now, self._decider, state.cursor,
                self.on_post, current, self._llm, forced=job.name in forced,
            )
            try:
                result = job.run(ctx)
            except Exception as e:
                state.ok = False
                state.error = str(e) if isinstance(e, (ConnectorError, DecisionError)) else f"{type(e).__name__}: {e}"
                self._failures[job.name] = self._failures.get(job.name, 0) + 1
                log.warning("任务 %s 失败（连续第 %d 次）：%s", job.name, self._failures[job.name], state.error)
            else:
                self._failures.pop(job.name, None)
                state.ok, state.error, state.cursor = True, None, ctx.cursor
                if result:
                    state.result = result
                    log.info("任务 %s：%s", job.name, result)
            state.last_run_at = int(now.timestamp())
            state.runs += 1
            save_state(self._conn, state)
        self.last_tick = now
