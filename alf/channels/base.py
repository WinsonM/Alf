"""多平台消息网关公共基类：统一轮询生命周期、回执气泡拆发、断点续传、防刷屏限流与引用对齐。"""
from __future__ import annotations

import logging
import sqlite3
import threading
import time
from collections import deque
from pathlib import Path
from typing import Callable

from alf.config import Settings
from alf.media import asr, attachments as media
from alf.storage import db
from alf.storage.state import JobState, load_state, save_state
from alf.text import bubbles, typing_pause
from alf.types import Quoted, Reply, Turn

MAX_SENDS_PER_MINUTE = 20
PAUSE_AFTER_FLOOD = 300
STALE_AFTER = 6 * 3600
QUOTED_CHARS = 300
OUTGOING_PREFIX = {
    "reminder": "⏰ 提醒：",
    "briefing": "☀️ ",
    "digest": "📝 ",
    "email": "📧 ",
    "calendar": "📅 ",
    "followup": "",
}


class ChannelError(RuntimeError):
    """渠道本轮收发失败，错误说明可直接展示给用户。"""


def format_outgoing(kind: str, text: str) -> str:
    return OUTGOING_PREFIX.get(kind, "") + text


class BaseChannel:
    """所有聊天渠道的共享骨架：由后台守护线程驱动 step()，出站统一消费 episodes 待发队列。"""

    name: str = ""
    label: str = ""

    def __init__(
        self,
        cfg: Settings,
        handle: Callable[[Turn, Callable[[Reply], None]], Reply] | None,
        *,
        poll: float,
        clock: Callable[[], float] = time.time,
        recognizer=None,
        pause: Callable[[float], None] = time.sleep,
        log: logging.Logger,
    ) -> None:
        self.cfg = cfg
        self.handle = handle
        self.poll = poll
        self.clock = clock
        self.recognizer = recognizer
        self.pause = pause
        self._log = log
        self.status: dict = {
            "ok": None, "error": None, "last_inbound": None,
            "last_outbound": None, "last_poll": None,
        }
        self._halt = threading.Event()
        self._thread: threading.Thread | None = None
        self._conn: sqlite3.Connection | None = None
        self._sent_at: deque[float] = deque()
        self._parts_sent: dict[int, int] = {}
        self._retry_at = 0.0
        self._failures = 0

    def start(self) -> None:
        if self.is_alive():
            return
        self._halt.clear()
        self._thread = threading.Thread(target=self.run, daemon=True, name=f"alf-{self.name}")
        self._thread.start()

    def stop(self) -> None:
        self._halt.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def is_alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def run(self) -> None:
        try:
            while not self._halt.is_set():
                try:
                    self.step()
                except Exception:
                    self._log.exception("%s 这一轮出错，下一轮继续", self.label or self.name)
                self._halt.wait(self.poll)
        finally:
            if self._conn is not None:
                self._conn.close()
                self._conn = None

    def step(self) -> None:
        if self._conn is None:
            self._conn = db.connect(self.cfg.db_path)
        if self.clock() < self._retry_at:
            return
        self.status["last_poll"] = int(self.clock())
        try:
            self._inbound()
            self._outbound()
        except ChannelError as e:
            self._failures += 1
            self._retry_at = max(self._retry_at, self.clock() + min(5 * 2 ** self._failures, 300))
            if self.status["error"] != str(e):
                self._log.warning("%s：%s", self.label or self.name, e)
            self.status.update(ok=False, error=str(e))
        else:
            self._failures = 0
            self.status.update(ok=True, error=None)

    def _inbound(self) -> None:
        raise NotImplementedError

    def _send_part(self, part: str, *, index: int) -> None:
        raise NotImplementedError

    def _dispatch_turn(self, turn: Turn | str | None, quoted_text: str | None = None) -> None:
        if turn is None:
            return
        if isinstance(turn, str):
            self._queue(turn)
            self._outbound()
            return
        if quoted_text:
            turn.reply_to = self._quoted(quoted_text)
        failed: list[ChannelError] = []

        def deliver(reply: Reply) -> None:
            try:
                self._outbound()
            except ChannelError as e:
                failed.append(e)

        try:
            if self.handle is not None:
                self.handle(turn, deliver)
        except Exception:
            self._log.exception("%s 处理消息时出错", self.label or self.name)
            self._queue("我刚才出了点问题，没处理好这条消息，再发一次试试？")
        if failed:
            raise failed[0]

    def _transcribe_voice(self, src: Path, extra_text: str = "", *, notify_download: bool = False) -> Turn | str:
        if self.recognizer is None:
            return "语音我现在听不了，先打字跟我说吧。"
        if notify_download and not self.recognizer.cached():
            self._queue("收到语音。第一次听要先下载识别模型（几百 MB），可能要等几分钟。")
            try:
                self._outbound()
            except ChannelError:
                pass
        try:
            attachment_id, heard = asr.transcribe_voice(
                self._conn, self.recognizer, src, self.cfg.attachment_dir, convert_wav=True,
            )
        except media.MediaError:
            raise
        except Exception as e:
            self._log.exception("语音识别失败")
            return f"这条语音没识别成（{type(e).__name__}），先打字跟我说吧。"
        if not heard.text:
            return "这条语音我没听清，再说一遍或者打字？"
        return Turn(
            " ".join(filter(None, [heard.text, extra_text])),
            source="voice", attachment_id=attachment_id,
            asr_confidence=heard.confidence, channel=self.name,
        )

    def _sent_episode(self, text: str) -> sqlite3.Row | None:
        rows = self._conn.execute(
            "SELECT id, kind, text FROM episodes WHERE role = 'alf' AND channel = ? AND delivered_at > 0"
            " ORDER BY id DESC LIMIT 200",
            (self.name,),
        ).fetchall()
        said = text.strip()
        return next(
            (row for row in rows
             if format_outgoing(row["kind"], row["text"]).strip() == said
             or said in (part.strip() for part in bubbles(row["kind"], row["text"]))),
            None,
        )

    def _quoted(self, text: str | None) -> Quoted | None:
        if not text:
            return None
        row = self._sent_episode(text)
        if row:
            return Quoted(text[:QUOTED_CHARS], row["id"], row["kind"], mine=True)
        own = self._conn.execute(
            "SELECT 1 FROM episodes WHERE role = 'user' AND channel = ? AND text = ? ORDER BY id DESC LIMIT 1",
            (self.name, text.strip()),
        ).fetchone()
        return Quoted(text[:QUOTED_CHARS], mine=False if own else None)

    def _load_state(self) -> JobState:
        return load_state(self._conn, self.name)

    def _save_cursor(self, state: JobState, value: int) -> None:
        state.cursor = str(value)
        save_state(self._conn, state)

    def _queue(self, text: str) -> None:
        with self._conn:
            self._conn.execute(
                "INSERT INTO episodes(session_id, role, text, created_at, channel) VALUES ('system', 'alf', ?, ?, ?)",
                (text, int(self.clock()), self.name),
            )

    def _outbound(self) -> None:
        now = self.clock()
        rows = self._conn.execute(
            "SELECT id, kind, text, created_at FROM episodes WHERE role = 'alf' AND channel = ? AND delivered_at IS NULL"
            " ORDER BY id LIMIT 20",
            (self.name,),
        ).fetchall()
        for r in rows:
            if now - r["created_at"] > STALE_AFTER:
                self._mark(r["id"], 0)
                self._log.warning("消息 #%d 积压太久，放弃发送", r["id"])
                continue
            while self._sent_at and now - self._sent_at[0] > 60:
                self._sent_at.popleft()
            if len(self._sent_at) >= MAX_SENDS_PER_MINUTE:
                self._retry_at = now + PAUSE_AFTER_FLOOD
                raise ChannelError(f"一分钟内要发的消息超过 {MAX_SENDS_PER_MINUTE} 条，暂停 5 分钟（怕是出了循环）")
            parts = bubbles(r["kind"], r["text"])
            parts[0] = format_outgoing(r["kind"], parts[0])
            for i, part in enumerate(parts):
                if i < self._parts_sent.get(r["id"], 0):
                    continue
                try:
                    self._send_part(part, index=i)
                except ChannelError:
                    self._parts_sent[r["id"]] = i
                    with self._conn:
                        self._conn.execute("UPDATE episodes SET send_attempts = send_attempts + 1 WHERE id = ?", (r["id"],))
                    raise
            self._parts_sent.pop(r["id"], None)
            self._mark(r["id"], int(now))
            self._sent_at.append(now)
            self.status["last_outbound"] = int(now)

    def _mark(self, episode_id: int, delivered_at: int) -> None:
        with self._conn:
            self._conn.execute("UPDATE episodes SET delivered_at = ? WHERE id = ?", (delivered_at, episode_id))

    @staticmethod
    def typing_delay(part: str) -> float:
        return typing_pause(part)
