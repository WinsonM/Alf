"""iMessage 渠道适配器：基于 BaseChannel 与 macOS「信息」App（apple_messages）收发消息。"""
from __future__ import annotations

import logging
import time
from collections import deque
from pathlib import Path
from typing import Callable

from alf.companion import feedback, mood
from alf.config import Settings
from alf.media import attachments as media
from alf.memory import lessons
from alf.types import Reply, Turn
from .apple_messages import (
    COUNT_ACCOUNTS_SCRIPT as COUNT_ACCOUNTS_SCRIPT,
    ONE_TO_ONE as ONE_TO_ONE,
    SEND_SCRIPT as SEND_SCRIPT,
    Attachment,
    ChatDB as ChatDB,
    Incoming,
    Reaction,
    decode_attributed_body as decode_attributed_body,
    explain_osascript as explain_osascript,
    imessage_account_count as imessage_account_count,
    send as send,
)
from .base import (
    MAX_SENDS_PER_MINUTE as MAX_SENDS_PER_MINUTE,
    OUTGOING_PREFIX as OUTGOING_PREFIX,
    PAUSE_AFTER_FLOOD as PAUSE_AFTER_FLOOD,
    QUOTED_CHARS as QUOTED_CHARS,
    STALE_AFTER as STALE_AFTER,
    BaseChannel,
    ChannelError as ChannelError,
    format_outgoing as format_outgoing,
)

log = logging.getLogger("alf.imessage")

CHANNEL = "imessage"
ECHO_WINDOW = 120
UNSUPPORTED = "这种附件我还看不了，目前能看图片、能听语音。"
MAX_IMAGES = 3
ATTACHMENT_WAIT = 6.0


class IMessageChannel(BaseChannel):
    """循环把主人新发来的 iMessage 交给 Alf，并把 episodes 待发队列送出。"""

    name = CHANNEL
    label = "iMessage"

    def __init__(
        self,
        cfg: Settings,
        handle: Callable[[Turn, Callable[[Reply], None]], Reply] | None,
        sender: Callable[[str, str], None] = send,
        chatdb: ChatDB | None = None,
        clock: Callable[[], float] = time.time,
        recognizer=None,
        pause: Callable[[float], None] = time.sleep,
    ) -> None:
        assert cfg.imessage is not None
        super().__init__(cfg, handle, poll=cfg.imessage.poll, clock=clock, recognizer=recognizer, pause=pause, log=log)
        self.im = cfg.imessage
        self.sender = sender
        self.chatdb = chatdb or ChatDB(self.im.db_path)
        self._recent_out: deque[tuple[float, str]] = deque(maxlen=50)

    def _inbound(self) -> None:
        state = self._load_state()
        if state.cursor is None:
            self._save_cursor(state, self.chatdb.max_rowid())
            return
        reactions: list[Reaction] = []
        messages, last = self.chatdb.new_messages(int(state.cursor), self.im.owners, reactions)
        for r in reactions:
            self._react(r)
        for m in messages:
            self._save_cursor(state, m.rowid)
            if m.text and self._is_echo(m.text):
                continue
            self.status["last_inbound"] = int(self.clock())
            self._dispatch_turn(self._turn_for(m), quoted_text=m.quoted)
        if last > int(state.cursor):
            self._save_cursor(state, last)

    def _turn_for(self, m: Incoming) -> Turn | str | None:
        audio = [a for a in m.attachments if a.kind == "audio"]
        images = [a for a in m.attachments if a.kind == "image"]
        try:
            if audio:
                src = self._fetch(audio[0])
                if src is None:
                    return "这条语音还没下载到这台 Mac 上，过几秒再发一次？"
                return self._transcribe_voice(src, m.text, notify_download=True)
            if images:
                return self._pictures(m, images[:MAX_IMAGES])
        except media.MediaError as e:
            return f"{e}，换一种方式发给我试试？"
        except OSError as e:
            log.warning("读附件失败：%s", e)
            return "这个附件我读不出来，再发一次试试？"
        if m.text:
            return Turn(m.text, channel=CHANNEL)
        return UNSUPPORTED if m.has_attachments else None

    def _fetch(self, a: Attachment) -> Path | None:
        if a.path is None:
            return None
        root = self.im.attachments_root.resolve()
        path = a.path.resolve()
        if root not in path.parents:
            log.warning("附件不在「信息」的附件目录里，没有读：%s", a.path.name)
            return None
        deadline = time.monotonic() + ATTACHMENT_WAIT
        while not (path.is_file() and path.stat().st_size > 0):
            if time.monotonic() >= deadline:
                return None
            time.sleep(0.25)
        return path

    def _pictures(self, m: Incoming, items: list[Attachment]) -> Turn | str:
        views, first = [], None
        for a in items:
            src = self._fetch(a)
            if src is None:
                continue
            attachment_id, stored = media.store(self._conn, src, self.cfg.attachment_dir, "image")
            views.append(media.to_jpeg(stored))
            first = first or attachment_id
        if not views:
            return "图片还没下载到这台 Mac 上，过几秒再发一次？"
        return Turn(m.text, attachment_id=first, channel=CHANNEL, images=views)

    def _react(self, r: Reaction) -> None:
        row = self._sent_episode(r.target)
        episode = row["id"] if row else None
        outcome = feedback.from_tapback(self._conn, r.kind, episode, int(self.clock()))
        if outcome:
            log.info("收到评价：%s（消息 #%s）", outcome, episode)
            lessons.note_rating(self._conn, episode, -1 if outcome == "down" else None, "👎", int(self.clock()))
        if outcome == "down":
            mood.strain(self._conn, int(self.clock()), "对一条消息点了 👎")
        elif outcome == "up":
            mood.ease(self._conn, int(self.clock()))

    def _is_echo(self, text: str) -> bool:
        now = self.clock()
        return any(now - at < ECHO_WINDOW and sent == text for at, sent in self._recent_out)

    def _send_part(self, part: str, *, index: int) -> None:
        if index:
            self.pause(self.typing_delay(part))
        self.sender(self.im.owners[0], part)
        self._recent_out.append((self.clock(), part))
