"""macOS「信息」App 底层读写：只读查询 chat.db、解码 NSArchiver typedstream、经 AppleScript 发送 iMessage。"""
from __future__ import annotations

import os
import sqlite3
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

from alf.config import normalize_handle
from alf.media import attachments as media
from .base import ChannelError

ONE_TO_ONE = 45  # chat.style：45 是一对一，43 是群聊

SEND_SCRIPT = """
on run {targetHandle, messageText}
    tell application "Messages"
        set targetService to 1st account whose service type = iMessage
        send messageText to participant targetHandle of targetService
    end tell
end run
"""
COUNT_ACCOUNTS_SCRIPT = 'tell application "Messages" to return count of (accounts whose service type = iMessage)'


@dataclass
class Attachment:
    path: Path | None
    kind: str | None


@dataclass
class Incoming:
    rowid: int
    text: str
    handle: str
    has_attachments: bool
    attachments: list[Attachment] = field(default_factory=list)
    quoted: str | None = None


@dataclass
class Reaction:
    rowid: int
    kind: int
    target: str


def decode_attributed_body(blob: bytes | None) -> str | None:
    """从「信息」存的 NSArchiver typedstream 富文本归档里取出纯文本。"""
    if not blob:
        return None
    i = blob.find(b"NSString")
    if i < 0:
        return None
    i = blob.find(b"\x84\x01+", i)
    if i < 0:
        return None
    i += 3
    if i >= len(blob):
        return None
    n = blob[i]
    if n == 0x81:
        n, i = int.from_bytes(blob[i + 1 : i + 3], "little"), i + 3
    elif n == 0x82:
        n, i = int.from_bytes(blob[i + 1 : i + 5], "little"), i + 5
    else:
        i += 1
    return blob[i : i + n].decode("utf-8", "replace") or None


def _apple_time(value) -> int | None:
    if not value:
        return None
    return int((value / 1e9 if value > 1e12 else value) + 978307200)


class ChatDB:
    """「信息」数据库的只读视图。每次查询新开一个连接，避免长连接读到旧快照。"""

    def __init__(self, path: Path):
        self.path = path

    def _connect(self) -> sqlite3.Connection:
        try:
            conn = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True, timeout=3)
            conn.row_factory = sqlite3.Row
            conn.execute("SELECT 1 FROM message LIMIT 1")
            return conn
        except sqlite3.Error as e:
            raise ChannelError(self._why_unreadable(e)) from e

    def _why_unreadable(self, error: sqlite3.Error) -> str:
        try:
            with open(self.path, "rb") as f:
                f.read(16)
        except FileNotFoundError:
            return f"找不到「信息」数据库 {self.path}：这台 Mac 的「信息」App 还没登录过"
        except PermissionError:
            return (
                "读不了「信息」数据库：需要在 系统设置 → 隐私与安全性 → 完全磁盘访问权限 里加上运行 Alf 的 python"
                f"（{os.path.realpath(sys.executable)}），加完后重启服务"
            )
        except OSError as e:
            return f"读不了「信息」数据库：{e}"
        return f"「信息」数据库能打开，但读取失败：{error}"

    def max_rowid(self) -> int:
        conn = self._connect()
        try:
            return conn.execute("SELECT COALESCE(MAX(ROWID), 0) FROM message").fetchone()[0]
        finally:
            conn.close()

    def new_messages(self, after: int, owners: tuple[str, ...], reactions: list[Reaction] | None = None) -> tuple[list[Incoming], int]:
        conn = self._connect()
        try:
            have = {r["name"] for r in conn.execute("PRAGMA table_info(message)")}
            extra = "".join(
                f", {'m.' + c if c in have else 'NULL'} AS {c}"
                for c in ("is_audio_message", "associated_message_guid", "thread_originator_guid")
            )
            rows = conn.execute(
                "SELECT m.ROWID AS rowid, m.text, m.attributedBody, m.is_from_me, m.cache_has_attachments,"
                f"       m.associated_message_type, m.item_type, h.id AS handle, c.style{extra}"
                " FROM message m"
                " LEFT JOIN handle h ON h.ROWID = m.handle_id"
                " LEFT JOIN chat_message_join j ON j.message_id = m.ROWID"
                " LEFT JOIN chat c ON c.ROWID = j.chat_id"
                " WHERE m.ROWID > ? ORDER BY m.ROWID",
                (after,),
            ).fetchall()
            out, last = [], after
            for r in rows:
                last = max(last, r["rowid"])
                if r["is_from_me"] or not r["handle"] or normalize_handle(r["handle"]) not in owners:
                    continue
                if r["style"] not in (None, ONE_TO_ONE):
                    continue
                if r["associated_message_type"]:
                    if reactions is not None and (target := self._reacted_to(conn, r["associated_message_guid"])):
                        reactions.append(Reaction(r["rowid"], r["associated_message_type"], target))
                    continue
                if r["item_type"]:
                    continue
                text = (r["text"] or decode_attributed_body(r["attributedBody"]) or "").replace("￼", "").strip()
                has = bool(r["cache_has_attachments"])
                out.append(
                    Incoming(
                        r["rowid"], text, r["handle"], has,
                        self._attachments(conn, r["rowid"], bool(r["is_audio_message"])) if has else [],
                        quoted=self._text_of(conn, r["thread_originator_guid"]),
                    )
                )
        except sqlite3.Error as e:
            raise ChannelError(f"查询「信息」数据库失败：{e}") from e
        finally:
            conn.close()
        return out, last

    def recent(self, owners: tuple[str, ...], limit: int = 8) -> list[dict]:
        conn = self._connect()
        try:
            have = {r["name"] for r in conn.execute("PRAGMA table_info(message)")}
            a_have = {r["name"] for r in conn.execute("PRAGMA table_info(attachment)")}
            cols = "".join(
                f", {'m.' + c if c in have else 'NULL'} AS {c}"
                for c in ("is_audio_message", "service", "date", "balloon_bundle_id", "thread_originator_guid")
            )
            rows = conn.execute(
                "SELECT m.ROWID AS rowid, m.text, m.attributedBody, m.is_from_me, m.cache_has_attachments,"
                f"       m.associated_message_type, m.item_type, h.id AS handle, c.style{cols}"
                " FROM message m LEFT JOIN handle h ON h.ROWID = m.handle_id"
                " LEFT JOIN chat_message_join j ON j.message_id = m.ROWID LEFT JOIN chat c ON c.ROWID = j.chat_id"
                " ORDER BY m.ROWID DESC LIMIT ?",
                (limit,),
            ).fetchall()
            out = []
            for r in rows:
                mine = bool(r["handle"]) and normalize_handle(r["handle"]) in owners
                verdict = (
                    "跳过：是这台 Mac 自己发出的" if r["is_from_me"] else
                    "跳过：发信地址不在「主人」名单里" if not mine else
                    "跳过：不是一对一聊天" if r["style"] not in (None, ONE_TO_ONE) else
                    f"跳过：是对某条消息的回应（类型 {r['associated_message_type']}）" if r["associated_message_type"] else
                    f"跳过：系统事件（类型 {r['item_type']}）" if r["item_type"] else "会处理"
                )
                text = (r["text"] or decode_attributed_body(r["attributedBody"]) or "").replace("￼", "").strip()
                extra = "".join(
                    f", {'a.' + c if c in a_have else 'NULL'} AS {c}"
                    for c in ("uti", "transfer_state", "total_bytes", "created_date", "start_date")
                )
                files = []
                for a in conn.execute(
                    f"SELECT a.filename, a.mime_type{extra} FROM attachment a JOIN message_attachment_join j"
                    " ON j.attachment_id = a.ROWID WHERE j.message_id = ? ORDER BY a.ROWID",
                    (r["rowid"],),
                ):
                    path = Path(a["filename"]).expanduser() if a["filename"] else None
                    files.append({
                        "kind": media.kind_of(path, a["mime_type"] or "", bool(r["is_audio_message"])),
                        "mime": a["mime_type"], "uti": a["uti"],
                        "ext": path.suffix.lower() if path else None,
                        "transfer_state": a["transfer_state"], "bytes": a["total_bytes"],
                        "created_here": _apple_time(a["created_date"]),
                        "download_started": _apple_time(a["start_date"]),
                        "on_disk": bool(path and path.is_file() and path.stat().st_size > 0),
                    })
                out.append({
                    "rowid": r["rowid"], "at": _apple_time(r["date"]),
                    "from_me": bool(r["is_from_me"]), "from_owner": mine,
                    "address_kind": None if not r["handle"] else "邮箱" if "@" in r["handle"] else "电话",
                    "service": r["service"], "one_to_one": r["style"] in (None, ONE_TO_ONE),
                    "associated_message_type": r["associated_message_type"], "item_type": r["item_type"],
                    "app": r["balloon_bundle_id"], "text_chars": len(text),
                    "is_reply": bool(r["thread_originator_guid"]),
                    "quoted_found": bool(self._text_of(conn, r["thread_originator_guid"])) if r["thread_originator_guid"] else None,
                    "has_attachments": bool(r["cache_has_attachments"]), "attachments": files, "verdict": verdict,
                })
            return out
        except sqlite3.Error as e:
            raise ChannelError(f"查询「信息」数据库失败：{e}") from e
        finally:
            conn.close()

    @staticmethod
    def _attachments(conn: sqlite3.Connection, rowid: int, audio_message: bool) -> list[Attachment]:
        try:
            rows = conn.execute(
                "SELECT a.filename, a.mime_type FROM attachment a JOIN message_attachment_join j ON j.attachment_id = a.ROWID"
                " WHERE j.message_id = ? ORDER BY a.ROWID",
                (rowid,),
            ).fetchall()
        except sqlite3.Error:
            return []
        out = []
        for r in rows:
            path = Path(r["filename"]).expanduser() if r["filename"] else None
            out.append(Attachment(path, media.kind_of(path, r["mime_type"] or "", audio_message)))
        return out

    @staticmethod
    def _reacted_to(conn: sqlite3.Connection, reference: str | None) -> str | None:
        if not reference:
            return None
        return ChatDB._text_of(conn, reference.rpartition("/")[2].removeprefix("bp:"))

    @staticmethod
    def _text_of(conn: sqlite3.Connection, guid: str | None) -> str | None:
        if not guid:
            return None
        try:
            row = conn.execute("SELECT text, attributedBody FROM message WHERE guid = ?", (guid,)).fetchone()
        except sqlite3.Error:
            return None
        return ((row["text"] or decode_attributed_body(row["attributedBody"]) or "").replace("￼", "").strip() or None) if row else None


def explain_osascript(stderr: str) -> str:
    err = " ".join(stderr.split())
    if "-1743" in err or "Not authorized" in err:
        return "没有控制「信息」App 的权限：系统设置 → 隐私与安全性 → 自动化，给 python 勾上「信息」"
    if "-1728" in err or "Can’t get" in err or "Can't get" in err:
        return f"「信息」App 发不到这个地址，确认它已登录 Alf 的 Apple ID、地址写对了（{err[:120]}）"
    if "-600" in err or "isn’t running" in err or "isn't running" in err:
        return "「信息」App 没有运行，而且启动不了"
    return f"发送失败：{err[:200] or '未知错误'}"


def send(handle: str, text: str) -> None:
    """让「信息」App 发一条 iMessage。地址和正文作为参数传给脚本，不拼进脚本文本里。"""
    try:
        r = subprocess.run(["osascript", "-e", SEND_SCRIPT, handle, text], capture_output=True, text=True, timeout=30)
    except subprocess.TimeoutExpired as e:
        raise ChannelError("「信息」App 没有响应") from e
    except OSError as e:
        raise ChannelError(f"运行不了 osascript：{e}") from e
    if r.returncode != 0:
        raise ChannelError(explain_osascript(r.stderr))


def imessage_account_count() -> int:
    """「信息」App 里登录了几个 iMessage 账号。"""
    try:
        r = subprocess.run(["osascript", "-e", COUNT_ACCOUNTS_SCRIPT], capture_output=True, text=True, timeout=30)
    except (subprocess.TimeoutExpired, OSError) as e:
        raise ChannelError(f"问不到「信息」App：{e}") from e
    if r.returncode != 0:
        raise ChannelError(explain_osascript(r.stderr))
    return int(r.stdout.strip() or 0)
