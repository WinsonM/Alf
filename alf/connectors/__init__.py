"""连接器：纯传输层，把外部新消息（IMAP 收信）拉进 Alf，以及 SMTP 发信检测。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol

from alf.config import EmailConfig, Settings


@dataclass
class Item:
    external_id: str
    sender: str
    title: str
    snippet: str
    received_at: int | None
    body: str = ""
    reply_to: str = ""
    message_id: str = ""
    references: str = ""


def sender_name(sender: str | None, limit: int = 16) -> str:
    """发件人的名字：有名字用名字，没有就用地址 @ 前面那段。"""
    sender = sender or ""
    name = sender.split("<")[0].strip().strip('"')
    return (name or sender.strip("<>").split("@")[0])[:limit] or "（未知发件人）"


class ConnectorError(RuntimeError):
    """连接器这次没拉成功。消息是给用户看的。"""


class Connector(Protocol):
    name: str
    kind: str
    label: str
    every: float

    def fetch_new(self, cursor: str | None) -> tuple[list[Item], str | None]: ...


def build(cfg: Settings) -> list[Connector]:
    from .email_imap import ImapEmail

    return [ImapEmail(mailbox) for mailbox in cfg.mailboxes]


def check_mailboxes(
    cfg: Settings,
    *,
    check_inbox: Callable[[EmailConfig], object] | None = None,
    check_outbox: Callable[[EmailConfig], None] | None = None,
) -> list[dict]:
    """逐个邮箱测试收信与发信连接（server 与 CLI 共用）。"""
    from . import email_smtp
    from .email_imap import ImapEmail

    inbox_fn = check_inbox or (lambda box: ImapEmail(box).preview(1))
    outbox_fn = check_outbox or email_smtp.check
    results = []
    for box in cfg.mailboxes:
        row = {"name": box.name, "label": box.label, "user": box.user, "receive": None, "send": None}
        for part, fn in (("receive", inbox_fn), ("send", outbox_fn)):
            try:
                fn(box)
                row[part] = "ok"
            except ConnectorError as e:
                row[part] = str(e)
        results.append(row)
    return results
