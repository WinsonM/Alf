"""多平台消息网关底座：统一抽象所有聊天渠道（iMessage / Telegram / 未来更多平台）。"""
from __future__ import annotations

from typing import Any, Protocol

from .base import BaseChannel as BaseChannel, ChannelError as ChannelError


class Channel(Protocol):
    name: str
    label: str
    status: dict[str, Any]

    def start(self) -> None: ...
    def stop(self) -> None: ...
    def is_alive(self) -> bool: ...


class ChannelRouter:
    """管理所有已启用的消息渠道：统一启停、状态汇总与多渠道推送。"""

    def __init__(self, channels: list[Channel] | None = None) -> None:
        self._channels: dict[str, Channel] = {}
        for ch in channels or []:
            self.register(ch)

    def register(self, channel: Channel) -> None:
        self._channels[channel.name] = channel

    def get(self, name: str) -> Channel | None:
        return self._channels.get(name)

    @property
    def all(self) -> list[Channel]:
        return list(self._channels.values())

    def start_all(self) -> None:
        for ch in self._channels.values():
            ch.start()

    def stop_all(self) -> None:
        for ch in self._channels.values():
            ch.stop()

    def statuses(self) -> list[dict[str, Any]]:
        return [
            {"name": ch.name, "label": ch.label, "configured": True, **(ch.status or {})}
            for ch in self._channels.values()
        ]
