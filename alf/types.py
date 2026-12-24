"""跨层共享的核心消息、回执与工具执行状态类型（零业务依赖）。"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable


@dataclass
class Quoted:
    """用户在渠道里长按某条消息点「回复」时，被回复的那一条。"""
    text: str
    episode_id: int | None = None
    kind: str | None = None
    mine: bool | None = None


@dataclass
class Turn:
    text: str
    source: str = "text"               # "text" | "voice"
    attachment_id: str | None = None
    asr_confidence: float | None = None
    channel: str | None = None
    images: list[Path] = field(default_factory=list)
    reply_to: Quoted | None = None


@dataclass
class Reply:
    text: str
    intent: str | None = None
    confidence: float | None = None


@dataclass
class ToolTrace:
    tool: str
    args: dict
    ok: bool
    summary: str = ""


@dataclass(frozen=True)
class ToolIssue:
    status: str
    code: str
    message: str

    def reported_in(self, text: str) -> bool:
        simplify = str.maketrans("", "", "。！？!?\n ")
        return self.message.translate(simplify) in text.translate(simplify)

    def result(self) -> dict:
        return {"error": self.message, "status": self.status, "reason_code": self.code}


@dataclass
class Done:
    """代码实际办成的一件事。line 是程序生成的回执；show 决定是否附在回复末尾。"""
    line: str
    show: bool = True
    reminder: Any = None


@dataclass
class Changes:
    """单轮对话中代码实际完成的改动、轨迹与阻塞状态。"""
    done: list[Done] = field(default_factory=list)
    drafts: list[int] = field(default_factory=list)
    owed: list = field(default_factory=list)
    already: list[str] = field(default_factory=list)
    trace: list[ToolTrace] = field(default_factory=list)
    issues: list[ToolIssue] = field(default_factory=list)
    searches: int = 0
    exhausted: bool = False
    checking_source: bool = False

    def note(self, line: str, *, show: bool = True, reminder: Any = None) -> None:
        self.done.append(Done(line, show, reminder))

    @property
    def blocker(self) -> ToolIssue | None:
        return next((issue for issue in reversed(self.issues) if issue.status in ("blocked", "unknown_outcome")), None)

    @property
    def lines(self) -> list[str]:
        return [d.line for d in self.done]

    def shown(self, time_said: Callable[[Any], bool]) -> list[str]:
        return [d.line for d in self.done if d.show and not (d.reminder is not None and time_said(d.reminder))]
