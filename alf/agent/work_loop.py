"""一个对话 Agent 循环。工具调用、最终回复和澄清由同一个模型选择。"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from typing import Callable

from alf.models.llm import LLM, LLMError
from alf.tools.registry import ToolRegistry
from alf.types import Changes, Turn
from . import rulebook

MAX_STEPS = 5


@dataclass
class WorkLoop:
    llm: LLM
    tools: ToolRegistry

    def run(
        self,
        messages: list[dict],
        now: datetime,
        turn: Turn,
        episode: int,
        changes: Changes,
        *,
        clean: Callable[[str], str],
        inspect: Callable[[str, bool], tuple[list[str], str | None]],
        review: Callable[[str], str | None] | None = None,
        refresh_now: Callable[[datetime], datetime] | None = None,
        loaded: frozenset[str] = frozenset(),
        instructions: Callable[[frozenset[str]], str] | None = None,
    ) -> str:
        remaining = MAX_STEPS
        revised = False
        safe_draft = None
        while remaining:
            remaining -= 1
            try:
                reply = self.llm.chat(
                    "chat",
                    messages,
                    tools=self.tools.definitions(),
                    max_tokens=800,
                    temperature=1.0,
                    presence_penalty=0.3,
                )
            except LLMError:
                if changes.blocker:
                    return changes.blocker.message
                if safe_draft:
                    return safe_draft
                raise
            if reply.tool_calls:
                safe_draft = None
                messages.append(reply.message)
                # 工具可以跨业务。既有权限检查始终生效，下一步补齐漏选的细则。
                names = {call.name for call in reply.tool_calls}
                missing = {key for key, tools in rulebook.TOOLS.items() if names.intersection(tools)} - loaded
                if missing and instructions:
                    loaded = loaded.union(missing)
                    messages[0] = {"role": "system", "content": instructions(loaded)}
                for call in reply.tool_calls:
                    if refresh_now is not None:
                        now = refresh_now(now)
                    result = self.tools.run(call, now, turn, episode, changes)
                    if refresh_now is not None:
                        now = refresh_now(now)
                    messages.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(result, ensure_ascii=False)})
                continue

            text = clean(reply.content)
            if not text:
                messages += [
                    {"role": "assistant", "content": reply.content or "（空回复）"},
                    {"role": "user", "content": "[系统检查] 没收到回复。需要时调用工具；否则回答或问一个必要的问题。"},
                ]
                continue

            problems, unverified = inspect(text, revised)
            if problems and remaining and not revised:
                revised = True
                safe_draft = text if not unverified else None
                messages += [
                    {"role": "assistant", "content": text},
                    {
                        "role": "user",
                        "content": (
                            problems[0]
                            if len(problems) == 1 and problems[0].startswith("[系统检查]")
                            else "[系统检查] 你刚写的这条还没有发给他。依据这些问题决定补做、问清楚或重新回复：\n"
                            + "\n".join(f"- {reason}" for reason in problems)
                        ),
                    },
                ]
                continue
            if unverified:
                return unverified
            # 执行纠错完成后再审最终措辞。润色独立于工具预算，不能再次执行操作。
            if review and not problems and (issue := review(text)):
                try:
                    polished = self.llm.chat("chat", [
                        *messages,
                        {"role": "assistant", "content": text},
                        {"role": "user", "content": (
                            "[系统检查] 只改未发草稿的措辞，按你自己的身份和语气直接回复。"
                            "保留实际执行结果和已核实的事实，不增加承诺，不调用工具。"
                            "此前已经发给他的错误仍要认真更正。\n" + issue
                        )},
                    ], max_tokens=800, temperature=0.5)
                except LLMError:
                    return text
                candidate = clean(polished.content)
                if candidate and not polished.tool_calls:
                    flaws, blocked = inspect(candidate, True)
                    if not flaws and not blocked:
                        return candidate
            return text
        changes.exhausted = True
        return "这轮先停在这里，还没确认整个请求都办完。"
