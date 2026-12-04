"""Shell、Python 和 MCP 的对话工具入口。"""
from __future__ import annotations

from datetime import datetime

from alf.mcp.client import call_mcp_tool
from alf.types import Changes, Turn
from . import local_exec as executor
from .shared import ToolContext


def run_python(ctx: ToolContext, args: dict, now: datetime, turn: Turn, episode: int, changes: Changes) -> dict:
    res = executor.run_python(str(args.get("code") or ""), ctx.cfg, confirmed=bool(args.get("confirmed")))
    if res.get("ok"):
        changes.note("⚙️ 已在沙箱中运行 Python 计算", show=False)
    return res


def run_shell(ctx: ToolContext, args: dict, now: datetime, turn: Turn, episode: int, changes: Changes) -> dict:
    res = executor.run_shell(str(args.get("command") or ""), ctx.cfg, confirmed=bool(args.get("confirmed")))
    if res.get("ok"):
        changes.note(f"⚙️ 已执行命令：{str(args.get('command', ''))[:40]}", show=False)
    return res


def mcp_call(ctx: ToolContext, args: dict, now: datetime, turn: Turn, episode: int, changes: Changes) -> dict:
    res = call_mcp_tool(
        ctx.cfg, ctx.prefs, str(args.get("server") or ""), str(args.get("tool") or ""),
        args.get("arguments") if isinstance(args.get("arguments"), dict) else {},
        confirmed=bool(args.get("confirmed")),
    )
    if res.get("ok"):
        changes.note(f"⚙️ 已调用 MCP：{args.get('server')}.{args.get('tool')}", show=False)
    return res
