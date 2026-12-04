"""对话工具的本地沙箱执行器和生命周期钩子。"""
from __future__ import annotations

import logging
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from alf.config import Settings

log = logging.getLogger("alf.executor")

EXEC_TIMEOUT = 15
MAX_OUTPUT_CHARS = 4000

DENY_SHELL = re.compile(
    r"(?:^|[;&|]\s*)(?:sudo|su|rm\s+-[rf]|mkfs|dd\s+if=|shutdown|reboot|killall|launchctl|chmod\s+777|chown)"
    r"|\b(?:curl|wget)\b[^|]*\|\s*(?:sh|bash|zsh|python)"
    r"|\.env\b|/\.ssh\b|id_rsa|keychain|/System\b|/etc/passwd",
    re.I,
)
ALLOW_SHELL_PREFIX = (
    "ls", "pwd", "date", "cal", "echo", "wc", "head", "tail", "sort", "uniq",
    "cat ", "find ", "grep ", "rg ", "du ", "df ", "uname", "sw_vers", "bc",
)
DENY_PYTHON = re.compile(r"\b(?:os\.system|subprocess|shutil\.rmtree|__import__\s*\(\s*['\"]os['\"])|\.env\b|/\.ssh\b")
WRITE_PYTHON = re.compile(r"\bopen\s*\([^)]*['\"][wax+]|pathlib\.Path.*\.write_|os\.remove|os\.unlink|os\.rename")


@dataclass
class HookDecision:
    action: str = "allow"        # allow | ask | deny
    reason: str = ""
    rewritten_args: dict | None = None


PreHook = Callable[[str, dict, dict], HookDecision | None]
PostHook = Callable[[str, dict, dict, dict], None]


@dataclass
class ToolHooks:
    """可插拔的 PreToolUse / PostToolUse 钩子链。"""

    pre: list[PreHook] = field(default_factory=list)
    post: list[PostHook] = field(default_factory=list)

    def run_pre(self, name: str, args: dict, ctx: dict) -> HookDecision:
        current_args = args
        for hook in self.pre:
            decision = hook(name, current_args, ctx)
            if decision is None:
                continue
            if decision.action in ("deny", "ask"):
                return decision
            if decision.rewritten_args is not None:
                current_args = decision.rewritten_args
        return HookDecision("allow", rewritten_args=current_args)

    def run_post(self, name: str, args: dict, result: dict, ctx: dict) -> None:
        for hook in self.post:
            try:
                hook(name, args, result, ctx)
            except Exception:
                log.exception("PostToolUse hook 执行失败：%s", name)


def sandbox_dir(cfg: Settings) -> Path:
    path = cfg.db_path.parent / "sandbox"
    path.mkdir(parents=True, exist_ok=True)
    return path


def classify_shell(command: str) -> HookDecision:
    cmd = " ".join(command.strip().split())
    if not cmd:
        return HookDecision("deny", "命令是空的")
    if DENY_SHELL.search(cmd):
        return HookDecision("deny", "包含高风险或敏感路径操作，已由安全策略拒绝")
    if any(op in cmd for op in (">", ">>", "|", "&&", ";", "`", "$(")):
        return HookDecision("ask", "包含管道、重定向或复合命令，需要你明确确认后再执行")
    if cmd.startswith(ALLOW_SHELL_PREFIX):
        return HookDecision("allow")
    return HookDecision("ask", f"非只读白名单命令「{cmd[:40]}」，需要你明确确认后再执行")


def classify_python(code: str) -> HookDecision:
    if not code.strip():
        return HookDecision("deny", "代码是空的")
    if DENY_PYTHON.search(code):
        return HookDecision("deny", "代码包含系统命令调用或敏感路径访问，已拒绝")
    if WRITE_PYTHON.search(code):
        return HookDecision("ask", "代码会写入或删除本地文件，需要你明确确认后再执行")
    return HookDecision("allow")


def _exec_in_sandbox(
    argv: list[str],
    cfg: Settings,
    decision: HookDecision,
    *,
    confirmed: bool,
    ask_hint: str,
    label: str,
    env: dict[str, str],
    empty_stdout: str = "",
    include_cwd: bool = False,
) -> dict:
    if decision.action == "deny":
        return {"error": decision.reason, "policy": "deny"}
    if decision.action == "ask" and not confirmed:
        return {"error": decision.reason, "needs_confirmation": True, "policy": "ask", "hint": ask_hint}
    cwd = sandbox_dir(cfg)
    try:
        proc = subprocess.run(argv, cwd=str(cwd), capture_output=True, text=True, timeout=EXEC_TIMEOUT,
                              env={"HOME": str(cwd), "LANG": "en_US.UTF-8", **env})
    except subprocess.TimeoutExpired:
        return {"error": f"{label}执行超过 {EXEC_TIMEOUT} 秒被中止"}
    except OSError as e:
        return {"error": f"执行失败：{e}"}
    out = (proc.stdout or "").strip()[:MAX_OUTPUT_CHARS]
    err = (proc.stderr or "").strip()[:1000]
    if proc.returncode != 0:
        return {"error": err or f"{label}退出码 {proc.returncode}", "stdout": out, "returncode": proc.returncode}
    return {
        "ok": True,
        "stdout": out or empty_stdout,
        **({"stderr": err} if err else {}),
        **({"cwd": str(cwd)} if include_cwd else {}),
    }


def run_shell(command: str, cfg: Settings, *, confirmed: bool = False) -> dict:
    return _exec_in_sandbox(
        ["/bin/sh", "-c", command], cfg, classify_shell(command),
        confirmed=confirmed,
        ask_hint="先向用户展示要执行的命令，等他下一轮明确同意后再传 confirmed=true 执行",
        label="命令",
        env={"PATH": "/usr/bin:/bin:/usr/local/bin"},
        include_cwd=True,
    )


def run_python(code: str, cfg: Settings, *, confirmed: bool = False) -> dict:
    return _exec_in_sandbox(
        [sys.executable, "-I", "-c", code], cfg, classify_python(code),
        confirmed=confirmed,
        ask_hint="先告诉用户这段代码会写文件，等他确认后再传 confirmed=true",
        label="Python ",
        env={"PYTHONIOENCODING": "utf-8"},
        empty_stdout="（执行完成，无输出）",
    )
