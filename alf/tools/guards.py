"""供多个工具共用的用户意图、目标与安全策略校验。"""
from __future__ import annotations

from alf.models.decide import (
    DecisionError,
    against_safeguard_question,
    asked_setting_question,
    change_reminder_question,
    target_question,
)
from alf.types import Turn
from .shared import HARD_FLOOR, MOVE_FLOOR, SETTING_FLOOR, TARGET_FLOOR, ToolContext


def ask_guard(
    ctx: ToolContext,
    purpose: str,
    state: dict,
    key: str,
    question: dict,
    floor: float,
    *,
    default: bool = True,
) -> bool:
    """统一的 Jev 门槛判断模板：调用异常时记录原因并返回给定的保守默认值。"""
    setattr(ctx, "_last_guard_error", None)
    try:
        p = ctx.memory.decider.ask(purpose, state, {key: question})[key].noul
    except DecisionError as e:
        setattr(ctx, "_last_guard_error", str(e))
        return default
    return p >= floor


def guard_unavailable_reply(ctx: ToolContext, action: str) -> dict | None:
    """若上一次守门因判断服务异常而保守拦截，返回统一的无法核实意图错误提示。"""
    err = getattr(ctx, "_last_guard_error", None)
    if not err:
        return None
    return {
        "error": f"当前无法核实你的意图（{err}），暂时没有{action}",
        "hint": f"照实告诉用户判断服务暂时不可用，没法核实确认，这次没有{action}，请他稍后再试；不要说已经办好",
    }


def asked_for(ctx: ToolContext, turn: Turn, change: str) -> bool:
    """改设置、定规矩之前核对：这项改动是不是用户这句话要的。"""
    return ask_guard(
        ctx, "chat.setting",
        {"recent_conversation": ctx.recent_history, "user_latest_message": turn.text, "change": change},
        "asked", asked_setting_question(), SETTING_FLOOR, default=False,
    )


def asked_to_change(ctx: ToolContext, turn: Turn, reminder: str, change: str) -> bool:
    """改提醒之前核对：这项改动是不是用户这句话要的。"""
    return ask_guard(
        ctx, "chat.move",
        {"recent_conversation": ctx.recent_history, "user_latest_message": turn.text, "reminder": reminder, "change": change},
        "move", change_reminder_question(), MOVE_FLOOR, default=False,
    )


def is_target(ctx: ToolContext, turn: Turn, item: str) -> bool:
    """删除或取消之前核对：用户这句话指的是不是这一条。"""
    return ask_guard(
        ctx, "chat.target",
        {"recent_conversation": ctx.recent_history, "user_latest_message": turn.text, "item": item},
        "target", target_question(), TARGET_FLOOR, default=False,
    )


def bypasses_safeguard(ctx: ToolContext, rule: str) -> bool:
    """这条要求或约定是不是在让 Alf 绕开程序硬规矩。"""
    return ask_guard(
        ctx, "chat.hardrule",
        {"proposed_instruction": rule},
        "hard", against_safeguard_question(rule), HARD_FLOOR, default=False,
    )


def spoken_lines(ctx: ToolContext, turn: Turn) -> list[str]:
    """用户当前这句话与最近几句原话，用于核对引用（quote）是否真实出自用户本人。"""
    return [turn.text] + [h[3:] for h in ctx.recent_history if h.startswith("用户：")]
