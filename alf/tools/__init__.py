"""由对话 Agent 调用的工具处理器绑定入口。"""
from collections.abc import Callable
from functools import partial

from alf.types import ToolIssue
from . import calendar, hearing, mail, memory, relationship, reminders, search, settings, system
from .registry import TOOLS as TOOLS, ToolRegistry as ToolRegistry

_HANDLERS = (
    reminders.create_reminder,
    reminders.update_reminder,
    reminders.cancel_reminder,
    calendar.add_calendar_event,
    calendar.add_apple_reminder,
    calendar.undo_apple_item,
    mail.read_email,
    mail.draft_email_reply,
    mail.send_email_draft,
    mail.discard_email_draft,
    memory.remember,
    memory.recall,
    memory.update_memory,
    memory.forget_memory,
    settings.change_setting,
    settings.note_correction,
    settings.settle_rule_proposal,
    relationship.note_about_self,
    relationship.withdraw_impression,
    relationship.make_pact,
    relationship.settle_pact,
    hearing.name_voice,
    hearing.drop_heard,
    search.web_search,
    system.run_python,
    system.run_shell,
    system.mcp_call,
)


def bind_handlers(ctx) -> dict:
    return {handler.__name__: partial(handler, ctx) for handler in _HANDLERS}


def bind_availability(ctx) -> dict[str, Callable[[], ToolIssue | None]]:
    return {
        "web_search": partial(search.availability, ctx),
        "name_voice": partial(hearing.availability, ctx),
        "drop_heard": partial(hearing.availability, ctx),
        "send_email_draft": partial(mail.availability, ctx),
    }
