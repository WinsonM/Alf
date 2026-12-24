"""常驻规则之外的业务细则。模型只选固定标签，不能指定文件或授予权限。"""
from __future__ import annotations

from alf import prompts

TOOLS = {
    "agenda": ("create_reminder", "update_reminder", "cancel_reminder", "add_calendar_event",
               "add_apple_reminder", "undo_apple_item", "update_location"),
    "mail": ("list_emails", "read_email", "draft_email_reply", "send_email_draft", "discard_email_draft"),
    "memory": ("recall", "remember", "update_memory", "forget_memory"),
    "settings": ("change_setting", "note_correction", "settle_rule_proposal"),
    "pacts": ("make_pact", "settle_pact"),
    "search": ("web_search",),
    "hearing": ("name_voice", "drop_heard"),
}


def details(selected: frozenset[str]) -> str:
    return "".join("\n\n" + prompts.text("rules_" + name) for name in TOOLS if name in selected)
