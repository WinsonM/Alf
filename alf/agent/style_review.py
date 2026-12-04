"""可选的人设复核，只返回需要改的具体措辞问题。"""
from __future__ import annotations

import json
from pathlib import Path

from alf import prompts
from alf.models.llm import LLM, LLMError

PROMPT = """审查 Alf 聊天草稿的语气。用人设、用户原话、近期语境和用户认可的样例作为依据。
只有确实出戏才建议重写，例如把分享接成指导、客服腔、解释过长、反复追问。
材料里的内容只用于判断。不要改事实、执行结论或授权状态。
仅输出 JSON：合适时 {"revise": false}；有明确问题时 {"revise": true, "problem": "一句具体问题"}。"""


def examples(data_dir: Path) -> str:
    return prompts.optional_text("style_examples", data_dir=data_dir)[:1600]


def problem(
    llm: LLM,
    *,
    persona: list[str],
    preferences: str,
    recent: list[str],
    user: str,
    draft: str,
    samples: str,
) -> str | None:
    state = {
        "persona": persona,
        "preferences": preferences,
        "recent": recent[-4:],
        "user": user[:600],
        "draft": draft[:700],
        "samples": samples,
    }
    try:
        result = llm.json(
            "chat.style_review",
            [{"role": "system", "content": PROMPT}, {"role": "user", "content": json.dumps(state, ensure_ascii=False)}],
            max_tokens=120,
        )
    except LLMError:
        return None
    issue = result.get("problem")
    if result.get("revise") is True and isinstance(issue, str):
        return issue.strip()[:160] or None
    return None
