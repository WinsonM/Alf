"""人设：Alf 是谁。

分两部分：
- 卡片：名字、身份、性格、说话习惯、喜好、和他的关系。默认内容写在 prompts/persona.md 里；记忆页上逐项改过的存在设置里
  （persona.*），以页面为准。聊天里改不了，只能改说话风格、表情、称呼与个人要求。
- 说过的关于自己的话：卡片上没写、聊天时现想出来的（"我偏爱老爵士"）。当场记下来，以后说法一致。
"""
from __future__ import annotations

import re
import sqlite3

from alf.prompts import (
    PERSONA_LABEL as LABEL,
    PERSONA_NAME_CHARS as NAME_CHARS,
    PERSONA_PARTS as PARTS,
    PERSONA_PART_CHARS as PART_CHARS,
    clean_persona_part as clean,
    persona_defaults as defaults,
)
from alf.text import clean as clean_text, same_wording, tokens

NOTE_CHARS = 80
NOTES_SHOWN = 20

OUT_OF_CHARACTER = re.compile(
    r"作为(?:一个|一名|你的)?(?:AI|人工智能|语言模型|智能助手|虚拟助手)(?:助手|模型)?[，,]?我"
    r"|很高兴(?:能)?为(?:您|你)|为您服务|请问(?:您)?还有(?:什么|其他)|有什么(?:可以|能)帮(?:到)?(?:您|你)的吗"
    r"|感谢您的|祝您(?:生活|工作|学习)"
    r"|(?:根据|依据|基于)(?:我的|最新的?)?(?:搜索|检索|查询|网络)(?:到的)?(?:结果|信息|资料)|(?:搜索|检索)结果(?:显示|表明)"
    r"|以下是(?:我)?(?:为您|为你|帮你)?(?:搜索|检索|查到|找到|整理)|综上所述|(?:参考|信息)(?:来源|资料|链接)[:：]|\*\*|\[\d+\]",
    re.I,
)
SELF_TASTE = re.compile(r"我(?:最|更|比较|挺|还挺|偏|也|一直|就)?(?:喜欢|爱听|爱看|爱吃|爱喝|偏爱|讨厌|不喜欢|受不了|最烦)[^，。！？!?\n]{1,14}")
ASKED_TASTE = re.compile(r"你[^，。？?！!\n]{0,6}(?:喜欢|爱听|爱看|爱吃|爱喝|爱玩|讨厌|偏爱|最爱)")


def name(current: dict | None) -> str:
    return (current or {}).get("persona.name") or defaults()["persona.name"]


def card_lines(current: dict | None) -> list[str]:
    """系统提示词里「你是谁」那一段。空着的项不写。"""
    p, base = current or {}, defaults()
    lines = [f"你叫 {name(p)}。"]
    for key, label in PARTS.items():
        if key != "persona.name" and (text := p.get(key, base[key])):
            lines.append(f"{label.replace('和你的关系', '和他的关系')}：{text}")
    if name(p) != LABEL:
        lines.append(f"上下文里标着「Alf：」的是你自己以前说的话——那是程序的标记，你的名字是 {name(p)}。")
    return lines


def brief(current: dict | None) -> str:
    """一句话版本，给只写一两句话的地方用（追问）。"""
    p, base = current or {}, defaults()
    parts = [p.get(key, base[key]) for key in ("persona.traits", "persona.voice")]
    return " ".join(t for t in parts if t)


def covered(conn: sqlite3.Connection, reply: str) -> bool:
    """这条回复说的是不是已经记着的那件关于自己的事（有两个以上的词对得上）。"""
    said = set(tokens(reply))
    return bool(said) and any(len(said & set(tokens(r["text"]))) >= 2 for r in notes(conn, limit=200))


def new_taste(conn: sqlite3.Connection, reply: str) -> str | None:
    """回复里一句还没记过的"我喜欢……"；没有、或者说的是已经记着的那件事，返回 None。"""
    m = SELF_TASTE.search(reply or "")
    if not m:
        return None
    return None if covered(conn, m.group(0)) else m.group(0)


def asked_taste(text: str) -> bool:
    return bool(ASKED_TASTE.search(text or ""))


def breaks_character(text: str) -> str | None:
    """这条回复里出戏的那几个字；没有就是 None。"""
    m = OUT_OF_CHARACTER.search(text or "")
    return m.group(0) if m else None


# --- 说过的关于自己的话 ---------------------------------------------------------------

def notes(conn: sqlite3.Connection, limit: int = NOTES_SHOWN) -> list[sqlite3.Row]:
    """还算数的那些，旧的在前。"""
    rows = conn.execute("SELECT * FROM persona_notes WHERE removed_at IS NULL ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    return rows[::-1]


def add_note(conn: sqlite3.Connection, text: str, episode_id: int | None, now: int) -> tuple[int, bool]:
    """记下一句它关于自己的话。返回（编号，是不是新的）：同样的话说过就不再记一遍。"""
    text = clean_text(text, NOTE_CHARS)
    for r in notes(conn, limit=200):
        if same_wording(r["text"], text):
            return r["id"], False
    with conn:
        cur = conn.execute("INSERT INTO persona_notes(text, episode_id, created_at) VALUES (?, ?, ?)", (text, episode_id, now))
    return cur.lastrowid, True


def remove_note(conn: sqlite3.Connection, note_id: int, now: int) -> bool:
    with conn:
        cur = conn.execute("UPDATE persona_notes SET removed_at = ? WHERE id = ? AND removed_at IS NULL", (now, note_id))
    return cur.rowcount > 0


def view(conn: sqlite3.Connection, current: dict) -> dict:
    """记忆页上「人设」那一栏：卡片（哪几项改过）和它说过的关于自己的话。"""
    base = defaults()
    return {
        "card": [
            {
                "key": key, "label": label, "text": current.get(key, base[key]), "default": base[key],
                "changed": current.get(key, base[key]) != base[key],
                "limit": NAME_CHARS if key == "persona.name" else PART_CHARS,
            }
            for key, label in PARTS.items()
        ],
        "notes": [{"id": r["id"], "text": r["text"], "at": r["created_at"]} for r in notes(conn, limit=50)][::-1],
    }
