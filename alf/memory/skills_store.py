"""经验沉淀（Skills）与 Changes 结合：从真实成功的工具执行轨迹中提炼可复用 SOP。

为什么和 Changes 绑定：
- 只有真正通过工具执行并记入 Changes.trace 的操作链才算“验证过的经验”，绝不把模型的空想写进技能库；
- 沉淀结果以人类可读的 Markdown 文件存放在 data/skills/<slug>.md（不进仓库），同时在 SQLite skills_index 建索引；
- 下一轮进入 _act 时，按当前消息检索最相关的沉淀经验注入上下文，让 Alf 越用越顺手。
"""
from __future__ import annotations

import json
import logging
import re
import sqlite3
from pathlib import Path
from typing import Any

from alf.storage import fts
from alf.text import clean
from alf.types import ToolTrace as TraceStep

log = logging.getLogger("alf.skills_store")

SKILL_DIR_NAME = "skills"
MIN_STEPS_FOR_SKILL = 2          # 单次简单工具调用没必要沉淀；多步组合或通用执行器任务才值得提炼
SLUG_BAD = re.compile(r"[^\w\u4e00-\u9fff-]+")

DISTILL_PROMPT = """你负责从私人助理 Alf 刚刚**真正执行成功**的一组工具操作记录里，提炼一条可复用的操作经验（Skill），输出 JSON。

什么时候值得提炼：
- 用户提出了一个多步、组合型、或需要特定技巧/脚本/MCP 配合才能办好的需求，而且这一轮已经验证走通了；
- 以后再遇到同类需求，照着这套步骤能少走弯路、一步办成。

什么时候不提炼（输出 {"save": false}）：
- 普通的一步建提醒、记一条普通事实、单纯闲聊；
- 包含一次性的私人数据（具体密码、某天某顿饭）且没有通用流程价值。

输出格式：
{"save": true, "slug": "简短英文或拼音标识", "title": "经验标题（15字内）",
 "triggers": ["触发关键词1", "触发关键词2"],
 "steps": ["步骤1（写清楚用什么工具、注意什么参数）", "步骤2"],
 "pitfalls": "这一轮遇到的坑或注意事项（没有就留空）"}
或 {"save": false}"""


def skills_dir(data_dir: Path) -> Path:
    path = data_dir / SKILL_DIR_NAME
    path.mkdir(parents=True, exist_ok=True)
    return path


def _clean_slug(raw: str, fallback: str) -> str:
    slug = SLUG_BAD.sub("-", (raw or "").strip().lower()).strip("-")[:48]
    return slug or fallback


def _sanitize_args(args: dict[str, Any]) -> dict[str, Any]:
    """脱敏参数，避免把大段邮件正文或敏感字写进经验文件。"""
    clean = {}
    for k, v in (args or {}).items():
        if any(s in k.lower() for s in ("password", "token", "secret", "key")):
            clean[k] = "***"
        else:
            s = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
            clean[k] = s[:160] + ("…" if len(s) > 160 else "")
    return clean


def should_distill(trace: list[TraceStep]) -> bool:
    """判断本轮 Changes.trace 是否值得拿去提炼经验。"""
    ok_steps = [t for t in trace if t.ok]
    if not ok_steps:
        return False
    if len(ok_steps) >= MIN_STEPS_FOR_SKILL:
        return True
    # 单步但动用了通用执行器（run_python / run_shell / mcp_call）也值得判断是否沉淀
    return any(t.tool in ("run_python", "run_shell", "mcp_call") for t in ok_steps)


def render_markdown(slug: str, title: str, triggers: list[str], tools: list[str],
                    steps: list[str], pitfalls: str, created_at: int) -> str:
    lines = [
        "---",
        f"slug: {slug}",
        f"title: {title}",
        f"triggers: {json.dumps(triggers, ensure_ascii=False)}",
        f"tools: {json.dumps(tools, ensure_ascii=False)}",
        f"created_at: {created_at}",
        "---",
        "",
        f"# {title}",
        "",
        "## 操作步骤",
        *(f"{i}. {s}" for i, s in enumerate(steps, 1)),
    ]
    if pitfalls:
        lines += ["", "## 注意事项", f"- {pitfalls}"]
    return "\n".join(lines) + "\n"


def save_skill(conn: sqlite3.Connection, data_dir: Path, *, slug: str, title: str, triggers: list[str],
               tools: list[str], steps: list[str], pitfalls: str, now: int, episode_id: int | None = None) -> Path:
    """把一条沉淀的经验写入 data/skills/<slug>.md 并在 SQLite 建索引。"""
    slug_clean = _clean_slug(slug, f"skill-{now}")
    path = skills_dir(data_dir) / f"{slug_clean}.md"
    body = render_markdown(slug_clean, title, triggers, tools, steps, pitfalls, now)
    path.write_text(body, encoding="utf-8")
    summary_parts = [*steps[:3], *([f"注意：{pitfalls}"] if pitfalls else [])]
    summary = clean("；".join(summary_parts), 240)
    with conn:
        conn.execute(
            "INSERT INTO skills_index(slug, title, triggers, tools, summary, path, source_episode, created_at, updated_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)"
            " ON CONFLICT(slug) DO UPDATE SET title=excluded.title, triggers=excluded.triggers,"
            " tools=excluded.tools, summary=excluded.summary, path=excluded.path, updated_at=excluded.updated_at",
            (slug_clean, title, json.dumps(triggers, ensure_ascii=False), json.dumps(tools, ensure_ascii=False),
             summary, str(path), episode_id, now, now))
        row = conn.execute("SELECT id FROM skills_index WHERE slug = ?", (slug_clean,)).fetchone()
        if row:
            fts.reindex(conn, "skills_fts", row["id"], " ".join([title, *triggers, *tools, summary]))
    return path


def distill(conn: sqlite3.Connection, llm, data_dir: Path, *, user_text: str, trace: list[TraceStep],
            receipts: list[str], now: int, episode_id: int | None = None) -> str | None:
    """基于本轮真实成功的 Changes.trace 提炼一条可复用经验。返回新经验标题，不值得提炼则返回 None。"""
    if llm is None or not should_distill(trace):
        return None
    payload = [{"tool": t.tool, "args": _sanitize_args(t.args), "ok": t.ok, "summary": t.summary[:120]} for t in trace]
    try:
        data = llm.json("skill.distill", [
            {"role": "system", "content": DISTILL_PROMPT},
            {"role": "user", "content": f"用户需求：{user_text[:300]}\n\n本轮工具执行轨迹：\n"
                                        f"{json.dumps(payload, ensure_ascii=False)}\n\n程序回执：\n"
                                        f"{chr(10).join(receipts) or '（无）'}"},
        ], max_tokens=450, temperature=0)
    except Exception as e:
        log.info("经验提炼跳过：%s", e)
        return None
    if not data.get("save"):
        return None
    title = " ".join(str(data.get("title") or "").split())[:40]
    steps = [" ".join(str(s).split())[:160] for s in (data.get("steps") or []) if str(s).strip()][:6]
    if not title or not steps:
        return None
    triggers = [" ".join(str(t).split())[:30] for t in (data.get("triggers") or []) if str(t).strip()][:6]
    tools = list(dict.fromkeys(t.tool for t in trace if t.ok))
    pitfalls = " ".join(str(data.get("pitfalls") or "").split())[:160]
    save_skill(conn, data_dir, slug=str(data.get("slug") or title), title=title, triggers=triggers,
               tools=tools, steps=steps, pitfalls=pitfalls, now=now, episode_id=episode_id)
    return title


def match(conn: sqlite3.Connection, query: str, limit: int = 2) -> list[dict]:
    """检索与当前消息最相关的已沉淀经验，注入 _act 上下文。"""
    terms = fts.query(query, content_only=True)
    if terms is None:
        return []
    rows = conn.execute(
        "SELECT s.* FROM skills_fts JOIN skills_index s ON s.id = skills_fts.rowid"
        " WHERE skills_fts MATCH ? AND s.removed_at IS NULL ORDER BY bm25(skills_fts) LIMIT ?",
        (terms, limit),
    ).fetchall()
    return [
        {
            "id": r["id"], "slug": r["slug"], "title": r["title"],
            "summary": r["summary"], "tools": json.loads(r["tools"] or "[]"),
        }
        for r in rows
    ]


def context_lines(conn: sqlite3.Connection, query: str, limit: int = 2) -> list[str]:
    """格式化为给 _act 看的经验参考块。"""
    hits = match(conn, query, limit=limit)
    if not hits:
        return []
    lines = []
    for h in hits:
        tools = "、".join(h["tools"])
        lines.append(f"· [{h['title']}]（工具：{tools}）{h['summary']}")
    return lines


def view(conn: sqlite3.Connection) -> list[dict]:
    """给记忆页/API 展示所有已沉淀的经验。"""
    rows = conn.execute("SELECT * FROM skills_index WHERE removed_at IS NULL ORDER BY updated_at DESC LIMIT 50").fetchall()
    return [{"id": r["id"], "slug": r["slug"], "title": r["title"], "triggers": json.loads(r["triggers"] or "[]"),
             "tools": json.loads(r["tools"] or "[]"), "summary": r["summary"], "path": r["path"],
             "updated_at": r["updated_at"]} for r in rows]


def remove(conn: sqlite3.Connection, skill_id: int, now: int) -> bool:
    row = conn.execute("SELECT id, path FROM skills_index WHERE id = ? AND removed_at IS NULL", (skill_id,)).fetchone()
    if not row:
        return False
    with conn:
        conn.execute("UPDATE skills_index SET removed_at = ? WHERE id = ?", (now, skill_id))
        fts.unindex(conn, "skills_fts", skill_id)
    try:
        Path(row["path"]).unlink(missing_ok=True)
    except OSError:
        pass
    return True
