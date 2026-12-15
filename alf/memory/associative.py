"""检索与 System Prompt 动态装配器（Read & Prompt Pipeline）。

职责：
1. 动态领域路由：按用户输入匹配 domains/*.md 顶部的 description YAML Frontmatter，按需挂载最相关的 1~2 个领域文件；
2. 悬置线索联想：扫描 state/pending_threads.json，命中 trigger_keywords 或语义高度相关时，将 pending 跃迁为 likely_activated，
   并注入 [ASSOCIATION_HINT: 疑似开启了此前悬置的计划 - <topic>]；
3. 关系变化联想：扫描 state/relation_graph.json，提及某联系人且存在非空 relation_shift_hypothesis 时，
   注入 [RELATION_SHIFT_HINT: <hypothesis>]；
4. 历史流水细节召回：仅在需要回忆具体历史对话细节时，通过混合检索（FTS5 + 本地向量 RRF + logs/*.jsonl 兜底）召回 Top-3 片段。
"""
from __future__ import annotations

import logging
import re
import sqlite3
from datetime import datetime, tzinfo
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from alf.text import clean, cut, has_content, squash, tokens
from . import hybrid, retrieve
from .hybrid import DomainDoc

log = logging.getLogger("alf.memory.associative")

_RECALL_DETAIL_CUES = re.compile(
    r"上次|之前|以前|当时|哪一?天|什么时候|怎么说的|原话|聊过|提过|记得我|还记得|最早|那次|上回|前阵子|几个月前|上个月"
)

_DOMAIN_SYNONYM_CUES: dict[str, re.Pattern[str]] = {
    "habits_and_taste": re.compile(
        r"健身|练[胸背腿肩手臂臀]|深蹲|卧推|硬拉|下拉|划船|推肩|弯举|哑铃|杠铃|绳索|重量|组数|训练|"
        r"吃什么|忌口|过敏|口味|饮食|早饭|午饭|晚饭|夜宵|咖啡|奶茶|作息|睡觉|熬夜|起床|出行|消费|习惯",
        re.I,
    ),
    "ongoing_projects": re.compile(
        r"项目|进度|课程|作业|论文|代码|重构|开发|实习|工作|面试|offer|考试|备考|计划|安排|毕业|签证|架构|研究|comp\d+",
        re.I,
    ),
    "relationships": re.compile(
        r"朋友|死党|哥们|闺蜜|室友|同学|同事|导师|老板|主管|家人|爸|妈|父母|对象|女朋友|男朋友|前任|前女友|前男友|合伙人|关系|人脉",
        re.I,
    ),
}

_STOP_TOKENS = {
    "用户", "自己", "什么", "怎么", "一下", "一个", "今天", "明天", "现在", "可以", "帮我",
    "那个", "这个", "还是", "或者", "如果", "就是", "没有", "看看", "问问", "知道", "觉得",
}


def _meaningful_tokens(text: str) -> set[str]:
    return {
        t for t in tokens(text)
        if len(t) >= 2
        and not t.isdigit()
        and (t.isascii() or not any(ch.isdigit() for ch in t))
        and t not in _STOP_TOKENS
    }


def _is_self_agent(edge: dict[str, Any], agent_name: str = "") -> bool:
    return hybrid.is_self_agent(edge, agent_name)


def _bigrams(text: str) -> set[str]:
    s = re.sub(r"\s+", "", squash(text))
    return {s[i : i + 2] for i in range(len(s) - 1)} if len(s) >= 2 else set()


# --- 1. 按需领域路由（匹配 domains/*.md 的 YAML description）--------------------------

def route_domains(
    memory_dir: Path,
    user_text: str,
    recent_context: list[str] | tuple[str, ...] = (),
    *,
    embedder=None,
    max_domains: int = 2,
) -> list[DomainDoc]:
    """根据当前用户输入匹配 domains/*.md 的 description Frontmatter，返回最相关的 1~2 个领域文件。"""
    if not hybrid.is_initialized(memory_dir) or not has_content(user_text, min_chars=2):
        return []
    docs = hybrid.list_domain_docs(memory_dir)
    if not docs:
        return []

    query_text = clean(user_text)
    q_tokens = _meaningful_tokens(query_text)
    q_bigrams = _bigrams(query_text)
    low_query = query_text.lower()

    # 若提及了关系图谱中的具体人名，给 relationships 领域加权
    resolved_agent = hybrid.read_agent_name(memory_dir)
    edges = hybrid.load_relation_graph(memory_dir)
    mentions_contact = False
    for edge in edges:
        if _is_self_agent(edge, resolved_agent):
            continue
        names = [str(edge.get("name") or ""), *(str(a) for a in (edge.get("aliases") or []))]
        if any(n and n.lower() in low_query for n in names):
            mentions_contact = True
            break

    vec_scores: dict[str, float] = {}
    if embedder is not None and len(docs) > 1 and len(query_text) >= 4:
        try:
            import numpy as np

            q_vec = embedder.encode([query_text], query=True)[0]
            d_vecs = embedder.encode([f"{d.name}: {d.description}" for d in docs])
            raw_cos = [float(np.dot(d_vec, q_vec)) for d_vec in d_vecs]
            mean_cos = sum(raw_cos) / len(raw_cos)
            for doc, c in zip(docs, raw_cos):
                # 仅当某领域描述的向量相似度显著高于均值时才给正分，避免闲聊误挂载
                if c - mean_cos >= 0.035:
                    vec_scores[doc.name] = (c - mean_cos) * 12.0
        except Exception:
            log.debug("领域路由向量打分跳过，回退字面路由", exc_info=True)

    scored: list[tuple[float, DomainDoc]] = []
    for doc in docs:
        if "（暂无记录）" in doc.body and len(doc.body) < 80:
            continue
        score = 0.0
        desc_tokens = _meaningful_tokens(doc.description)
        desc_bigrams = _bigrams(doc.description)
        score += len(q_tokens & desc_tokens) * 1.6
        score += min(len(q_bigrams & desc_bigrams) * 0.45, 2.2)

        cue_pat = _DOMAIN_SYNONYM_CUES.get(doc.name)
        if cue_pat and cue_pat.search(query_text):
            score += 2.0
        if doc.name == "relationships" and mentions_contact:
            score += 2.5

        # 检查是否命中该领域内记录的具体槽位词（如某个训练动作名、项目代号、课程号）
        for m in re.finditer(r"\[([^\]]{2,30})\]|\*\*([^*]{2,24})\*\*", doc.body):
            tag = (m.group(1) or m.group(2) or "").strip()
            for part in re.split(r"[·/\s()（）]+", tag):
                p = part.strip().lower()
                if len(p) >= 2 and p in low_query:
                    score += 2.2
                    break

        score += vec_scores.get(doc.name, 0.0)
        if score >= 1.2:
            scored.append((score, doc))

    scored.sort(key=lambda pair: (-pair[0], pair[1].name))
    return [doc for _, doc in scored[:max_domains]]


# --- 2. 悬置意图线索扫描（state/pending_threads.json -> [ASSOCIATION_HINT]）----------

def scan_pending_threads(
    memory_dir: Path,
    user_text: str,
    now_ts: int,
    *,
    conn: sqlite3.Connection | None = None,
    embedder=None,
    mark_activated: bool = True,
) -> list[dict[str, Any]]:
    """扫描 pending_threads.json：先自动关闭数据库已过期 fact_*，再对命中线索触发事件开启联想。"""
    if not hybrid.is_initialized(memory_dir) or not has_content(user_text, min_chars=2):
        return []
    threads = hybrid.load_pending_threads(memory_dir)
    if not threads:
        return []

    dirty = hybrid.reconcile_expired_fact_threads(conn, threads, now_ts)

    low_text = clean(user_text).lower()
    squashed_text = squash(user_text)
    q_tokens = _meaningful_tokens(user_text)

    matched: list[dict[str, Any]] = []

    candidates = [t for t in threads if t.get("status") in ("pending", "likely_activated")]
    if not candidates:
        if dirty:
            hybrid.save_pending_threads(memory_dir, threads)
        return []

    sem_hits: set[str] = set()
    if embedder is not None and len(clean(user_text)) >= 4:
        try:
            import numpy as np

            q_vec = embedder.encode([clean(user_text)], query=True)[0]
            t_texts = [f"{t.get('topic', '')} {t.get('context_summary', '')}" for t in candidates]
            t_vecs = embedder.encode(t_texts)
            for t, tv in zip(candidates, t_vecs):
                if float(np.dot(tv, q_vec)) >= 0.83:
                    sem_hits.add(str(t.get("id")))
        except Exception:
            log.debug("悬置线索向量匹配跳过", exc_info=True)

    for thread in candidates:
        tid = str(thread.get("id") or "")
        keywords = [clean(k) for k in (thread.get("trigger_keywords") or []) if clean(k)]
        kw_hit = any(
            (kw.lower() in low_text) or (len(squash(kw)) >= 2 and squash(kw) in squashed_text)
            for kw in keywords
        )
        topic_tokens = _meaningful_tokens(f"{thread.get('topic', '')} {thread.get('context_summary', '')}")
        token_hit = len(q_tokens & topic_tokens) >= 3
        if kw_hit or token_hit or (tid in sem_hits):
            if mark_activated:
                if thread.get("status") == "pending":
                    thread["status"] = "likely_activated"
                    dirty = True
                if thread.get("last_triggered_at") != now_ts:
                    thread["last_triggered_at"] = now_ts
                    dirty = True
            matched.append(dict(thread))

    if dirty:
        hybrid.save_pending_threads(memory_dir, threads)
    return matched[:2]


# --- 3. 关系图谱扫描（state/relation_graph.json -> [RELATION_SHIFT_HINT]）-------------

def scan_relation_shifts(
    memory_dir: Path,
    user_text: str,
    recent_context: list[str] | tuple[str, ...] = (),
) -> list[dict[str, Any]]:
    """扫描 relation_graph.json：提及某联系人且存在非空 relation_shift_hypothesis 时返回提示。"""
    if not hybrid.is_initialized(memory_dir) or not clean(user_text):
        return []
    edges = hybrid.load_relation_graph(memory_dir)
    if not edges:
        return []

    probe_text = clean(user_text).lower()
    # 支持紧接着上一句指代（如上一句刚提了名字，这一句说"帮我再改正式一点"）
    recent_tail = " ".join(recent_context[-2:]).lower() if recent_context else ""

    resolved_agent = hybrid.read_agent_name(memory_dir)
    matched: list[dict[str, Any]] = []
    for edge in edges:
        if _is_self_agent(edge, resolved_agent):
            continue
        hyp = clean(edge.get("relation_shift_hypothesis") or "")
        if not hyp:
            continue
        name = clean(edge.get("name") or "")
        if not name:
            continue
        aliases = [clean(a) for a in (edge.get("aliases") or []) if clean(a)]
        all_names = [name, *aliases]
        in_current = any(n.lower() in probe_text for n in all_names)
        in_recent = (not in_current) and len(probe_text) <= 40 and any(n.lower() in recent_tail for n in all_names)
        if in_current or in_recent:
            matched.append(dict(edge))
    return matched[:2]


# --- 4. 原始日志按需细节召回（logs/YYYY-MM.jsonl + FTS5/向量 RRF Top-3）---------------

def needs_detail_recall(user_text: str) -> bool:
    return bool(_RECALL_DETAIL_CUES.search(user_text or ""))


def recall_historical_logs(
    conn: sqlite3.Connection | None,
    memory_dir: Path,
    user_text: str,
    *,
    embedder=None,
    episode_id: int | None = None,
    tz: tzinfo = ZoneInfo("Australia/Sydney"),
    limit: int = 3,
) -> list[str]:
    """混合检索（SQLite FTS5 + 向量 RRF 优先，logs/*.jsonl 补充）召回 Top-3 历史对话片段。"""
    out: list[str] = []
    seen_snippets: set[str] = set()

    if conn is not None:
        exclude_chunks: set[int] = set()
        if episode_id is not None:
            here = conn.execute(
                "SELECT id FROM chunks WHERE id <= ? AND last_episode >= ?",
                (episode_id, episode_id),
            ).fetchone()
            if here:
                exclude_chunks.add(int(here["id"]))
        for hit in retrieve.search(conn, "chunk", user_text, limit=limit, embedder=embedder, exclude=exclude_chunks):
            row = conn.execute("SELECT text, started_at FROM chunks WHERE id = ?", (hit.ref_id,)).fetchone()
            if row:
                dt = datetime.fromtimestamp(row["started_at"], tz).strftime("%Y-%m-%d")
                snippet = cut(row["text"], 180)
                key = squash(snippet)[:40]
                if key and key not in seen_snippets:
                    seen_snippets.add(key)
                    out.append(f"· [{dt}] {snippet}")
                    if len(out) >= limit:
                        return out

    if hybrid.is_initialized(memory_dir) and len(out) < limit:
        excl = {episode_id} if episode_id is not None else frozenset()
        for item in hybrid.search_jsonl_logs(memory_dir, user_text, limit=limit * 2, exclude_ids=excl):
            ts = int(item.get("ts") or 0)
            dt = datetime.fromtimestamp(ts, tz).strftime("%Y-%m-%d %H:%M") if ts else str(item.get("iso") or "")[:16]
            who = "用户" if item.get("role") == "user" else "Alf"
            snippet = cut(item.get("text") or "", 160)
            key = squash(snippet)[:40]
            if key and key not in seen_snippets:
                seen_snippets.add(key)
                out.append(f"· [{dt} {who}] {snippet}")
                if len(out) >= limit:
                    break
    return out


# --- 5. 统一上下文注入块拼装 ---------------------------------------------------------

def context_lines(
    conn: sqlite3.Connection,
    memory_dir: Path | None,
    user_text: str,
    now: datetime,
    *,
    recent_context: list[str] | tuple[str, ...] = (),
    embedder=None,
    episode_id: int | None = None,
    mark_activated: bool = True,
) -> list[str]:
    """生成本轮需要动态挂载进工作上下文的领域记忆、主动联想提示与历史细节片段。"""
    if memory_dir is None or not hybrid.is_initialized(memory_dir):
        return []

    ts = int(now.timestamp())
    tz = now.tzinfo or ZoneInfo("Australia/Sydney")
    lines: list[str] = []

    # 1) 按需挂载 1~2 个匹配的 domains/*.md
    mounted = route_domains(memory_dir, user_text, recent_context, embedder=embedder, max_domains=2)
    for doc in mounted:
        lines += [
            "",
            f"[按需挂载的领域记忆 · {doc.name}]（{doc.description}）",
            cut(doc.body, 1800),
        ]

    # 2) 扫描 pending_threads.json -> [ASSOCIATION_HINT]
    matched_threads = scan_pending_threads(
        memory_dir, user_text, ts, conn=conn, embedder=embedder, mark_activated=mark_activated,
    )
    for thr in matched_threads:
        topic = clean(thr.get("topic") or "未决计划")
        ctx_sum = clean(thr.get("context_summary") or "")
        detail = f"（线索背景：{ctx_sum}）" if ctx_sum else ""
        lines += [
            "",
            f"[ASSOCIATION_HINT: 疑似开启了此前悬置的计划 - {topic}]{detail}"
            " 策略要求：先直接、高质量地回答用户当前问题，仅在回复结尾轻声顺带试探确认一句；未获用户明确确认前，严禁擅自修改或新建日程/待办。",
        ]

    # 3) 扫描 relation_graph.json -> [RELATION_SHIFT_HINT]
    shifted_edges = scan_relation_shifts(memory_dir, user_text, recent_context)
    for edge in shifted_edges:
        hyp = clean(edge.get("relation_shift_hypothesis") or "")
        cname = clean(edge.get("name") or "")
        role = clean(edge.get("baseline_role") or "联系人")
        btone = clean(edge.get("baseline_tone") or "自然")
        lines += [
            "",
            f"[RELATION_SHIFT_HINT: {hyp}]（涉及联系人「{cname}」，原基线：{role} / {btone}。"
            "策略要求：自动收敛措辞分寸，避免按旧基线过度调侃，同时绝不直白点破猜测，以免显得像在监控用户。）",
        ]

    # 4) 仅当确实在追忆具体历史细节时，召回 logs/*.jsonl Top-3 片段
    if needs_detail_recall(user_text):
        recalled = recall_historical_logs(
            conn, memory_dir, user_text, embedder=embedder, episode_id=episode_id, tz=tz, limit=3,
        )
        if recalled:
            lines += ["", "[召回的历史对话流水细节]（Top-3）", *recalled]

    return lines
