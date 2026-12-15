"""异步旁路记忆整理器（Async Side-Query Consolidator）。

在每轮对话回复发出后的后台异步线程中执行（绝不阻塞主对话输出）：
1. 增量落盘：将本轮对话追加写入当月 logs/YYYY-MM.jsonl，同步向量/全文检索索引；将新事实增量合入 domains/*.md 与 INDEX.md；
   将待办提醒、约定与日程同步写入 state/active_tasks.json。
2. 悬置线索状态机（state/pending_threads.json）：
   - 捕获新提起的未决计划/悬置意图（status="pending"）；
   - 根据用户对试探确认的肯定或否定，将 likely_activated 线索正式跃迁为 active 或 closed。
3. 关系漂移检测（Drift Check，state/relation_graph.json -> domains/relationships.md）：
   - 对比本轮提及联系人时的语气/角色（recent_tone）与 baseline_tone，在连续显著反差（如对调侃好友连续起草极度正式的交接消息）
     或长期断联重提时生成/更新 relation_shift_hypothesis；
   - 若用户明示关系变更，直接更新 baseline_role / baseline_tone 并刷新 domains/relationships.md。
"""
from __future__ import annotations

import logging
import re
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from alf import prefs
from alf.config import Settings
from alf.text import clean, cut, same_wording
from alf.types import Turn
from . import embed, hybrid, retrieve

log = logging.getLogger("alf.memory.consolidator")

_CONFIRM_THREAD = re.compile(
    r"^(?:对|是的?|嗯+|没错|确实|正有此意|正打算|准备去|打算去|已经定了|定下来了|开始弄了|弄起来了)"
    r"|(?:准备|打算|决定|已经)(?:去|办|定|订|买|启动|推进|报名)",
)
_CLOSE_THREAD = re.compile(
    r"不去了|取消了|算了|黄了|作罢|不打算|不弄了|放弃了|改主意了|早就(?:办完|弄完|结束)了|不是(?:这|那)件事|没这打算"
)
_NEW_TENTATIVE_PLAN = re.compile(
    r"(?:一直想|在想要不要|纠结要不要|考虑要不要|盘算着|琢磨着|有空想|过阵子想|年底想|放假想)([^，。！？!?\n]{3,32})"
)

_FORMAL_HANDOVER_CUES = re.compile(
    r"正式|交接|结算|清算|敬语|烦请|特此|知悉|查收|谨启|顺颂|公事|协议|解除|退出|切割|移交|确认函|书面|措辞严谨|官方|公函|归还|账目"
)
_POLITE_FORMAL_CUES = re.compile(r"您|贵司|惠存|劳驾|恳请|望知悉|请查收|礼貌且疏离|客气生分")
_COLD_TENSE_CUES = re.compile(r"绝交|拉黑|闹翻|吵架|冷战|别提他|别提她|不想理|心寒|翻脸|撕破脸")
_CASUAL_WARM_CUES = re.compile(r"哈哈|损他|损她|调侃|开黑|撸串|约酒|约饭|哥们|死党|闺蜜|逗他|搞笑|吐槽")

_EXPLICIT_REL_PATTERNS: tuple[tuple[re.Pattern[str], str, str], ...] = (
    (re.compile(r"拆伙了|散伙了|解除合作"), "前合伙人（已拆伙）", "礼貌正式"),
    (re.compile(r"分手了|成了前任|前女友|前男友"), "前任", "客气疏离"),
    (re.compile(r"绝交了|闹翻了|拉黑了"), "已断交联系人", "冷淡疏离"),
    (re.compile(r"(?:成了|变成|升成)我的?(?:老板|上司|直属主管|领导)"), "直属上司", "礼貌正式"),
)

_CASUAL_BASELINES = ("轻松", "调侃", "亲近", "熟稔", "自然", "随和", "死党", "玩笑")
_CONTRAST_TONES = ("极度正式", "礼貌正式", "公事交接", "冷淡疏离", "紧张冲突")
LONG_SILENCE_DAYS = 90


def _extract_keywords(
    text: str,
    topic: str = "",
    llm_keywords: list[str] | tuple[str, ...] = (),
) -> list[str]:
    """提取悬置线索完整语义触发词（禁止使用 FTS5 滑窗 2-gram 碎片）。"""
    return hybrid.extract_thread_keywords(text, topic, llm_keywords)


def _is_self_agent(edge_or_item: dict[str, Any], agent_name: str = "") -> bool:
    return hybrid.is_self_agent(edge_or_item, agent_name)


def classify_contact_tone(user_text: str) -> tuple[str, int]:
    """基于用户原话识别本轮针对联系人的语气类别与正式/反差强度。"""
    txt = clean(user_text)
    formal_hits = len(_FORMAL_HANDOVER_CUES.findall(txt)) + len(_POLITE_FORMAL_CUES.findall(txt))
    cold_hits = len(_COLD_TENSE_CUES.findall(txt))
    casual_hits = len(_CASUAL_WARM_CUES.findall(txt))

    if cold_hits > 0:
        return "紧张冲突", cold_hits + 1
    if formal_hits >= 2:
        return "极度正式", formal_hits
    if formal_hits == 1 and casual_hits == 0:
        return "礼貌正式", 1
    if casual_hits > 0:
        return "轻松调侃", casual_hits
    return "自然日常", 0


def _is_casual_baseline(baseline_tone: str) -> bool:
    bt = clean(baseline_tone)
    return any(k in bt for k in _CASUAL_BASELINES)


def _is_contrasting_tone(tone: str) -> bool:
    t = clean(tone)
    return any(k in t for k in _CONTRAST_TONES)


# --- 1. 悬置意图线索池维护（state/pending_threads.json）------------------------------

def update_pending_threads(
    memory_dir: Path,
    conn: sqlite3.Connection,
    *,
    user_text: str,
    episode_id: int,
    now_ts: int,
    triggered_before_turn: set[str] | frozenset[str] = frozenset(),
    side_threads: list[dict[str, Any]] | tuple[dict[str, Any], ...] = (),
) -> bool:
    """维护 pending_threads.json：推进已激活线索状态机，并收录新提起的悬置计划。"""
    threads = hybrid.load_pending_threads(memory_dir)
    changed = hybrid.reconcile_expired_fact_threads(conn, threads, now_ts)
    txt = clean(user_text)

    # 1) 根据模型旁路输出推进状态或新增线索
    for item in side_threads:
        if not isinstance(item, dict):
            continue
        action = str(item.get("action") or "").strip().lower()
        topic = clean(item.get("topic") or "", 40)
        tid = clean(item.get("id") or "", 40)
        if action in ("activate", "active", "close", "closed"):
            new_status = "active" if action.startswith("activ") else "closed"
            for thr in threads:
                if (tid and thr.get("id") == tid) or (topic and (same_wording(thr.get("topic"), topic) or topic in str(thr.get("topic")))):
                    if thr.get("status") != new_status:
                        thr["status"] = new_status
                        thr["last_triggered_at"] = now_ts
                        changed = True
        elif action == "add" and topic:
            if not any(same_wording(t.get("topic"), topic) and t.get("status") != "closed" for t in threads):
                kws = _extract_keywords(txt, topic, item.get("trigger_keywords") or ())
                threads.append({
                    "id": f"thr_{episode_id}_{len(threads) + 1}",
                    "topic": topic,
                    "status": "pending",
                    "trigger_keywords": kws[:6],
                    "context_summary": clean(item.get("summary") or txt, 120),
                    "created_at": now_ts,
                    "last_triggered_at": None,
                })
                changed = True

    # 2) 对上一轮已处于 likely_activated 的线索，依据用户本轮确认或否定做确定性跃迁
    for thr in threads:
        if thr.get("status") != "likely_activated":
            continue
        tid = str(thr.get("id") or "")
        # 仅当该线索在本轮之前就已被激活试探过，或用户本轮话语直接带有明确作罢/确认词时推进
        was_probed_earlier = tid in triggered_before_turn
        kws = [clean(k).lower() for k in (thr.get("trigger_keywords") or []) if clean(k)]
        mentions_topic = any(k in txt.lower() for k in kws) or clean(thr.get("topic", "")).lower() in txt.lower()

        if _CLOSE_THREAD.search(txt) and (was_probed_earlier or mentions_topic):
            thr["status"] = "closed"
            thr["last_triggered_at"] = now_ts
            changed = True
        elif _CONFIRM_THREAD.search(txt) and was_probed_earlier:
            thr["status"] = "active"
            thr["last_triggered_at"] = now_ts
            changed = True

    # 3) 从本轮新写入数据库的 follow_up / expires_at 事实自动同步进 pending_threads.json
    new_loop_facts = conn.execute(
        "SELECT id, topic, text, quote, recorded_at, expires_at, aftermath FROM facts"
        " WHERE source_episode = ? AND valid_to IS NULL AND category != 'moment'"
        " AND (aftermath IS NULL OR aftermath != 'done')"
        " AND (follow_up = 1 OR (expires_at IS NOT NULL AND expires_at > ?))",
        (episode_id, now_ts),
    ).fetchall()
    for r in new_loop_facts:
        fid = f"fact_{r['id']}"
        topic_val = clean(r["topic"] or r["text"][:28])
        if not any(t.get("id") == fid or (same_wording(t.get("topic"), topic_val) and t.get("status") != "closed") for t in threads):
            threads.append({
                "id": fid,
                "topic": topic_val,
                "status": "pending",
                "trigger_keywords": _extract_keywords(r["text"], r["topic"] or ""),
                "context_summary": clean(r["text"]) + (f"（原话：{clean(r['quote'])}）" if r["quote"] else ""),
                "created_at": int(r["recorded_at"]),
                "last_triggered_at": None,
            })
            changed = True

    # 4) 规则兜底捕获口语里的未决意向（如"一直在想要不要去学潜水"）
    if m := _NEW_TENTATIVE_PLAN.search(txt):
        plan = clean(m.group(1), 30)
        if len(plan) >= 3 and not any(
            (plan in str(t.get("topic", "")) or str(t.get("topic", "")) in plan) and t.get("status") != "closed"
            for t in threads
        ):
            threads.append({
                "id": f"thr_{episode_id}",
                "topic": plan,
                "status": "pending",
                "trigger_keywords": _extract_keywords(plan, plan),
                "context_summary": cut(txt, 100),
                "created_at": now_ts,
                "last_triggered_at": None,
            })
            changed = True

    if changed:
        hybrid.save_pending_threads(memory_dir, threads)
    return changed


# --- 2. 关系漂移检测（Drift Check，state/relation_graph.json）------------------------

def update_relation_graph(
    memory_dir: Path,
    *,
    user_text: str,
    now_ts: int,
    tz=ZoneInfo("Australia/Sydney"),
    side_relations: list[dict[str, Any]] | tuple[dict[str, Any], ...] = (),
    agent_name: str = "",
) -> bool:
    """对提及的联系人执行关系漂移检测（Drift Check），必要时生成假设或更新基线并刷新 relationships.md。"""
    resolved_agent = hybrid.read_agent_name(memory_dir, agent_name)
    raw_edges = hybrid.load_relation_graph(memory_dir)
    edges = [e for e in raw_edges if not _is_self_agent(e, resolved_agent)]
    changed = len(edges) != len(raw_edges)
    txt = clean(user_text)
    if not txt and not side_relations:
        if changed:
            hybrid.save_relation_graph(memory_dir, edges)
            hybrid.sync_relationships_domain(memory_dir, edges, now_ts=now_ts, tz=tz, agent_name=resolved_agent)
        return changed

    low_txt = txt.lower()
    side_by_name: dict[str, dict[str, Any]] = {}
    for item in side_relations:
        if isinstance(item, dict) and clean(item.get("name")) and not _is_self_agent(item, resolved_agent):
            side_by_name[clean(item["name"]).lower()] = item

    # 1) 检查已有关系边是否在本轮被提及
    matched_names: set[str] = set()
    for edge in edges:
        cname = clean(edge.get("name") or "")
        if not cname or _is_self_agent(edge, resolved_agent):
            continue
        if not edge.get("relationship_tier"):
            edge["relationship_tier"] = hybrid.infer_relationship_tier(clean(edge.get("baseline_role") or ""))
            changed = True
        aliases = [clean(a) for a in (edge.get("aliases") or []) if clean(a)]
        all_names = [cname, *aliases]
        side_info = next((side_by_name[n.lower()] for n in all_names if n.lower() in side_by_name), None)
        mentioned = any(n.lower() in low_txt for n in all_names) or (side_info is not None)
        if not mentioned:
            continue

        matched_names.add(cname.lower())
        prev_last = int(edge.get("last_mentioned_at") or 0)
        prev_count = int(edge.get("mention_count") or 0)
        silence_days = int((now_ts - prev_last) // 86400) if prev_last and now_ts > prev_last else 0

        lex_tone, lex_strength = classify_contact_tone(txt)
        llm_tone = clean((side_info or {}).get("observed_tone") or "")
        observed_tone = llm_tone if (llm_tone and lex_strength == 0) else (
            "极度正式" if lex_tone == "极度正式" else (llm_tone or lex_tone)
        )

        edge["mention_count"] = prev_count + 1
        edge["last_mentioned_at"] = now_ts
        edge["recent_tone"] = observed_tone
        changed = True

        # 检查是否明示了关系变更
        explicit_hit = None
        for pat, new_role, new_tone in _EXPLICIT_REL_PATTERNS:
            if pat.search(txt):
                explicit_hit = (new_role, new_tone)
                break
        if side_info and side_info.get("explicit_change") and clean(side_info.get("role")):
            explicit_hit = (clean(side_info["role"]), observed_tone or "自然日常")

        if explicit_hit is not None:
            edge["baseline_role"], edge["baseline_tone"] = explicit_hit
            edge["relationship_tier"] = hybrid.infer_relationship_tier(explicit_hit[0])
            edge["recent_tone"] = explicit_hit[1]
            edge["relation_shift_hypothesis"] = ""
            edge["hypothesis_confidence"] = 0.0
            edge["recent_observations"] = []
            continue

        # 维护近期观测窗口（最多保留 5 条）用于识别连续反差
        obs_list = list(edge.get("recent_observations") or [])
        obs_list.append({"at": now_ts, "tone": observed_tone, "strength": lex_strength, "excerpt": cut(txt, 48)})
        obs_list = obs_list[-5:]
        edge["recent_observations"] = obs_list

        baseline_tone = clean(edge.get("baseline_tone") or "自然日常")
        baseline_role = clean(edge.get("baseline_role") or "联系人")

        # 计算末尾连续出现正式/冷淡反差语气的轮数
        contrast_streak = 0
        total_strength = 0
        for ob in reversed(obs_list):
            if _is_contrasting_tone(str(ob.get("tone") or "")):
                contrast_streak += 1
                total_strength += int(ob.get("strength") or 1)
            else:
                break

        llm_shift_note = clean((side_info or {}).get("shift_note") or "")
        if _is_casual_baseline(baseline_tone) and contrast_streak >= 1:
            # 连续 >= 2 次显著正式/交接反差，或单次带有极强公事切割信号 / 模型明确给出漂移说明时生成假设
            if contrast_streak >= 2 or lex_strength >= 3 or llm_shift_note:
                conf = round(min(0.95, 0.58 + 0.14 * contrast_streak + 0.04 * min(total_strength, 4)), 2)
                edge["hypothesis_confidence"] = max(float(edge.get("hypothesis_confidence") or 0.0), conf)
                if llm_shift_note:
                    edge["relation_shift_hypothesis"] = llm_shift_note
                else:
                    streak_desc = f"连续 {contrast_streak} 次" if contrast_streak >= 2 else "突然"
                    edge["relation_shift_hypothesis"] = (
                        f"与{baseline_role}「{cname}」往常互动基线为「{baseline_tone}」，"
                        f"但近期{streak_desc}转为「{observed_tone}」的正式交接/公事措辞，"
                        "疑似出现合作变动、职责切割或关系降温，未确认前宜收敛调侃、保持稳重分寸"
                    )
        elif silence_days >= LONG_SILENCE_DAYS and prev_count >= 3 and not edge.get("relation_shift_hypothesis"):
            edge["relation_shift_hypothesis"] = (
                f"与{baseline_role}「{cname}」已相隔约 {silence_days} 天未再提及，今日重新提起，关系近况可能已有变化"
            )
            edge["hypothesis_confidence"] = 0.55
        elif _is_casual_baseline(observed_tone) and edge.get("relation_shift_hypothesis"):
            # 若连续恢复轻松调侃，逐步消解旧假设
            casual_streak = 0
            for ob in reversed(obs_list):
                if _is_casual_baseline(str(ob.get("tone") or "")):
                    casual_streak += 1
                else:
                    break
            if casual_streak >= 2:
                edge["relation_shift_hypothesis"] = ""
                edge["hypothesis_confidence"] = 0.0

    # 2) 若旁路抽取发现了全新的联系人，加入图谱
    for low_name, item in side_by_name.items():
        if low_name in matched_names or _is_self_agent(item, resolved_agent):
            continue
        cname = clean(item.get("name") or "")
        if not cname:
            continue
        role = clean(item.get("role") or "联系人")
        tone = clean(item.get("observed_tone") or "自然日常")
        edges.append({
            "name": cname,
            "aliases": [clean(a) for a in (item.get("aliases") or []) if clean(a)],
            "relationship_tier": hybrid.infer_relationship_tier(role),
            "baseline_role": role,
            "baseline_tone": tone,
            "recent_tone": tone,
            "mention_count": 1,
            "last_mentioned_at": now_ts,
            "relation_shift_hypothesis": "",
            "hypothesis_confidence": 0.0,
        })
        changed = True

    if changed:
        hybrid.save_relation_graph(memory_dir, edges)
        hybrid.sync_relationships_domain(memory_dir, edges, now_ts=now_ts, tz=tz, agent_name=resolved_agent)
    return changed


# --- 3. 回合后统一异步整理入口 -------------------------------------------------------

def consolidate_turn(
    conn: sqlite3.Connection,
    cfg: Settings,
    *,
    turn: Turn,
    reply_text: str,
    now: datetime,
    user_episode_id: int,
    alf_episode_id: int,
    session_id: str,
    triggered_threads_before: set[str] | frozenset[str] = frozenset(),
    side_data: dict[str, Any] | None = None,
) -> None:
    """在后台异步线程中完成本轮混合记忆落盘、状态同步与主动联想推理。"""
    memory_dir = cfg.resolved_memory_dir
    if not hybrid.is_initialized(memory_dir):
        return

    ts = int(now.timestamp())
    tz = now.tzinfo or cfg.tz
    side = side_data or {}

    # 1) 追加原始对话流水到当月 logs/YYYY-MM.jsonl
    q_text = turn.reply_to.text if turn.reply_to else None
    hybrid.append_log_entry(
        memory_dir,
        episode_id=user_episode_id,
        ts=ts,
        session_id=session_id,
        role="user",
        kind="chat",
        text=turn.text,
        channel=turn.channel,
        source=turn.source,
        quoted=q_text,
        tz=tz,
    )
    hybrid.append_log_entry(
        memory_dir,
        episode_id=alf_episode_id,
        ts=ts,
        session_id=session_id,
        role="alf",
        kind="chat",
        text=reply_text,
        channel=turn.channel,
        source="text",
        tz=tz,
    )

    # 2) 将本轮后台抽取的新事实增量同步至 domains/*.md 与 INDEX.md
    turn_facts = conn.execute(
        "SELECT * FROM facts WHERE source_episode = ? AND valid_to IS NULL ORDER BY id ASC",
        (user_episode_id,),
    ).fetchall()
    needs_index_refresh = False
    for r in turn_facts:
        # 共同经历由专属上下文召回，避免在项目文件里再复制一份私人对话。
        if r["ours"]:
            continue
        superseded = [
            int(s["id"])
            for s in conn.execute("SELECT id FROM facts WHERE superseded_by = ?", (r["id"],)).fetchall()
        ]
        target = hybrid.classify_fact_target(r["category"], r["topic"], r["slot"], r["text"])
        if target == "index":
            needs_index_refresh = True
        elif target == "relationships":
            # 关系事实合入关系图谱与 relationships.md
            edges = hybrid.load_relation_graph(memory_dir)
            hybrid.sync_relationships_domain(
                memory_dir, edges, extra_facts=[f"#{r['id']} {clean(r['text'])}"], now_ts=ts, tz=tz,
            )
        else:
            hybrid.upsert_domain_fact(
                memory_dir,
                target,
                fact_id=int(r["id"]),
                text=r["text"],
                topic=r["topic"],
                slot=r["slot"],
                recorded_at=int(r["recorded_at"]),
                quote=r["quote"],
                superseded_ids=superseded,
                tz=tz,
            )
    if needs_index_refresh:
        hybrid.refresh_index_from_db(conn, cfg, memory_dir)

    # 3) 同步明确待办、日程、周期提醒至 state/active_tasks.json
    hybrid.sync_active_tasks_from_db(conn, memory_dir, tz, ts)

    # 4) 维护悬置意图线索池 state/pending_threads.json
    side_threads = side.get("threads") if isinstance(side.get("threads"), list) else ()
    update_pending_threads(
        memory_dir,
        conn,
        user_text=turn.text,
        episode_id=user_episode_id,
        now_ts=ts,
        triggered_before_turn=triggered_threads_before,
        side_threads=side_threads,
    )

    # 5) 关系漂移检测 state/relation_graph.json -> domains/relationships.md
    side_relations = side.get("relations") if isinstance(side.get("relations"), list) else ()
    current_agent_name = str(prefs.load(conn, cfg).get("persona.name") or "")
    update_relation_graph(
        memory_dir,
        user_text=turn.text,
        now_ts=ts,
        tz=tz,
        side_relations=side_relations,
        agent_name=current_agent_name,
    )

    # 6) 刷新全文检索分段与（已预热时的）增量向量索引
    retrieve.ensure_indexed(conn)
    if getattr(embed, "_loaded", False):
        emb = embed.default()
        if emb is not None:
            retrieve.sync(conn, emb, ts, limit=16)
