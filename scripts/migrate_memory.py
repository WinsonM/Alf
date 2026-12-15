#!/usr/bin/env python3
"""一次性幂等数据迁移脚本：将现有 SQLite + prompts/skills 记忆无损迁移至四层混合记忆架构。

执行步骤：
1. 自动创建安全备份：将 data/alf.db（一致快照）及 data/prompts/、data/skills/ 完整备份至
   data/archive/backup_<timestamp>/，并将历史演进快照 data/alf-before-*.db 归档至 data/archive/legacy_snapshots/（零删除）。
2. 幂等导出四层混合存储（data/memory/，已存在 .migrated 且未传 --force 时跳过覆盖）：
   - agent_persona.md       Agent 独立人设（与用户习惯严格分离）
   - INDEX.md               用户核心锚点（严格 < 600 字）
   - domains/*.md           relationships.md / habits_and_taste.md / ongoing_projects.md（含 YAML frontmatter）
   - state/*.json           active_tasks.json / pending_threads.json / relation_graph.json
   - logs/YYYY-MM.jsonl     按月导出的全部历史 episodes 流水（保留原 SQLite FTS5 + 向量索引作检索加速层）
3. 在仓库根目录创建 memory -> data/memory 软链接（若不存在），并输出迁移前后对账报告。
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import sys
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from alf import prefs, prompts  # noqa: E402
from alf.config import Settings  # noqa: E402
from alf.memory import hybrid  # noqa: E402
from alf.storage import db  # noqa: E402
from alf.text import clean  # noqa: E402


def _backup_data_dir(data_dir: Path, now_dt: datetime) -> Path:
    archive_root = data_dir / "archive"
    stamp = now_dt.strftime("%Y%m%d_%H%M%S")
    backup_dir = archive_root / f"backup_{stamp}"
    suffix = 1
    while backup_dir.exists():
        backup_dir = archive_root / f"backup_{stamp}_{suffix}"
        suffix += 1
    backup_dir.mkdir(parents=True, exist_ok=True)

    src_db = data_dir / "alf.db"
    if src_db.is_file():
        src_conn = sqlite3.connect(f"file:{src_db}?mode=ro", uri=True)
        dst_conn = sqlite3.connect(backup_dir / "alf.db")
        try:
            src_conn.backup(dst_conn)
        finally:
            dst_conn.close()
            src_conn.close()

    for sub in ("prompts", "skills", "memory"):
        src_sub = data_dir / sub
        if src_sub.is_dir() and any(src_sub.iterdir()):
            shutil.copytree(src_sub, backup_dir / sub, dirs_exist_ok=True)

    # 归档顶层遗留的 alf-before-*.db 历史快照到 data/archive/legacy_snapshots/（移动归档，严禁删除）
    legacy_dbs = sorted(data_dir.glob("alf-before-*.db"))
    if legacy_dbs:
        legacy_dir = archive_root / "legacy_snapshots"
        legacy_dir.mkdir(parents=True, exist_ok=True)
        for old_db in legacy_dbs:
            target = legacy_dir / old_db.name
            if not target.exists():
                shutil.move(str(old_db), str(target))

    # 为 data/prompts/persona.md 留一份同目录 .bak 备份便于核查
    persona_src = data_dir / "prompts" / "persona.md"
    persona_bak = data_dir / "prompts" / "persona.md.bak"
    if persona_src.is_file() and not persona_bak.exists():
        shutil.copy2(persona_src, persona_bak)

    return backup_dir


def _extract_trigger_keywords(text: str, topic: str | None = None) -> list[str]:
    return hybrid.extract_thread_keywords(text, topic or "")


def migrate_data_dir(
    data_dir: Path,
    *,
    memory_dir: Path | None = None,
    create_root_symlink: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    """对指定 data_dir 执行完整备份与四层混合记忆幂等迁移，返回对账统计字典。"""
    data_dir = data_dir.resolve()
    mem_dir = (memory_dir or (data_dir / "memory")).resolve()
    marker_path = mem_dir / ".migrated"

    if marker_path.is_file() and not force:
        saved = json.loads(marker_path.read_text(encoding="utf-8"))
        saved["skipped_idempotent"] = True
        return saved

    loc_defaults = prompts.location_defaults(data_dir=data_dir, fallback_tz=os.getenv("ALF_TZ"))
    tz = ZoneInfo(loc_defaults["location.tz"])
    now_dt = datetime.now(tz)
    now_ts = int(now_dt.timestamp())

    backup_dir = _backup_data_dir(data_dir, now_dt)
    hybrid.ensure_dirs(mem_dir)

    db_path = data_dir / "alf.db"
    conn = db.connect(db_path)
    try:
        cfg = Settings(
            tz=tz,
            db_path=db_path,
            attachment_dir=data_dir / "attachments",
            decision_threshold=0.6,
            fact_side_threshold=0.8,
            default_hour=9,
            asr_model="small",
            asr_language=None,
            asr_low_confidence=0.6,
            memory_dir=mem_dir,
        )
        current_prefs = prefs.load(conn, cfg)
        tz = prefs.active_tz(cfg, current_prefs)

        # --- 盘点源数据条数 ---
        active_facts = conn.execute(
            "SELECT * FROM facts WHERE valid_to IS NULL ORDER BY id ASC"
        ).fetchall()
        all_facts_count = conn.execute("SELECT COUNT(*) FROM facts").fetchone()[0]
        impressions_rows = conn.execute(
            "SELECT * FROM impressions WHERE status = 'current' ORDER BY id ASC"
        ).fetchall()
        people_rows = conn.execute("SELECT * FROM people ORDER BY id ASC").fetchall()
        reminders_pending = conn.execute(
            "SELECT * FROM reminders WHERE status = 'pending' ORDER BY due_at ASC"
        ).fetchall()
        pacts_active = conn.execute(
            "SELECT * FROM pacts WHERE status = 'active' ORDER BY id ASC"
        ).fetchall()
        compactions_rows = conn.execute(
            "SELECT * FROM memory_compactions WHERE faded_at IS NULL ORDER BY period ASC"
        ).fetchall()
        skills_rows = conn.execute(
            "SELECT * FROM skills_index WHERE removed_at IS NULL ORDER BY id ASC"
        ).fetchall()
        episodes_rows = conn.execute(
            "SELECT * FROM episodes ORDER BY created_at ASC, id ASC"
        ).fetchall()
        persona_notes = conn.execute(
            "SELECT text FROM persona_notes WHERE removed_at IS NULL ORDER BY id ASC"
        ).fetchall()
        embeddings_count = conn.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0]

        # 1) agent_persona.md（严格保持 Agent 自身独立人设，不混入用户习惯）
        raw_persona_card = prompts.persona_defaults(data_dir=data_dir)
        for k in prompts.PERSONA_PARTS:
            row = conn.execute("SELECT value FROM settings WHERE key = ?", (k,)).fetchone()
            if row:
                try:
                    raw_persona_card[k] = json.loads(row["value"])
                except ValueError:
                    pass
        persona_md = hybrid.build_agent_persona_md(
            raw_persona_card,
            current_prefs,
            [r["text"] for r in persona_notes],
        )
        hybrid._atomic_write_text(mem_dir / "agent_persona.md", persona_md)

        # 2) INDEX.md（< 600 字用户核心锚点）
        identity_lines: list[str] = []
        pref_lines: list[str] = []
        redline_lines: list[str] = []

        # 3) 分拣 facts 到 domains / INDEX
        habits_bullets: list[str] = []
        projects_bullets: list[str] = []
        relationship_bullets: list[str] = []

        for r in active_facts:
            cat = r["category"]
            top = r["topic"]
            sl = r["slot"]
            txt = r["text"]
            target = hybrid.classify_fact_target(cat, top, sl, txt)
            bullet = hybrid.format_fact_bullet(
                r["id"],
                txt,
                topic=top,
                slot=sl,
                recorded_at=r["recorded_at"],
                quote=r["quote"],
                tz=tz,
            )
            if target == "index":
                if cat == "feedback":
                    scope_tag = f"（{r['scope']}）" if r["scope"] else ""
                    redline_lines.append(f"{txt}{scope_tag}")
                elif cat == "location" and sl == "住处":
                    identity_lines.insert(0, txt)
                elif cat in ("preference", "health"):
                    pref_lines.append(txt)
                else:
                    identity_lines.append(txt)
            elif target == "relationships":
                relationship_bullets.append(bullet)
            elif target == "habits_and_taste":
                habits_bullets.append(bullet)
            else:
                projects_bullets.append(bullet)

        for imp in impressions_rows:
            if imp["formed_at"] is not None or imp["days"] >= 1:
                pref_lines.append(f"画像：{imp['text']}")

        if extra_style := clean(current_prefs.get("style.extra") or "", 80):
            redline_lines.insert(0, extra_style)

        # 检查旧 milestones.md（若存在则并入 INDEX / ongoing_projects 并归档原文件）
        old_milestones_file = data_dir / "memory" / "milestones.md"
        milestone_lines: list[str] = []
        if old_milestones_file.is_file():
            for ln in old_milestones_file.read_text(encoding="utf-8").splitlines():
                if ln.startswith("- **"):
                    milestone_lines.append(ln.lstrip("- ").strip())
            shutil.move(str(old_milestones_file), str(backup_dir / "milestones.md"))

        for ms in milestone_lines:
            projects_bullets.append(f"- [重大节点] {ms}")

        index_md = hybrid.build_index_md(
            user_name=str(current_prefs.get("style.user_name") or ""),
            location={k: str(current_prefs.get(k, "")) for k in prompts.LOCATION_PARTS},
            identity_lines=identity_lines,
            preference_lines=pref_lines,
            redline_lines=redline_lines,
        )
        assert len(index_md) < hybrid.INDEX_HARD_LIMIT, f"INDEX.md 超出 600 字上限：{len(index_md)}"
        hybrid._atomic_write_text(mem_dir / "INDEX.md", index_md)

        # 写入 domains/habits_and_taste.md
        habits_title, habits_desc = hybrid.DOMAIN_SPECS["habits_and_taste"]
        habits_body = [f"# {habits_title}", ""]
        if habits_bullets:
            habits_body += ["## 健身数据与日常习惯", *habits_bullets]
        else:
            habits_body.append("（暂无记录）")
        hybrid._atomic_write_text(
            mem_dir / "domains" / "habits_and_taste.md",
            f"{hybrid.render_frontmatter('habits_and_taste', habits_desc)}\n" + "\n".join(habits_body).strip() + "\n",
        )

        # 写入 domains/ongoing_projects.md（合并 study_work、关键 moment、周日摘要与已沉淀操作经验）
        proj_title, proj_desc = hybrid.DOMAIN_SPECS["ongoing_projects"]
        proj_body = [f"# {proj_title}", ""]
        if projects_bullets:
            proj_body += ["## 项目进展与关键经历", *projects_bullets]
        if compactions_rows:
            proj_body += ["", "## 近期阶段摘要"]
            for c in compactions_rows:
                proj_body.append(
                    hybrid.format_compaction_bullet(c["level"], c["period"], int(c["importance"]), c["summary"])
                )
        if skills_rows:
            proj_body += ["", "## 已验证的操作经验（SOP）"]
            for sk in skills_rows:
                tools_str = "、".join(json.loads(sk["tools"] or "[]"))
                proj_body.append(f"- **{clean(sk['title'])}**（工具：{tools_str}）：{clean(sk['summary'])}")
        if len(proj_body) <= 2:
            proj_body.append("（暂无记录）")
        hybrid._atomic_write_text(
            mem_dir / "domains" / "ongoing_projects.md",
            f"{hybrid.render_frontmatter('ongoing_projects', proj_desc)}\n" + "\n".join(proj_body).strip() + "\n",
        )

        # 4) state/active_tasks.json
        hybrid.sync_active_tasks_from_db(conn, mem_dir, tz, now_ts)
        active_tasks = hybrid.load_active_tasks(mem_dir)

        # 5) state/pending_threads.json（仅限当前仍有效的未了结 follow_up / 未到期 expires_at / 未完结 aftermath='open'）
        loop_rows = conn.execute(
            "SELECT * FROM facts WHERE valid_to IS NULL AND category != 'moment'"
            " AND (aftermath IS NULL OR aftermath != 'done')"
            " AND (follow_up = 1 OR (expires_at IS NOT NULL AND expires_at > ?) OR aftermath = 'open')"
            " ORDER BY id ASC",
            (now_ts,),
        ).fetchall()
        pending_threads: list[dict[str, Any]] = []
        for r in loop_rows:
            pending_threads.append({
                "id": f"fact_{r['id']}",
                "topic": clean(r["topic"] or r["text"][:28]),
                "status": "pending",
                "trigger_keywords": _extract_trigger_keywords(r["text"], r["topic"]),
                "context_summary": clean(r["text"]) + (f"（原话：{clean(r['quote'])}）" if r["quote"] else ""),
                "created_at": int(r["recorded_at"]),
                "last_triggered_at": int(r["touched_at"]) if r["touched_at"] else None,
            })
        hybrid.save_pending_threads(mem_dir, pending_threads)

        # 6) state/relation_graph.json + domains/relationships.md（严格排除 Agent 自身）
        alf_name = clean(raw_persona_card.get("persona.name") or "Alf")
        edges: list[dict[str, Any]] = []
        known_names: set[str] = set()

        # 6a. 已命名的声纹人物
        for p in people_rows:
            if p["is_me"] or p["ignored"]:
                continue
            pname = clean(p["name"] or "")
            if not pname or hybrid.is_self_agent({"name": pname}, alf_name):
                continue
            utt_stats = conn.execute(
                "SELECT COUNT(*) AS c, MAX(started_at) AS last_ts FROM utterances WHERE person_id = ?",
                (p["id"],),
            ).fetchone()
            role = "身边联系人（录音声纹已识别）"
            edges.append({
                "name": pname,
                "aliases": [],
                "relationship_tier": hybrid.infer_relationship_tier(role),
                "baseline_role": role,
                "baseline_tone": "自然日常",
                "recent_tone": "自然日常",
                "mention_count": max(1, int(utt_stats["c"] or 1)),
                "last_mentioned_at": int(utt_stats["last_ts"] or p["named_at"] or p["created_at"]),
                "relation_shift_hypothesis": "",
                "hypothesis_confidence": 0.0,
            })
            known_names.add(pname.lower())

        # 6b. 历史及当前 relationship 事实
        rel_fact_rows = conn.execute(
            "SELECT * FROM facts WHERE category = 'relationship' ORDER BY id ASC"
        ).fetchall()
        rel_extra_lines = list(relationship_bullets)
        for rf in rel_fact_rows:
            status_note = "" if rf["valid_to"] is None else "（历史记录）"
            line = f"#{rf['id']} {clean(rf['text'])}{status_note}"
            if rf["valid_to"] is not None:
                rel_extra_lines.append(line)

        hybrid.save_relation_graph(mem_dir, edges)
        hybrid.sync_relationships_domain(mem_dir, edges, extra_facts=rel_extra_lines, now_ts=now_ts, tz=tz, agent_name=alf_name)

        # 7) logs/YYYY-MM.jsonl（全量按月导出 episodes）
        # 清空已有重导出的月文件以确保幂等对账精确一致
        for old_jsonl in (mem_dir / "logs").glob("*.jsonl"):
            old_jsonl.unlink()
        hybrid._log_tail_ids.clear()

        logs_by_month: dict[str, int] = {}
        for ep in episodes_rows:
            p = hybrid.append_log_entry(
                mem_dir,
                episode_id=int(ep["id"]),
                ts=int(ep["created_at"]),
                session_id=str(ep["session_id"]),
                role=str(ep["role"]),
                kind=str(ep["kind"]),
                text=str(ep["text"]),
                channel=ep["channel"],
                source=str(ep["source"]),
                quoted=ep["quoted"],
                tz=tz,
            )
            logs_by_month[p.name] = logs_by_month.get(p.name, 0) + 1

        if create_root_symlink:
            root_link = ROOT / "memory"
            if not root_link.exists() and not root_link.is_symlink():
                rel_target = os.path.relpath(mem_dir, ROOT)
                root_link.symlink_to(rel_target)

        report = {
            "migrated_at": now_dt.isoformat(timespec="seconds"),
            "backup_dir": str(backup_dir),
            "memory_dir": str(mem_dir),
            "source_counts": {
                "facts_total": all_facts_count,
                "facts_active": len(active_facts),
                "impressions_current": len(impressions_rows),
                "reminders_pending": len(reminders_pending),
                "pacts_active": len(pacts_active),
                "compactions_active": len(compactions_rows),
                "skills_active": len(skills_rows),
                "episodes_total": len(episodes_rows),
                "embeddings_preserved": embeddings_count,
            },
            "migrated_counts": {
                "agent_persona_chars": len(persona_md),
                "index_chars": len(index_md),
                "index_under_600": len(index_md) < 600,
                "habits_and_taste_items": len(habits_bullets),
                "ongoing_projects_items": len(projects_bullets) + len(compactions_rows) + len(skills_rows),
                "relationships_edges": len(edges),
                "active_tasks_reminders": len(active_tasks.get("reminders", [])),
                "pending_threads": len(pending_threads),
                "logs_by_month": logs_by_month,
                "logs_total_exported": sum(logs_by_month.values()),
            },
        }
        hybrid._atomic_write_json(marker_path, report)
        return report
    finally:
        conn.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="将现有记忆数据备份并幂等迁移到四层混合记忆目录")
    parser.add_argument("--data-dir", type=Path, default=Path(os.getenv("ALF_DATA_DIR") or (ROOT / "data")))
    parser.add_argument("--memory-dir", type=Path, default=None)
    parser.add_argument("--no-symlink", action="store_true", help="不在项目根目录创建 memory 软链接")
    parser.add_argument("--force", action="store_true", help="即使存在 .migrated 标记也重新导出")
    args = parser.parse_args()

    report = migrate_data_dir(
        args.data_dir,
        memory_dir=args.memory_dir,
        create_root_symlink=not args.no_symlink,
        force=args.force,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
