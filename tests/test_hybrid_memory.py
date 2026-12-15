"""四层混合记忆 + 主动联想推理架构全链路单元测试。

覆盖第四阶段三大核心验证场景：
1. 存量兼容与幂等迁移测试：旧事实、健身记录与跨月历史对话无损迁移并在新架构下正常按需挂载与召回；
2. 状态跃迁联想测试：pending 线索 -> 关联提问触发 [ASSOCIATION_HINT] & likely_activated（先答后试探、不擅改日程） -> 确认/否定跃迁 active/closed；
3. 关系变化联想测试：轻松调侃好友 -> 连续要求起草极度正式的交接消息 -> 旁路整理器生成 relation_shift_hypothesis -> 下轮触发 [RELATION_SHIFT_HINT] -> 明示变更刷新基线与 relationships.md。
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

from alf import prefs
from alf.agent import chat
from alf.agent.chat import ChatAgent
from alf.agenda.reminders import Reminders
from alf.companion import impressions
from alf.config import Settings
from alf.memory import associative, consolidator, hybrid
from alf.memory.store import FEEDBACK, MOMENT, Memory
from alf.models.decide import Decider
from alf.models.llm import LLM
from alf.storage import db, timeline
from alf.types import Turn
from scripts.migrate_memory import migrate_data_dir

from .conftest import NOW, TZ, FakeLLM, Scripted


def _make_file_cfg(data_dir: Path) -> Settings:
    return Settings(
        tz=TZ,
        db_path=data_dir / "alf.db",
        attachment_dir=data_dir / "attachments",
        decision_threshold=0.6,
        fact_side_threshold=0.8,
        default_hour=9,
        asr_model="tiny",
        asr_language=None,
        asr_low_confidence=0.6,
        memory_dir=data_dir / "memory",
    )


def test_legacy_migration_reconciliation_and_recall_compatibility(tmp_path: Path):
    data_dir = tmp_path / "data"
    (data_dir / "prompts").mkdir(parents=True)
    (data_dir / "prompts" / "persona.md").write_text(
        "# 人设\n\n## 名字\nAlf\n\n## 身份\n住在 Mac 里的独立助理。\n\n## 性格\n嘴上利落，办事稳当。\n",
        encoding="utf-8",
    )
    cfg = _make_file_cfg(data_dir)
    conn = db.connect(cfg.db_path)
    decider = Decider(Scripted(rel="unrelated", same=0.9, target=0.9, claim=0.05), conn)
    mem = Memory(conn, decider, cfg.decision_threshold)
    ts_aug = int(datetime(2026, 8, 15, 14, 0, tzinfo=TZ).timestamp())
    ts_sep = int(NOW.timestamp())

    # 写入旧版各层存量数据：核心住处、红线要求、健身主题槽位、重要经历、印象、待办提醒、跨月对话流水
    mem.write("住在悉尼", "location", now=ts_aug, slot="住处", quote="住在悉尼")
    mem.write("回复尽量简短，别连续追问", FEEDBACK, now=ts_aug, quote="回复简短别追问")
    mem.write("深蹲做组用 85kg", "health", now=ts_sep, topic="健身", slot="深蹲", quote="深蹲85kg")
    mem.write("上斜哑铃卧推用 30kg", "preference", now=ts_sep, topic="健身", slot="上斜哑铃卧推", quote="上斜30kg")
    mem.write("在等暑期实习的终面结果", "study_work", now=ts_sep, follow_up=True, importance=7, quote="等暑期实习终面结果")
    mem.write("8月15日去蓝山徒步了", MOMENT, now=ts_aug, importance=7, feeling="风景绝了", quote="去蓝山徒步")

    imp_id = impressions.add(conn, "习惯晚上集中写代码", [{"episode": 1, "quote": "晚上写代码效率高", "at": ts_aug}], ts_aug)
    impressions.reinforce(conn, imp_id, [{"episode": 2, "quote": "又写到半夜", "at": ts_sep}], ts_sep, TZ)
    Reminders(conn, TZ).add("交编译原理大作业", NOW + timedelta(days=2), now=ts_sep)

    timeline.log_turn(conn, "s1", "user", Turn("上次蓝山徒步那家山顶咖啡馆叫 Echo Point Brew"), ts_aug)
    timeline.log_turn(conn, "s1", "alf", Turn("名字挺好记"), ts_aug + 5)
    timeline.log_turn(conn, "s2", "user", Turn("今天练腿状态不错，深蹲85kg很稳"), ts_sep - 3600)
    timeline.log_turn(conn, "s2", "alf", Turn("稳扎稳打"), ts_sep - 3595)
    conn.close()

    # 1) 执行迁移并对账
    report = migrate_data_dir(data_dir, create_root_symlink=False)
    assert Path(report["backup_dir"]).is_dir()
    assert (Path(report["backup_dir"]) / "alf.db").is_file()
    assert report["source_counts"]["episodes_total"] == 4
    assert report["migrated_counts"]["logs_total_exported"] == 4
    assert report["migrated_counts"]["logs_by_month"] == {"2026-08.jsonl": 2, "2026-09.jsonl": 2}
    assert report["migrated_counts"]["index_under_600"] is True

    # 幂等重跑验证
    again = migrate_data_dir(data_dir, create_root_symlink=False)
    assert again.get("skipped_idempotent") is True

    mem_dir = cfg.resolved_memory_dir
    index_text = (mem_dir / "INDEX.md").read_text(encoding="utf-8")
    assert len(index_text) < 600
    assert "悉尼" in index_text and "住在悉尼" not in index_text and "回复尽量简短" in index_text

    # 验证所有 domains/*.md 顶部均包含 YAML frontmatter (name, description)
    docs = {d.name: d for d in hybrid.list_domain_docs(mem_dir)}
    assert {"relationships", "habits_and_taste", "ongoing_projects"} <= set(docs)
    for d in docs.values():
        raw = d.path.read_text(encoding="utf-8")
        assert raw.startswith("---\nname: ") and "\ndescription: " in raw.split("---")[1]

    # 2) 验证在新架构下：System Prompt 顶部常驻加载 agent_persona.md + INDEX.md，健身记录按需挂载，历史对话细节可召回
    conn2 = db.connect(cfg.db_path)
    try:
        fake = FakeLLM(
            "你深蹲现在是 85kg，上斜哑铃卧推 30kg",
            [("recall", {"query": "蓝山 咖啡馆"})],
            "你当时说那家山顶咖啡馆叫 Echo Point Brew",
        )
        agent = ChatAgent(
            conn2,
            LLM(fake, conn2),
            Decider(Scripted(rel="unrelated", claim=0.05, accepted=0.05), conn2),
            cfg,
            clock=lambda: NOW,
        )

        # 问健身：自动路由挂载 habits_and_taste.md，且常驻前缀位于 System Prompt 顶部
        r1 = agent.handle(Turn("看看我现在深蹲和卧推都是多少重量"))
        assert "85kg" in r1.text
        sys_prompt = fake.chat_requests[0]["messages"][0]["content"]
        assert sys_prompt.startswith("# Agent 独立人设（Alf）")
        assert "# 用户核心锚点（INDEX）" in sys_prompt
        assert sys_prompt.index("# 用户核心锚点（INDEX）") < sys_prompt.index("## 你能做的事")
        assert "[按需挂载的领域记忆 · habits_and_taste]" in fake.context(0)
        assert "深蹲做组用 85kg" in fake.context(0)

        # 问跨月历史对话细节：既自动触发 Top-3 历史流水细节注入，也能通过 recall 工具完整取回
        r2 = agent.handle(Turn("还记得我上次蓝山徒步提过的那家咖啡馆叫什么吗？"))
        assert "Echo Point Brew" in r2.text
        assert "Echo Point Brew" in fake.context(1)
    finally:
        conn2.close()


def test_pending_thread_association_hint_and_lifecycle_transitions(tmp_path: Path):
    data_dir = tmp_path / "data"
    cfg = _make_file_cfg(data_dir)
    mem_dir = cfg.resolved_memory_dir
    hybrid.ensure_default_domains(mem_dir)
    hybrid._atomic_write_text(
        mem_dir / "agent_persona.md",
        hybrid.build_agent_persona_md({"persona.name": "Alf", "persona.traits": "靠谱克制，分寸感强"}),
    )
    hybrid._atomic_write_text(mem_dir / "INDEX.md", hybrid.build_index_md(identity_lines=["住在悉尼"]))

    # 预置一条处于 pending 状态的悬置计划线索
    ts0 = int(NOW.timestamp()) - 5 * 86400
    hybrid.save_pending_threads(mem_dir, [{
        "id": "thr_hokkaido",
        "topic": "冬季去北海道二世谷滑雪旅行",
        "status": "pending",
        "trigger_keywords": ["北海道", "札幌", "二世谷", "滑雪", "雪具"],
        "context_summary": "用户上周提过今年冬天想去北海道滑雪，但一直没定具体出发时间",
        "created_at": ts0,
        "last_triggered_at": None,
    }])

    conn = db.connect(cfg.db_path)
    try:
        fake = FakeLLM(
            "12月悉尼飞札幌往返一般在 900 到 1300 澳币左右，转机东京会便宜些\n对了，你这是准备把之前念叨的北海道滑雪提上日程啦？",
            "太棒了，等你定好具体哪天出发跟我说，我再帮你记提醒",
        )
        agent = ChatAgent(
            conn,
            LLM(fake, conn),
            Decider(Scripted(rel="unrelated", claim=0.05, accepted=0.05), conn),
            cfg,
            clock=lambda: NOW,
        )

        # 第 1 轮：用户查询关联的客观问题（飞札幌机票） -> 注入 [ASSOCIATION_HINT]，状态变为 likely_activated，且不擅改任何日程
        reply1 = agent.handle(Turn("12月飞札幌的机票大概什么价位？"))
        ctx1 = fake.context(0)
        sys1 = fake.chat_requests[0]["messages"][0]["content"]

        assert "[ASSOCIATION_HINT: 疑似开启了此前悬置的计划 - 冬季去北海道二世谷滑雪旅行]" in ctx1
        assert "先直接高质量完成当前查询，再在结尾轻声试探确认" in sys1
        assert "900 到 1300 澳币" in reply1.text and "北海道滑雪" in reply1.text
        assert agent.reminders.pending() == []

        threads_after_t1 = hybrid.load_pending_threads(mem_dir)
        assert threads_after_t1[0]["status"] == "likely_activated"
        assert threads_after_t1[0]["last_triggered_at"] == int(NOW.timestamp())

        # 第 2 轮：用户肯定确认 -> 异步旁路整理器将其正式跃迁为 active
        agent.clock = lambda: NOW + timedelta(minutes=2)
        agent.handle(Turn("对，正打算下个月去滑一周"))
        threads_after_t2 = hybrid.load_pending_threads(mem_dir)
        assert threads_after_t2[0]["status"] == "active"

        # 补充验证：若另一条 likely_activated 线索被用户否定，则跃迁为 closed
        hybrid.save_pending_threads(mem_dir, [{
            "id": "thr_diving",
            "topic": "考潜水证",
            "status": "likely_activated",
            "trigger_keywords": ["潜水", "凯恩斯"],
            "context_summary": "纠结要不要去考 OW 潜水证",
            "created_at": ts0,
            "last_triggered_at": int(NOW.timestamp()),
        }])
        fake.script.append("行，那以后有空再说")
        agent.clock = lambda: NOW + timedelta(minutes=5)
        agent.handle(Turn("今年不去了，考潜水证这事取消了"))
        assert hybrid.load_pending_threads(mem_dir)[0]["status"] == "closed"
    finally:
        conn.close()


def test_relation_drift_generates_hypothesis_and_injects_hint_async(tmp_path: Path):
    data_dir = tmp_path / "data"
    cfg = _make_file_cfg(data_dir)
    mem_dir = cfg.resolved_memory_dir
    hybrid.ensure_default_domains(mem_dir)
    hybrid._atomic_write_text(
        mem_dir / "agent_persona.md",
        hybrid.build_agent_persona_md({"persona.name": "Alf", "persona.traits": "敏锐但有分寸，绝不当面八卦"}),
    )
    hybrid._atomic_write_text(mem_dir / "INDEX.md", hybrid.build_index_md(identity_lines=["独立开发者"]))

    # 预置好友「阿杰」：基线为死党好友 + 轻松调侃，初始无任何漂移假设
    ts_base = int(NOW.timestamp()) - 10 * 86400
    initial_edges = [{
        "name": "阿杰",
        "aliases": ["杰哥"],
        "baseline_role": "死党好友兼早期搭档",
        "baseline_tone": "轻松调侃",
        "recent_tone": "轻松调侃",
        "mention_count": 12,
        "last_mentioned_at": ts_base,
        "relation_shift_hypothesis": "",
        "hypothesis_confidence": 0.0,
    }]
    hybrid.save_relation_graph(mem_dir, initial_edges)
    hybrid.sync_relationships_domain(mem_dir, initial_edges, now_ts=ts_base, tz=TZ)

    conn = db.connect(cfg.db_path)
    fake = FakeLLM(
        "已为你拟好致阿杰的项目代码与文档移交说明，请过目",
        "已按严谨书面措辞拟好账目清算与协议解除确认函",
        "收到，下午三点交接材料的话建议提前把清单核对一遍",
        "明白了，旧的一页翻过去，接下来专注你自己的新方向",
    )
    agent = ChatAgent(
        conn,
        LLM(fake, conn),
        Decider(Scripted(rel="unrelated", claim=0.05, accepted=0.05, fun=0.2, annoyed=0.05), conn),
        cfg,
        clock=lambda: NOW,
        async_postprocess=True,
    )
    try:
        # 第 1 次正式交接请求
        agent.handle(Turn("帮我给阿杰起草一段正式的项目代码移交说明，全程用敬语「您」，结尾写特此知悉"))
        agent.wait_postprocess(timeout=3.0)

        # 第 2 次连续要求起草极度正式的清算与协议解除消息
        agent.clock = lambda: NOW + timedelta(minutes=10)
        agent.handle(Turn("再给阿杰起草一份正式的账目结算与合作协议解除确认函，措辞严谨书面，烦请他签字归还钥匙"))
        agent.wait_postprocess(timeout=3.0)

        # 验证异步旁路整理器已自动生成 relation_shift_hypothesis 并同步到 relationships.md
        edges = hybrid.load_relation_graph(mem_dir)
        ajie = next(e for e in edges if e["name"] == "阿杰")
        assert ajie["recent_tone"] == "极度正式"
        assert ajie["relation_shift_hypothesis"] != ""
        assert "轻松调侃" in ajie["relation_shift_hypothesis"]
        assert "正式" in ajie["relation_shift_hypothesis"]
        assert ajie["hypothesis_confidence"] >= 0.8

        rel_md = (mem_dir / "domains" / "relationships.md").read_text(encoding="utf-8")
        assert "阿杰" in rel_md and "近期动态假设" in rel_md

        # 第 3 轮：再次提及阿杰时，自动向上下文注入 [RELATION_SHIFT_HINT: ...]
        agent.clock = lambda: NOW + timedelta(hours=1)
        agent.handle(Turn("阿杰刚回消息说下午三点过来拿交接材料"))
        agent.wait_postprocess(timeout=3.0)

        ctx3 = fake.context(2)
        assert "[RELATION_SHIFT_HINT: " in ctx3
        assert ajie["relation_shift_hypothesis"] in ctx3

        # 第 4 轮：用户明示关系已变更 -> 基线角色与语气正式刷新，旧假设清空，relationships.md 同步更新
        agent.clock = lambda: NOW + timedelta(hours=3)
        agent.handle(Turn("跟你说一声，我和阿杰已经正式拆伙了"))
        agent.wait_postprocess(timeout=3.0)

        edges_final = hybrid.load_relation_graph(mem_dir)
        ajie_final = next(e for e in edges_final if e["name"] == "阿杰")
        assert "拆伙" in ajie_final["baseline_role"]
        assert ajie_final["baseline_tone"] == "礼貌正式"
        assert ajie_final["relation_shift_hypothesis"] == ""
        assert ajie_final["hypothesis_confidence"] == 0.0
    finally:
        agent.shutdown(wait=True)
        conn.close()


def test_no_duplicate_persona_in_system_prompt_when_hybrid_enabled(tmp_path: Path):
    """任务 1：启用混合记忆且存在 agent_persona.md 时，system_prompt() 不再在末尾重复注入 ## 你是谁 与静态人设。"""
    mem_dir = tmp_path / "memory"
    hybrid.ensure_dirs(mem_dir)
    unique_trait = "秀尽学园学生会长，代号 Queen，练合气道"
    persona_card = {
        "persona.name": "真",
        "persona.identity": unique_trait,
        "persona.traits": "认真守规矩，脑子清楚",
        "persona.voice": "沉稳的学姐口吻",
    }
    hybrid._atomic_write_text(mem_dir / "agent_persona.md", hybrid.build_agent_persona_md(persona_card))
    hybrid._atomic_write_text(mem_dir / "INDEX.md", hybrid.build_index_md(user_name="winson"))

    sp = chat.system_prompt(
        {**persona_card, "style.user_name": "winson", "style.extra": "少摆编号"},
        points=65,
        feeling="这会儿气氛轻松。",
        memory_dir=mem_dir,
    )
    assert sp.startswith("# Agent 独立人设（真）")
    assert sp.count(unique_trait) == 1
    assert "## 你是谁" not in sp
    assert "你叫 真。" not in sp
    # 动态状态（称呼、额外要求、当前情绪基调）仍保留在末尾
    assert "## 当前交互状态" in sp
    assert "称呼用户为「winson」" in sp
    assert "少摆编号" in sp
    assert "这会儿气氛轻松。" in sp


def test_index_excludes_lifestyle_habits_and_deduplicates_location(tmp_path: Path):
    """任务 2：INDEX.md 不混入饮食/健身习惯（统一归 habits_and_taste.md），对同义住处去重，且严格 < 600 字。"""
    data_dir = tmp_path / "data"
    (data_dir / "prompts").mkdir(parents=True)
    (data_dir / "prompts" / "location.md").write_text(
        "# 所在地与时区\n\n## 时区\nAsia/Shanghai\n\n## 所在地\n扬州\n\n## 假期地区\nCN\n\n## 备注\n\n",
        encoding="utf-8",
    )
    cfg = _make_file_cfg(data_dir)
    mem_dir = cfg.resolved_memory_dir
    hybrid.ensure_default_domains(mem_dir)
    conn = db.connect(cfg.db_path)
    try:
        prefs.save(conn, cfg, {"style.user_name": "winson"})
        decider = Decider(Scripted(rel="unrelated"), conn)
        mem = Memory(conn, decider, cfg.decision_threshold)
        ts = int(NOW.timestamp())
        mem.write("住在扬州", "location", now=ts, slot="住处")
        mem.write("2026年11月26日从悉尼回国，现在人在扬州", "location", now=ts)
        mem.write("爱吃越南粉", "preference", now=ts)
        mem.write("对花生过敏", "health", now=ts)
        mem.write("说话要有人味，别摆编号", FEEDBACK, now=ts)
        imp_id = impressions.add(conn, "不喜欢被反复提醒，说一遍就够", [{"episode": 1, "quote": "别反复说", "at": ts - 86400}], ts - 86400)
        impressions.reinforce(conn, imp_id, [{"episode": 2, "quote": "说一次就行", "at": ts}], ts, TZ)

        assert hybrid.classify_fact_target("preference", None, None, "爱吃越南粉") == "habits_and_taste"
        assert hybrid.classify_fact_target("health", None, None, "对花生过敏") == "habits_and_taste"

        idx_path = hybrid.refresh_index_from_db(conn, cfg, mem_dir)
        idx_text = idx_path.read_text(encoding="utf-8")
        assert len(idx_text) < 600
        assert "当前所在地与时区：扬州（Asia/Shanghai）" in idx_text
        assert "- 住在扬州" not in idx_text
        assert "2026年11月26日从悉尼回国" not in idx_text
        assert "爱吃越南粉" not in idx_text
        assert "对花生过敏" not in idx_text
        assert "画像：不喜欢被反复提醒" in idx_text
        assert "说话要有人味" in idx_text
    finally:
        conn.close()


def test_pending_threads_clean_keywords_and_expired_facts_auto_close(tmp_path: Path):
    """任务 3：不产生 2-gram 残缺触发词，且数据库已失效（valid_to 非空或 aftermath='done'）的 fact_* 自动关闭。"""
    kws1 = hybrid.extract_thread_keywords("11月26日坐飞机回中国")
    kws2 = hybrid.extract_thread_keywords("11月21日约了nik去徒步")
    kws3 = hybrid.extract_thread_keywords("这学期在上 COMP5339，11月20日有考试")
    garbage = {"日坐", "坐飞", "机回", "日约", "约了", "去徒", "这学", "期在", "在上", "日有"}
    assert not (set(kws1) & garbage) and "回国" in kws1
    assert not (set(kws2) & garbage) and "nik" in kws2 and "徒步" in kws2
    assert not (set(kws3) & garbage) and "COMP5339" in kws3 and "考试" in kws3

    data_dir = tmp_path / "data"
    cfg = _make_file_cfg(data_dir)
    mem_dir = cfg.resolved_memory_dir
    hybrid.ensure_default_domains(mem_dir)
    conn = db.connect(cfg.db_path)
    try:
        ts_nov = int(NOW.timestamp()) - 20 * 86400
        ts_now = int(NOW.timestamp())
        with conn:
            f_exp = conn.execute(
                "INSERT INTO facts(category, text, recorded_at, valid_from, valid_to, expires_at, aftermath)"
                " VALUES ('other', '11月26日坐飞机回中国', ?, ?, ?, ?, 'open')",
                (ts_nov, ts_nov, ts_nov + 86400, ts_nov + 86400),
            ).lastrowid
            f_done = conn.execute(
                "INSERT INTO facts(category, text, recorded_at, valid_from, valid_to, aftermath)"
                " VALUES ('study_work', '考 COMP5339', ?, ?, NULL, 'done')",
                (ts_nov, ts_nov),
            ).lastrowid

        hybrid.save_pending_threads(mem_dir, [
            {
                "id": f"fact_{f_exp}",
                "topic": "11月26日坐飞机回中国",
                "status": "likely_activated",
                "trigger_keywords": ["回国", "飞机"],
                "context_summary": "11月26日坐飞机回中国",
                "created_at": ts_nov,
                "last_triggered_at": ts_nov,
            },
            {
                "id": f"fact_{f_done}",
                "topic": "考 COMP5339",
                "status": "pending",
                "trigger_keywords": ["COMP5339"],
                "context_summary": "考 COMP5339",
                "created_at": ts_nov,
                "last_triggered_at": None,
            },
        ])

        hits = associative.scan_pending_threads(mem_dir, "我回国了，COMP5339 也考完了", ts_now, conn=conn)
        assert hits == []
        saved = hybrid.load_pending_threads(mem_dir)
        assert [t["status"] for t in saved] == ["closed", "closed"]
    finally:
        conn.close()


def test_relation_graph_filters_self_agent_and_preserves_non_decaying_tiers(tmp_path: Path):
    """任务 4：过滤 Agent 自身（含自定义名与 aliases），关系层级不随静默天数衰减，仅展示独立静默天数。"""
    mem_dir = tmp_path / "memory"
    hybrid.ensure_default_domains(mem_dir)
    hybrid._atomic_write_text(
        mem_dir / "agent_persona.md",
        hybrid.build_agent_persona_md({"persona.name": "真"}),
    )

    now_ts = int(NOW.timestamp())
    silent_200d = now_ts - 200 * 86400
    raw_edges = [
        {
            "name": "真",
            "aliases": ["Alf"],
            "baseline_role": "私人助理与朋友（好感度 57/100 · 刚熟悉）",
            "baseline_tone": "朋友熟稔",
            "recent_tone": "克制稳重",
            "mention_count": 7,
            "last_mentioned_at": now_ts - 86400,
            "relation_shift_hypothesis": "不该出现的自身假设",
            "hypothesis_confidence": 0.9,
        },
        {
            "name": "老妈",
            "aliases": ["妈妈"],
            "baseline_role": "母亲",
            "baseline_tone": "亲近自然",
            "recent_tone": "亲近自然",
            "mention_count": 5,
            "last_mentioned_at": silent_200d,
            "relation_shift_hypothesis": "",
            "hypothesis_confidence": 0.0,
        },
        {
            "name": "陈教授",
            "aliases": [],
            "baseline_role": "研究生导师",
            "baseline_tone": "礼貌正式",
            "recent_tone": "礼貌正式",
            "mention_count": 3,
            "last_mentioned_at": now_ts - 5 * 86400,
            "relation_shift_hypothesis": "",
            "hypothesis_confidence": 0.0,
        },
    ]
    hybrid.save_relation_graph(mem_dir, raw_edges)

    # 扫描与更新均自动剔除「真 / Alf」自身，且旁路传入 Agent 自身也不会入库
    assert associative.scan_relation_shifts(mem_dir, "真，帮我看看 Alf 的设置") == []
    consolidator.update_relation_graph(
        mem_dir,
        user_text="今天一切顺利",
        now_ts=now_ts,
        tz=TZ,
        side_relations=[{"name": "真", "aliases": ["Alf"], "role": "助理"}],
        agent_name="真",
    )
    cleaned_edges = hybrid.load_relation_graph(mem_dir)
    assert all(e["name"] != "真" and "Alf" not in e.get("aliases", []) for e in cleaned_edges)

    rel_md = (mem_dir / "domains" / "relationships.md").read_text(encoding="utf-8")
    assert "**真**" not in rel_md
    assert "活跃度" not in rel_md
    # 静默 200 天的母亲仍保持［核心亲密］并排在［紧密协作］之前
    assert "**老妈**（又叫：妈妈）［核心亲密］" in rel_md
    assert "已静默 200 天" in rel_md
    assert "**陈教授**［紧密协作］" in rel_md
    assert rel_md.index("**老妈**") < rel_md.index("**陈教授**")


def test_upsert_domain_fact_inserts_into_fact_section_and_summary_truncates_cleanly(tmp_path: Path):
    """任务 5：多章节 domains/*.md 中新事实精准插入主事实节末尾（不落入阶段摘要或 SOP 节），日摘要按整句安全截断。"""
    mem_dir = tmp_path / "memory"
    hybrid.ensure_default_domains(mem_dir)
    proj_path = mem_dir / "domains" / "ongoing_projects.md"

    long_summary = (
        "上午整理了退租账单并核对了电费扣款日期。"
        "下午和导师确认了论文实验章节的修改方向，决定补充两组消融对比实验。"
        "晚上开始收拾行李准备月底回国的机票和托运事项，还在考虑要不要顺路去趟东京但还没最后拍板决定下来"
    )
    safe_summary_line = hybrid.format_compaction_bullet("day", "2026-12-07", 5, long_summary, max_chars=95)
    assert safe_summary_line.endswith("。")
    assert "决定下来" not in safe_summary_line

    initial_md = (
        f"{hybrid.render_frontmatter('ongoing_projects', hybrid.DOMAIN_SPECS['ongoing_projects'][1])}\n"
        "# 长期项目与关键经历\n\n"
        "## 项目进展与关键经历\n"
        "- #10 第一阶段代码重构完成（2026-12-01）\n\n"
        "## 近期阶段摘要\n"
        f"{safe_summary_line}\n\n"
        "## 已验证的操作经验（SOP）\n"
        "- **先回忆再读邮件核实**（工具：recall、read_email）：先查线索再读正文\n"
    )
    hybrid._atomic_write_text(proj_path, initial_md)

    hybrid.upsert_domain_fact(
        mem_dir,
        "ongoing_projects",
        fact_id=59,
        text="2026年11月26日从悉尼回国，回到扬州家里",
        recorded_at=int(NOW.timestamp()),
        tz=TZ,
    )

    updated = proj_path.read_text(encoding="utf-8")
    pos_fact_sec = updated.index("## 项目进展与关键经历")
    pos_f10 = updated.index("- #10 ")
    pos_f59 = updated.index("- #59 ")
    pos_summary_sec = updated.index("## 近期阶段摘要")
    pos_sop_sec = updated.index("## 已验证的操作经验（SOP）")
    assert pos_fact_sec < pos_f10 < pos_f59 < pos_summary_sec < pos_sop_sec
