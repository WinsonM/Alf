"""测试五项 Harness 升级：模型无关路由、多平台网关（Telegram）、受控执行器与 Hook、Changes 经验沉淀、类人记忆衰减压缩。"""
from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx

from alf.memory import compaction, skills_store
from alf.storage import db
from alf.tools import local_exec as executor
from alf.models import llm
from alf.agent.offline import Reply, Turn
from alf.channels import ChannelRouter
from alf.channels.telegram import TelegramChannel, TelegramConfig
from alf.config import LLMConfig, Settings

TZ = ZoneInfo("Australia/Sydney")


def make_cfg(tmp_path: Path) -> Settings:
    return Settings(
        tz=TZ,
        db_path=tmp_path / "alf.db",
        attachment_dir=tmp_path / "attachments",
        decision_threshold=0.6,
        fact_side_threshold=0.8,
        default_hour=9,
        asr_model="small",
        asr_language=None,
        asr_low_confidence=0.6,
    )


class ScriptedLLMBackend:
    def __init__(self, name: str, model: str, replies: list[str]):
        self.name = name
        self.model = model
        self._replies = list(replies)
        self.calls: list[list[dict]] = []

    def complete(self, messages, *, tools=None, json_mode=False, max_tokens=1024, temperature=None, presence_penalty=None):
        self.calls.append(messages)
        content = self._replies.pop(0)
        return llm.LLMReply(content=content, message={"role": "assistant", "content": content}, usage={"model": self.model})


# --- 1. 模型无关与按角色路由 ------------------------------------------------------

def test_anthropic_backend_converts_messages_and_tools():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["headers"] = dict(request.headers)
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={
            "model": "claude-sonnet-4-20250514",
            "stop_reason": "tool_use",
            "content": [
                {"type": "text", "text": "我帮你算一下"},
                {"type": "tool_use", "id": "tu_1", "name": "run_python", "input": {"code": "print(2+2)"}},
            ],
            "usage": {"input_tokens": 100, "output_tokens": 20, "cache_read_input_tokens": 50},
        })

    cfg = LLMConfig(api_key="test-key", base_url="https://api.anthropic.com", model="claude-sonnet-4-20250514")
    backend = llm.AnthropicBackend(cfg, client=httpx.Client(transport=httpx.MockTransport(handler)))
    reply = backend.complete(
        [{"role": "system", "content": "你是 Alf"}, {"role": "user", "content": "算 2+2"}],
        tools=[{"type": "function", "function": {"name": "run_python", "description": "run", "parameters": {"type": "object"}}}],
    )
    assert seen["url"] == "https://api.anthropic.com/v1/messages"
    assert seen["headers"]["x-api-key"] == "test-key"
    assert seen["body"]["system"] == "你是 Alf"
    assert reply.tool_calls[0].name == "run_python"
    assert reply.tool_calls[0].arguments == {"code": "print(2+2)"}
    assert reply.usage["cached_tokens"] == 50


def test_llm_role_routing(tmp_path: Path):
    conn = db.connect(tmp_path / "alf.db")
    default_b = ScriptedLLMBackend("deepseek", "deepseek-flash", ['{"ok": 1}'])
    compact_b = ScriptedLLMBackend("ollama", "qwen2.5:14b", ['{"summary": "ok"}'])
    client = llm.LLM(default_b, conn, routes={"compact": compact_b})
    client.chat("chat", [{"role": "user", "content": "hi"}])
    client.json("memory.compact", [{"role": "user", "content": "summarize"}])
    assert len(default_b.calls) == 1
    assert len(compact_b.calls) == 1


# --- 2. 多平台网关（ChannelRouter + TelegramChannel） ----------------------------

def test_telegram_channel_allowlist_and_bubbles(tmp_path: Path):
    cfg = make_cfg(tmp_path)
    conn = db.connect(cfg.db_path)
    sent: list[dict] = []
    updates_queue = [
        [{"update_id": 100, "message": {"chat": {"id": 999}, "text": "old"}}],
        [
            {"update_id": 101, "message": {"chat": {"id": 888}, "text": "stranger"}},
            {"update_id": 102, "message": {"chat": {"id": 999}, "text": "你好"}},
        ],
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        method = request.url.path.rsplit("/", 1)[-1]
        body = json.loads(request.content)
        if method == "getUpdates":
            return httpx.Response(200, json={"ok": True, "result": updates_queue.pop(0) if updates_queue else []})
        if method == "sendMessage":
            sent.append(body)
        return httpx.Response(200, json={"ok": True, "result": True})

    def fake_handle(turn: Turn, on_reply):
        with conn:
            conn.execute("INSERT INTO episodes(session_id, role, text, created_at, channel) VALUES ('s', 'alf', ?, ?, 'telegram')",
                         ("第一句\n第二句", 1700000000))
        on_reply(Reply("第一句\n第二句"))
        return Reply("第一句\n第二句")

    tg = TelegramChannel(
        cfg,
        TelegramConfig(bot_token="tok", allowed_chat_ids=("999",)),
        fake_handle,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        clock=lambda: 1700000010.0,
        pause=lambda _: None,
    )
    router = ChannelRouter([tg])
    assert router.get("telegram") is tg
    tg.step()   # 首次只记游标
    tg.step()   # 忽略 888，处理 999，并按气泡拆成两条发
    assert [m["text"] for m in sent] == ["第一句", "第二句"]


# --- 3. 通用执行底座与 Hook 权限平面 --------------------------------------------

def test_executor_policy_and_hooks(tmp_path: Path):
    cfg = make_cfg(tmp_path)
    assert executor.classify_shell("rm -rf /").action == "deny"
    assert executor.classify_shell("ls -la").action == "allow"
    assert executor.classify_shell("echo hi > a.txt").action == "ask"
    assert executor.classify_python("import subprocess").action == "deny"
    assert executor.classify_python("print(6 * 7)").action == "allow"

    res = executor.run_python("print(6 * 7)", cfg)
    assert res["ok"] is True and res["stdout"] == "42"

    denied = executor.run_shell("echo hi > out.txt", cfg, confirmed=False)
    assert denied.get("needs_confirmation") is True

    hooks = executor.ToolHooks(pre=[lambda name, args, ctx: executor.HookDecision("deny", "blocked") if name == "run_shell" else None])
    assert hooks.run_pre("run_shell", {"command": "ls"}, {}).action == "deny"
    assert hooks.run_pre("run_python", {"code": "print(1)"}, {}).action == "allow"


# --- 4. Changes 轨迹与经验沉淀（skills_store） ----------------------------------

def test_skills_distill_and_match(tmp_path: Path):
    conn = db.connect(tmp_path / "alf.db")
    backend = ScriptedLLMBackend("deepseek", "deepseek-flash", [json.dumps({
        "save": True,
        "slug": "calc-split-bill",
        "title": "聚餐AA分账计算",
        "triggers": ["AA", "分账", "聚餐"],
        "steps": ["用 run_python 按人数和附加费算每人应付金额"],
        "pitfalls": "注意保留两位小数",
    }, ensure_ascii=False)])
    client = llm.LLM(backend, conn)
    trace = [skills_store.TraceStep("run_python", {"code": "print(120/3)"}, True, "40.0")]
    title = skills_store.distill(conn, client, tmp_path, user_text="帮我算下聚餐AA分账",
                                 trace=trace, receipts=["⚙️ 已在沙箱中运行 Python 计算"], now=1700000000)
    assert title == "聚餐AA分账计算"
    assert (tmp_path / "skills" / "calc-split-bill.md").is_file()
    lines = skills_store.context_lines(conn, "今晚聚餐AA怎么分账")
    assert any("聚餐AA分账计算" in line for line in lines)


# --- 5. 类人记忆衰减会话压缩 + milestones.md 永久档案 ---------------------------

def test_human_like_compaction_decay_and_milestones(tmp_path: Path):
    conn = db.connect(tmp_path / "alf.db")
    now = datetime(2026, 11, 24, 18, 0, tzinfo=TZ)
    day_old = (now - timedelta(days=5)).date().isoformat()
    day_recent = (now - timedelta(days=1)).date().isoformat()
    t_old = int((now - timedelta(days=5)).timestamp())
    t_recent = int((now - timedelta(days=1)).timestamp())

    with conn:
        conn.execute("INSERT INTO episodes(session_id, role, text, created_at) VALUES ('s', 'user', '我拿到悉尼大学正式 offer 了！太开心了', ?)", (t_old,))
        conn.execute("INSERT INTO episodes(session_id, role, text, created_at) VALUES ('s', 'alf', '恭喜你！', ?)", (t_old + 10,))
        conn.execute("INSERT INTO episodes(session_id, role, text, created_at) VALUES ('s', 'user', '昨天去练腿，深蹲做到 85kg', ?)", (t_recent,))
        conn.execute("INSERT INTO episodes(session_id, role, text, created_at) VALUES ('s', 'alf', '进步很快', ?)", (t_recent + 10,))

    backend = ScriptedLLMBackend("deepseek", "deepseek-flash", [
        json.dumps({"summary": "用户拿到悉尼大学正式 offer，非常开心。", "importance": 9,
                    "milestones": [{"event": "拿到悉尼大学正式 offer", "quote": "我拿到悉尼大学正式 offer 了", "feeling": "太开心了", "importance": 9}]}, ensure_ascii=False),
        json.dumps({"summary": "昨天练腿，深蹲做到 85kg。", "importance": 5, "milestones": []}, ensure_ascii=False),
        json.dumps({"summary": "那周拿到了悉尼大学 offer。", "importance": 6, "milestones": []}, ensure_ascii=False),
    ])
    client = llm.LLM(backend, conn)

    # 1) 压缩 5 天前和昨天的日摘要；重大事件自动写入 data/memory/milestones.md
    assert compaction.compact_day(conn, client, day_old, now, tmp_path)["milestones"] == 1
    assert compaction.compact_day(conn, client, day_recent, now, tmp_path)["milestones"] == 0
    assert (tmp_path / "memory" / "milestones.md").is_file()
    assert "拿到悉尼大学正式 offer" in (tmp_path / "memory" / "milestones.md").read_text(encoding="utf-8")

    # 2) 超过 3 天的日摘要自动折叠进粗粒度周摘要；上下文只保留近 3 天日摘要 + 永久重大事件
    assert compaction.compact_older_to_weeks(conn, client, now, tmp_path) == 1
    ctx = "\n".join(compaction.context_lines(conn, now, tmp_path))
    assert "深蹲做到 85kg" in ctx
    assert "拿到悉尼大学正式 offer" in ctx

    # 3) 中期周摘要可通过 recall 按需唤醒，且超过 30 天（未达重大门槛）自然淡出
    recalled = compaction.recall_weeks(conn, "悉尼大学 offer", now)
    assert len(recalled) == 1
    far_future = now + timedelta(days=45)
    # 故意把该周重要度调成普通（5 分），验证超过 30 + 7 天后自然淡出
    with conn:
        conn.execute("UPDATE memory_compactions SET importance = 5 WHERE level = 'week'")
    assert compaction.forget_old_weeks(conn, far_future) == 1
    assert compaction.recall_weeks(conn, "悉尼大学 offer", far_future) == []
