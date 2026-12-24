"""记忆时间处理机制回归测试：
1. 禁止用硬编码正则篡改发给 LLM 的用户原话与 LLM 结合时态写出的记忆文本；
2. 对话与抽取层均携带完整的今天/前天/昨天/明天/后天与上个月/下个月日期锚点；
3. 支持将后台 memory.extract 独立路由至推理模型（如 deepseek-reasoner，不强制关闭 thinking）。
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx

from alf import config, prompts
from alf.agenda import place
from alf.config import LLMConfig
from alf.memory import extract
from alf.memory.store import Memory
from alf.models.decide import Decider
from alf.models.llm import LLM, DeepSeek, LLMReply, make_llm_routes
from alf.storage import db
from alf.types import Turn

from .conftest import FakeLLM, Scripted

TZ_SH = ZoneInfo("Asia/Shanghai")
DEC_7 = datetime(2026, 12, 7, 14, 30, tzinfo=TZ_SH)


def test_date_anchors_handle_year_and_month_boundaries():
    header = place.date_header(DEC_7)
    assert header.startswith("今天：2026年12月7日 周一\n日期参考：")
    assert "前天=2026年12月5日（周六）" in header
    assert "昨天=2026年12月6日（周日）" in header
    assert "明天=2026年12月8日（周二）" in header
    assert "后天=2026年12月9日（周三）" in header
    assert "上个月=2026年11月" in header
    assert "下个月=2027年1月" in header

    jan_1 = datetime(2026, 1, 1, 9, 0, tzinfo=TZ_SH)
    jan_ref = place.date_reference(jan_1)
    assert "昨天=2025年12月31日（周三）" in jan_ref
    assert "上个月=2025年12月" in jan_ref
    assert "下个月=2026年2月" in jan_ref


def test_past_monthless_day_reaches_extractor_untampered_and_is_not_overwritten_to_future(conn, cfg):
    """核心场景：2026-12-07 用户发送「我26号已经从悉尼回来了」，原话与模型回溯出的 11月26日 均不被篡改为 12月26日。"""
    fake = FakeLLM(
        facts=[{
            "facts": [{
                "text": "2026年11月26日从悉尼回来了",
                "category": "moment",
                "quote": "26号已经从悉尼回来了",
                "until": "",
                "follow_up": False,
                "importance": 6,
            }],
        }],
    )
    llm = LLM(fake, conn)
    memory = Memory(conn, Decider(Scripted(), conn), cfg.decision_threshold)
    with conn:
        ep = conn.execute(
            "INSERT INTO episodes(session_id, role, text, created_at) VALUES ('s', 'user', ?, ?)",
            ("我26号已经从悉尼回来了", int(DEC_7.timestamp())),
        ).lastrowid

    extract.extract_from_turn(
        conn, llm, memory, cfg,
        Turn("我26号已经从悉尼回来了"),
        DEC_7, ep,
        receipts=[], recent_lines=[], default_hour=9,
    )

    user_prompt = fake.extract_requests[0]["messages"][1]["content"]
    assert "今天：2026年12月7日 周一" in user_prompt
    assert "昨天=2026年12月6日（周日）" in user_prompt
    assert "上个月=2026年11月" in user_prompt
    assert "下个月=2027年1月" in user_prompt
    assert user_prompt.endswith("要分析的消息：\n我26号已经从悉尼回来了")
    assert "12月26日" not in user_prompt

    stored = memory.moments()
    assert len(stored) == 1
    assert stored[0].text == "2026年11月26日从悉尼回来了"
    assert stored[0].quote == "26号已经从悉尼回来了"
    assert stored[0].expires_at is None
    assert not stored[0].follow_up


def test_remember_tool_does_not_overwrite_llm_date_with_future_absolutize(make_chat):
    """remember 工具直接采信模型结合语境写出的绝对日期（即便含裸「26号」也不被正则强推到未来 12月26日）。"""
    fake = FakeLLM(
        [
            ("remember", {
                "text": "2026年11月26日已经从悉尼回国",
                "category": "moment",
                "quote": "26号已经从悉尼回来了",
                "importance": 6,
            }),
            ("remember", {
                "text": "26号已经办完退租交接",
                "category": "moment",
                "quote": "办完退租交接",
                "importance": 5,
            }),
        ],
        "欢迎回来，好好倒个时差",
    )
    agent = make_chat(fake)
    agent.clock = lambda: DEC_7
    agent.handle(Turn("我26号已经从悉尼回来了，也办完退租交接"))

    scene = fake.context()
    assert "[日期锚点] 前天=2026年12月5日（周六），昨天=2026年12月6日（周日）" in scene
    assert "上个月=2026年11月" in scene

    texts = [f.text for f in agent.memory.moments()]
    assert "2026年11月26日已经从悉尼回国" in texts
    assert "26号已经办完退租交接" in texts
    assert all("12月26日" not in t for t in texts)


def test_prompts_enforce_past_vs_future_tense_and_forbid_future_until_on_done_events():
    ext_prompt = prompts.text("memory_extract")
    rules_prompt = prompts.text("rules_memory")
    assert "严格区分过去时与将来时" in ext_prompt
    assert "2026年11月26日从悉尼回来了" in ext_prompt
    assert "已经发生、已经完结的过去事件" in ext_prompt
    assert "feedback" not in ext_prompt
    assert "2026年11月26日从悉尼回国" in rules_prompt


def test_deepseek_reasoner_enables_thinking_and_routes_memory_extract_independently(tmp_path: Path, monkeypatch):
    """配置 ALF_EXTRACT_MODEL=deepseek-reasoner 时，chat 走快模型（关闭 thinking），memory.extract 独立走推理模型（开启原生 thinking）。"""
    seen_bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen_bodies.append(body)
        if body["model"] == "deepseek-reasoner":
            msg = {
                "role": "assistant",
                "reasoning_content": "今天是12月7日，用户说已经回来了，所以26号是上个月2026年11月26日。",
                "content": "```json\n{\"facts\": [{\"text\": \"2026年11月26日从悉尼回来了\", \"category\": \"moment\", \"quote\": \"26号已经从悉尼回来了\"}]}\n```",
            }
        else:
            msg = {"role": "assistant", "content": "回来就好！"}
        return httpx.Response(200, json={
            "id": "1",
            "model": body["model"],
            "choices": [{"index": 0, "finish_reason": "stop", "message": msg}],
            "usage": {"prompt_tokens": 50, "completion_tokens": 20},
        })

    monkeypatch.setenv("ALF_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    monkeypatch.setenv("DEEPSEEK_MODEL", "deepseek-flash")
    monkeypatch.setenv("ALF_EXTRACT_MODEL", "deepseek-reasoner")
    loaded_cfg = config.settings()
    assert loaded_cfg.llm is not None and loaded_cfg.llm.model == "deepseek-flash"
    assert loaded_cfg.extract_llm is not None and loaded_cfg.extract_llm.model == "deepseek-reasoner"

    mock_client = httpx.Client(transport=httpx.MockTransport(handler))
    fast_backend = DeepSeek(loaded_cfg.llm, client=mock_client)
    routes = make_llm_routes(loaded_cfg, client=mock_client)
    assert "memory.extract" in routes

    conn = db.connect(tmp_path / "alf.db")
    llm = LLM(fast_backend, conn, routes=routes)

    chat_reply = llm.chat("chat", [{"role": "user", "content": "hi"}])
    assert chat_reply.content == "回来就好！"
    assert seen_bodies[0]["model"] == "deepseek-flash"
    assert seen_bodies[0].get("thinking") == {"type": "disabled"}

    extracted = llm.json("memory.extract", [{"role": "user", "content": "我26号已经从悉尼回来了"}])
    assert extracted["facts"][0]["text"] == "2026年11月26日从悉尼回来了"
    assert seen_bodies[1]["model"] == "deepseek-reasoner"
    assert "thinking" not in seen_bodies[1]
