"""架构修复与性能优化回归测试（对应 5 项加固需求）。"""
from __future__ import annotations

import threading
import time
from datetime import timedelta

from alf import prefs, prompts
from alf.agent import speak
from alf.agent.chat import ChatAgent
from alf.config import LLMConfig
from alf.models.decide import Decider, DecisionError
from alf.models.llm import LLM, AnthropicBackend
from alf.storage import db, timeline
from alf.types import Reply, Turn

from .conftest import NOW, FakeLLM, Scripted
import httpx


def test_style_examples_injected_only_once_in_messages(make_chat, cfg):
    samples = cfg.db_path.parent / "prompts" / "style_examples.md"
    samples.parent.mkdir(parents=True, exist_ok=True)
    samples.write_text("用户：有点烦\nAlf：怎么了，慢慢说", encoding="utf-8")

    fake = FakeLLM("怎么了，慢慢说")
    agent = make_chat(fake)
    agent.handle(Turn("今天有点烦"))

    [req] = fake.chat_requests
    total_hits = sum(
        str(m.get("content", "")).count("[用户认可的语气样例]")
        for m in req["messages"]
    )
    assert total_hits == 1
    assert req["temperature"] == 1.0
    assert req["presence_penalty"] == 0.3


def test_async_postprocess_returns_immediately_and_persists_in_background(cfg):
    file_conn = db.connect(cfg.db_path)
    gate = threading.Event()
    entered = threading.Event()

    class SlowExtractLLM(FakeLLM):
        def complete(self, messages, *, tools=None, json_mode=False, max_tokens=1024, temperature=None, presence_penalty=None):
            if json_mode and messages[0]["content"] == prompts.text("memory_extract"):
                entered.set()
                gate.wait(timeout=3.0)
            return super().complete(
                messages,
                tools=tools,
                json_mode=json_mode,
                max_tokens=max_tokens,
                temperature=temperature,
                presence_penalty=presence_penalty,
            )

    fake = SlowExtractLLM(
        "记着呢",
        facts=[{"facts": [{"text": "对猕猴桃过敏", "category": "health", "quote": "对猕猴桃过敏"}]}],
    )
    backend = Scripted(rel="unrelated", fun=0.8, annoyed=0.05)
    agent = ChatAgent(
        file_conn,
        LLM(fake, file_conn),
        Decider(backend, file_conn),
        cfg,
        clock=lambda: NOW,
        async_postprocess=True,
    )
    pushed: list[Reply] = []
    try:
        t0 = time.monotonic()
        reply = agent.handle(
            Turn("顺便说一句我对猕猴桃过敏", source="voice", asr_confidence=0.4),
            on_reply=pushed.append,
        )
        elapsed = time.monotonic() - t0

        assert reply.text == "记着呢"
        assert elapsed < 1.0
        assert entered.wait(timeout=2.0)
        # 后台仍在等待 gate 时，主线程已拿到首条回复且未阻塞
        assert [r.text for r in pushed] == ["记着呢"]

        gate.set()
        agent.wait_postprocess(timeout=3.0)

        facts = [f.text for f in agent.memory.current()]
        assert "对猕猴桃过敏" in facts
        assert any("猕猴桃过敏" in r.text for r in pushed[1:])
        rows = timeline.fetch(file_conn)
        assert any("猕猴桃过敏" in r["text"] for r in rows)
    finally:
        gate.set()
        agent.shutdown(wait=True)
        file_conn.close()


def test_write_guards_fail_closed_with_clear_error_when_decider_unavailable(make_chat, conn, cfg):
    guard_keys = {"asked", "move", "target"}

    class GuardOutageBackend(Scripted):
        def decide(self, purpose, state, questions):
            if guard_keys & set(questions):
                raise DecisionError("Jev 服务连接超时")
            return super().decide(purpose, state, questions)

    fake = FakeLLM(
        [("cancel_reminder", {"id": 1})],
        [("update_reminder", {"id": 1, "time_text": "明天下午四点"})],
        [("forget_memory", {"id": 1})],
        [("change_setting", {"setting": "style.emoji", "value": "off"})],
        "现在无法核实确认，我这次什么也没改动，请稍后再试",
    )
    agent = make_chat(fake, backend=GuardOutageBackend(rel="unrelated", claim=0.05, accepted=0.05))
    agent.reminders.add("交报告", NOW + timedelta(hours=3), now=int(NOW.timestamp()))
    agent.memory.write("住在中关村", "location", now=int(NOW.timestamp()))

    reply = agent.handle(Turn("把提醒和记忆改一下，顺便关掉表情"))
    assert "稍后再试" in reply.text
    # 全部写操作均被保守拦截，状态未发生任何破坏性变更
    assert len(agent.reminders.pending()) == 1
    assert agent.reminders.pending()[0].due == NOW + timedelta(hours=3)
    assert [f.text for f in agent.memory.current()] == ["住在中关村"]
    assert prefs.load(conn, cfg)["style.emoji"] is True

    tool_msgs = [
        m["content"]
        for m in fake.chat_requests[-1]["messages"]
        if m.get("role") == "tool"
    ]
    assert len(tool_msgs) == 4
    for payload in tool_msgs:
        assert "当前无法核实你的意图" in payload
        assert "稍后再试" in payload


def test_anthropic_backend_accepts_and_ignores_presence_penalty():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = request.content.decode("utf-8")
        return httpx.Response(200, json={
            "model": "claude-sonnet-4-20250514",
            "stop_reason": "end_turn",
            "content": [{"type": "text", "text": "好"}],
            "usage": {"input_tokens": 10, "output_tokens": 2},
        })

    backend = AnthropicBackend(
        LLMConfig(provider="anthropic", api_key="sk-ant", model="claude-sonnet-4-20250514", base_url="https://api.anthropic.com"),
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    res = backend.complete([{"role": "user", "content": "你好"}], temperature=0.8, presence_penalty=0.3)
    assert res.content == "好"
    assert "presence_penalty" not in seen["body"]


def test_multi_step_tools_still_run_style_review_on_fourth_tool_step(make_chat, conn, cfg):
    prefs.save(conn, cfg, {"style.review": True, "memory.auto": False})
    fake = FakeLLM(
        [("recall", {"query": "A"})],
        [("recall", {"query": "B"})],
        [("recall", {"query": "C"})],
        [("recall", {"query": "D"})],
        "建议你列个详细计划表执行",
        "翻了一圈没记过这茬\n先歇会儿",
        facts=[{"revise": True, "problem": "太像说教布置任务"}],
    )
    reply = make_chat(fake).handle(Turn("帮我翻翻以前记没记过这件事，今天太累了"))
    assert reply.text == "翻了一圈没记过这茬\n先歇会儿"
    purposes = [
        r[0]
        for r in conn.execute("SELECT purpose FROM model_calls ORDER BY id").fetchall()
        if r[0] in ("chat", "chat.style_review")
    ]
    assert purposes == ["chat", "chat", "chat", "chat", "chat", "chat.style_review", "chat"]
