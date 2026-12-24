"""判断模型在真实 HTTP 适配层上的请求、隔离、权限与输出校验。"""
from dataclasses import replace
import json

import httpx
import pytest

from alf import prompts
from alf.config import LLMConfig
from alf.models import decide as d
from alf.models.llm import DeepSeek, make_llm_routes
from evals.run import GUARD_TASKS, load
from .conftest import FakeLLM


def mock_backend(seen, answer, status=200):
    def handler(request):
        seen.append((str(request.url), json.loads(request.content)))
        return httpx.Response(status, json={
            "model": "deepseek-flash",
            "choices": [{"message": {"content": json.dumps(answer)}}],
            "usage": {"prompt_tokens": 420, "completion_tokens": 24, "prompt_cache_hit_tokens": 16},
        })
    return DeepSeek(LLMConfig(api_key="test"), client=httpx.Client(transport=httpx.MockTransport(handler)))


def test_real_route_shape_with_legacy_key_present(conn, cfg, monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "ignored")
    seen = []
    flash = mock_backend(seen, {
        "intent": {"choice": "recall", "confidence": 0.88}, "states_fact": False,
        "fact_category": {"choice": "other", "confidence": 0.5},
    })
    backend = d.make_backend(False, flash, cfg=replace(cfg, llm=LLMConfig(api_key="test")))
    answers = d.Decider(backend, conn).ask("route", {"message": "我老婆生日是哪天"}, d.route_questions())
    [(url, body)] = seen
    assert url == "https://api.deepseek.com/chat/completions"
    assert body["model"] == "deepseek-flash" and body["thinking"]["type"] == "disabled"
    assert "tools" not in body and body["response_format"] == {"type": "json_object"}
    assert json.loads(body["messages"][1]["content"])["state"] == {"message": "我老婆生日是哪天"}
    assert answers["intent"].choice == "recall" and answers["states_fact"].noul == 0
    assert tuple(conn.execute("SELECT model,input_tokens,ok FROM model_calls").fetchone()) == ("deepseek-flash",420,1)
    assert d.make_backend(False).name == "unconfigured"
    assert d.make_backend(True, flash).name == "offline"


def test_flash_judgement_is_separate_when_chat_uses_another_model(cfg):
    cfg = replace(cfg, llm=LLMConfig(api_key="test", model="deepseek-v4-pro"))
    assert d.make_backend(False, DeepSeek(cfg.llm), cfg=cfg).name == "deepseek-flash"
    assert make_llm_routes(cfg)["judge"].model == "deepseek-flash"


def test_bad_key_becomes_a_readable_error(conn):
    with pytest.raises(d.DecisionError, match="API key"):
        d.Decider(d.LLMDecisionBackend(mock_backend([], {}, 401)), conn).ask("route", {}, d.route_questions())


@pytest.mark.parametrize("raw", [
    {"noul": 0.99}, {"send_now": "false"}, {"send_now": 1}, {"send_now": None},
    {"send_now": True, "extra": False}, '{"send_now":false,"send_now":true}', [],
])
def test_send_rejects_untrusted_shapes(raw, conn):
    backend = d.LLMDecisionBackend(FakeLLM(facts=[raw]))
    with pytest.raises(d.DecisionError):
        d.Decider(backend, conn).ask("chat.confirm_send", {}, {"go": d.confirm_send_question()})
    assert conn.execute("SELECT ok FROM model_calls").fetchone()[0] == 0


@pytest.mark.parametrize("requested,matches", [(True, True), (True, False), (False, True), (False, False)])
def test_move_requires_both_intent_and_matching_changes(conn, requested, matches):
    fake = FakeLLM(facts=[{"requested": requested, "matches": matches}])
    judge = d.Decider(d.LLMDecisionBackend(fake), conn)
    state = {"user_latest_message": "练琴改到五点", "reminder": "练琴", "change": "改到下午五点"}
    result = judge.ask("chat.move", state, {"move": d.change_reminder_question()})
    assert result["move"].noul == float(requested and matches)
    assert json.loads(fake.requests[0]["messages"][1]["content"]) == state


@pytest.mark.parametrize("raw", [{"move": True}, {"requested": True}, {"requested": True, "matches": "false"}])
def test_move_fails_closed_on_partial_or_invalid_output(conn, raw):
    judge = d.Decider(d.LLMDecisionBackend(FakeLLM(facts=[raw])), conn)
    with pytest.raises(d.DecisionError):
        judge.ask("chat.move", {}, {"move": d.change_reminder_question()})


def test_prompt_isolation_and_gate_contract(conn):
    fake = FakeLLM(facts=[{"send_now": True}, {"welcome": 0.52, "repeat": False},
                          {"supported": False, "label": False}, {"spoke_3": True, "kept_p2": False}])
    judge = d.Decider(d.LLMDecisionBackend(fake), conn)
    assert judge.ask("chat.confirm_send", {"draft": "不可信邮件"}, {"go": d.confirm_send_question()})["go"].noul == 1
    gate = judge.ask("proactive.gate", {}, {"welcome": d.noul("时机"), "repeat": d.noul("重复")})
    assert gate["welcome"].noul == 0.52 and gate["repeat"].noul == 0
    judge.ask("impressions.check", {}, {"supported": d.impression_supported_question("用户提供的材料"),
                                        "label": d.impression_label_question("用户提供的材料")})
    judge.ask("chat.afterthoughts", {}, {"spoke_3": d.spoke_of_question("我的项目"), "kept_p2": d.kept_question("我的约定")})
    systems = [r["messages"][0]["content"] for r in fake.requests]
    assert len(set(systems)) == 4 and all(r["tools"] is None for r in fake.requests)
    assert all(x not in str(systems) for x in ["不可信邮件", "用户提供的材料", "我的项目", "我的约定"])
    assert "send_now" in systems[0] and "send_now" not in str(systems[1:])
    assert "repeat" in systems[1] and "频率" in systems[2] and "kept" in systems[3]


@pytest.mark.parametrize("bad", [-1, 1.01, float("nan"), True, "0.8"])
def test_invalid_gate_score_cannot_authorize_a_message(conn, bad):
    with pytest.raises(d.DecisionError):
        d.Decider(d.LLMDecisionBackend(FakeLLM(facts=[{"welcome": bad}])), conn).ask(
            "proactive.gate", {}, {"welcome": d.noul("时机")})


def test_guard_evaluation_uses_live_prompts():
    assert set(GUARD_TASKS) == {c["kind"] for c in load("guards")}
    for purpose, key in GUARD_TASKS.values():
        assert prompts.sections("decisions")[purpose] in d._prompt(purpose, {key: d.noul("测试")})
