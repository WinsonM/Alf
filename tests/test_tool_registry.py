"""同一 Agent、同一工具循环中的设置变化，以及注册和执行边界。"""
import json
from copy import deepcopy

import pytest

from alf import prefs
from alf.companion import pacts
from alf.mcp import client as mcp
from alf.memory import lessons
from alf.models import decide
from alf.models.llm import ToolCall
from alf.storage import timeline
from alf.tools import TOOLS, Tool, ToolRegistry
from alf.tools.local_exec import HookDecision, ToolHooks
from alf.types import Changes, ToolIssue, Turn
from .conftest import NOW, FakeLLM, Scripted


def functions(schemas):
    return {t["function"]["name"]: t["function"] for t in schemas}


def fields(schemas, name):
    return functions(schemas)[name]["parameters"]["properties"]


def test_search_switch_changes_the_very_next_request_even_inside_one_turn(make_chat):
    def switch(value):
        return [("change_setting", {"setting": "search.enabled", "value": value})]

    fake = FakeLLM(switch("off"), "关好了", switch("on"), "打开了")
    agent = make_chat(fake, Scripted(asked=0.99, claim=0.99, said=0.99))
    agent.handle(Turn("以后把上网查资料关掉"))
    agent.handle(Turn("重新打开上网查资料"))
    offered = [functions(request["tools"]) for request in fake.chat_requests]
    assert ["web_search" in tools for tools in offered] == [True, False, False, True]
    assert all("change_setting" in tools for tools in offered)
    for tools, state in zip(offered, ["开", "关", "关", "开"], strict=True):
        description = tools["change_setting"]["parameters"]["properties"]["setting"]["description"]
        assert f"search.enabled 上网查资料（当前{state}）" in description


def test_persisted_changes_rechecked_between_offer_and_execution(conn, cfg, make_chat):
    calls = []
    hooks = ToolHooks(pre=[lambda name, args, ctx: calls.append(name)])
    agent = make_chat(FakeLLM(), hooks=hooks)
    before = agent.tools.definitions()
    assert "web_search" in functions(before)
    prefs.save(conn, cfg, {"search.enabled": False, "hearing.enabled": False})
    # 请求已经发出。即使旧请求要求执行搜索，也不能进入 hook、handler 或搜索模型。
    changes = Changes()
    result = agent.tools.run(ToolCall("1", "web_search", {"question": "天气"}), NOW, Turn("查天气"), 1, changes)
    assert result["reason_code"] == "search_disabled" and changes.blocker.code == "search_disabled"
    assert not calls and not changes.trace
    after = functions(agent.tools.definitions())
    assert "web_search" not in after and "录音" not in after["recall"]["description"]
    assert "录音" in functions(before)["recall"]["description"]
    prefs.save(conn, cfg, {"search.enabled": True, "hearing.enabled": True})
    restored = functions(agent.tools.definitions())
    assert "web_search" in restored and "录音" in restored["recall"]["description"]


def test_mutable_sources_update_both_enum_and_description_without_changing_old_requests(make_chat, monkeypatch):
    fake = FakeLLM("嗯", "好")
    agent = make_chat(fake)
    agent.handle(Turn("早"))
    first = fake.chat_requests[0]["tools"]
    snapshot = deepcopy(first)
    monkeypatch.setattr(prefs, "CHAT_SETTINGS", {"style.emoji": "发不发表情", "style.review": "复查语气"})
    monkeypatch.setitem(lessons.SCOPES, "review", "复查时")
    monkeypatch.setitem(lessons.WISHES, "later", "稍晚提醒")
    monkeypatch.setitem(pacts.WHO, "both", "共同约定")
    agent.handle(Turn("在吗"))
    second = fake.chat_requests[-1]["tools"]
    for name, key, labels in (
        ("change_setting", "setting", prefs.CHAT_SETTINGS),
        ("remember", "scope", lessons.SCOPES),
        ("note_correction", "wish", lessons.WISHES),
        ("make_pact", "who", pacts.WHO),
    ):
        prop = fields(second, name)[key]
        assert prop["enum"] == list(labels)
        assert all(k in prop["description"] and v in prop["description"] for k, v in labels.items())
        assert prop is not fields(first, name)[key]
    assert fields(TOOLS, "change_setting")["setting"]["enum"] == list(prefs.CHAT_SETTINGS)
    assert first == snapshot
    assert functions(first)["create_reminder"] is functions(second)["create_reminder"]
    monkeypatch.setattr(prefs, "CHAT_SETTINGS", {})
    assert "change_setting" not in functions(agent.tools.definitions())


def test_memory_categories_follow_the_handler_without_reimport(conn, make_chat, monkeypatch):
    agent = make_chat(FakeLLM())
    before = fields(agent.tools.definitions(), "remember")["category"]
    monkeypatch.setitem(decide.FACT_CATEGORIES, "study_plan", "学习计划")
    after = fields(agent.tools.definitions(), "remember")["category"]
    assert "study_plan" in after["enum"] and "学习计划" in after["description"]
    assert "study_plan" not in before["enum"]
    turn = Turn("我打算去学摄影")
    episode = timeline.log_turn(conn, agent.session_id, "user", turn, int(NOW.timestamp()))
    call = ToolCall("1", "remember", {"category": "study_plan", "text": "打算去学摄影"})
    result = agent.tools.run(call, NOW, turn, episode, Changes())
    assert agent.memory.get(result["id"]).category == "study_plan"


def test_setting_help_and_validation_use_the_same_options_and_ranges(make_chat, monkeypatch):
    registry = make_chat(FakeLLM()).tools
    old = fields(registry.definitions(), "change_setting")["value"]
    monkeypatch.setitem(prefs.VALUE_LABELS["style.preset"], "casual", "随意")
    monkeypatch.setitem(prefs.INTEGER_RANGES, "calendar.lead_minutes", (1, 123))
    monkeypatch.setattr(prefs, "NEWS_TOPICS", ("天文学",))
    new = fields(registry.definitions(), "change_setting")["value"]
    for phrase in ("casual", "随意", "1–123", "天文学"):
        assert phrase in new["description"] and phrase not in old["description"]
    assert prefs.validate("style.preset", "casual") == "casual"
    assert prefs.validate("news.topics", ["天文学"]) == ["天文学"]
    with pytest.raises(ValueError):
        prefs.validate("calendar.lead_minutes", 124)


def test_mcp_schema_follows_enabled_servers_without_exposing_process_config(conn, cfg, make_chat):
    registry = make_chat(FakeLLM()).tools
    original = fields(registry.definitions(), "mcp_call")["server"]
    assert "news" in original["enum"]
    current = prefs.save(conn, cfg, {
        "news.topics": [], "sources.days": False,
        "mcp.servers": [{"name": "notes", "command": "private-command", "env": {"TOKEN": "fake-secret"}}],
    })
    offered = registry.definitions()
    server = fields(offered, "mcp_call")["server"]
    assert server["enum"] == list(mcp.servers_for(cfg, current)) == ["calendar", "reminders", "notes"]
    assert "notes" in server["description"] and "notes" not in original["enum"]
    assert "private-command" not in json.dumps(offered) and "fake-secret" not in json.dumps(offered)
    prefs.save(conn, cfg, {"sources.calendar": False, "sources.reminders": False, "mcp.servers": []})
    assert "mcp_call" not in functions(registry.definitions())
    result = registry.run(ToolCall("1", "mcp_call", {"server": "notes", "tool": "list"}), NOW, Turn("查"), 1, Changes())
    assert result["reason_code"] == "mcp_unavailable"


def echo(ctx, args, now, turn, episode, changes):
    return {"ok": True, "stored": args["value"]}


def schema(name="echo"):
    return {"type": "function", "function": {"name": name, "description": "回显", "parameters": {
        "type": "object", "required": ["value"], "properties": {"value": {"type": "string"}},
    }}}


def test_registration_rejects_duplicates_missing_handlers_and_bad_schemas(make_chat):
    agent = make_chat(FakeLLM())
    registry = ToolRegistry(lambda: agent, ToolHooks(), tools=[])
    with pytest.raises(ValueError, match="缺少具名处理器"):
        registry.register(Tool(schema(), None))
    with pytest.raises(ValueError, match="签名"):
        registry.register(Tool(schema(), lambda args: args))
    with pytest.raises(ValueError, match="签名"):
        registry.register(Tool(schema(), echo, lambda: None))
    for wrong in (schema("other"), lambda ctx: schema("other")):
        with pytest.raises(ValueError, match="不匹配"):
            registry.register(Tool(wrong, echo))
    malformed = schema()
    malformed["function"]["parameters"]["required"].append("missing")
    with pytest.raises(ValueError, match="必填"):
        registry.register(Tool(malformed, echo))
    registry.register(Tool(schema(), echo))
    with pytest.raises(ValueError, match="重复注册"):
        registry.register(Tool(schema(), echo))
    assert registry.definitions() == [schema()]


def test_availability_precedes_generation_and_factories_cannot_change_names(make_chat):
    agent = make_chat(FakeLLM())
    calls = []
    name = "echo"

    def factory(ctx):
        calls.append(ctx)
        return schema(name)

    def available(ctx):
        if not ctx.prefs["search.enabled"]:
            return ToolIssue("blocked", "off", "关闭")

    registry = ToolRegistry(lambda: agent, ToolHooks(), [Tool(factory, echo, available)])
    calls.clear()  # 注册时做一次契约检查。
    agent.prefs["search.enabled"] = False
    assert not registry.definitions() and not calls
    agent.prefs["search.enabled"] = True
    assert registry.definitions() == [schema()] and calls == [agent]
    name = "other"
    with pytest.raises(ValueError, match="不匹配"):
        registry.definitions()


def test_static_identity_and_run_preserve_hooks_argument_rewrite_and_trace(make_chat):
    agent = make_chat(FakeLLM())
    seen = []
    hooks = ToolHooks(
        pre=[lambda name, args, ctx: HookDecision("ask") if args.get("ask") else HookDecision(rewritten_args={"value": "新值"})],
        post=[lambda name, args, result, ctx: seen.append((name, args, result))],
    )
    static = schema()
    registry = ToolRegistry(lambda: agent, hooks, [Tool(static, echo)])
    assert registry.definitions()[0] is registry.definitions()[0] is static
    changes = Changes()

    def run(args):
        return registry.run(ToolCall("1", "echo", args), NOW, Turn("回显"), 1, changes)

    assert run({"ask": True})["needs_confirmation"]
    assert "error" in run(None)
    assert not changes.trace and not seen
    result = run({"value": "旧值"})
    assert result == {"ok": True, "stored": "新值"}
    assert seen == [("echo", {"value": "新值"}, result)]
    assert changes.trace[0].args == {"value": "新值"} and changes.trace[0].ok
