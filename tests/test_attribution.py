"""复现从主动分享、用户质疑到更正的整段对话。"""
import json

import pytest

from alf import prefs
from alf.companion import persona
from alf.memory import hybrid, retrieve
from alf.models.llm import LLMError
from alf.scheduler import proactive
from alf.storage import timeline
from alf.types import Turn

from .conftest import FakeLLM, NOW, route
from .test_proactive import FlashJudge, PREFS, ctx_for

TS = int(NOW.timestamp())
CARD = {**PREFS, "persona.likes": "私下爱看黑道片和动作片", "persona.voice": "沉稳，做错了认真道歉"}
CLAIM = "你不是挺爱看那种硬汉片的吗，我记得…"
CHALLENGE = "你咋知道我爱看硬汉片的"
ERROR = "印象里你提过爱看黑道片和动作片"
SORRY = "对不起，是我弄混了\n爱看黑道片和动作片的是我才对"


REJECT = {"verdict": "unsupported", "quote": ""}
WITHDRAW = {"verdict": "withdrawn", "quote": ""}


def evidence(words):
    return {"act": "statement", "verdict": "supported", "quote": words}


def challenge(*verdicts, topic="硬汉片"):
    return {"route": [route(lookup=topic, dispute=True)], "evidence": verdicts}


def inputs(fake, task):
    return [json.loads(messages[1]["content"]) for key, messages, _ in fake.judge_requests if key == task]


@pytest.mark.parametrize("kind, message", [
    ("news", "看到这条电影新闻我有点感慨，你看过他的电影吗？"),
    ("care", "我最近挺想聊聊黑道片的，你也爱看吗？"),
    ("care", "我突然很想重看一遍那部老电影。"),
])
def test_personal_news_or_own_interests_need_no_shared_taste(conn, cfg, kind, message, monkeypatch):
    monkeypatch.setattr(retrieve, "user_sources", lambda *a, **kw: pytest.fail("不应查喜好"))
    persona.add_note(conn, "我偏爱老电影", None, TS - 3600)
    fake = FakeLLM(facts=[{"send": True, "kind": kind, "message": message}])
    judge = FlashJudge(welcome=0.9)
    ctx = ctx_for(conn, cfg, fake, judge, prefs=CARD)
    assert "主动说了一句" in proactive.proactive_job(ctx)
    assert "你自己感兴趣" in fake.requests[0]["messages"][0]["content"]
    assert "我偏爱老电影" in fake.requests[0]["messages"][1]["content"]
    assert inputs(fake, "sharing") == [{"message": message}]
    assert not inputs(fake, "evidence")
    assert timeline.fetch(conn)[-1]["text"] == message


def test_persona_and_repeated_challenge_cannot_prove_user_preference(conn, cfg):
    timeline.log_turn(conn, "t", "alf", Turn(ERROR), TS - 4000)
    timeline.log_turn(conn, "t", "user", Turn(CHALLENGE), TS - 3600)
    fake = FakeLLM(facts=[{"send": True, "kind": "news", "message": CLAIM, "why": "他爱看硬汉片"}],
                   judgments={"sharing": [{"topic": "硬汉片"}], "evidence": [REJECT]})
    assert "不足" in proactive.proactive_job(ctx_for(conn, cfg, fake, FlashJudge(welcome=1.0), prefs=CARD))
    assert inputs(fake, "evidence")[0]["user_words"] == [CHALLENGE]
    assert proactive.recent(conn)[0]["outcome"] == "held"


@pytest.mark.parametrize("said, verdict, outcome", [
    ("我看过几部硬汉片", REJECT, "held"), ("我确实爱看硬汉片", evidence("我确实爱看硬汉片"), "sent"),
])
def test_gate_checks_user_words_not_why_or_persona(conn, cfg, said, verdict, outcome):
    timeline.log_turn(conn, "t", "user", Turn(said), TS - 4000)
    fake = FakeLLM(facts=[{"send": True, "kind": "news", "message": CLAIM}],
                   judgments={"sharing": [{"topic": "硬汉片"}], "evidence": [verdict]})
    backend = FlashJudge(welcome=0.9)
    proactive.proactive_job(ctx_for(conn, cfg, fake, backend, prefs=CARD))
    assert inputs(fake, "evidence")[0]["user_words"] == [said]
    assert proactive.recent(conn)[0]["outcome"] == outcome


def test_recall_before_first_response_then_review_even_after_repair(make_chat, conn, cfg):
    prefs.save(conn, cfg, {"memory.auto": False, "memory.semantic": False, "persona.voice": CARD["persona.voice"]})
    timeline.post(conn, "nudge", CLAIM, TS - 25)
    fake = FakeLLM(ERROR, "我认，这话我说岔了", SORRY, judgments=challenge(REJECT, WITHDRAW, WITHDRAW),
                   facts=[{"revise": True, "problem": "用沉稳的口吻认真道歉"}])
    agent = make_chat(fake)
    assert agent.handle(Turn(CHALLENGE)).text == SORRY
    assert "[本轮出处核对]" in fake.context(0)
    assert '"said_before": []' in fake.context(0)
    assert "原话不足" in fake.chat_requests[1]["messages"][-1]["content"]
    state = json.loads(fake.extract_requests[0]["messages"][1]["content"])
    assert state["draft"] == "我认，这话我说岔了"
    assert "做错了认真道歉" in str(state["persona"])
    assert fake.chat_requests[-1]["tools"] is None
    assert not persona.notes(conn)


def test_real_quote_from_same_chunk_and_no_false_narrator(make_chat, conn, cfg):
    prefs.save(conn, cfg, {"memory.auto": False, "memory.semantic": False})
    timeline.log_turn(conn, "t", "user", Turn("我爱看硬汉片"), TS - 50)
    timeline.log_turn(conn, "t", "alf", Turn(ERROR), TS - 40)
    timeline.log_turn(conn, "t", "user", Turn(CHALLENGE), TS - 35)
    timeline.log_turn(conn, "t", "alf", Turn(CLAIM), TS - 30)
    fake = FakeLLM("你刚才说过「我爱看硬汉片」", judgments=challenge(evidence("我爱看硬汉片")))
    assert "我爱看硬汉片" in make_chat(fake).handle(Turn("我啥时候说的呀")).text
    state = json.loads(fake.extract_requests[0]["messages"][1]["content"])
    assert [s["he_said"] for s in state["sources"]["said_before"]] == ["我爱看硬汉片", CHALLENGE]
    assert not persona.notes(conn)


def test_elliptical_followup_keeps_watched_but_rejects_liked(make_chat, conn, cfg):
    prefs.save(conn, cfg, {"memory.auto": False})
    timeline.log_turn(conn, "t", "user", Turn("练三头那个动作是22公斤"), TS - 86400)
    for role, text in [("alf", CLAIM), ("user", CHALLENGE), ("alf", ERROR),
                       ("user", "我看过啊 看过好几部"), ("alf", "你看过哪几部？"),
                       ("user", "我爱看的黑道便是啥？"), ("alf", "你没提过具体是哪几部，只说了爱看那一类")]:
        timeline.log_turn(conn, "t", role, Turn(text), TS - 60)
    question = "我啥时候说的呀"
    fake = FakeLLM("你没提过具体是哪几部，只说了爱看那一类", SORRY,
                   judgments=challenge(REJECT, WITHDRAW, topic="黑道片和动作片"))
    assert make_chat(fake).handle(Turn(question)).text == SORRY
    assert ERROR in str(inputs(fake, "route")[0]["recent"])
    assert inputs(fake, "evidence")[0]["user_words"] == ["我看过啊 看过好几部", "我爱看的黑道便是啥？"]


def test_positive_statement_stays_a_user_preference(make_chat, conn, cfg):
    prefs.save(conn, cfg, {"memory.auto": True})
    statement = "我确实爱看硬汉片"
    fake = FakeLLM("那有机会一起看吧", judgments={"evidence": [evidence(statement)]}, facts=[{"facts": [
        {"category": "preference", "text": "爱看硬汉片", "quote": statement}
    ]}])
    make_chat(fake).handle(Turn(statement))
    assert "[本轮出处核对]" not in fake.context()
    assert conn.execute("SELECT quote FROM facts WHERE category='preference'").fetchone()[0] == statement


def test_no_taste_write_through_either_tool_or_background_extraction(make_chat, conn, cfg):
    prefs.save(conn, cfg, {"memory.semantic": False, "memory.auto": True})
    pref = {"category": "preference", "text": "爱看硬汉片", "quote": "我爱看硬汉片"}
    fake = FakeLLM([("note_about_self", {"text": ERROR}), ("remember", pref)], SORRY,
                   facts=[{"revise": False}, {"facts": [pref]}], judgments=challenge(REJECT, WITHDRAW, REJECT))
    make_chat(fake).handle(Turn(CHALLENGE))
    results = [json.loads(m["content"]) for m in fake.chat_requests[-1]["messages"] if m["role"] == "tool"]
    assert len(results) == 2 and all("error" in r for r in results)
    assert not persona.notes(conn)
    assert not conn.execute("SELECT * FROM facts WHERE category='preference'").fetchall()


def test_bad_claim_after_retry_falls_back_and_apology_is_allowed(make_chat, conn, cfg):
    prefs.save(conn, cfg, {"memory.auto": False, "memory.semantic": False})
    fake = FakeLLM(ERROR, ERROR, judgments=challenge(REJECT, REJECT))
    assert "没能核实" in make_chat(fake).handle(Turn(CHALLENGE)).text
    negative = FakeLLM("没找到你说过这句话\n对不起，是我记错了", facts=[LLMError("不可用")], judgments=challenge(WITHDRAW))
    assert "没找到你说过" in make_chat(negative).handle(Turn("我啥时候说的呀")).text


def test_style_only_rewrite_can_never_call_tools(make_chat, conn, cfg):
    prefs.save(conn, cfg, {"memory.auto": False})
    fake = FakeLLM("是我记错了", [("note_about_self", {"text": "我爱吃苹果"})],
                   facts=[{"revise": True, "problem": "应道歉"}], judgments={"route": [route(dispute=True)]})
    assert make_chat(fake).handle(Turn("并非如此")).text == "是我记错了"
    assert not persona.notes(conn)


def test_jsonl_fallback_never_labels_alf_as_the_user(make_chat, cfg):
    root = cfg.resolved_memory_dir
    (root / "domains").mkdir(parents=True)
    for i, (role, text) in enumerate([("alf", "黑道片我爱看"), ("user", "黑道片看过两部")], 50):
        hybrid.append_log_entry(root, episode_id=i, ts=TS-60, session_id="t", role=role, kind="chat", text=text)
    fake = FakeLLM([("recall", {"query": "黑道片"})], "看过两部")
    make_chat(fake).handle(Turn("我以前看过什么片"))
    result = json.loads(fake.chat_requests[-1]["messages"][-1]["content"])
    assert [r["he_said"] for r in result["said_before"]] == ["黑道片看过两部"]


def test_mixed_denial_and_new_preference_are_checked_individually(make_chat, conn, cfg):
    prefs.save(conn, cfg, {"memory.auto": True, "memory.semantic": False})
    message = "我可没说过喜欢推理，我喜欢的是散文"
    fake = FakeLLM("对不起，是我弄混了", judgments={
        "route": [route("memory", dispute=True)],  # 即使漏掉主题也要查
        "evidence": [WITHDRAW, REJECT, evidence("我喜欢的是散文")],
    }, facts=[{"revise": False}, {"facts": [
        {"text": "喜欢推理", "quote": "喜欢推理", "category": "preference"},
        {"text": "喜欢散文", "quote": "我喜欢的是散文", "category": "preference"},
    ]}])
    make_chat(fake).handle(Turn(message))
    assert "[本轮出处核对]" in fake.context()
    assert all(item["user_words"] == [message] for item in inputs(fake, "evidence")[1:])
    assert [row[0] for row in conn.execute("SELECT text FROM facts WHERE category='preference'")] == ["喜欢散文"]


@pytest.mark.parametrize("bad", [LLMError("不可用"), {}, WITHDRAW, evidence("虚构的引文")])
def test_missing_evidence_never_confirms_a_user_preference(make_chat, conn, cfg, bad):
    prefs.save(conn, cfg, {"memory.auto": False})
    fake = FakeLLM([("remember", {"text": "喜欢科幻片", "category": "preference"})],
                   "好", judgments={"evidence": [bad]})
    make_chat(fake).handle(Turn("电影几点开场"))
    assert not conn.execute("SELECT * FROM facts WHERE category='preference'").fetchall()


def test_malformed_sharing_decision_cannot_wave_through_an_assertion(conn, cfg):
    fake = FakeLLM(facts=[{"send": True, "kind": "news", "message": CLAIM}], judgments={"sharing": [{}]})
    assert "没能判断" in proactive.proactive_job(ctx_for(conn, cfg, fake, FlashJudge(welcome=1.0), prefs=CARD))
    assert proactive.recent(conn)[0]["outcome"] == "held"


def test_no_sharing_review_on_silent_tick(conn, cfg):
    fake = FakeLLM(facts=[{"send": False}])
    proactive.proactive_job(ctx_for(conn, cfg, fake, FlashJudge(welcome=1.0), prefs=CARD))
    assert not fake.judge_requests


def test_claim_needs_both_statement_and_matching_quote(make_chat, conn, cfg):
    prefs.save(conn, cfg, {"memory.auto": False})
    bad = {"act": "question", "verdict": "supported", "quote": "我爱看硬汉片"}
    fake = FakeLLM([("remember", {"category": "preference", "text": "喜欢硬汉片"})], "抱歉",
                   judgments={"evidence": [bad]})
    make_chat(fake).handle(Turn(CHALLENGE))
    assert not conn.execute("SELECT * FROM facts WHERE category='preference'").fetchall()


def test_preference_correction_keeps_verified_source_and_rejects_an_unsupported_edit(make_chat, conn, cfg):
    prefs.save(conn, cfg, {"memory.auto": False})
    old, new = "我喜欢散文", "我现在更爱读诗"
    fake = FakeLLM(
        [("remember", {"text": "爱读散文", "category": "preference", "quote": "错误引用"})], "好",
        [("update_memory", {"id": 1, "text": "爱读推理"})], "我没找到依据",
        [("update_memory", {"id": 1, "text": "更爱读诗"})], "原来是诗啊",
        judgments={"evidence": [evidence(old), REJECT, evidence(new)]},
    )
    agent = make_chat(fake)
    agent.handle(Turn(old))
    agent.handle(Turn("你确定我爱读推理？"))
    assert [(f.text, f.quote) for f in agent.memory.current()] == [("爱读散文", old)]
    agent.handle(Turn(new))
    assert [(f.text, f.quote) for f in agent.memory.current()] == [("更爱读诗", new)]


def test_self_note_rejected_if_judge_labels_it_a_correction(make_chat, conn, cfg):
    prefs.save(conn, cfg, {"memory.auto": False})
    fake = FakeLLM([("note_about_self", {"text": SORRY})], SORRY,
                   judgments={"self": [{"kind": "correction", "quote": SORRY}]})
    make_chat(fake).handle(Turn("怎么回事"))
    assert not persona.notes(conn)
