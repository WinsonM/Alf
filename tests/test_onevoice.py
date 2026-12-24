"""先办事、后说话，说话只有一个出口（2026-11-18）。

出发点是一张截图：他在解释一个字，它答完又催了一句不相干的待办，时间还心算错了；内部编号念了出来；
同一句话被记了两遍，多发了一条"把原来记的……换成了……"。这里的测试按那几件事排。
"""
from datetime import timedelta

import pytest

from alf.companion import pacts, persona
from alf.agent import speak
from alf.agent.offline import Turn
from alf.models.decide import Decider
from alf.models.llm import LLMError
from alf.memory.store import Memory, restates, same_matter
from alf.agenda.reminders import same_title

from .conftest import NOW, FakeLLM, Scripted, route

TS = int(NOW.timestamp())


# --- 一句话只走一条记忆通道 -------------------------------------------------------------

@pytest.mark.parametrize("a, b, same", [
    ("俯卧腿弯举用 40kg", "俯卧腿弯举（prone leg curl）用 40kg", True),     # 只多了个英文名
    ("俯卧腿弯举用 40kg", "俯卧腿弯举 40kg", True),
    ("俯卧腿弯举用 40kg", "俯卧腿弯举用 45kg", False),                      # 数变了：是另一回事
    ("上斜哑铃卧推 30kg", "平板哑铃卧推 30kg", False),                      # 器械一样、动作不同
    ("卧推用 60kg", "深蹲用 100kg", False),
    ("女朋友叫小雨", "对花生过敏", False),
])
def test_two_wordings_of_one_thing_are_recognised_by_their_numbers_and_words(a, b, same):
    assert same_matter(a, b) is same and same_matter(b, a) is same


@pytest.mark.parametrize("old, new, quiet", [
    ("俯卧腿弯举用 40kg", "俯卧腿弯举（prone leg curl）用 40kg", True),     # 旧的那句原样包在新的里面
    ("住在 Newtown", "现在住在 Newtown 那边", True),
    ("俯卧腿弯举用 40kg", "俯卧腿弯举用 45kg", False),                      # 数变了
    ("住在 Glebe", "住在 Newtown", False),
    ("对花生过敏", "已经不对花生过敏了", False),                            # 旧话都在，意思反了
    ("妈妈的生日是11月25日", "妈妈的生日是11月26日", False),
])
def test_a_rewording_that_keeps_everything_the_old_note_said_is_not_a_change(old, new, quiet):
    assert restates(old, new) is quiet


def test_what_the_conversation_just_stored_is_not_stored_again_by_the_background_pass(make_chat, conn):
    """截图里的事：对话里记下了重量，后台又抽出同一件事的另一种写法，把刚记的"换掉"并追发了一条回执。"""
    fake = FakeLLM([("remember", {"text": "俯卧腿弯举用 40kg", "category": "health", "topic": "健身", "slot": "俯卧腿弯举"})], "40kg 记上了",
                   facts=[{"facts": [{"text": "俯卧腿弯举（prone leg curl）用 40kg", "category": "health", "quote": "俯卧腿弯举40kg",
                                      "topic": "健身", "slot": "俯卧腿弯举"}]}])
    agent = make_chat(fake)
    sent = []
    agent.handle(Turn("俯卧腿弯举40kg"), on_reply=lambda r: sent.append(r.text))
    assert sent == ["40kg 记上了"]                                           # 只有一条消息
    assert [(f.text, f.valid_to) for f in agent.memory.history()] == [("俯卧腿弯举用 40kg", None)]   # 没有第二条，也没有被换掉


def test_the_background_pass_still_picks_up_what_the_conversation_missed(make_chat):
    """一句话里两件事，对话只记了一件：另一件照旧由后台补上——只是不碰已经记过的那件。"""
    fake = FakeLLM([("remember", {"text": "卧推用 60kg", "category": "health", "topic": "健身", "slot": "卧推"})], "记上了",
                   facts=[{"facts": [{"text": "卧推 60kg", "category": "health", "quote": "卧推60", "topic": "健身", "slot": "卧推"},
                                     {"text": "深蹲用 100kg", "category": "health", "quote": "深蹲100", "topic": "健身", "slot": "深蹲"}]}])
    agent = make_chat(fake)
    sent = []
    agent.handle(Turn("今天卧推60 深蹲100"), on_reply=lambda r: sent.append(r.text))
    assert sent == ["记上了"]
    assert sorted(f.text for f in agent.memory.current()) == ["卧推用 60kg", "深蹲用 100kg"]


def test_a_note_written_this_turn_is_left_alone_even_when_the_judge_calls_the_new_one_an_update(conn):
    """措辞差得远、程序认不出是同一件事时的最后一道：刚在对话里写下的那条，后台这一遍不改。"""
    m = Memory(conn, Decider(Scripted(rel="updates", same=0.95), conn), 0.6)
    first = m.write("周末去了蓝山徒步", "other", now=TS).fact
    res = m.write("上周六和室友爬了 Blue Mountains", "other", now=TS + 3, settled=frozenset({first.id}))
    assert (res.status, res.fact.id, res.superseded) == ("duplicate", first.id, [])
    assert [f.text for f in m.current()] == ["周末去了蓝山徒步"]
    # 不是这一轮写的，照旧可以被换掉
    assert m.write("上周六和室友爬了 Blue Mountains", "other", now=TS + 6).status == "updated"


def test_replacing_a_note_with_a_rewording_of_itself_is_done_quietly(make_chat):
    """隔了几天他又报了一遍同样的数，模型的写法略有不同：照样换成新的写法，但不用特意告诉他。"""
    fake = FakeLLM([("remember", {"text": "俯卧腿弯举（prone leg curl）用 40kg", "category": "health", "topic": "健身", "slot": "俯卧腿弯举"})], "还是 40，稳")
    agent = make_chat(fake)
    agent.memory.write("俯卧腿弯举用 40kg", "health", now=TS - 86400, topic="健身", slot="俯卧腿弯举")
    assert agent.handle(Turn("腿弯举今天还是40")).text == "还是 40，稳"
    assert [f.text for f in agent.memory.current()] == ["俯卧腿弯举（prone leg curl）用 40kg"]
    # 数变了的那种照旧要让他看到
    fake.script += [[("remember", {"text": "俯卧腿弯举用 45kg", "category": "health", "topic": "健身", "slot": "俯卧腿弯举"})], "涨了"]
    assert agent.handle(Turn("腿弯举加到45了")).text == "涨了\n📝 把原来记的「俯卧腿弯举（prone leg curl）用 40kg」换成了：俯卧腿弯举用 45kg"


# --- 重复的提醒 -------------------------------------------------------------------------

@pytest.mark.parametrize("a, b, same", [("练腿", "练腿", True), ("练腿", "去练腿", True), ("交作业", "交 COMP5999 作业", True),
                                        ("交作业", "给妈妈打电话", False), ("练腿", "练胸", False)])
def test_two_reminder_titles_for_one_thing(a, b, same):
    assert same_title(a, b) is same


def test_a_second_reminder_for_the_same_thing_at_the_same_time_is_not_created(make_chat):
    """截图里的事：前后 20 秒建了两条一模一样的提醒，之后它来问"另一条重复的要不要撤掉"。"""
    fake = FakeLLM([("create_reminder", {"title": "练腿", "time_text": "今晚八点"})], "八点叫你",
                   [("create_reminder", {"title": "去练腿", "time_text": "今晚八点"})], "嗯，八点叫你")
    agent = make_chat(fake)
    assert agent.handle(Turn("今晚八点提醒我练腿")).text == "八点叫你"
    assert agent.handle(Turn("记得八点叫我练腿啊")).text == "嗯，八点叫你"     # "到时候叫你"有那条已有的提醒作证：不打回，也不附回执
    assert [r.title for r in agent.reminders.pending()] == ["练腿"]


def test_the_same_title_at_another_time_or_another_thing_at_the_same_time_is_a_new_reminder(make_chat):
    fake = FakeLLM([("create_reminder", {"title": "练腿", "time_text": "今晚八点"}),
                    ("create_reminder", {"title": "练腿", "time_text": "明晚八点"}),
                    ("create_reminder", {"title": "给妈妈打电话", "time_text": "今晚八点"})], "都设好了")
    agent = make_chat(fake)
    agent.handle(Turn("今晚八点和明晚八点提醒我练腿，今晚八点还要给妈妈打电话"))
    assert sorted(r.title for r in agent.reminders.pending()) == ["练腿", "练腿", "给妈妈打电话"]


def test_asking_again_with_a_different_lead_points_the_model_at_the_existing_reminder(make_chat):
    fake = FakeLLM([("create_reminder", {"title": "练腿", "time_text": "今晚八点"})], "八点叫你",
                   [("create_reminder", {"title": "练腿", "time_text": "今晚八点，提前半小时"})],
                   [("update_reminder", {"id": 1, "lead_minutes": 30})], "改成七点半叫你")
    agent = make_chat(fake)
    agent.handle(Turn("今晚八点提醒我练腿"))
    agent.handle(Turn("练腿提前半小时叫我"))
    [r] = agent.reminders.pending()
    assert (r.lead_minutes, r.notify) == (30, NOW.replace(hour=19, minute=30))
    assert r.due - r.notify == timedelta(minutes=30)


# --- 先说话：小上下文里读他这句话 -------------------------------------------------------

def purposes(conn):
    return [r["purpose"] for r in conn.execute("SELECT purpose FROM model_calls ORDER BY id")]


def test_small_talk_ends_after_one_agent_decision(make_chat, conn):
    fake = FakeLLM("可以啊，今晚能早点睡了")
    agent = make_chat(fake)
    agent.reminders.add("练腿", NOW + timedelta(minutes=50), now=TS)
    assert agent.handle(Turn("ppt 终于做完了")).text == "可以啊，今晚能早点睡了"
    assert len(fake.chat_requests) == 1 and fake.chat_requests[0]["tools"]
    assert purposes(conn).count("chat") == 1
    assert "chat.route" not in purposes(conn) and "chat.say" not in purposes(conn)


def test_the_agent_has_context_and_decides_when_to_ask(make_chat):
    fake = FakeLLM("要提醒的是哪件事？")
    agent = make_chat(fake)
    agent.reminders.add("练腿", NOW + timedelta(minutes=50), now=TS)
    assert agent.handle(Turn("提醒我那件事")).text == "要提醒的是哪件事？"
    assert len(fake.chat_requests) == 1 and "[待办提醒]" in fake.context()
    assert [r.title for r in agent.reminders.pending()] == ["练腿"]


def test_receipts_are_not_shown_as_things_it_said(make_chat):
    fake = FakeLLM([("create_reminder", {"title": "交作业", "time_text": "明天下午三点"})], "到时候叫你", "嗯")
    agent = make_chat(fake)
    assert agent.handle(Turn("明天下午三点提醒我交作业")).text == "到时候叫你\n⏰ 交作业｜明天 9月23日（周三）15:00"
    agent.handle(Turn("好"))
    history = fake.context().split("[最近对话]\n")[1].split("\n\n")[0]
    assert history == "—— 今天 10:00（上午）——\n用户：明天下午三点提醒我交作业\nAlf：到时候叫你\n—— 现在 10:00（上午）——"


def test_agent_continues_after_first_success_to_complete_multi_step_request(make_chat, conn):
    fake = FakeLLM(
        [("create_reminder", {"title": "带电脑", "time_text": "明天早上九点"})],
        [("create_reminder", {"title": "交报告", "time_text": "明天早上十点"})],
        "明早九点叫你带电脑，十点叫你交报告",
    )
    agent = make_chat(fake)
    agent.handle(Turn("明天早上九点提醒我带电脑，十点提醒我交报告"))
    assert [r.title for r in agent.reminders.pending()] == ["带电脑", "交报告"]
    assert purposes(conn).count("chat") == 3
    observations = [m["content"] for m in fake.chat_requests[2]["messages"] if m["role"] == "tool"]
    assert len(observations) == 2 and "带电脑" in observations[0] and "交报告" in observations[1]


def test_what_the_program_decides_is_visible_in_the_tool_result(make_chat):
    fake = FakeLLM([("create_reminder", {"title": "交报告", "time_text": "后天"})],
                   "后天九点叫你，没说几点我先定的九点")
    make_chat(fake).handle(Turn("后天提醒我交报告"))
    assert "用户没说几点，先定在了 09:00" in fake.chat_requests[1]["messages"][-1]["content"]


def test_agent_can_finish_after_reading_tool_result(make_chat):
    fake = FakeLLM([("recall", {"query": "深蹲"})], "深蹲记的是 100kg")
    agent = make_chat(fake)
    agent.memory.write("深蹲用 100kg", "health", now=TS, topic="健身", slot="深蹲")
    assert agent.handle(Turn("我深蹲多少来着")).text == "深蹲记的是 100kg"
    assert len(fake.chat_requests) == 2
    assert "深蹲用 100kg" in fake.chat_requests[1]["messages"][-1]["content"]


def test_unbacked_promise_reenters_the_same_agent_loop(make_chat):
    fake = FakeLLM("好，明早七点叫你",
                   [("create_reminder", {"title": "起床", "time_text": "明早七点"})],
                   "好，明早七点叫你")
    agent = make_chat(fake, backend=Scripted(rel="unrelated", claim=0.05, accepted=0.98, said=0.9))
    assert agent.handle(Turn("明早七点叫我")).text == "好，明早七点叫你"
    assert [r.title for r in agent.reminders.pending()] == ["起床"]
    assert len(fake.chat_requests) == 3


def test_agent_can_recover_from_an_empty_response(make_chat):
    fake = FakeLLM("", "在的")
    assert make_chat(fake).handle(Turn("在吗")).text == "在的"
    assert "没收到回复" in fake.chat_requests[1]["messages"][-1]["content"]


def test_known_receipts_are_preserved_if_model_fails_after_tool_use(make_chat):
    fake = FakeLLM([("remember", {"text": "对花生过敏", "category": "health"})],
                   LLMError("DeepSeek 响应超时"))
    text = make_chat(fake).handle(Turn("记一下我对花生过敏")).text
    assert "DeepSeek 响应超时" in text and "📝 记下了：对花生过敏" in text


def test_initial_agent_context_can_resolve_a_pact_invocation(make_chat, conn):
    pacts.add(conn, "他说「老规矩」就是明早七点叫他", "both", now=TS, standing=True)
    fake = FakeLLM([("create_reminder", {"title": "起床", "time_text": "明早七点"})], "老规矩，七点叫你")
    make_chat(fake).handle(Turn("老规矩"))
    assert "说出了你们的暗号" in fake.context(0) and len(fake.chat_requests) == 2


def test_what_it_says_about_itself_in_a_direct_reply_is_kept_by_the_program(make_chat, conn):
    fake = FakeLLM("老爵士吧，写代码的时候放着不吵", "还是老爵士",
                   judgments={"route": [route(about_alf=True)], "self": [{"kind": "self", "quote": "老爵士吧，写代码的时候放着不吵"}]})
    agent = make_chat(fake)
    agent.handle(Turn("你喜欢听什么歌"))
    [note] = persona.notes(conn)
    assert note["text"] == "他问「你喜欢听什么歌」时我说：老爵士吧，写代码的时候放着不吵"
    agent.handle(Turn("你到底喜欢听啥"))
    assert "老爵士吧，写代码的时候放着不吵" in fake.context()                   # 下一次它看得到自己说过什么
    assert len(persona.notes(conn)) == 1                                      # 说的是同一件事：不重复记


# --- 出口处的检查 -----------------------------------------------------------------------

@pytest.mark.parametrize("text, aside, found", [
    ("八点叫你练腿", False, []),
    ("好，八点叫你（提醒 #8 和 #9 都是这件事）", False, ["内部编号", "括号里有一段"]),
    ("另一条重复的要不要顺手撤掉？你现在在哪？", False, ["不止一个问题"]),
    ("是语气词那个了。\n\n腿练完了没？", False, ["分成了两段"]),
    ("到家就好。\n\n对了，面试有消息了吗", True, []),                          # 给了名额：可以另起一句
    ("很高兴为您服务", False, ["不像你的写法"]),
])
def test_what_the_program_can_count_in_a_reply(text, aside, found):
    flaws = speak.flaws(text, his="嗯", aside=aside)
    assert len(flaws) == len(found) and all(any(f in flaw for flaw in flaws) for f in found)


def test_a_reply_with_countable_flaws_is_said_again_once(make_chat):
    fake = FakeLLM("懂了，是那个了。\n\n腿练完了没？（提醒 #8 还有四十分钟）", "懂了，是语气词那个了")
    assert make_chat(fake).handle(Turn("就是提醒一次le那个le")).text == "懂了，是语气词那个了"
    check = fake.chat_requests[-1]["messages"][-1]["content"]
    assert check.startswith("[系统检查]") and "内部编号" in check and "分成了两段" in check and "括号里" in check
    # 重说一次之后还是这样：照发，不卡着他
    stubborn = FakeLLM("好（提醒 #8）", "好（提醒 #8）")
    assert make_chat(stubborn).handle(Turn("嗯嗯")).text == "好（提醒 #8）" and len(stubborn.chat_requests) == 2


def test_final_reply_does_not_expose_a_persistent_unverified_claim(make_chat):
    lying = FakeLLM("设好了，到时候叫你", "提醒设好了")
    reply = make_chat(lying).handle(Turn("提醒是哪个提")).text
    assert "提醒没有任何改动" in reply and "设好了" not in reply


# --- 顺带问一句：名额由程序发 -----------------------------------------------------------

def aside_rig(make_chat, conn, fake, **judge):
    agent = make_chat(fake, backend=Scripted(rel="unrelated", claim=0.05, **judge))
    worry = agent.memory.write("在等实习面试的结果", "study_work", now=TS - 2 * 86400, follow_up=True, importance=7).fact
    return agent, worry


def test_an_idle_message_gets_one_thing_it_may_ask_about_and_then_a_long_pause(make_chat, conn):
    raised = lambda q, state: 0.9 if "面试" in state["assistant_reply"] else 0.03   # noqa: E731
    fake = FakeLLM("到家就好。面试那边有消息了吗", "嗯嗯", "行")
    agent, worry = aside_rig(make_chat, conn, fake, raised=raised)
    agent.handle(Turn("刚到家"))
    assert "（可以顺带问一句——接完他的话之后，一句就够：在等实习面试的结果（他挂在心上、还没了结的事）" in fake.context(0)
    assert agent.memory.get(worry.id).asks == 1                               # 它问了：记一次
    agent.handle(Turn("哈哈"))
    assert "可以顺带问一句" not in fake.context()                               # 刚问过：隔几个小时再说
    later = make_chat(FakeLLM("嗯"), backend=Scripted(rel="unrelated"), now=NOW + timedelta(hours=4))
    other = later.memory.write("纠结要不要换专业", "study_work", now=TS, follow_up=True, importance=8).fact
    later.handle(Turn("到图书馆了"))
    assert "可以顺带问一句" in later.llm.backend.context() and other.text in later.llm.backend.context()


@pytest.mark.parametrize("said", ["你说我要不要买个小毯子", "明天早上八点提醒我带外套", "为啥悉尼这么冷", "帮我记一下房租是每周 420",
                                  "今天图书馆空调开得巨冷，我坐了一下午手都僵了，后来换到三楼才好一点，结果三楼又吵得要命"])
def test_no_aside_when_he_is_asking_telling_or_in_the_middle_of_something(make_chat, conn, said):
    fake = FakeLLM("嗯")
    agent, _ = aside_rig(make_chat, conn, fake)
    agent.handle(Turn(said))
    assert "可以顺带问一句" not in fake.context(0)


def test_no_aside_when_he_set_it_to_quiet_or_is_annoyed_or_is_answering_a_nudge(make_chat, conn, cfg):
    from alf.companion import mood
    from alf import prefs
    from alf.storage import timeline

    fake = FakeLLM(*(["嗯"] * 4))
    agent, _ = aside_rig(make_chat, conn, fake)
    prefs.save(conn, cfg, {"proactive.level": "quiet"})
    agent.handle(Turn("刚到家"))
    assert "可以顺带问一句" not in fake.context()
    prefs.save(conn, cfg, {"proactive.level": "active"})
    mood.strain(conn, TS, "你怎么又没记住")
    agent.handle(Turn("刚到家"))
    assert "可以顺带问一句" not in fake.context()                               # 他最近不太满意：先把话接好
    conn.execute("DELETE FROM mood")
    timeline.post(conn, "reminder", "⏰ 该练腿了", TS, None)
    agent.handle(Turn("知道了"))
    assert "可以顺带问一句" not in fake.context()                               # 他在回应它刚发的提醒
    conn.execute("DELETE FROM episodes WHERE kind = 'reminder'")
    agent.handle(Turn("刚到家"))
    assert "可以顺带问一句" in fake.context()


def test_an_offer_it_did_not_take_is_not_repeated_every_turn(make_chat, conn):
    fake = FakeLLM("到家就好", "嗯")
    agent, worry = aside_rig(make_chat, conn, fake)
    agent.handle(Turn("刚到家"))
    assert "可以顺带问一句" in fake.context() and agent.memory.get(worry.id).asks == 0    # 给了名额，它觉得不合适没问
    agent.handle(Turn("先洗个澡"))
    assert "可以顺带问一句" not in fake.context()
    assert speak.aside_open(conn, agent.prefs, TS + speak.ASIDE_OFFER_GAP + 1)          # 过半小时可以再给：这次没用掉


# --- 这一条的分寸、剩余时间、约定的兜底 -------------------------------------------------

def test_after_a_question_the_next_reply_is_told_not_to_end_with_another(make_chat):
    fake = FakeLLM("有多砸，大家都砸还是就你？😅", "那还行", "嗯")
    agent = make_chat(fake)
    agent.handle(Turn("小测考砸了"))
    agent.handle(Turn("都砸了"))
    assert "你上一条是以问句结尾的" in fake.context() and "你前两条里带过表情了：这一条不带" in fake.context()
    agent.handle(Turn("哈哈"))
    assert "你上一条是以问句结尾的" not in fake.context() and "带过表情" in fake.context()


def test_the_working_step_is_given_the_time_left_instead_of_computing_it(make_chat):
    """截图里的事：19:10 它说"八点还剩不到四十分钟"。还有多久由程序算好写在提醒后面。"""
    fake = FakeLLM("在")
    agent = make_chat(fake)
    agent.reminders.add("练腿", NOW + timedelta(minutes=49), now=TS)
    agent.reminders.add("交作业", NOW + timedelta(days=2), now=TS)
    agent.handle(Turn("在吗"))
    assert "#1 练腿｜今天 9月22日（周二）10:49（还有 49 分钟）" in fake.context()
    assert "#2 交作业｜后天 9月24日（周四）10:00\n" in fake.context()         # 远的不写
    assert (speak.left(49), speak.left(60), speak.left(125)) == ("49 分钟", "1 小时", "2 小时 5 分钟")


def test_saying_his_own_commitment_is_done_settles_it_even_if_the_model_does_not(make_chat, conn):
    done = lambda q, state: 0.9 if "简历" in q["instructions"] and "改完" in state["user_latest_message"] else 0.03   # noqa: E731
    row, _ = pacts.add(conn, "这周日前把简历改完", "user", now=TS)
    habit, _ = pacts.add(conn, "每天背 20 个单词", "user", now=TS, standing=True)
    agent = make_chat(FakeLLM("可以啊，比说好的还早", "嗯"), backend=Scripted(rel="unrelated", claim=0.05, kept=done, spoke=done))
    agent.handle(Turn("简历改完了！"))
    settled = pacts.get(conn, row["id"])
    assert (settled["status"], settled["outcome"]) == ("kept", "简历改完了！")
    assert pacts.get(conn, habit["id"])["status"] == "active"                 # 一直有效的习惯没有"做完"这回事
    row2, _ = pacts.add(conn, "月底前把简历投出去", "user", now=TS)
    agent.handle(Turn("简历还差一段"))
    assert pacts.get(conn, row2["id"])["status"] == "active"


def test_notes_from_one_sentence_do_not_replace_each_other(make_chat):
    """真实模型上见过：后台从一句话里抽出两条，后一条把前一条"更新"掉，还追发了一条回执。"""
    fake = FakeLLM("行", facts=[{"facts": [{"text": "9月22日练的是胸", "category": "other", "quote": "练胸"},
                                                  {"text": "打算9月23日练腿", "category": "other", "quote": "腿明天再说"}]}])
    agent = make_chat(fake, backend=Scripted(rel="updates", same=0.95))        # 判断替身一口咬定后一条是前一条的更新
    sent = []
    agent.handle(Turn("练胸 腿明天再说吧"), on_reply=lambda r: sent.append(r.text))
    assert sent == ["行"] and [f.text for f in agent.memory.current()] == ["9月22日练的是胸"]


def test_a_reminder_is_not_moved_on_a_sentence_that_only_mentions_a_time(make_chat):
    """回放真实对话时遇到的：他一句带着钟点的话被当成要挪提醒。建要时间有出处、取消要对得上，改也得是他要的。"""
    asked = lambda q, state: 0.93 if "改到" in state["user_latest_message"] else 0.3   # noqa: E731
    fake = FakeLLM([("update_reminder", {"id": 1, "time_text": "八点半"})], "八点半能练完的话，那正好",
                   [("update_reminder", {"id": 1, "time_text": "八点半"})], "改到八点半了")
    agent = make_chat(fake, backend=Scripted(rel="unrelated", claim=0.05, move=asked))
    agent.reminders.add("练腿", NOW.replace(hour=20), now=TS)
    assert agent.handle(Turn("八点半应该就练完了")).text == "八点半能练完的话，那正好"
    assert agent.reminders.pending()[0].due == NOW.replace(hour=20)                 # 没动
    refused = [m for m in fake.chat_requests[1]["messages"] if m["role"] == "tool"][0]["content"]
    assert "不是要这样改「练腿」这条提醒，没有改" in refused
    assert agent.handle(Turn("练腿改到八点半")).text == "改到八点半了"              # 时间说对了：不用再附回执
    assert agent.reminders.pending()[0].due == NOW.replace(hour=20, minute=30)


def test_a_reminder_does_not_repeat_unless_he_said_so(make_chat):
    """隔离实例里试出来的：他说"八点半叫我练腿"，模型传来的时间是「每天八点半」——"每天"是它自己加的。"""
    fake = FakeLLM([("create_reminder", {"title": "练腿", "time_text": "每天晚上八点半"})],
                   [("create_reminder", {"title": "练腿", "time_text": "晚上八点半"})], "今晚八点半叫你",
                   [("create_reminder", {"title": "吃药", "time_text": "每天早上八点"})], "每天早上八点叫你吃药")
    agent = make_chat(fake)
    assert agent.handle(Turn("晚上八点半叫我练腿")).text == "今晚八点半叫你"
    refused = [m for m in fake.chat_requests[1]["messages"] if m["role"] == "tool"][0]["content"]
    assert "「每天」重复这一条用户没有说过，所以没有建提醒" in refused
    assert [(r.title, r.recurrence) for r in agent.reminders.pending()] == [("练腿", None)]
    agent.handle(Turn("每天早上八点提醒我吃药"))                                       # 他自己说的"每天"：照建
    assert ("吃药", "DAILY") in [(r.title, r.recurrence) for r in agent.reminders.pending()]


def test_voice_review_can_rewrite_small_talk_once(make_chat, conn, cfg):
    from alf import prefs

    prefs.save(conn, cfg, {"style.review": True, "memory.auto": False})
    samples = cfg.db_path.parent / "prompts" / "style_examples.md"
    samples.parent.mkdir()
    samples.write_text("用户：今天好累。Alf：那就歇会儿", encoding="utf-8")
    fake = FakeLLM("建议做个计划", "听着都累\n先歇会儿", facts=[{"revise": True, "problem": "用户在吐槽，回复却在布置任务"}])
    agent = make_chat(fake)

    assert agent.handle(Turn("今天忙了一天累坏了")).text == "听着都累\n先歇会儿"
    assert len(fake.chat_requests) == 2
    assert fake.context(0).count("[用户认可的语气样例]") == 1
    assert "回复却在布置任务" in fake.chat_requests[1]["messages"][-1]["content"]
    assert conn.execute("SELECT COUNT(*) FROM model_calls WHERE purpose = 'chat.style_review'").fetchone()[0] == 1


def test_style_review_does_not_consume_tool_step_budget(make_chat, conn, cfg):
    from alf import prefs

    prefs.save(conn, cfg, {"style.review": True, "memory.auto": False})
    fake = FakeLLM(
        [("recall", {"query": "A"})],
        [("recall", {"query": "B"})],
        [("recall", {"query": "C"})],
        "建议做个计划",
        "查过了。先歇会儿。",
        facts=[{"revise": True, "problem": "语气太公式化"}],
    )
    reply = make_chat(fake).handle(Turn("这事让我挺累，有没有相关记录"))
    assert reply.text == "查过了\n先歇会儿"
    assert [p for p in purposes(conn) if p in ("chat", "chat.style_review")] == [
        "chat", "chat", "chat", "chat", "chat.style_review", "chat",
    ]
