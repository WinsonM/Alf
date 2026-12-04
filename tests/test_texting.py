"""发消息的样子（2026-11-22，用户：要像人，就不能每条都是一整句完整的书面话）。

- 一条回复里它说的话一行一条地发，回执单独一条；
- 句尾的句号由程序去掉，几句话在句号处拆成几行；
- 前几条叮嘱过的事，这一条不再叮嘱：先写在上下文里，出口处再查一遍。
"""
import pytest

from alf import prefs
from alf.agent import speak
from alf.storage import timeline
from alf.agent.offline import Turn

from .conftest import NOW, FakeLLM

TS = int(NOW.timestamp())


@pytest.mark.parametrize("text, parts", [
    ("诶？\n怎么突然说这个", ["诶？", "怎么突然说这个"]),
    ("好嘞\n⏰ 交作业｜明天 15:00\n📝 记下了：x", ["好嘞", "⏰ 交作业｜明天 15:00\n📝 记下了：x"]),         # 回执不管几行，合成最后一条
    ("一\n\n二", ["一", "二"]),                                                                      # 空行不单独成一条
    ("一\n二\n三\n四", ["一\n二\n三\n四"]),                                                          # 超过三行：多半是一首诗，整块发
    ("草稿好了\n✉️ 回信草稿（还没发）\n从 a 发给 b\n┄┄┄\n正文\n┄┄┄", ["草稿好了", "✉️ 回信草稿（还没发）\n从 a 发给 b\n┄┄┄\n正文\n┄┄┄"]),
    ("好了～", ["好了～"]),
])
def test_what_it_said_is_split_by_line_and_the_receipts_follow_as_one(text, parts):
    assert speak.bubbles("chat", text) == parts
    assert speak.bubbles("briefing", text) == [text]                                                  # 不是聊天的消息不拆


@pytest.mark.parametrize("reply, tidied", [
    ("周日晚上还去练，挺有干劲的。练完再吃，别拖太晚。", "周日晚上还去练，挺有干劲的\n练完再吃，别拖太晚"),
    ("好。", "好"), ("诶？\n怎么突然说这个。", "诶？\n怎么突然说这个"),
    ("一。二。三。四。", "一。二。三。四"),                 # 拆开会超过三条：不拆，只去掉句尾那个
    ("等等……", "等等……"), ("真的？！", "真的？！"),          # 别的标点不动
    ("看这个 https://example.com/a.b", "看这个 https://example.com/a.b"),
])
def test_the_full_stop_at_the_end_is_dropped_and_sentences_become_lines(reply, tidied):
    assert speak.tidy(reply) == tidied


def test_the_reply_he_gets_has_no_trailing_full_stops_unless_he_chose_the_formal_style(make_chat, conn, cfg):
    fake = FakeLLM("周日晚上还去练。挺有干劲的。", "好的。已为您记录。")
    agent = make_chat(fake)
    assert agent.handle(Turn("我去健身了")).text == "周日晚上还去练\n挺有干劲的"
    prefs.save(conn, cfg, {"style.preset": "secretary"})
    assert agent.handle(Turn("嗯")).text == "好的。已为您记录。"                                       # "像秘书"是他要的书面样子：不动
    assert "一行就是单独发出去的一条" in fake.chat_requests[0]["messages"][0]["content"]               # 提示词里交代了发消息的样子


def test_advice_is_recognised_and_a_reworded_repeat_counts_as_the_same(conn):
    earlier = [a for old in ("去吧，练完记得吃饭，别拖太晚", "多喝点水，少说话") for a in speak.advice(old)]
    assert earlier == ["练完记得吃饭", "别拖太晚", "多喝点水"]
    for again, old in (("练完记得吃点东西", "练完记得吃饭"), ("别又拖到很晚才吃", "别拖太晚"), ("记得多喝水", "多喝点水")):
        assert speak.said_before(again, earlier) == old
    for new in ("记得带伞", "早点睡", "记得吃药", "注意安全"):
        assert speak.said_before(new, earlier) is None
    assert speak.advice("练背可不轻松 今天几组") == []


def test_what_it_already_nagged_about_is_listed_and_a_repeat_is_sent_back_once(make_chat, conn):
    for text in ("去吧，练完记得吃饭，别拖太晚", "嗯，练完记得吃点东西"):
        conn.execute("INSERT INTO episodes(session_id, role, text, created_at) VALUES ('s', 'alf', ?, ?)", (text, TS - 600))
    fake = FakeLLM("练背啊\n练完记得吃饭", "练背啊 今天几组")
    reply = make_chat(fake).handle(Turn("今天练背"))
    assert reply.text == "练背啊 今天几组"                                                             # 打回一次，重说的那条发出去
    assert "这些叮嘱你最近已经说过：「练完记得吃饭」「别拖太晚」「练完记得吃点东西」" in fake.context(0)   # 先写在上下文里
    redo = fake.chat_requests[1]["messages"][-1]["content"]
    assert "「练完记得吃饭」这句叮嘱你前面说过了" in redo and "不要换个说法再说一遍" in redo
    # 没叮嘱过的事照常说，不打回
    fresh = FakeLLM("那早点睡")
    assert make_chat(fresh).handle(Turn("困了")).text == "那早点睡" and len(fresh.chat_requests) == 1


def test_the_page_gets_the_same_split_as_the_phone(conn):
    timeline.post(conn, "chat", "诶？\n怎么突然说这个\n⏰ 起床｜明天 08:00", TS)
    timeline.post(conn, "reminder", "交作业（15:00）\n别忘了带电脑", TS)
    conn.execute("INSERT INTO episodes(session_id, role, text, created_at) VALUES ('s', 'user', '两行\n的话', ?)", (TS,))
    chat, reminder, his = timeline.fetch(conn)
    assert chat["parts"] == ["诶？", "怎么突然说这个", "⏰ 起床｜明天 08:00"]
    assert reminder["parts"] == [reminder["text"]] and his["parts"] == ["两行\n的话"]                  # 提醒和他自己的话不拆


def test_pacing_avoids_repeated_and_stock_openers():
    notes = speak.pacing(["哈哈，真巧", "哈哈哈\n确实是这样", "今天天气不错"])
    assert any("反复用「哈哈」起头" in n and "具体细节" in n for n in notes)

    notes_stock = speak.pacing(["去忙吧", "好嘞\n我记着"])
    assert any("刚用「好嘞」起头" in n for n in notes_stock)

    notes_plain = speak.pacing(["明天早上有雨", "下午三点没别的安排"])
    assert not any("起头" in n for n in notes_plain)
