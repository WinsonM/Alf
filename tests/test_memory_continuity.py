"""通过真实数据库读写和模拟模型，验证跨轮记忆以及晚报的审核用途。"""
import json
from datetime import timedelta

import pytest

from alf.agent.chat_context import history, HISTORY_ROWS
from alf.memory import compaction, transitions
from alf.memory.store import Memory, MOMENT
from alf.models.decide import Decider
from alf.models.llm import LLM
from alf.scheduler import jobs
from alf.scheduler.heartbeat import JobContext
from alf.storage import db, timeline
from alf.types import Turn
from .conftest import NOW, FakeLLM, Scripted

TS = int(NOW.timestamp())
DAY = 86400


def say(conn, text, at=TS, role="user", channel=None):
    return timeline.log_turn(conn, "test", role, Turn(text, channel=channel), at)


def memory(conn):
    return Memory(conn, Decider(Scripted(rel="unrelated"), conn), 0.6)


def results(fake):
    return [json.loads(row["content"]) for row in fake.chat_requests[-1]["messages"] if row["role"] == "tool"]


def test_previous_homes_are_background_not_current_facts(conn, make_chat):
    m = memory(conn)
    def home(city, said, day):
        at = TS - day * DAY
        return m.write(f"住在{city}", "location", now=at, episode_id=say(conn, said, at)).fact
    home("悉尼", "我在悉尼住着", 10)
    home("上海", "我从悉尼搬到上海了", 8)
    current = home("东京", "最近我搬到东京了", 5)
    assert not m.search("悉尼")
    assert transitions.past_facts(conn, "今天天气怎么样") == []
    assert transitions.past_facts(conn, "我现在住哪") == []
    assert [(a.text, b.text) for a, b in transitions.past_facts(conn, "我以前住过哪里")] == [
        ("住在上海", "住在东京"), ("住在悉尼", "住在东京")]
    fake = FakeLLM([("recall", {"query": "我以前住过哪里"})], "之前住过悉尼和上海，现在住在东京")
    make_chat(fake).handle(Turn("有点想念悉尼的海了"))
    assert "以前「住在悉尼」，现在「住在东京」" in fake.context()
    assert [x["previous"] for x in results(fake)[0]["changes"]] == ["住在上海", "住在悉尼"]
    m.forget(current.id, now=TS + 1)
    assert transitions.past_facts(conn, "以前住哪") == []


@pytest.mark.parametrize("said", [
    "你记错了，我从来没住过悉尼，我现在住上海", "我准备搬到上海", "我不是搬到上海",
    "如果我搬到上海呢", "我去上海出差", "我现在住北京", "我刚搬到上海了吗？",
    "我一直住在上海，现在住上海", "我还没搬到上海",
])
def test_wrong_or_hypothetical_changes_do_not_become_history(conn, said):
    m = memory(conn)
    f = m.write("住在悉尼", "location", now=TS - DAY).fact
    # 即使工具把目标值写成了上海，不能仅凭版本链声称在悉尼住过。
    m.revise(f.id, "住在上海", now=TS, episode_id=say(conn, said))
    assert transitions.past_facts(conn, "我以前住在悉尼吗") == []


def test_correction_breaks_history_chain_before_a_real_move(conn):
    m = memory(conn)
    m.write("住在悉尼", "location", now=TS - 2 * DAY)
    m.write("住在墨尔本", "location", now=TS - DAY, episode_id=say(conn, "你记错了，我现在住在墨尔本", TS - DAY))
    m.write("住在上海", "location", now=TS, episode_id=say(conn, "我搬到上海了"))
    assert [(a.text, b.text) for a, b in transitions.past_facts(conn, "以前住过哪些地方")] == [
        ("住在墨尔本", "住在上海")]


def test_history_can_recall_progress_in_one_slot(conn):
    m = memory(conn)
    data = {"topic": "健身", "slot": "卧推"}
    m.write("卧推 50kg", "health", now=TS - DAY, **data)
    m.write("卧推 60kg", "health", now=TS, episode_id=say(conn, "我现在卧推 60 了"), **data)
    assert [(a.text, b.text) for a, b in transitions.past_facts(conn, "卧推进步多少")] == [
        ("卧推 50kg", "卧推 60kg")]
    assert not transitions.past_facts(conn, "之前我都去过哪些地方")


def test_shared_exchange_from_extraction_survives_other_moments_and_is_recalled(conn, make_chat):
    old = NOW - timedelta(days=60)
    joke = "今天给你颁个被窝骑士勋章"
    reply = "哈哈这个外号我喜欢，笑死我了"
    fake = FakeLLM(joke, "给你留着", facts=[{}, {"facts": [{
        "category": "moment", "ours": True, "text": "喜欢 Alf 起的外号",
        "quote": "这个外号我喜欢", "alf_quote": "被窝骑士", "feeling": "笑死我了",
    }]}])
    agent = make_chat(fake, now=old)
    agent.handle(Turn("早上又没能起得来"))
    agent.handle(Turn(reply))
    m = memory(conn)
    [f] = m.moments(ours=True)
    assert m.shared_quotes([f]) == {f.id: "被窝骑士"}
    assert f.feeling == "笑死我了"
    for n in range(6):
        m.write(f"旅行去了第{n}站", MOMENT, now=TS - 2 * DAY + n)
    fake = FakeLLM([("recall", {"query": "被窝骑士"})], "那枚勋章还留着呢")
    make_chat(fake).handle(Turn("还记得被窝骑士吗"))
    assert fake.context().count(f"#{f.id} 喜欢 Alf 起的外号") == 1
    assert "当时你说「被窝骑士」，他回「这个外号我喜欢」" in fake.context()
    [item] = results(fake)[0]["memories"]
    assert (item["ours"], item["alf_said"], item["he_replied"]) == (True, "被窝骑士", "这个外号我喜欢")
    m.forget(f.id, now=TS)
    assert m.shared_quotes([f]) == {} and not m.search("被窝骑士")


def test_shared_recall_without_specific_keywords_skips_forgotten_moments(conn, make_chat):
    m = memory(conn)
    old = TS - 90 * DAY
    m.write("海边散步", MOMENT, now=old)
    f = m.write("笑称早饭是开机仪式", MOMENT, ours=True, now=old).fact
    query = "我们以前有什么梗"
    assert not m.shared_for_query("我们今天去哪吃饭")
    fake = FakeLLM([("recall", {"query": query})], "开机仪式呀")
    make_chat(fake).handle(Turn(query))
    assert fake.context().count(f"#{f.id} {f.text}") == 1
    assert [item["id"] for item in results(fake)[0]["memories"]] == [f.id]
    assert not m.moments_recalled(query, {f.id})
    m.forget(f.id, now=TS)
    assert not m.shared_for_query(query)
    assert not m.moments_recalled(query, set())


def test_memory_page_pairs_verified_quotes_for_active_exchanges_only(cfg):
    from fastapi.testclient import TestClient
    from alf.models.decide import OfflineBackend
    from alf.runtime.server import create_app

    conn = db.connect(cfg.db_path)
    say(conn, "今天也要开机吗", role="alf")
    reaction = say(conn, "哈哈开机去啦")
    f = memory(conn).write("笑称早饭是开机仪式", MOMENT, ours=True, now=TS,
                           quote="开机去啦", alf_quote="今天也要开机吗", episode_id=reaction).fact
    conn.close()
    app = create_app(cfg, OfflineBackend(), start_heartbeat=False)
    with TestClient(app, base_url="http://127.0.0.1") as client:
        [item] = client.get("/api/memory").json()["facts"]
        assert (item["alf_quote"], item["quote"]) == ("今天也要开机吗", "开机去啦")
        assert client.delete(f"/api/memory/{f.id}").status_code == 200
        assert not client.get("/api/memory").json()["facts"]
        [past] = client.get("/api/memory?all=true").json()["facts"]
        assert "alf_quote" not in past


@pytest.mark.parametrize("intervening,matched", [("📝 补发的记忆回执", True), ("先聊点别的", False)])
def test_quote_skips_only_receipt_rows(conn, intervening, matched):
    say(conn, "给你放一天土豆假", role="alf")
    say(conn, intervening, role="alf")
    source = say(conn, "土豆假好好笑")
    m = memory(conn)
    f = m.write("笑谈休息日", MOMENT, now=TS, ours=True, episode_id=source,
                quote="土豆假好好笑", alf_quote="放一天土豆假").fact
    assert (f.id in m.shared_quotes([f])) is matched


@pytest.mark.parametrize("quote,channel", [("这是编的", None), ("内部代号", None), ("另一边的梗", "telegram")])
def test_alf_quote_needs_matching_channel_and_actual_chat_body(conn, make_chat, quote, channel):
    fake = FakeLLM("另一边的梗\n📝 内部代号", [("remember", {
        "category": "moment", "ours": True, "text": "夸了 Alf", "quote": "真有意思",
        "alf_quote": quote, "feeling": "感动得哭了",
    })], "嘿嘿")
    agent = make_chat(fake)
    agent.handle(Turn("你说说看", channel=channel))
    agent.handle(Turn("真有意思"))
    m = memory(conn)
    [f] = m.moments(ours=True)
    assert m.shared_quotes([f]) == {} and f.feeling is None


def test_nightly_shared_moment_with_same_source_never_creates_second_digest_line(conn, cfg):
    say(conn, "今天想偷个懒")
    say(conn, "批准你休个土豆假", role="alf")
    say(conn, "土豆假太好笑了")
    say(conn, "我去休息啦")
    data = {"moments": [
        {"ours": True, "text": "和 Alf 约定了休息日的玩笑", "from": [2], "quote": "土豆假太好笑了",
         "alf_quote": "休个土豆假", "feeling": "太好笑了"},
        {"ours": True, "text": "休息日有了新名字", "from": [1, 2]},
    ]}
    m = memory(conn)
    job = JobContext(conn, cfg, NOW.replace(hour=21), m.decider, None, llm=LLM(FakeLLM(facts=[data]), conn), prefs={})
    assert jobs.moments_job(job) == "归纳了 1 条经历"
    [f] = m.moments()
    assert m.shared_quotes([f]) == {f.id: "休个土豆假"}
    job.cursor = None
    assert jobs.digest_job(job) == "汇总了 1 条新记忆"
    assert json.loads(job.cursor)["ids"] == [f.id]
    assert jobs.digest_job(job) is None


def test_receipt_and_digest_both_still_show_the_update(conn, cfg, make_chat):
    m = memory(conn)
    m.write("住在悉尼", "location", now=TS - DAY)
    fake = FakeLLM([("remember", {"text": "住在上海", "category": "location", "quote": "搬到上海"})], "好")
    reply = make_chat(fake).handle(Turn("我搬到上海了"))
    assert "📝" in reply.text and "悉尼" in reply.text and "上海" in reply.text
    job = JobContext(conn, cfg, NOW.replace(hour=21), m.decider, None, prefs={})
    assert jobs.digest_job(job) == "汇总了 1 条新记忆"
    assert "住在上海（换掉了：住在悉尼）" in conn.execute("SELECT text FROM episodes WHERE kind='digest'").fetchone()[0]
    assert len(m.current()) == 1


def test_shared_schema_is_added_on_opening_an_existing_database(tmp_path):
    path = tmp_path / "old.db"
    conn = db.connect(path)
    memory(conn).write("已有的共同经历", MOMENT, now=TS, ours=True)
    conn.execute("DROP TABLE shared_exchanges")
    conn.close()
    conn = db.connect(path)
    m = memory(conn)
    assert m.moments(ours=True)[0].text == "已有的共同经历"
    assert m.shared_quotes(m.moments()) == {}
    conn.close()


def test_64_recent_rows_and_eight_new_rows_to_compact(conn, tmp_path):
    assert HISTORY_ROWS == compaction.HOT_WINDOW_ROWS == 64
    say(conn, "昨天以前的记录", TS - DAY - 1)
    for n in range(71):
        last = say(conn, f"消息 {n:03}", TS - 1000 + n)
    fake = FakeLLM(facts=[{"summary": "最早的对话"}])
    llm = LLM(fake, conn)
    compaction.maybe_compact_today(conn, llm, NOW, tmp_path, last)
    assert not fake.requests
    last = say(conn, "消息 071", TS - 900)
    assert history(conn, NOW, last + 1) == [f"用户：消息 {n:03}" for n in range(8, 72)]
    compaction.maybe_compact_today(conn, llm, NOW, tmp_path, last)
    scene = fake.requests[0]["messages"][1]["content"]
    assert "消息 007" in scene and "消息 008" not in scene
    assert conn.execute("SELECT last_episode_id FROM memory_compactions").fetchone()[0] == last - 64


def test_compaction_keeps_interaction_details_without_copying_digest_or_receipts(conn, tmp_path):
    day = NOW - timedelta(days=3)
    ts = int(day.timestamp())
    say(conn, "今天也休个土豆假\n📝 私密回执", ts, "alf")
    say(conn, "哈哈这个名字太好了", ts + 1)
    timeline.post(conn, "digest", "晚报里有旧事", ts + 2)
    fake = FakeLLM(facts=[{"summary": "Alf 叫它土豆假，他说这个名字太好了"}, {"summary": "两人笑称休息日为土豆假"}])
    llm = LLM(fake, conn)
    compaction.compact_day(conn, llm, day.date().isoformat(), NOW, tmp_path)
    assert compaction.compact_older_to_weeks(conn, llm, NOW, tmp_path) == 1
    daily, weekly = [r["messages"] for r in fake.requests]
    assert "共同梗" in daily[0]["content"] and "共同梗" in weekly[0]["content"]
    assert "私密回执" not in daily[1]["content"] and "旧事" not in daily[1]["content"]
    assert "太好了" in weekly[1]["content"]
    assert "土豆假" in compaction.recall_weeks(conn, "土豆假", NOW)[0]["summary"]
