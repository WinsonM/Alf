"""现在是什么时候、他在哪：由程序算好写给模型的那两行（alf/agent/place.py）。

出自 2026-11-22 的两件事：傍晚回了他一句"今天起得挺早呢"；他在悉尼，播报却照着节气提醒"天冷了多穿一件"。
"""
import json
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pytest

from alf.scheduler import jobs, proactive
from alf.agenda import place
from alf.agent.offline import Turn
from alf.models.decide import Decider
from alf.scheduler.heartbeat import JobContext, JobState, save_state
from alf.models.llm import LLM

from .conftest import NOW, FakeLLM, Scripted

SYDNEY = ZoneInfo("Australia/Sydney")


@pytest.mark.parametrize("hour, part", [(0, "凌晨"), (4, "凌晨"), (5, "清晨"), (8, "上午"), (11, "中午"), (13, "下午"),
                                        (17, "傍晚"), (18, "傍晚"), (19, "晚上"), (23, "深夜")])
def test_the_hour_is_named_as_a_part_of_the_day(hour, part):
    assert place.part_of_day(NOW.replace(hour=hour)) == part
    assert place.now_line(NOW.replace(hour=18, minute=11)) == "[现在] 2026年9月22日 周二 18:11（傍晚）"


@pytest.mark.parametrize("zone, month, expected", [
    ("Australia/Sydney", 11, ("春天", True)), ("Australia/Sydney", 1, ("夏天", True)), ("Australia/Sydney", 7, ("冬天", True)),
    ("Asia/Shanghai", 11, ("秋天", False)), ("Europe/London", 1, ("冬天", False)),
    ("Asia/Singapore", 11, None),             # 热带：一年到头差不多，不说春夏秋冬
])
def test_the_season_comes_from_where_the_timezone_is(zone, month, expected):
    assert place.season(ZoneInfo(zone), NOW.replace(month=month)) == expected


def test_a_timezone_without_a_place_says_nothing_rather_than_guess():
    fixed = timezone(timedelta(hours=10))
    assert place.season(fixed, NOW) is None and place.where_line(fixed, NOW) is None
    assert place.lines(NOW.astimezone(fixed), fixed) == ["[现在] 2026年9月22日 周二 10:00（上午）"]
    assert place.latitude("Nowhere/Made_Up") is None


def test_only_the_southern_hemisphere_is_warned_about_solar_terms():
    south, north = place.where_line(SYDNEY, NOW.replace(month=11)), place.where_line(ZoneInfo("Asia/Shanghai"), NOW.replace(month=11))
    assert south.startswith("[他在哪] Australia/Sydney（南半球，那里现在是春天）") and "不要照着它提醒他天冷天热、添衣减衣" in south
    assert north == "[他在哪] Asia/Shanghai（北半球，那里现在是秋天）。上面的钟点就是他那里的时间。"


def test_a_gap_in_the_conversation_is_marked_and_the_last_line_says_now(make_chat, conn):
    # 早上发过播报，傍晚他来了一句：两段话之间标了时间，最后一行是现在
    morning, evening = NOW.replace(hour=8, minute=1), NOW.replace(hour=18, minute=11)
    for when, kind, text in ((morning, "briefing", "早！今天日程都空着。"), (morning + timedelta(minutes=10), "nudge", "出门带伞。")):
        conn.execute("INSERT INTO episodes(session_id, role, kind, text, created_at) VALUES ('s', 'alf', ?, ?, ?)", (kind, text, int(when.timestamp())))
    fake = FakeLLM("晚上好啦")
    agent = make_chat(fake)
    agent.clock = lambda: evening
    agent.handle(Turn("哦哈哟"))
    scene = fake.context()
    assert scene.startswith("[现在] 2026年9月22日 周二 18:11（傍晚）\n[他在哪] Australia/Sydney（南半球，那里现在是春天）")
    assert scene.split("[最近对话]\n")[1].split("\n\n")[0] == \
        "—— 今天 08:01（上午）——\nAlf：[今日安排] 早！今天日程都空着。\nAlf：[主动说的] 出门带伞。\n—— 现在 18:11（傍晚）——"
    assert "照现在的钟点接" in fake.chat_requests[0]["messages"][0]["content"]          # 说话的提示词里交代了：招呼和钟点对不上，以钟点为准
    # 程序自己取"他最近说的话"时不带这些标记：它们不是谁说的话
    from alf.agent import chat_context

    assert all(not line.startswith("——") for line in chat_context.history(agent.conn, evening, 10**9))


def test_yesterday_and_older_days_are_named_in_the_marks():
    now = NOW.replace(hour=9)
    assert place.stamp(now - timedelta(hours=13), now) == "—— 昨天 20:00（晚上）——"
    assert place.stamp(now - timedelta(days=3), now) == "—— 9月19日 09:00（上午）——"


def test_the_briefing_and_the_nudge_are_told_where_he_is_before_the_solar_term(conn, cfg):
    now = NOW.replace(month=11, day=22, hour=8, minute=0)
    snapshot = {"at": int(now.timestamp()), "sources": {"days": {"special_days": {"lunar": "农历十月初四", "today": ["小雪"], "upcoming": []}}}}
    save_state(conn, JobState("sources", cursor=json.dumps(snapshot, ensure_ascii=False)))
    fake = FakeLLM('{"note": "早。今天小雪。"}')
    ctx = JobContext(conn, cfg, now, Decider(Scripted(), conn), None, llm=LLM(fake, conn), prefs={})
    jobs.briefing_job(ctx)
    seen = fake.requests[0]["messages"][1]["content"]
    assert seen.index("[他在哪] Australia/Sydney（南半球，那里现在是春天）") < seen.index("[今天是什么日子]") < seen.index("小雪")
    situation = proactive.situation(ctx, proactive.Habits.load(conn, now), snapshot)
    assert situation.startswith("[现在] 2026年11月22日 周日 08:00（上午）\n[他在哪] Australia/Sydney（南半球")
