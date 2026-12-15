"""所在地与时区独立文档（location.md）及动态更新联动测试。"""
from __future__ import annotations

import os
from datetime import datetime
from zoneinfo import ZoneInfo

from alf import prefs, prompts
from alf.agent.chat import ChatAgent
from alf.mcp import client as mcp_client
from alf.models.decide import Decider
from alf.models.llm import LLM
from alf.scheduler import jobs
from alf.scheduler.heartbeat import JobContext
from alf.types import Turn

from .conftest import FakeApple, FakeLLM, Scripted

SYDNEY = ZoneInfo("Australia/Sydney")
TOKYO = ZoneInfo("Asia/Tokyo")
SHANGHAI = ZoneInfo("Asia/Shanghai")


def _search_reply(digest: str = "东京明天晴，12 到 19 度", url: str = "https://weather.example/tokyo") -> dict:
    return {
        "content": digest,
        "server_tool_calls": [
            {
                "calls": [
                    {
                        "status": "completed",
                        "action": {"queries": ["东京明天天气"]},
                        "sources": [{"title": "东京天气预报", "url": url, "site_name": "气象台"}],
                    }
                ]
            }
        ],
    }


def test_editing_location_markdown_hot_reloads_timezone_and_context_without_restart(make_chat, conn, cfg):
    # 悉尼 2026-09-22 10:00 AEST (UTC+10) == 上海同刻 08:00 CST (UTC+8)
    sydney_ten = datetime(2026, 9, 22, 10, 0, tzinfo=SYDNEY)
    fake = FakeLLM("早呀", "到上海啦", [("create_reminder", {"title": "见客户", "time_text": "今天下午三点"})], "下午三点叫你")
    agent = make_chat(fake, now=sydney_ten)

    agent.handle(Turn("在吗"))
    assert "[现在] 2026年9月22日 周二 10:00（上午）" in fake.context(0)
    assert "[他在哪] Australia/Sydney（南半球，那里现在是春天）（当前在：悉尼）" in fake.context(0)

    # 直接在数据目录下编辑 prompts/location.md，不重启、不调 API
    loc_file = cfg.db_path.parent / "prompts" / "location.md"
    loc_file.parent.mkdir(parents=True, exist_ok=True)
    loc_file.write_text(
        "# 所在地与时区\n\n## 时区\nAsia/Shanghai\n\n## 所在地\n上海\n\n## 假期地区\nCN\n\n## 备注\n陆家嘴出差一周\n",
        encoding="utf-8",
    )
    os.utime(loc_file, ns=(loc_file.stat().st_mtime_ns + 2_000_000,) * 2)

    agent.handle(Turn("刚落地"))
    scene = fake.context(1)
    assert "[现在] 2026年9月22日 周二 08:00（上午）" in scene
    assert "[他在哪] Asia/Shanghai（北半球，那里现在是秋天）（当前在：上海）" in scene
    assert "备注：陆家嘴出差一周" in scene
    assert "农历、节气说的是中国的时令" not in scene

    # 接下来建的提醒直接按上海当地时间（Asia/Shanghai 15:00）落库
    agent.handle(Turn("今天下午三点提醒我见客户"))
    [r] = agent.reminders.pending()
    assert r.due.tzinfo == SHANGHAI and r.due.hour == 15
    assert r.due == datetime(2026, 9, 22, 15, 0, tzinfo=SHANGHAI)


def test_arrival_in_chat_updates_location_md_and_links_weather_and_schedule_in_same_turn(conn, cfg):
    # 悉尼 10:00 (UTC+10) 时，东京是 09:00 (UTC+9)
    sydney_ten = datetime(2026, 9, 22, 10, 0, tzinfo=SYDNEY)
    fake_apple = FakeApple()
    fake = FakeLLM(
        [("update_location", {"place": "东京", "notes": "出差三天", "quote": "我刚到东京出差三天"})],
        [
            ("web_search", {"question": "东京明天天气怎么样"}),
            ("create_reminder", {"title": "去银座开会", "time_text": "明天上午十点"}),
            ("add_calendar_event", {"title": "东京晚宴", "time_text": "今天晚上七点", "location": "六本木"}),
        ],
        # 模型用第 1 次 chat（update_location）、第 2 次 search（独立走 search 路由，不占主循环脚本？注意 FakeLLM 非 json 均走 script）
        _search_reply("东京明天晴，13 到 21 度"),
        "欢迎到东京！明天晴 13 到 21 度，明早十点去银座开会、今晚七点的晚宴也都按东京时间给你安排好了",
    )
    # 注意：第 2 轮返回 3 个 tool_calls 时，WorkLoop 依次跑 web_search（内部调一次 fake.complete）、create_reminder、add_calendar_event，
    # 所以 _search_reply 要排在第 2 轮 tool_calls 之后、最终回复之前！
    judge = Scripted(rel="unrelated", same=0.9, target=0.9, claim=0.9, said=0.9, move=0.9, asked=0.95, searched=0.9)
    agent = ChatAgent(
        conn, LLM(fake, conn), Decider(judge, conn), cfg,
        clock=lambda: sydney_ten, apple_api=fake_apple,
    )
    prefs.save(conn, cfg, {"memory.auto": False})

    reply = agent.handle(Turn("我刚到东京出差三天，帮我看看明天天气，再设个明天上午十点去银座开会的提醒，把今天晚上七点在六本木的东京晚宴加到日历"))

    # 1. location.md 已生成并写明了 Asia/Tokyo 与东京
    loc_path = cfg.db_path.parent / "prompts" / "location.md"
    assert loc_path.is_file()
    doc_text = loc_path.read_text(encoding="utf-8")
    assert "## 时区\nAsia/Tokyo" in doc_text
    assert "## 所在地\n东京" in doc_text
    assert "## 假期地区\nJP" in doc_text
    assert "## 备注\n出差三天" in doc_text

    # 2. 同轮 web_search 内部系统提示词已拿到更新后的 Asia/Tokyo 与「当前所在城市是 东京」
    search_req = next(
        r for r in fake.chat_requests
        if r["tools"] == [{"type": "deepseek_web_search"}, {"type": "deepseek_read_url"}]
    )
    assert "用户所在的时区是 Asia/Tokyo，当前所在城市是 东京" in search_req["messages"][0]["content"]

    # 3. 同轮创建的提醒按东京时区 2026-09-23 10:00 JST 计算（而非悉尼 10:00 AEST）
    [rem] = agent.reminders.pending()
    assert rem.title == "去银座开会"
    assert rem.due == datetime(2026, 9, 23, 10, 0, tzinfo=TOKYO)

    # 4. 同轮写入 Apple 日历的日程按东京时区 2026-09-22 19:00 JST 计算
    [(ev_title, ev_start, ev_end, all_day, ev_loc)] = list(fake_apple.events.values())
    assert ev_title == "东京晚宴" and ev_loc == "六本木" and not all_day
    assert ev_start == datetime(2026, 9, 22, 19, 0, tzinfo=TOKYO)
    assert ev_end == datetime(2026, 9, 22, 20, 0, tzinfo=TOKYO)

    # 5. 回复附带 📍 所在地与时区更新回执（当地时间 09:00）
    assert "📍 所在地与时区已更新：东京（Asia/Tokyo），当地时间 09:00" in reply.text


def test_mcp_and_briefing_follow_updated_location_doc(conn, cfg):
    saved = prefs.save(conn, cfg, {"location.place": "伦敦"})
    assert saved["location.tz"] == "Europe/London"
    assert saved["location.holidays"] == "GB"

    servers = mcp_client.servers_for(cfg, saved)
    assert servers["days"].env["ALF_TZ"] == "Europe/London"
    assert servers["days"].env["ALF_HOLIDAY_REGIONS"] == "GB"

    london_morning = datetime(2026, 12, 7, 8, 0, tzinfo=ZoneInfo("Europe/London"))
    fake = FakeLLM('{"note": "伦敦早安"}')
    ctx = JobContext(conn, cfg, london_morning, Decider(Scripted(), conn), None, llm=LLM(fake, conn), prefs=saved)
    jobs.briefing_job(ctx)
    seen = fake.requests[0]["messages"][1]["content"]
    assert "[他在哪] Europe/London（北半球，那里现在是冬天）（当前在：伦敦）" in seen
