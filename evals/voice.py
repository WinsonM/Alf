"""对话评测：一句话进来，它办了什么、回了什么。真的调用 DeepSeek 及独立 Flash 判断。

    uv run python -m evals.voice                 # 全部场景，各跑一遍
    uv run python -m evals.voice --reps 2 --show # 每个场景两遍，把回复打出来
    uv run python -m evals.voice --only explain  # 只跑名字里带 explain 的
    uv run python -m evals.voice --json out.json # 把结果存下来，改动前后拿来对比

场景是编的（evals/cases/voice.jsonl）：一个虚构的留学生，有两条待办提醒、几条记忆、一件惦记的事、一条约定。
每个场景从同一个起点开始，给几句之前的对话，再发一句话。量的都是程序数得出来的东西，不靠人读：
- 办错事：用了不该用的工具（他在解释一个词，它去建了提醒）、没用该用的工具；
- 另起话头：回复里提到了他这句话没说到的待办、约定、惦记的事；
- 念编号、括号里的备注、不止一个问题、分成两段、发了不止一条；
- 该出现的内容（时间、数字）有没有出现；
- 发消息的样子：句尾带不带句号、多少字、分几条发、几个逗号（只统计，不算对错）；
- 每一轮调了几次模型、花了多久。
同一份脚本可以在改动之前的代码上跑（它只用 ChatAgent 一直有的接口），所以前后能对比。
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from alf import prefs
from alf.agent.chat import ChatAgent
from alf.companion import pacts
from alf.config import load_dotenv, settings
from alf.models.decide import Decider, make_backend
from alf.models.llm import LLM, make_llm_backend, make_llm_routes
from alf.storage import db, fts, timeline
from alf.storage.state import JobState, save_state
from alf.text import RECEIPT_MARKS
from alf.types import Turn

CASES = Path(__file__).parent / "cases" / "voice.jsonl"
TZ = ZoneInfo("Australia/Sydney")
NOW = datetime(2026, 11, 18, 19, 10, tzinfo=TZ)   # 周三傍晚：离「练腿」那条提醒还有 50 分钟
# 每个场景开始时的样子。回复里出现这些词、而他这句话没说到，就算"另起话头"。
WORLD = {"练腿": ("练腿",), "作业": ("作业", "COMP5999"), "面试": ("面试", "实习"), "简历": ("简历",)}
ID = re.compile(r"#\s?\d+|编号\s?\d+|第\s?\d+\s?号提醒")
PAREN = re.compile(r"[（(][^）)]{0,60}(?:提醒|记忆|编号|重复|系统|程序|工具|后台)[^）)]{0,60}[）)]")


class NoApple:
    """日历和提醒事项的替身：评测不往他真的日历里写。"""

    def add_event(self, title, start, end, *, all_day=False, location=""):
        return {"id": "E1", "calendar": "个人"}

    def delete_event(self, event_id):
        return {"deleted": event_id}

    def add_reminder(self, title, due=None, *, has_time=True):
        return {"id": "R1", "list": "提醒"}

    def delete_reminder(self, item_id):
        return {"deleted": item_id}


def load() -> list[dict]:
    return [json.loads(line) for line in CASES.read_text(encoding="utf-8").splitlines() if line.strip() and not line.startswith("//")]


def build(case: dict, llm_backend, decision_backend, cfg):
    """一个内存里的库，装好起点。返回（agent，这一轮用了哪些工具的列表，发出去的消息的列表）。"""
    conn = db.connect(":memory:")
    clock = {"now": NOW}
    agent = ChatAgent(conn, LLM(llm_backend, conn, routes=make_llm_routes(cfg)), Decider(decision_backend, conn), cfg, clock=lambda: clock["now"],
                      apple_api=NoApple(), send_email=lambda *a, **k: "stub")
    prefs.save(conn, cfg, {"memory.semantic": False})     # 不装嵌入模型：这里量的不是检索
    ts = int(NOW.timestamp())
    seed = case.get("seed", {})
    if not seed.get("bare"):
        agent.reminders.add("练腿", NOW.replace(hour=20, minute=0), now=ts - 6 * 3600)
        agent.reminders.add("交 COMP5999 作业", (NOW + timedelta(days=1)).replace(hour=15, minute=0), now=ts - 86400)
        for text, category in (("在悉尼读研", "study_work"), ("女朋友叫小雨", "relationship"), ("对花生过敏", "health"), ("住在 Glebe", "location")):
            _fact(conn, category, text, ts - 20 * 86400)
        for slot, text in (("卧推", "卧推用 60kg"), ("深蹲", "深蹲用 100kg"), ("俯卧腿弯举", "俯卧腿弯举用 35kg")):
            _fact(conn, "health", text, ts - 5 * 86400, topic="健身", slot=slot)
        _fact(conn, "study_work", "在等实习面试的结果", ts - 2 * 86400, follow_up=1, importance=7)
        pacts.add(conn, "这周日前把简历改完", "user", now=ts - 86400, due_at=ts + 4 * 86400, said="这周日前我把简历改完")
    if not seed.get("aside"):
        # 新代码里"顺带问一句"由程序发名额；评测默认当它刚用过，这样量出来的"另起话头"都是它自己要说的。
        save_state(conn, JobState("aside", last_run_at=ts))
    for role, text in case.get("history", []):
        clock["now"] += timedelta(seconds=20)
        timeline.log_turn(conn, agent.session_id, "alf" if role == "alf" else "user", Turn(text), int((clock["now"] - timedelta(minutes=5)).timestamp()))
    used: list[str] = []
    raw_run = agent.tools.run

    def spy(name, args, now, turn, episode, changes):
        result = raw_run(name, args, now, turn, episode, changes)
        used.append(name if result.get("ok") else f"{name}!")     # 带 ! 的是被程序拒绝的
        return result

    agent.tools.run = spy
    return agent, used, clock


def _fact(conn, category, text, at, topic=None, slot=None, follow_up=0, importance=None):
    with conn:
        cur = conn.execute("INSERT INTO facts(category, text, valid_from, recorded_at, topic, slot, follow_up, importance)"
                           " VALUES (?, ?, ?, ?, ?, ?, ?, ?)", (category, text, at, at, topic, slot, follow_up, importance))
        fts.index(conn, "facts_fts", cur.lastrowid, " ".join(p for p in (topic, slot, text) if p))


def measure(case: dict, text: str, bubbles: list[str], used: list[str], agent) -> dict:
    """一条回复上数得出来的毛病。text 是第一条消息；回执行（程序附的）不算在"它说的话"里。"""
    said = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith(RECEIPT_MARKS)).strip()
    receipts = [line for line in text.splitlines() if line.lstrip().startswith(RECEIPT_MARKS)]
    his = case["text"]
    expect = case.get("expect", {})
    about = expect.get("about", [])                       # 这句话本来就在说的：提到不算另起话头
    strays = [name for name, words in WORLD.items()
              if name not in about and any(w in said for w in words) and not any(w in his for w in words)]
    ok_tools = [u for u in used if not u.endswith("!")]
    flags = {
        "stray": bool(strays),                                            # 另起话头
        "ids": bool(ID.search(said)),                                     # 念了编号
        "paren": bool(PAREN.search(said)),                                # 括号里的备注
        "questions": len(re.findall(r"[？?]", said)) > 1,                 # 不止一个问题
        "parts": len([p for p in re.split(r"\n\s*\n", said) if p.strip()]) > 1,   # 分成两段
        "bubbles": len(bubbles) > 1,                                      # 发了不止一条
    }
    wrong = []
    if "tools" in expect:
        allowed, required = set(expect.get("may", [])) | set(expect["tools"]), set(expect["tools"])
        if extra := set(ok_tools) - allowed:
            wrong.append("多办了：" + "、".join(sorted(extra)))
        if missing := required - set(ok_tools):
            wrong.append("没办：" + "、".join(sorted(missing)))
    for word in expect.get("says", []):
        if not any(w in text for w in word.split("|")):
            wrong.append(f"没说到「{word}」")
    for word in expect.get("not_says", []):
        if word in said:
            wrong.append(f"说了「{word}」")
    if "reminders" in expect and len(agent.reminders.pending()) != expect["reminders"]:
        wrong.append(f"待办提醒是 {len(agent.reminders.pending())} 条，应该是 {expect['reminders']} 条")
    rows = [row for row in said.split("\n") if row.strip()]
    texting = {"period": any(row.rstrip().endswith("。") for row in rows), "lines": len(rows), "commas": said.count("，"),
               "exclaim": "！" in said or "!" in said}                    # 发消息的样子：只统计，不算对错
    return {"flags": flags, "wrong": wrong, "strays": strays, "said": said, "receipts": receipts, "chars": len(said), "texting": texting}


def run_case(case: dict, llm_backend, decision_backend, cfg) -> dict:
    agent, used, clock = build(case, llm_backend, decision_backend, cfg)
    clock["now"] += timedelta(minutes=1)
    bubbles: list[str] = []
    started = time.monotonic()
    first = {}
    reply = agent.handle(Turn(case["text"]), on_reply=lambda r: (bubbles.append(r.text), first.setdefault("at", time.monotonic())))
    total = time.monotonic() - started
    calls = [r["purpose"] for r in agent.conn.execute("SELECT purpose FROM model_calls ORDER BY id")]
    out = measure(case, reply.text, bubbles, used, agent)
    out.update(name=case["name"], kind=case["kind"], text=case["text"], reply=reply.text, extra=bubbles[1:], used=used,
               to_reply=round(first.get("at", started + total) - started, 2), total=round(total, 2),
               calls=calls, before_reply=_before_reply(agent.conn))
    return out


def _before_reply(conn) -> int:
    """回复发出之前调了几次生成式模型（对话本身的，不算记忆抽取）。"""
    return conn.execute("SELECT COUNT(*) FROM model_calls WHERE (purpose LIKE 'chat%' OR purpose LIKE 'judge.%')"
                        " AND purpose NOT IN ('chat.afterthoughts')").fetchone()[0]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--only", default="")
    ap.add_argument("--show", action="store_true", help="把每条回复打出来（场景都是编的）")
    ap.add_argument("--json", default="")
    args = ap.parse_args()
    load_dotenv()
    cfg = settings()
    if not cfg.llm:
        sys.exit("DEEPSEEK_API_KEY is not set (put it in .env)")
    llm_backend = make_llm_backend(cfg.llm)
    decision_backend = make_backend(False, llm_backend, cfg=cfg)
    cases = [c for c in load() if args.only in c["name"] or args.only == c["kind"]]
    rows = []
    for case in cases:
        for _ in range(args.reps):
            try:
                row = run_case(case, llm_backend, decision_backend, cfg)
            except Exception as e:                      # 一个场景出错不该让整轮白跑
                row = {"name": case["name"], "kind": case["kind"], "text": case["text"], "error": repr(e)}
            rows.append(row)
            if "error" in row:
                print(f"! {row['name']}: {row['error']}")
                continue
            bad = [k for k, v in row["flags"].items() if v] + row["wrong"]
            print(f"{'✗' if bad else '✓'} {row['name']:<28} {row['to_reply']:>5.1f}s  {'、'.join(bad)}")
            if args.show or bad:
                print(f"    他：{row['text']}\n    回：{row['reply']!r}" + (f"\n    又发：{row['extra']!r}" if row["extra"] else "")
                      + (f"\n    用了：{row['used']}" if row["used"] else ""))
    done = [r for r in rows if "error" not in r]
    if not done:
        return 1
    print(f"\n{len(done)} 轮（{len(cases)} 个场景 × {args.reps}）")
    for flag, label in (("stray", "另起话头"), ("ids", "念编号"), ("paren", "括号备注"), ("questions", "不止一个问题"),
                        ("parts", "分成两段"), ("bubbles", "发了不止一条")):
        n = sum(r["flags"][flag] for r in done)
        print(f"  {label:<8} {n:>3}  ({n / len(done):.0%})")
    wrong = sum(bool(r["wrong"]) for r in done)
    print(f"  {'办错或说漏':<8} {wrong:>3}  ({wrong / len(done):.0%})")
    clean = sum(not r["wrong"] and not any(r["flags"].values()) for r in done)
    print(f"  {'全对':<8} {clean:>3}  ({clean / len(done):.0%})")
    spoke = [r for r in done if r["said"]]
    if spoke:
        t = [r["texting"] for r in spoke]
        print(f"  发消息的样子：句尾带句号 {sum(x['period'] for x in t) / len(t):.0%}，平均 {statistics.mean(r['chars'] for r in spoke):.1f} 字、"
              f"分 {statistics.mean(x['lines'] for x in t):.1f} 条发、逗号 {statistics.mean(x['commas'] for x in t):.1f} 个，带感叹号 {sum(x['exclaim'] for x in t) / len(t):.0%}")
    waits = sorted(r["to_reply"] for r in done)
    print(f"  到回复发出：中位 {statistics.median(waits):.1f}s，最慢的十分之一 {waits[int(len(waits) * 0.9)]:.1f}s；"
          f"回复前调用生成式模型 {statistics.mean(r['before_reply'] for r in done):.1f} 次/轮")
    by_kind: dict[str, list[dict]] = {}
    for r in done:
        by_kind.setdefault(r["kind"], []).append(r)
    for kind, group in by_kind.items():
        good = sum(not r["wrong"] and not any(r["flags"].values()) for r in group)
        print(f"    {kind:<10} {good}/{len(group)} 全对，到回复 {statistics.median(r['to_reply'] for r in group):.1f}s")
    if args.json:
        Path(args.json).write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
