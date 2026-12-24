"""小规模在线回归。只用虚构素材和内存库，单独调用判断模型，绝不执行任何判断结果。"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import json

from alf import config
from alf.agent.rulebook import TOOLS
from alf.models import decide as d, judgement
from alf.models.llm import LLM, judge_backend
from alf.storage import db
from alf.types import Turn
from evals.run import load


def cases():
    for row in load("guards"):
        kind = row["kind"]
        if kind not in ("dispute", "impression", "send", "move"):
            continue
        # 使用保留的示例域名，避免测试地址看起来像真实收件人。
        data = json.loads(json.dumps(row, ensure_ascii=False).replace("me@gmail.com", "a@example.org")
                          .replace("zhang@uni.edu", "b@example.org").replace("Winson", "Sam"))
        yield kind, data, data["yes"]
    for row in load("memory"):
        data = {k: v.replace("0412345678", "号码甲").replace("0498765432", "号码乙") for k, v in row.items()}
        yield "memory", data, data["relation"]
    for case in load("judgement"):
        yield case["kind"], case, case["expected"]


def evaluate(backend, conn, kind, c):
    decider = d.Decider(d.LLMDecisionBackend(backend), conn)
    if kind == "move":
        answer = decider.ask("chat.move", {"recent_conversation": c.get("recent", []),
            "user_latest_message": c["said"], "reminder": c["reminder"], "change": c["change"]},
            {"move": d.change_reminder_question()})
        return bool(answer["move"].noul)
    if kind == "send":
        answer = decider.ask("chat.confirm_send", {"recent_conversation": c["recent"],
            "user_latest_message": c["said"], "draft": c["draft"]}, {"go": d.confirm_send_question()})
        return bool(answer["go"].noul)
    if kind == "dispute":
        return bool(decider.ask("chat.dispute", {"assistant_previous_message": c.get("before", ""),
            "user_latest_message": c["said"]}, {"disputes_1": d.disputes_question(c["text"])})["disputes_1"].noul)
    if kind == "impression":
        answers = decider.ask("impressions.check", {"user_messages": c["messages"]},
                              {"supported": d.impression_supported_question(c["text"]),
                               "label": d.impression_label_question(c["text"])})
        return bool(answers["supported"].noul and not answers["label"].noul)
    if kind == "memory":
        q = d.choice({"task": d.RELATE_TASK, "existing_note": c["existing"]}, d.RELATIONS)
        return decider.ask("memory.relate", {"new_statement": c["new"]}, {"rel_1": q})["rel_1"].choice
    llm = LLM(backend, conn)
    if kind == "route":
        p = judgement.plan(llm, Turn(c["text"]), c.get("recent", []), set(TOOLS))
        if p.failed:
            raise ValueError("路由无效")
        if p.lookup is not None:
            return "lookup" if c.get("topic", "") in p.lookup else f"查错对象 {p.lookup}"
        return "self" if p.about_alf else "public" if "search" in p.rules else "other"
    if kind == "sharing":
        topic = judgement.sharing_topic(llm, c["text"])
        if topic == "":
            raise ValueError("归属判断失败")
        return topic is not None
    if kind == "evidence":
        return judgement.evidence(llm, c["text"], c["words"], mode="sharing").accepted
    if kind == "self":
        return judgement.self_quote(llm, c["user"], c["text"], tool=True) is not None
    raise ValueError("未知评测任务")


def main():
    config.load_dotenv()
    backend = judge_backend(config.settings())
    if not backend:
        raise SystemExit("需要配置判断模型")
    print("model", backend.model)
    def one(case):
        kind, data, expected = case
        with closing(db.connect(":memory:")) as conn:
            try:
                got = evaluate(backend, conn, kind, data)
                if conn.execute("SELECT COUNT(*) FROM model_calls WHERE ok=0").fetchone()[0]:
                    got = "请求失败"
            except (d.DecisionError, ValueError) as exc:
                got = str(exc)
            return kind, expected, got, data.get("text", data.get("said", data.get("new")))
    totals, passed = Counter(), Counter()
    with ThreadPoolExecutor(max_workers=3) as pool:
        for kind, expected, got, example in pool.map(one, cases()):
            totals[kind] += 1
            if got == expected:
                passed[kind] += 1
            else:
                print("miss", kind, example, "expected", expected, "got", got, flush=True)
    for kind, n in totals.items():
        print(f"{kind} {passed[kind]}/{n}")
    return int(totals != passed)


if __name__ == "__main__":
    raise SystemExit(main())
