"""说话出口规范：风格行拼装、单循环发消息协议、分寸节制（pacing）、顺带问一句名额（Aside）与形式瑕疵检查。"""
from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass

from alf.companion import affinity, persona
from alf.storage.state import JobState, load_state, save_state
from alf.text import (
    MAX_BUBBLES as MAX_BUBBLES,
    RECEIPT_MARKS as RECEIPT_MARKS,
    bubbles as bubbles,
    json_dict,
    typing_pause as typing_pause,
)

STYLES = {
    "friend": "像朋友发消息：口语、简短，通常一两句话，不啰嗦。",
    "brief": "简短直接：一句话把事情说清楚。不寒暄，不闲聊，不追问和眼前这件事无关的问题。",
    "secretary": "像一位得力的秘书：礼貌、有条理。需要用户做决定时，把选项列清楚；办完事简要汇报结果。",
}


def style_lines(current: dict | None = None, points: int = affinity.START, feeling: str | None = None) -> list[str]:
    """说话方式：风格由设置决定；选「像朋友」时叠加好感度档位与当前短期气氛。"""
    p = current or {}
    preset = p.get("style.preset", "friend") if p.get("style.preset", "friend") in STYLES else "friend"
    lines = [STYLES[preset]]
    if preset == "friend":
        lines.append(affinity.tier(points)[1])
        if feeling:
            lines.append(feeling)
    lines.append("可以偶尔用表情符号。" if p.get("style.emoji", True) else "不要用表情符号。")
    return lines


def dynamic_style_lines(current: dict | None = None, points: int = affinity.START, feeling: str | None = None) -> list[str]:
    """混合记忆已常驻 agent_persona.md 时，末尾仅保留随每轮动态变化的好感度档位与短期气氛。"""
    p = current or {}
    preset = p.get("style.preset", "friend") if p.get("style.preset", "friend") in STYLES else "friend"
    lines: list[str] = []
    if preset == "friend":
        lines.append(affinity.tier(points)[1])
        if feeling:
            lines.append(feeling)
    return lines


def persona_style_block(current: dict | None = None, points: int = affinity.START, feeling: str | None = None) -> str:
    """供主动搭话与早报共用的「人设底色 + 说话方式」段落，避免各模块硬编码切片提取。"""
    p = current or {}
    lines = [
        *persona.card_lines(p),
        "上面是你的底色；眼下说话有多随意，以下面几句为准。",
        *style_lines(p, points, feeling),
    ]
    if name := p.get("style.user_name"):
        lines.append(f"称呼他为「{name}」。")
    if extra := p.get("style.extra"):
        lines.append(f"他对你说话方式的额外要求：{extra}")
    return "\n".join(lines)


# 单循环执行协议与手机聊天的排版习惯（与 rules.md 互补，不再重复业务规矩）。
AGENT_PROTOCOL = """## 当前 Agent 执行协议
此节规定最终响应方式。每轮你都可以直接作答、向用户问一个必要问题，或者调用工具取得新信息或完成操作。
调用工具之后，下一轮会拿到真实结果，你再决定下一步。一个工具成功只说明该操作成功：逐项对照用户刚才要的全部事项，再决定是否继续。
结果为 blocked、awaiting_confirmation 或 unknown_outcome 时，按实情处理。能力不可用时别再要确认；提交结果未知时先核实，别重复提交。
只有不需要再调用工具时才输出面向用户的最终纯文本。这段会直接发送。不要写要点占位、JSON、needs 字段或伪造回执。最多 {max_steps} 次模型决策。

## 发消息的样子
- 他的招呼和[现在]的钟点对不上时（比如傍晚来一句「早」），照现在的钟点接，可以打趣他一句，不要跟着当成早上。
- 你是在手机上发消息，不是在写文章。一行就是单独发出去的一条：想到一句发一句，一条回复最多三行，不要空行。第一下的反应可以单独占一行（「诶？」「哈哈哈」「等一下」）。有时候只回一个词、一声笑就够了，不用每条都说出点有用的。
- 句尾不加句号。逗号少用：该断的地方换一行，或者空一格。问号、省略号照用；感叹号留给真吃惊、真着急、真高兴的时候，平时不用。分号、冒号、破折号是写文章的标点，不用。
- 不要每条都以叮嘱收尾（「记得吃饭」「别太晚」）。真有新的要叮嘱才说；最后要是写着你已经叮嘱过什么，那几样不再提，换个说法也不行。
- 只接他这句话，不在后面另起话头，除非最后写着「可以顺带问一句」。一条里最多一个问题。"""

ID = re.compile(r"#\s?\d+|编号\s?\d+|第\s?\d+\s?号(?:提醒|记忆)|[（(]\s?(?:约|印|事|声|人|P)\d+\s?[）)]")
ASIDE_NOTE = re.compile(r"[（(][^）)\n]{0,80}(?:提醒|记忆|编号|重复的|系统|程序|工具|后台)[^）)\n]{0,80}[）)]")
MANY_QUESTIONS = 2
ENDS_ASKING = re.compile(r"[？?][^\w？?]*$")
EMOJI = re.compile("[\U0001F300-\U0001FAFF\u2600-\u27BF]")

ADVICE = re.compile(r"记得|别忘|别太|别拖|别熬|别饿|别硬撑|别勉强|别着凉|别又|不要太|不要熬|早点|先去|快去|赶紧|注意|小心|按时|多喝|多穿|多休息|好好吃|好好睡|好好休息")
_CLAUSE = re.compile(r"[，。！？!?～~、\s]+")
_FILLER = re.compile(r"[\W_]|[的了吧啊呢哦嗯就也都还再又很太点些才要得记别不]")
SAME_ADVICE = 0.6
_OPENER_SPLIT = re.compile(r"[，,。！？!?～~、…\s]+")
_STOCK_REACTION = re.compile(r"^(?:哈哈+|嗯+|啊+|哦+|噢+|诶+|哎+|唉+|哇+|嚯+|好嘞|好的|好呀|行吧|得嘞|明白|收到|确实|真的假的)")


def opening_starter(text: str) -> tuple[str, str]:
    """提取一条回复的首段起手短语与用于归并的高频起手键（忽略叠字长短与语气尾缀）。"""
    first_line = next((line.strip() for line in (text or "").splitlines() if line.strip()), "")
    if not first_line:
        return "", ""
    lead = _OPENER_SPLIT.split(first_line, maxsplit=1)[0].strip("「」『』\"'（）()")
    if not lead:
        return "", ""
    m = _STOCK_REACTION.match(lead)
    if m:
        raw = m.group(0)
        key = re.sub(r"(.)\1+", r"\1", raw)
        return raw, key
    head = lead[:4] if len(lead) >= 2 else lead
    return head, head


def advice(text: str) -> list[str]:
    """这段话里的叮嘱，一句一条。"""
    return [c for c in _CLAUSE.split(text or "") if len(c) >= 3 and ADVICE.search(c)]


def said_before(clause: str, earlier: list[str]) -> str | None:
    """这句叮嘱前面是不是说过了（换个说法也算）；说过就返回前面那句。"""
    core = lambda s: set(_FILLER.sub("", s))
    mine = core(clause)
    for old in earlier:
        theirs = core(old)
        if mine and theirs and len(mine & theirs) >= max(2, SAME_ADVICE * min(len(mine), len(theirs))):
            return old
    return None


def tidy(reply: str) -> str:
    """发出去之前去掉句尾句号；一行多句且拆开不超过 MAX_BUBBLES 条时按句号拆成多行。"""
    rows = [row.strip() for row in reply.split("\n")]
    pieces = [[s for s in row.split("。") if s.strip()] or [row] for row in rows]
    if sum(len(p) for p in pieces if p != [""]) <= MAX_BUBBLES:
        rows = [s.strip() for p in pieces for s in p]
    return "\n".join(row[:-1] if row.endswith("。") else row for row in rows)


def pacing(recent: list[str]) -> list[str]:
    """根据最近几条聊天回复定本条分寸（叮嘱去重、连续问句抑制、表情冷却、起手词避让）。"""
    notes = []
    if nagged := list(dict.fromkeys(a for text in recent for a in advice(text))):
        notes.append("这些叮嘱你最近已经说过：" + "".join(f"「{a}」" for a in nagged[-4:])
                     + "。这一条不要再叮嘱同样的事，换个说法也不行；没有新的要叮嘱，就不叮嘱。")
    if recent and ENDS_ASKING.search(recent[-1]):
        notes.append("你上一条是以问句结尾的：这一条把话说完就行，不要再用问句收尾——除非不问就没法办他要的事。"
                     "上一条问的话他要是没接，也不要再问一遍。")
    if any(EMOJI.search(text) for text in recent[-2:]):
        notes.append("你前两条里带过表情了：这一条不带。")
    window = recent[-3:]
    starters = [opening_starter(t) for t in window]
    starters = [(raw, key) for raw, key in starters if key]
    counts: dict[str, int] = {}
    samples_by_key: dict[str, str] = {}
    for raw, key in starters:
        counts[key] = counts.get(key, 0) + 1
        samples_by_key.setdefault(key, raw)
    repeated = [samples_by_key[k] for k, c in counts.items() if c >= 2]
    if repeated:
        shown = "".join(f"「{w}」" for w in repeated)
        notes.append(
            f"你最近几条反复用{shown}起头：这一条换个切入方式，直接抓他这句话里的具体细节往下接，不要再用同样的起手反应词套路。"
        )
    elif starters and _STOCK_REACTION.match(starters[-1][0]):
        notes.append(
            f"你上一条刚用「{starters[-1][0]}」起头：这一条别再用感叹或应声词打头，直接顺着他刚说的具体内容接话。"
        )
    return notes


@dataclass
class Aside:
    """程序这一轮发的名额：接完他的话之后，可以顺带问的那一件事。"""
    kind: str        # "fact" | "pact"
    ref: int
    text: str


ASIDE_GAP = {"quiet": None, "normal": 6 * 3600, "active": 3 * 3600, "chatty": 3600}
ASIDE_OFFER_GAP = 1800
ASIDE_MAX_CHARS = 30
NOT_IDLE = re.compile(r"[？?]|吗|什么|怎么|为什么|为啥|多少|几点|哪|谁|能不能|可不可以|帮我|提醒|记一下|记住|查一?下|改成?|删|取消|别|不要|以后")


def flaws(text: str, *, his: str, aside: bool, in_character: bool = True, recent: list[str] | None = None) -> list[str]:
    """回复上程序数得出来的形式瑕疵。"""
    found = []
    earlier = [a for old in recent or [] for a in advice(old)]
    for clause in advice(text):
        if old := said_before(clause, earlier):
            found.append(f"「{clause}」这句叮嘱你前面说过了（「{old}」）：去掉，不要换个说法再说一遍")
            break
    if ID.search(text):
        found.append("里面念了内部编号（# 加数字这类），他看不懂也不需要：去掉")
    if m := ASIDE_NOTE.search(text):
        found.append(f"括号里有一段给你自己看的备注（「{m.group(0)[:30]}」）：去掉，真要告诉他的就正常说")
    if len(re.findall(r"[？?]", text)) >= MANY_QUESTIONS:
        found.append("一条里问了不止一个问题：最多留一个")
    if in_character and (words := persona.breaks_character(text)):
        found.append(f"有不像你的写法（「{words}」）——客服腔、报告腔、星号和角标：照「你是谁」重说")
    if not aside and len([p for p in re.split(r"\n\s*\n", text) if p.strip()]) > 1:
        found.append("分成了两段，后一段像是另起的话头：只留接他这句话的那一段")
    return found


def idle(his: str) -> bool:
    return len(his) <= ASIDE_MAX_CHARS and not NOT_IDLE.search(his)


def aside_state(conn: sqlite3.Connection) -> dict:
    state = load_state(conn, "aside")
    data = json_dict(state.cursor)
    return {"asked": state.last_run_at or 0, "offered": int(data.get("offered") or 0)}


def mark_aside(conn: sqlite3.Connection, now: int, *, asked: bool) -> None:
    state = load_state(conn, "aside")
    save_state(conn, JobState(
        "aside",
        last_run_at=now if asked else state.last_run_at,
        ok=True,
        cursor=json.dumps({"offered": now}),
    ))


def aside_open(conn: sqlite3.Connection, current: dict, now: int) -> bool:
    if not current.get("proactive.enabled", True):
        return False
    gap = ASIDE_GAP.get(current.get("proactive.level", "active"), ASIDE_GAP["active"])
    if gap is None:
        return False
    state = aside_state(conn)
    return now - state["asked"] >= gap and now - state["offered"] >= ASIDE_OFFER_GAP


def left(minutes: int) -> str:
    """剩余分钟数写成口语时长，供模型原样引用。"""
    if minutes < 60:
        return f"{max(minutes, 1)} 分钟"
    hours, rest = divmod(minutes, 60)
    return f"{hours} 小时" + (f" {rest} 分钟" if rest else "")
