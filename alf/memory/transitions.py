"""从事实版本链还原有原话支持的变化。旧版本仍可审核，但不能自动视为曾经的事实。"""
from __future__ import annotations

import re
import sqlite3

from alf.storage.fts import COMMON
from alf.text import same_wording, squash, tokens
from .store import FEEDBACK, HOME, LOCATION, MOMENT, Fact, not_yet, restates, same_place

_PAST = re.compile(r"以前|之前|曾经|过去|原来|从前|当时|那会|最早|历史|变过|变化|进步|搬家|搬来|搬到|搬过|哪里搬|哪儿搬|当年")
_RESIDENCE = re.compile(r"住|搬|定居|居住|家在|城市")
_UNCERTAIN = re.compile(
    r"记错|搞错|弄错|说错|写错|打错|听错|改错|纠正|更正|不对|有误|错了|从没|从来没|没住|没搬|没变|不是|"
    r"并非|一直住|从来不|没在|根本不|还没|不曾|想要搬|假如|如果|假设|要是|是否|比如|例如|[?？]"
)
_MOVE = re.compile(r"搬(?:家)?(?:到|去|来|回|进|过来|走)|迁居|移居|定居|改住|现在(?:常)?住|如今住")
_CHANGED = re.compile(r"现在|如今|已经|改成|变成|换成|改为|换了|变了|涨到|降到|升到|提高到|加到|提升到|不再|以前.+现在")
_PLACE_PREFIX = re.compile(r".*(?:住在|常住|搬到|搬去|搬来|搬回|定居在?|移居|人在|现居|住处[:：])")
_NUMBER = re.compile(r"\d+(?:\.\d+)?")


def _city(text: str) -> str:
    return squash(_PLACE_PREFIX.sub("", text).rstrip("。！了啊呢啦"))


def _changed(old: Fact, new: Fact, said: str) -> bool:
    """同一条版本链也可能只是在更正录入错误。单凭数据库写入时间不能推断发生了变化。"""
    if (not said or _UNCERTAIN.search(said) or not_yet(said, new.recorded_at)
            or old.category != new.category or old.category in (MOMENT, FEEDBACK)
            or old.needs_confirmation or new.needs_confirmation or old.expires_at or new.expires_at
            or same_wording(old.text, new.text) or restates(old.text, new.text)):
        return False
    if new.category == LOCATION and new.slot == HOME:
        city = _city(new.text)
        return bool(_MOVE.search(said) and city and city in squash(said)
                    and not same_place(old.text, new.text) and _city(old.text) != city)
    if not _CHANGED.search(said):
        return False
    # 数字变化必须能对上具体项目与数值，不能把同主题的另一项训练当成进步。
    if old.topic or new.topic:
        if not (same_wording(old.topic, new.topic) and same_wording(old.slot, new.slot)):
            return False
        if not set(tokens(new.slot)) & set(tokens(said)):
            return False
    numbers = set(_NUMBER.findall(new.text))
    if numbers and not numbers.issubset(_NUMBER.findall(said)):
        return False
    return bool((set(tokens(new.text)) & set(tokens(said))) - COMMON - {"目前", "喜欢"})


def past_facts(conn: sqlite3.Connection, query: str, limit: int = 3) -> list[tuple[Fact, Fact]]:
    """按需提供「曾经、当前」两端。纠错、遗忘、过期或来历不明的链不往回猜。"""
    q = squash(query)
    if not q or limit <= 0:
        return []
    asking = bool(_PAST.search(query))
    terms = {t for t in tokens(query) if len(t) > 1 and not t.isdigit()} - COMMON - {"历史", "曾经", "原来"}
    # 平时只检查是否提到旧居，避免每次聊天都读取所有主题的历史及对应原话。
    # 只沿仍在使用的事实往前找，旧库无须重写或把私聊重放给模型。
    rows = conn.execute(
        "WITH RECURSIVE chain(id) AS ("
        " SELECT f.id FROM facts f WHERE f.valid_to IS NULL AND (? OR f.category=?)"
        " AND EXISTS (SELECT 1 FROM facts p WHERE p.superseded_by=f.id)"
        " UNION ALL SELECT p.id FROM facts p JOIN chain c ON p.superseded_by=c.id AND p.id<c.id"
        ") SELECT f.*, e.text AS said FROM chain c JOIN facts f ON f.id=c.id"
        " LEFT JOIN episodes e ON e.id=f.source_episode AND e.role='user' AND e.kind='chat'"
        " ORDER BY f.id DESC", (asking, LOCATION)
    )
    # 新版本始终用新 id 插入。倒序走一遍，只有能一路追到现值的记录才往前传。
    versions: dict[int, tuple[Fact, str, Fact]] = {}
    out = []
    for row in rows:
        old = Fact.from_row(row)
        if not old.superseded_by:
            if old.valid_to is None:
                versions[old.id] = old, row["said"] or "", old
            continue
        if old.superseded_by not in versions:
            continue
        new, said, current = versions[old.superseded_by]
        if not _changed(old, new, said):
            continue
        versions[old.id] = old, row["said"] or "", current
        if same_wording(old.text, current.text):
            continue
        if current.category == LOCATION and current.slot == HOME:
            city = _city(old.text)
            relevant = (asking and _RESIDENCE.search(query)) or (len(city) >= 2 and city in q)
        else:
            description = " ".join(filter(None, (old.topic, old.slot, old.text, current.text)))
            relevant = asking and not terms.isdisjoint(tokens(description))
        if relevant:
            out.append((old, current))
            if len(out) >= limit:
                break
    return out
