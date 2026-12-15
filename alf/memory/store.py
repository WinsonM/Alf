"""Semantic memory: judged at write time, retrieved at read time.

Write: new statement -> similar current facts (same category + full-text match)
       -> Jev judges each pair (duplicate / updates / unrelated)
       -> code inserts, skips, or closes outdated facts (valid_to + superseded_by).
Read:  full-text candidates -> Jev picks the one that answers the question.

Three layers, all in the one `facts` table (2026-11-17):
- core    (topic IS NULL): who the user is, people, lasting preferences, how he wants Alf to behave.
                           Small, sent with every turn.
- topic   (topic set):     groups of detail that keep growing (training weights, a course, a trip).
                           Only a one-line index is always sent; a group is sent whole when it is relevant.
                           A keyword search cannot do this job: "健身记录" shares no word with "绳索下压 22.5kg".
- moment  (category):      dated things that happened. The latest few are sent; older ones come back when what he
                           says now touches them (a full-text match), or when they mattered a lot (`importance`).
                           `ours` marks things that happened between him and Alf rather than in his own life;
                           `feeling` keeps how he said it felt, in his words.
A fact with `expires_at` stops being current once that time passes ("11月20日有考试").

Open loops (2026-11-17, after Anima Brain's time-aware follow-up ranking): things that are not settled yet and are
worth asking about later - an upcoming dated event, a worry, a plan, a result he is waiting for. They are ordinary
facts with `follow_up` set (or with a date), ranked by how much they matter and how recently they came up.

The stored text is always the user's own words (with relative dates made
absolute): Jev chooses, code owns the string.
"""
from __future__ import annotations

import math
import re
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime

from alf.models.decide import NONE, RELATE_TASK, RELATIONS, Decider, DecisionError, choice, pick, same_note_question
from alf.storage import fts
from alf.text import chat_body, clean, same_wording as same_wording, squash, tokens

DETAIL_ALWAYS = 30
TOPIC_IN_CONTEXT = 40

SAME_NOTE_FLOOR = 0.3   # below this P(same note), a "correction" is refused as an overwrite of something else
# Replacing an old fact on the model's say-so needs more than a relation verdict. Measured 2026-11-16:
# both Jev and DeepSeek called "绳索后拉用20kg" an update of "绳索下拉…22.5kg" (different exercises), with
# P(same note) = 0.63, while clear-cut updates scored 0.84-0.95. Below this bar both facts are kept and
# the user is asked.
SUPERSEDE_FLOOR = 0.8
MOMENT = "moment"         # a dated thing that happened; never part of the always-loaded layer
FEEDBACK = "feedback"     # how the user wants Alf to talk or work; always loaded, shown under its own heading
CATEGORY_LABELS = {
    "relationship": "人际",
    "important_date": "日期",
    "health": "健康",
    "preference": "喜好",
    "location": "地点",
    "study_work": "学习工作",
    "contact": "联系方式",
    "other": "其他",
    FEEDBACK: "对 Alf 的要求",
    MOMENT: "经历",
}
TOPIC_CHARS = 12
# Open-loop ranking, simplified from Anima Brain's  I x (1 + A) x exp(-t / (14 + 30A)) + U  (Alf has no arousal value):
#   priority = importance x exp(-days_since_it_came_up / LOOP_FADE_DAYS) + 2 / (1 + days_until_the_event)
# An exam three days away, mentioned today, importance 8: 8.5.  A worry from ten days ago, importance 6: 3.7.
# The same worry after two months: 0.3, below LOOP_MIN - by then it has faded without anyone closing it.
LOOP_FADE_DAYS = 21
LOOP_MIN = 1.0
LOOP_QUIET = 20 * 3600    # it came up within this long: no need to raise it again today
LOOP_MAX_ASKS = 2         # Alf raised it this many times and he did not pick it up: stop
DEFAULT_IMPORTANCE = 5
_COMMON = fts.COMMON     # bigrams too common to mean that two sentences are about the same thing
_SHARED_QUERY = re.compile(
    r"(?:我们|咱们|我俩|咱俩|你和我|我和你|你我).{0,16}(?:共同经历|回忆|玩笑|梗|趣事|默契|故事|外号)"
    r"|(?:共同|专属)的?(?:回忆|经历|梗)"
)
_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_NEGATION = re.compile(r"[不没别未无非停]|^(?:no|not|never|dont|stop)$")
# How much of the shorter sentence's wording the two must share to be "the same matter" (same_matter), and how much of
# the old wording a rewording must keep (restates). Set by hand from the cases in tests/test_onevoice.py: one training
# move reworded with its English name added shares 0.83; two different moves on the same equipment and at the same
# weight ("上斜哑铃卧推 30kg" / "平板哑铃卧推 30kg") share 0.67 and must stay two notes.
SAME_MATTER = 0.8
RESTATED = 0.8
# 他常住的地方（2026-11-22，用户的要求：住在哪这种事她得自己记下，搬家了自己更新）。它只有一个现值，所以和
# "同一主题的同一项"一样办：新的直接换掉旧的，不问模型——问的话三次里有一次拿不准、两条都留着再来问他。
# 认法两条：模型在 slot 里填了「住处」；或者这句话本身就是在说住在哪、搬到哪。
HOME = "住处"
LOCATION = "location"
_LIVES = re.compile(r"住在|定居|常住|搬到|搬去|搬来|搬回|搬进")
_STAYS = re.compile(r"住在|人在|定居|常住|搬到|搬去|搬来|搬回|搬进")     # 以前记下、没标「住处」的那些：「人在悉尼」也算
# 说的是打算、或者去别处待一阵，不是"现在住在哪"：不当成住处的新值。宁可漏换一次，不能把住处换成一趟出差。
_NOT_SETTLED = re.compile(r"要搬|想搬|打算|准备|计划|考虑|可能|也许|下个?月|下周|明年|出差|旅行|旅游|度假|探亲|暂时|临时|这周|这几天|这两天|过几天|玩几天|待[一两几]")
_PLACE_FILLER = re.compile(r"现在|目前|已经|刚刚?|住在|人在|定居在?|常住在?|搬到|搬去|搬来|搬回|搬进|[我了的啦呢啊吧]")


_DATED = re.compile(r"(?:(\d{4})年)?(\d{1,2})月(?:(\d{1,2})[日号])?")
_YEAR = re.compile(r"(\d{4})年(?!\d{1,2}月)")


def not_yet(text: str, now: int) -> bool:
    """这句话说的是还没发生的事：有打算、出差这类字眼，或者写着一个还没到的日子。

    后一种是真实模型上试出来的（2026-11-22）：他说"我下个月要搬去墨尔本"，提取出来的是"2026年12月搬到墨尔本"——
    "要"字没了，光看字眼像是已经搬了。日子还没到，就还没搬。
    """
    if _NOT_SETTLED.search(text):
        return True
    today = datetime.fromtimestamp(now)
    for year, month, day in _DATED.findall(text):
        y, m = int(year) if year else today.year, int(month)
        if (y, m, int(day)) > (today.year, today.month, today.day) if day else (y, m) > (today.year, today.month):
            return True
    return any(int(year) > today.year for year in _YEAR.findall(text))


def is_home(text: str, now: int) -> bool:
    """这句话是不是在说他现在住在哪（不是打算搬，也不是去别处待一阵）。"""
    return bool(_LIVES.search(text)) and not not_yet(text, now)


def same_place(a: str, b: str) -> bool:
    """两句话说的是不是同一个地方：去掉"住在""搬到""现在"这些字之后剩下的地名一样。"""
    x, y = (squash(_PLACE_FILLER.sub("", t)) for t in (a, b))
    return bool(x) and x == y


def _importance(value) -> int | None:
    try:
        return max(1, min(10, int(value))) if value is not None else None
    except (TypeError, ValueError):
        return None


def loop_priority(f: Fact, now: int) -> float:
    """How pressing an open loop is right now. See the constants above for the formula and worked numbers."""
    came_up = f.touched_at or f.recorded_at
    score = (f.importance or DEFAULT_IMPORTANCE) * math.exp(-max(0, now - came_up) / 86400 / LOOP_FADE_DAYS)
    if f.expires_at is not None:
        score += 2 / (1 + max(0, f.expires_at - now) / 86400)
    return score


def was_said(quote: str | None, *spoken: str) -> bool:
    """Is `quote` really something he said? Compared with spacing, punctuation and case removed, so a model that
    tidies a comma still passes, but one that quotes words he never used does not."""
    q = squash(quote)
    return len(q) >= 2 and any(q in squash(text) for text in spoken)


def _numbers(text: str) -> list[str]:
    return sorted(_NUMBER.findall(text))


def same_matter(a: str, b: str) -> bool:
    """Two wordings of one thing: the same numbers, and most of the shorter one's words are in the other."""
    x, y = set(tokens(a)), set(tokens(b))
    return bool(x and y) and _numbers(a) == _numbers(b) and len(x & y) >= SAME_MATTER * min(len(x), len(y))


def restates(old: str, new: str) -> bool:
    """The new wording still says everything the old one did: no number changed, the old words are (nearly) all
    there, and nothing negating was added."""
    was, now = set(tokens(old)), set(tokens(new))
    if not was or _numbers(old) != _numbers(new) or len(was & now) < RESTATED * len(was):
        return False
    return not any(_NEGATION.search(t) for t in now - was)


@dataclass
class Fact:
    id: int
    category: str
    text: str
    recorded_at: int
    valid_to: int | None
    superseded_by: int | None
    source: str
    needs_confirmation: bool
    topic: str | None = None        # None = core layer
    slot: str | None = None         # which item of the topic this is the value of
    expires_at: int | None = None
    aftermath: str | None = None    # "open" once expired and not yet talked about; "done" after
    quote: str | None = None        # his own words this fact came from
    follow_up: bool = False         # an open loop: worth asking about later
    importance: int | None = None   # 1-10
    touched_at: int | None = None   # last time it came up in conversation
    asks: int = 0                   # times Alf raised it and he did not pick it up
    scope: str | None = None        # feedback only: where the rule applies. None = everywhere; chat | mail | proactive
    ours: bool = False              # moment only: it happened between him and Alf
    feeling: str | None = None      # moment only: how he said it felt, in his own words

    @classmethod
    def from_row(cls, r: sqlite3.Row) -> Fact:
        return cls(r["id"], r["category"], r["text"], r["recorded_at"], r["valid_to"],
                   r["superseded_by"], r["source"], bool(r["needs_confirmation"]),
                   r["topic"], r["slot"], r["expires_at"], r["aftermath"],
                   r["quote"], bool(r["follow_up"]), r["importance"], r["touched_at"], r["asks"], r["scope"],
                   bool(r["ours"]), r["feeling"])

    def recorded(self, tz) -> str:
        return f"{datetime.fromtimestamp(self.recorded_at, tz):%-m月%-d日}"


@dataclass
class WriteResult:
    fact: Fact
    status: str               # "added" | "updated" | "duplicate"
    superseded: list[Fact]
    maybe_same: list[Fact] = field(default_factory=list)   # kept alongside the new fact; the user should be asked


class Memory:
    def __init__(self, conn: sqlite3.Connection, decider: Decider, threshold: float):
        self.conn = conn
        self.decider = decider
        self.threshold = threshold

    def get(self, fact_id: int) -> Fact:
        return Fact.from_row(self.conn.execute("SELECT * FROM facts WHERE id = ?", (fact_id,)).fetchone())

    def current(self, category: str | None = None, limit: int = 100) -> list[Fact]:
        rows = self.conn.execute(
            "SELECT * FROM facts WHERE valid_to IS NULL AND (? IS NULL OR category = ?)"
            " ORDER BY recorded_at DESC, id DESC LIMIT ?", (category, category, limit))
        return [Fact.from_row(r) for r in rows]

    # --- layers -------------------------------------------------------------------

    def core(self, limit: int = 100) -> list[Fact]:
        """The always-loaded layer: current facts that belong to no topic and are not moments."""
        rows = self.conn.execute(
            "SELECT * FROM facts WHERE valid_to IS NULL AND topic IS NULL AND category != ?"
            " ORDER BY recorded_at DESC, id DESC LIMIT ?", (MOMENT, limit))
        return [Fact.from_row(r) for r in rows]

    def topics(self) -> list[tuple[str, int, int]]:
        """(topic, number of current facts, last recorded) - most recently touched first."""
        rows = self.conn.execute(
            "SELECT topic, COUNT(*) AS n, MAX(recorded_at) AS last FROM facts"
            " WHERE valid_to IS NULL AND topic IS NOT NULL AND category != ? GROUP BY topic ORDER BY last DESC, topic", (MOMENT,))
        return [(r["topic"], r["n"], r["last"]) for r in rows]

    def in_topic(self, topic: str, limit: int = 60) -> list[Fact]:
        rows = self.conn.execute(
            "SELECT * FROM facts WHERE valid_to IS NULL AND topic = ? AND category != ?"
            " ORDER BY recorded_at DESC, id DESC LIMIT ?", (self.topic_name(topic), MOMENT, limit))
        return [Fact.from_row(r) for r in rows]

    def topic_name(self, topic: str) -> str:
        """Reuse an existing topic's spelling ("健身" for " 健身 " or "健 身") so one topic does not split into two."""
        name = clean(topic, TOPIC_CHARS)
        return next((t for t, _, _ in self.topics() if same_wording(t, name)), name)

    def moments(self, limit: int = 5, since: int = 0, *, ours: bool | None = None) -> list[Fact]:
        rows = self.conn.execute(
            "SELECT * FROM facts WHERE valid_to IS NULL AND category = ? AND recorded_at >= ?"
            " AND (? IS NULL OR ours = ?) ORDER BY recorded_at DESC, id DESC LIMIT ?", (MOMENT, since, ours, ours, limit))
        return [Fact.from_row(r) for r in rows]

    def shared_for_query(self, query: str, limit: int = 3) -> list[Fact]:
        """问「我们以前有什么梗」时，原话和记忆正文可能一个词也对不上。"""
        return self.moments(ours=True, limit=limit) if _SHARED_QUERY.search(query) else []

    def shared_quotes(self, facts: list[Fact]) -> dict[int, str]:
        ids = [f.id for f in facts if f.ours and f.valid_to is None]
        if not ids:
            return {}
        rows = self.conn.execute(
            "SELECT x.fact_id, x.alf_quote FROM shared_exchanges x JOIN facts f ON f.id=x.fact_id"
            f" WHERE f.valid_to IS NULL AND x.fact_id IN ({','.join('?' for _ in ids)})", ids)
        return {row["fact_id"]: row["alf_quote"] for row in rows}

    def _save_exchange(self, fact_id: int, episode: int, quote: str, alf_quote: str) -> None:
        """只保留可逐字核验的对话配对。不能拿其他渠道、后来发的消息或回执作证。"""
        replies = self.conn.execute(
            "SELECT a.id, a.text, u.text AS reaction FROM episodes u JOIN episodes a"
            " ON a.id < u.id AND a.session_id=u.session_id AND a.channel IS u.channel"
            " WHERE u.id=? AND u.role='user' AND u.kind='chat' AND a.role='alf' AND a.kind='chat'"
            " AND a.created_at BETWEEN u.created_at-86400 AND u.created_at ORDER BY a.id DESC",
            (episode,))
        phrase = clean(alf_quote, 80)
        for row in replies:
            body = chat_body(row["text"])
            if not body:
                continue  # 后台可能单独补发回执，跳过它，仍只核对紧邻的上一条聊天。
            if len(squash(phrase)) >= 2 and quote in clean(row["reaction"]) and phrase in clean(body):
                self.conn.execute("INSERT INTO shared_exchanges(fact_id, alf_episode, alf_quote) VALUES (?, ?, ?)",
                                  (fact_id, row["id"], phrase))
            break

    def moments_recalled(self, text: str, skip: set[int], limit: int = 3) -> list[Fact]:
        """Older moments that what he just said touches on: "蓝山" brings back the hike from two months ago.
        Plain full-text match, best first; `skip` holds the ones already shown."""
        asked = {t for t in tokens(text) if len(t) > 1 and not t.isdigit() and t not in _COMMON}
        out = []
        hits = self.search(text, limit=limit + len(skip) + 8, category=MOMENT) if asked else []
        quotes = self.shared_quotes(hits)
        for f in hits:
            words = [f.text, f.quote, quotes.get(f.id)] if f.ours else [f.text]
            shared = asked & set(tokens(" ".join(filter(None, words))))
            # Any shared bigram is a match for the index, and "考试" alone would drag in every exam he ever sat.
            # So: two shared words, or one that hardly occurs anywhere else in memory (a place, a name).
            if f.id not in skip and (len(shared) >= 2 or any(self._rare(t) for t in shared)):
                out.append(f)
        if len(out) < limit:
            seen = skip | {f.id for f in out}
            out.extend(f for f in self.shared_for_query(text, limit + len(skip)) if f.id not in seen)
        return out[:limit]

    def _rare(self, token: str) -> bool:
        return self.conn.execute("SELECT COUNT(*) FROM facts_fts WHERE facts_fts MATCH ?", (f'"{token}"',)).fetchone()[0] <= 2

    def moments_that_mattered(self, before: int, limit: int = 2, floor: int = 8) -> list[Fact]:
        """Moments from before `before` that were a big deal (importance >= floor), newest first. A friend does not
        forget the day you graduated just because it was more than a month ago."""
        rows = self.conn.execute(
            "SELECT * FROM facts WHERE valid_to IS NULL AND category = ? AND recorded_at < ? AND importance >= ?"
            " ORDER BY recorded_at DESC, id DESC LIMIT ?", (MOMENT, before, floor, limit))
        return [Fact.from_row(r) for r in rows]

    def expire(self, now: int) -> int:
        """Close facts whose date has passed. They are kept, and flagged so Alf can ask how it went."""
        due_ids = [
            r["id"]
            for r in self.conn.execute(
                "SELECT id FROM facts WHERE valid_to IS NULL AND expires_at IS NOT NULL AND expires_at <= ?",
                (now,),
            )
        ]
        if not due_ids:
            return 0
        with self.conn:
            cur = self.conn.execute(
                "UPDATE facts SET valid_to = expires_at, aftermath = 'open'"
                " WHERE valid_to IS NULL AND expires_at IS NOT NULL AND expires_at <= ?",
                (now,),
            )
            fts.unindex(self.conn, "facts_fts", due_ids)
        return cur.rowcount

    def just_past(self, now: int, days: int = 3) -> list[Fact]:
        """Dated facts that ended in the last few days and have not been talked about since."""
        rows = self.conn.execute(
            "SELECT * FROM facts WHERE aftermath = 'open' AND valid_to >= ? ORDER BY valid_to, id", (now - days * 86400,))
        return [Fact.from_row(r) for r in rows]

    def settle(self, fact_id: int) -> None:
        """He told how it went (or it no longer needs asking about): the loop is closed."""
        with self.conn:
            self.conn.execute("UPDATE facts SET aftermath = 'done' WHERE id = ? AND aftermath = 'open'", (fact_id,))
            self.conn.execute("UPDATE facts SET follow_up = 0 WHERE id = ?", (fact_id,))

    # --- open loops ---------------------------------------------------------------

    def open_loops(self, now: int, limit: int = 4, quiet: bool = True) -> list[tuple[Fact, float]] | list[Fact]:
        """Unsettled things worth bringing up now, most pressing first, with their priority.
        With quiet=False: the ones that already came up today as well (to notice if he returns to them), as bare facts."""
        rows = self.conn.execute(
            "SELECT * FROM facts WHERE valid_to IS NULL AND category != ? AND (follow_up = 1 OR expires_at IS NOT NULL)", (MOMENT,))
        ranked = []
        for f in map(Fact.from_row, rows):
            # Asked twice without an answer, or already came up today: not something to raise now. With quiet=False
            # these are kept, because he may still answer - and that has to be noticed.
            if quiet and (f.asks >= LOOP_MAX_ASKS or (f.touched_at is not None and now - f.touched_at < LOOP_QUIET)):
                continue
            score = loop_priority(f, now)
            if score >= LOOP_MIN:
                ranked.append((f, round(score, 2)))
        ranked = sorted(ranked, key=lambda pair: (-pair[1], pair[0].id))[:limit]
        return ranked if quiet else [f for f, _ in ranked]

    def touch(self, fact_id: int, now: int, *, by_user: bool) -> None:
        """This came up in conversation. If he talked about it, the count of unanswered asks starts over;
        if only Alf raised it, that is one more ask he did not pick up."""
        with self.conn:
            self.conn.execute("UPDATE facts SET touched_at = ?, asks = CASE WHEN ? THEN 0 ELSE asks + 1 END WHERE id = ?",
                              (now, by_user, fact_id))

    def retag(self, fact_id: int, *, topic: str | None, slot: str | None, expires_at: int | None,
              category: str | None = None) -> None:
        """Change how a fact is filed, not what it says (used when tidying facts stored before there were layers)."""
        topic = self.topic_name(topic) if topic else None
        with self.conn:
            self.conn.execute("UPDATE facts SET topic = ?, slot = ?, expires_at = ?, category = COALESCE(?, category) WHERE id = ?",
                              (topic, slot if topic else None, expires_at, category, fact_id))
            self._index(fact_id)

    def _index(self, fact_id: int) -> None:
        """Index the topic and slot with the text, so a search for "健身" finds the facts filed under it."""
        r = self.conn.execute(
            "SELECT f.topic, f.slot, f.text, CASE WHEN f.ours THEN f.quote END, x.alf_quote"
            " FROM facts f LEFT JOIN shared_exchanges x ON f.id=x.fact_id WHERE f.id=?", (fact_id,)).fetchone()
        fts.reindex(self.conn, "facts_fts", fact_id, " ".join(filter(None, r)))

    def history(self, limit: int = 200) -> list[Fact]:
        rows = self.conn.execute("SELECT * FROM facts ORDER BY id DESC LIMIT ?", (limit,))
        return [Fact.from_row(r) for r in rows]

    def search(self, text: str, limit: int = 8, category: str | None = None) -> list[Fact]:
        q = fts.query(text)
        if not q:
            return []
        rows = self.conn.execute(
            "SELECT f.* FROM facts_fts JOIN facts f ON f.id = facts_fts.rowid"
            " WHERE facts_fts MATCH ? AND f.valid_to IS NULL AND (? IS NULL OR f.category = ?) ORDER BY bm25(facts_fts) LIMIT ?",
            (q, category, category, limit))
        return [Fact.from_row(r) for r in rows]

    def write(self, text: str, category: str, *, now: int, source: str = "text",
              attachment_id: str | None = None, episode_id: int | None = None,
              confidence: float | None = None, needs_confirmation: bool = False,
              topic: str | None = None, slot: str | None = None, expires_at: int | None = None,
              quote: str | None = None, follow_up: bool = False, importance: int | None = None,
              scope: str | None = None, ours: bool = False, feeling: str | None = None, alf_quote: str | None = None,
              settled: frozenset[int] = frozenset()) -> WriteResult:
        """`settled`: facts written a moment ago, in the conversation itself, with all of its context. A write that
        would replace or repeat one of them (the background pass looking at the same sentence again) leaves it alone."""
        ours = category == MOMENT and ours is True
        if ours and episode_id is not None and quote:
            # 工具、后台抽取和晚间归纳可以用不同措辞描述同一段互动。
            existing = self.conn.execute(
                "SELECT * FROM facts WHERE source_episode=? AND category=? AND ours=1", (episode_id, MOMENT))
            for row in existing:
                if same_wording(row["quote"], quote) or same_matter(row["text"], text):
                    return WriteResult(Fact.from_row(row), "duplicate", [])
        topic = self.topic_name(topic) if topic and str(topic).strip() else None
        slot = " ".join(str(slot).split()) or None if slot else None
        homes: list[Fact] = []      # 这一条要换掉的旧住处
        kept: set[int] = set()      # 现在的住处里，这一条碰不得的（它说的是打算、出差，不是搬了）
        if not topic:
            # 没有主题的事只认一个槽位：他常住的地方。模型标了、或者这句话本身就是在说住在哪，都算；说的是打算和出差就不算。
            home = category == LOCATION and not not_yet(text, now) and (bool(slot and same_wording(slot, HOME)) or is_home(text, now))
            slot = HOME if home else None
            lives = [f for f in self.current(LOCATION, limit=200) if f.topic is None
                     and (f.slot == HOME or (f.slot is None and _STAYS.search(f.text) and not _NOT_SETTLED.search(f.text)))] \
                if category == LOCATION else []
            if home:
                homes = lives
                # 还是那个地方，只是换了个说法：不动。带着日期的旧话（"12月搬到墨尔本"）不拿来比——那是当时的打算，
                # 现在他说搬了，就该换。
                if same := next((f for f in homes if (f.slot == HOME or not _DATED.search(f.text)) and same_place(f.text, text)), None):
                    return WriteResult(same, "duplicate", [])
            else:
                kept = {f.id for f in lives}                      # 一句"下个月要搬"不该由模型判成"住处变了"
        group = self.in_topic(topic, limit=200) if topic else []
        # Same topic, same slot: this is the new value of that item. No model is asked - the 2026-11-16 failures
        # ("绳索后拉 20kg" judged an update of "绳索下拉 22.5kg") came from guessing which note a number belongs to.
        keyed = next((f for f in group if slot and f.slot and same_wording(f.slot, slot)), None) if topic else (homes[0] if homes else None)
        by_id = {f.id: f for f in (group[:5] if topic else self.current(category, limit=5)) + self.search(text, limit=5)}
        # Same topic, different slot: a different item by construction, never a candidate for replacement.
        candidates = [f for f in by_id.values()
                      if f.ours == ours and not (keyed and f.id == keyed.id) and f.id not in {h.id for h in homes} | kept
                      and not (slot and f.topic == topic and f.slot and not same_wording(f.slot, slot))][:6]
        if same := next((f for f in [*([keyed] if keyed else []), *candidates] if same_wording(f.text, text)), None):
            return WriteResult(same, "duplicate", [])     # word-for-word the same: no need to ask a model
        if keyed and keyed.id in settled:
            return WriteResult(keyed, "duplicate", [])    # this item got its value this very turn
        duplicate, outdated, maybe_same = None, ([keyed] if keyed else []) + [f for f in homes if keyed and f.id != keyed.id], []
        if candidates:
            # One question per candidate, each carrying only its own note (keeps state small and relevant).
            questions = {f"rel_{f.id}": choice({"task": RELATE_TASK, "existing_note": f.text}, RELATIONS)
                         for f in candidates}
            answers = self.decider.ask("memory.relate", {"new_statement": text}, questions)
            for f in candidates:
                a = answers[f"rel_{f.id}"]
                if a.confidence < self.threshold:
                    continue
                if f.id in settled and a.choice in ("updates", "duplicate"):
                    return WriteResult(f, "duplicate", [])
                if a.choice == "updates":
                    # Closing an old fact is the one destructive thing a write can do, so it needs a second,
                    # stricter check. Unsure means: keep both, and let the caller ask the user.
                    (outdated if self._same_note_score(f.text, text) >= SUPERSEDE_FLOOR else maybe_same).append(f)
                elif a.choice == "duplicate" and duplicate is None:
                    duplicate = f
            if duplicate and not outdated:
                return WriteResult(duplicate, "duplicate", [])
        with self.conn:
            cur = self.conn.execute(
                "INSERT INTO facts(category, text, valid_from, recorded_at, source, source_attachment,"
                " source_episode, confidence, needs_confirmation, topic, slot, expires_at, quote, follow_up, importance, scope,"
                " ours, feeling) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (category, text, now, now, source, attachment_id, episode_id, confidence, needs_confirmation, topic, slot,
                 expires_at, quote, bool(follow_up) and category != MOMENT, _importance(importance),
                 scope if category == FEEDBACK else None, bool(ours) and category == MOMENT,
                 (" ".join(str(feeling).split())[:40] or None) if feeling and category == MOMENT else None))
            new_id = cur.lastrowid
            if ours and episode_id and quote and alf_quote:
                self._save_exchange(new_id, episode_id, quote, alf_quote)
            for f in outdated:
                self.conn.execute("UPDATE facts SET valid_to = ?, superseded_by = ? WHERE id = ?", (now, new_id, f.id))
            if outdated:
                fts.unindex(self.conn, "facts_fts", [f.id for f in outdated])
            self._index(new_id)
        return WriteResult(self.get(new_id), "updated" if outdated else "added", outdated, maybe_same)

    def _same_note_score(self, old_text: str, new_text: str) -> float:
        """P(new_text is a revision of old_text). Falls back to shared wording when no judge is available."""
        try:
            return self.decider.ask("memory.guard", {"existing_note": old_text, "proposed_text": new_text},
                                    {"same": same_note_question()})["same"].noul
        except DecisionError:
            return 1.0 if set(tokens(old_text)) & set(tokens(new_text)) else 0.0

    def recall(self, question: str) -> tuple[Fact | None, float]:
        candidates = self.search(question, limit=8)
        if not candidates:
            return None, 0.0
        a = self.decider.ask("memory.recall", {"question": question}, {
            "answer": pick("Which remembered note answers the user's question?",
                           {f"f{f.id}": f.text for f in candidates},
                           "None of these notes answers the question."),
        })["answer"]
        if a.choice == NONE or a.confidence < self.threshold:
            return None, a.confidence
        return next(f for f in candidates if f"f{f.id}" == a.choice), a.confidence

    def same_note(self, fact_id: int, text: str) -> bool | None:
        """Is `text` a revision of this fact (True), or a different fact that would overwrite it (False)?

        Returns None when there is no such current fact. If the decider is unavailable, falls back to
        whether the two share any wording at all: crude, but it still stops the worst overwrites.
        """
        old = self.conn.execute("SELECT text FROM facts WHERE id = ? AND valid_to IS NULL", (fact_id,)).fetchone()
        if not old:
            return None
        return self._same_note_score(old["text"], text) >= SAME_NOTE_FLOOR

    def revise(self, fact_id: int, text: str, *, now: int, source: str = "text",
               episode_id: int | None = None) -> tuple[Fact, Fact] | None:
        """The user corrected a fact: store the new wording and close the old one, linked to it."""
        old = self.conn.execute("SELECT * FROM facts WHERE id = ? AND valid_to IS NULL", (fact_id,)).fetchone()
        if not old:
            return None
        with self.conn:
            # The corrected wording stays filed where the old one was, and stays an open loop if it was one.
            cur = self.conn.execute(
                "INSERT INTO facts(category, text, valid_from, recorded_at, source, source_episode, topic, slot, expires_at,"
                " follow_up, importance, touched_at, asks, scope, ours, feeling) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (old["category"], text, now, now, source, episode_id, old["topic"], old["slot"], old["expires_at"],
                 old["follow_up"], old["importance"], old["touched_at"], old["asks"], old["scope"], old["ours"], old["feeling"]))
            self.conn.execute("UPDATE facts SET valid_to = ?, superseded_by = ? WHERE id = ?", (now, cur.lastrowid, fact_id))
            fts.unindex(self.conn, "facts_fts", fact_id)
            self._index(cur.lastrowid)
        return Fact.from_row(old), self.get(cur.lastrowid)

    def forget(self, fact_id: int, *, now: int) -> Fact | None:
        """Stop using a fact. It is closed, not deleted, so there is a record of what was once believed."""
        old = self.conn.execute("SELECT * FROM facts WHERE id = ? AND valid_to IS NULL", (fact_id,)).fetchone()
        if not old:
            return None
        with self.conn:
            self.conn.execute("UPDATE facts SET valid_to = ? WHERE id = ?", (now, fact_id))
            fts.unindex(self.conn, "facts_fts", fact_id)
        return Fact.from_row(old)

    def recorded_since(self, since: int) -> list[Fact]:
        """Current facts learned after `since`, oldest first (for the nightly digest)."""
        rows = self.conn.execute(
            "SELECT * FROM facts WHERE valid_to IS NULL AND recorded_at > ? ORDER BY id", (since,))
        return [Fact.from_row(r) for r in rows]

    def confirm(self, fact_id: int) -> None:
        with self.conn:
            self.conn.execute("UPDATE facts SET needs_confirmation = 0 WHERE id = ?", (fact_id,))
