"""对话编排主干：装配上下文、驱动单循环 Agent、核对出口回执与维护回复后记忆。"""
from __future__ import annotations

import logging
import re
import sqlite3
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from typing import Callable

from alf import prefs, prompts
from alf.agenda import apple
from alf.agenda.reminders import Reminders
from alf.companion import affinity, feedback, impressions, mood, pacts, persona
from alf.config import Settings
from alf.connectors import email_smtp
from alf.media import attachments as media
from alf.memory import compaction, embed, extract, lessons, skills_store
from alf.memory.store import LOOP_MAX_ASKS, LOOP_QUIET, MOMENT, Fact, Memory
from alf.models.decide import (
    Backend,
    Decider,
    DecisionError,
    annoyed_question,
    disputes_question,
    interesting_question,
    kept_question,
    raised_question,
    spoke_of_question,
)
from alf.models.llm import LLM, LLMBackend, LLMError
from alf.storage import db, timeline
from alf.text import clean as clean_text, strip_fake_receipts
from alf.tools import bind_availability, bind_handlers
from alf.tools.local_exec import ToolHooks
from alf.tools.mail import Outbox
from alf.tools.registry import ToolRegistry
from alf.tools.shared import DISPUTE_FLOOR, LOOP_FLOOR
from alf.types import Changes, Reply, Turn
from . import speak, style_review, verify
from .chat_context import LOOPS_IN_CONTEXT, ChatContext, history
from .offline import Agent
from .work_loop import MAX_STEPS as MAX_STEPS, WorkLoop

log = logging.getLogger("alf.chat")

ANNOYED_FLOOR = 0.6
KEPT_FLOOR = 0.72
DENIAL = re.compile(r"哪有|才不|才没|没有吧|别(?:这么|这样)?说我|谁说|瞎猜|乱(?:说|讲)|胡说|不对|我不是|我没|我真的不|不是(?:这|那)样|冤枉|你误会")


@dataclass(frozen=True)
class _PostTurnJob:
    turn: Turn
    reply_text: str
    now: datetime
    ts: int
    episode: int
    shown: int
    prefs_snapshot: dict
    receipts: list[str]
    trace: list[dict]
    loops: list[Fact]
    hidden: list[Fact]
    pacts_rows: list[dict]
    aside: speak.Aside | None
    rated: int | None
    on_reply: Callable[[Reply], None] | None


def base_prompt() -> str:
    """对话 Agent 固定的工具能力、业务规矩和执行协议前缀。"""
    return prompts.text("abilities") + "\n\n" + prompts.text("rules") + "\n\n" + speak.AGENT_PROTOCOL.format(max_steps=MAX_STEPS)


def system_prompt(current: dict | None = None, points: int = affinity.START, feeling: str | None = None) -> str:
    """固定主体在前，随设置与好感度变化的「你是谁」和「说话方式」放在末尾以最大化前缀缓存命中。"""
    p = current or {}
    lines = [
        "## 你是谁",
        *("- " + line for line in persona.card_lines(p)),
        "- 上面是你的底色。眼下说话有多随意、多亲近，以下面的「说话方式」为准。",
        "",
        "## 说话方式",
        *("- " + line for line in speak.style_lines(p, points, feeling)),
    ]
    if name := p.get("style.user_name"):
        lines.append(f"- 称呼用户为「{name}」。")
    if extra := p.get("style.extra"):
        lines.append(f"- 用户对你说话方式的额外要求（照做，但不能违背上面关于提醒和记忆的规则）：{extra}")
    return base_prompt() + "\n\n" + "\n".join(lines)


class ChatAgent:
    def __init__(
        self,
        conn: sqlite3.Connection,
        llm: LLM,
        decider: Decider,
        cfg: Settings,
        clock: Callable[[], datetime] | None = None,
        session_id: str | None = None,
        apple_api=apple,
        send_email: Callable[..., str] = email_smtp.send,
        hooks: ToolHooks | None = None,
        async_postprocess: bool = False,
    ):
        self.conn, self.llm, self.cfg, self.apple, self.send_email = conn, llm, cfg, apple_api, send_email
        self.hooks = hooks or ToolHooks()
        self.clock = clock or (lambda: datetime.now(cfg.tz))
        self.session_id = session_id or uuid.uuid4().hex[:8]
        self.memory = Memory(conn, decider, cfg.decision_threshold)
        self.reminders = Reminders(conn, cfg.tz)
        self.prefs = prefs.defaults(cfg)
        self.recent_history: list[str] = []
        self._rated: int | None = None
        self.tools = ToolRegistry(bind_handlers(self), self.hooks, bind_availability(self))
        self.async_postprocess = async_postprocess
        self._post_executor: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="alf-postprocess") if async_postprocess else None
        )
        self._worker_conn: sqlite3.Connection | None = None
        self._last_post_future: Future | None = None
        self._closed = False

    @property
    def outbox(self) -> Outbox:
        return Outbox(self.conn, self.cfg, self.memory.decider, self.send_email)

    def previous_reply(self, episode: int) -> str:
        return timeline.previous_reply(self.conn, episode)

    def embedder(self):
        return embed.default() if self.prefs.get("memory.semantic", True) else None

    def wait_postprocess(self, timeout: float | None = None) -> None:
        """等待当前队列中的后台后处理任务执行完毕。"""
        if self._post_executor is None or self._closed:
            return
        fut = self._post_executor.submit(lambda: None)
        fut.result(timeout=timeout)

    def shutdown(self, wait: bool = True) -> None:
        """优雅关闭后台后处理队列并在工作线程内释放独立 SQLite 连接。"""
        if self._post_executor is None or self._closed:
            return
        self._closed = True

        def _close_worker_conn() -> None:
            if self._worker_conn is not None:
                self._worker_conn.close()
                self._worker_conn = None

        try:
            self._post_executor.submit(_close_worker_conn)
        except RuntimeError:
            pass
        self._post_executor.shutdown(wait=wait)

    def handle(self, turn: Turn, on_reply: Callable[[Reply], None] | None = None) -> Reply:
        now = self.clock()
        ts = int(now.timestamp())
        self.prefs = prefs.load(self.conn, self.cfg)
        episode = timeline.log_turn(self.conn, self.session_id, "user", turn, ts)
        changes = Changes()
        self.memory.expire(ts)
        pacts.lapse(self.conn, ts)

        quoted = turn.reply_to.episode_id if turn.reply_to and turn.reply_to.mine else None
        rated = feedback.from_text(self.conn, turn.text, episode, ts, target=quoted)
        self._rated = rated[0] if rated else None
        if rated:
            mood.strain(self.conn, ts, turn.text) if rated[0] < 0 else mood.ease(self.conn, ts)
            lessons.note_rating(self.conn, rated[1], rated[0], turn.text, ts, episode)

        self._loops: list[Fact] = []
        self._hidden: list[Fact] = []
        self._pacts: list[sqlite3.Row] = []
        denied = self._take_back(turn, ts, episode, changes)
        self._aside: speak.Aside | None = None
        try:
            text = self._respond(turn, now, episode, changes, denied)
            default_hour = self.prefs["reminders.default_hour"]
            receipts = changes.lines if changes.exhausted else changes.shown(lambda r: verify.time_said(text, r, now, default_hour))
            if (blocker := changes.blocker) and not blocker.reported_in(text):
                receipts.append(blocker.message)
        except LLMError as e:
            log.warning("对话调用失败：%s", e)
            text = (
                f"我这边刚才卡了一下（{e}），不过下面这些已经办好了："
                if changes.done
                else f"我这会儿连不上脑子（{e}），等下再跟我说一遍？"
            )
            receipts = changes.lines

        reply = Reply("\n".join([text, *receipts]))
        shown = timeline.log_turn(self.conn, self.session_id, "alf", Turn(reply.text, channel=turn.channel), ts)
        if changes.drafts:
            with self.conn:
                self.conn.executemany("UPDATE email_drafts SET shown_episode = ? WHERE id = ?", [(shown, d) for d in changes.drafts])
        if on_reply:
            on_reply(reply)

        job = _PostTurnJob(
            turn=turn,
            reply_text=text,
            now=now,
            ts=ts,
            episode=episode,
            shown=shown,
            prefs_snapshot=dict(self.prefs),
            receipts=list(changes.lines),
            trace=list(changes.trace),
            loops=list(self._loops),
            hidden=list(self._hidden),
            pacts_rows=[dict(r) for r in self._pacts],
            aside=self._aside,
            rated=self._rated,
            on_reply=on_reply,
        )
        if self._post_executor is not None and not self._closed:
            self._last_post_future = self._post_executor.submit(self._run_postprocess_worker, job)
        else:
            self._run_postprocess(self.conn, self.llm, self.memory, job)
        return reply

    def _run_postprocess_worker(self, job: _PostTurnJob) -> None:
        try:
            if self._worker_conn is None:
                self._worker_conn = db.connect(self.cfg.db_path)
            conn = self._worker_conn
            worker_llm = LLM(self.llm.backend, conn, routes=self.llm.routes)
            worker_decider = Decider(self.memory.decider.backend, conn)
            worker_memory = Memory(conn, worker_decider, self.cfg.decision_threshold)
            self._run_postprocess(conn, worker_llm, worker_memory, job)
        except Exception:
            log.exception("后台回复后处理出错")

    def _run_postprocess(self, conn: sqlite3.Connection, llm: LLM, memory: Memory, job: _PostTurnJob) -> None:
        if job.prefs_snapshot.get("memory.auto"):
            try:
                recent_lines = history(conn, job.now, job.episode)
                if extra := extract.extract_from_turn(
                    conn, llm, memory, self.cfg, job.turn, job.now, job.episode,
                    job.receipts, recent_lines, job.prefs_snapshot["reminders.default_hour"],
                ):
                    note = Reply("\n".join(extra))
                    timeline.log_turn(conn, self.session_id, "alf", Turn(note.text, channel=job.turn.channel), job.ts)
                    if job.on_reply:
                        job.on_reply(note)
            except Exception:
                log.exception("回复后提取记忆出错")
            try:
                compaction.maybe_compact_today(conn, llm, job.now, self.cfg.db_path.parent, job.shown)
            except Exception:
                log.exception("回复后归档对话出错")
            if job.trace:
                try:
                    skills_store.distill(
                        conn, llm, self.cfg.db_path.parent, user_text=job.turn.text,
                        trace=job.trace, receipts=job.receipts, now=job.ts, episode_id=job.episode,
                    )
                except Exception:
                    log.exception("回复后提炼技能出错")
        self._afterthoughts(conn, memory, job)

    def _respond(self, turn: Turn, now: datetime, episode: int, changes: Changes, denied: list[str]) -> str:
        self.recent_history = history(self.conn, now, episode)[-6:]
        style_samples = style_review.examples(self.cfg.db_path.parent)
        self._aside = self._pick_aside(turn, now, episode)
        self._watch(now)

        outbox = self.outbox
        invoked = pacts.invoked_cues(self.conn, turn.text)
        context = ChatContext(
            self.conn, self.cfg, self.prefs, self.memory, self.reminders, outbox,
            turn, now, self.embedder, denied, self._rated, invoked, style_samples=style_samples,
        )
        scene = context.working(episode)
        recent_replies = context.recent_replies
        scene += self._aside_note(now)
        if blocker := outbox.confirmation_blocker(turn, now):
            changes.issues.append(blocker)
            scene += f"\n\n[当前发信状态] {blocker.status}：{blocker.message}"

        points = affinity.score(self.conn)
        tone = mood.tone(self.conn, int(now.timestamp()))
        messages = [
            {"role": "system", "content": system_prompt(self.prefs, points, tone)},
            {
                "role": "user",
                "content": scene if not turn.images else [
                    {"type": "text", "text": scene},
                    *({"type": "image_url", "image_url": {"url": media.data_url(image)}} for image in turn.images),
                ],
            },
        ]

        def clean_draft(draft: str) -> str:
            draft = strip_fake_receipts(draft)
            return draft if self.prefs.get("style.preset") == "secretary" else speak.tidy(draft)

        def inspect(draft: str, revised: bool) -> tuple[list[str], str | None]:
            return verify.check_reply(
                self.conn, self.memory.decider, draft, turn, now, changes,
                prefs=self.prefs, aside=self._aside is not None,
                recent_replies=recent_replies, revised=revised,
            )

        def review(draft: str) -> str | None:
            preferences = [*speak.style_lines(self.prefs, points, tone), self.prefs.get("style.extra", "")]
            return style_review.problem(
                self.llm, persona=persona.card_lines(self.prefs),
                preferences="\n".join(filter(None, preferences)),
                recent=self.recent_history, user=turn.text, draft=draft, samples=style_samples,
            )

        text = WorkLoop(self.llm, self.tools).run(
            messages, now, turn, episode, changes,
            clean=clean_draft, inspect=inspect,
            review=review if self.prefs.get("style.review") else None,
        )
        if not changes.exhausted and not changes.blocker and not any(line.startswith("🎭") for line in changes.lines):
            self._keep_own_word(turn, text, now, episode, changes)
        return text

    def _keep_own_word(self, turn: Turn, text: str, now: datetime, episode: int, changes: Changes) -> None:
        if "你" not in turn.text:
            return
        words = persona.new_taste(self.conn, text)
        if not words and persona.asked_taste(turn.text) and not persona.covered(self.conn, text):
            words = f"他问「{turn.text[:16]}」时我说：{text}"
        if words:
            words = clean_text(words, persona.NOTE_CHARS)
            persona.add_note(self.conn, words, episode, int(now.timestamp()))
            changes.note(f"🎭 记下了一句关于自己的话：{words}", show=False)

    def _pick_aside(self, turn: Turn, now: datetime, episode: int) -> speak.Aside | None:
        ts = int(now.timestamp())
        if not speak.aside_open(self.conn, self.prefs, ts) or not speak.idle(turn.text) or turn.images or turn.reply_to:
            return None
        if mood.current(self.conn, ts)[1] >= mood.FELT:
            return None
        last = self.conn.execute("SELECT kind, created_at FROM episodes WHERE id < ? AND role = 'alf' ORDER BY id DESC LIMIT 1", (episode,)).fetchone()
        if last is not None and last["kind"] != "chat" and ts - last["created_at"] < speak.ASIDE_OFFER_GAP:
            return None
        quiet = lambda f: f.asks >= LOOP_MAX_ASKS or (f.touched_at and ts - f.touched_at < LOOP_QUIET)
        if past := [f for f in self.memory.just_past(ts) if not quiet(f)]:
            return speak.Aside("fact", past[0].id, f"{past[0].text}（刚过去，可以问问怎么样）")
        due = [r for r in pacts.active(self.conn) if pacts.worth_raising(r, ts) and r["due_at"] is not None and r["due_at"] - ts < 2 * 86400]
        if due:
            return speak.Aside("pact", due[0]["id"], f"他答应过：{due[0]['text']}{pacts.due_note(due[0], now)}")
        if loops := self.memory.open_loops(ts, limit=1):
            return speak.Aside("fact", loops[0][0].id, f"{loops[0][0].text}（他挂在心上、还没了结的事）")
        rest = [r for r in pacts.active(self.conn) if pacts.worth_raising(r, ts)]
        return speak.Aside("pact", rest[0]["id"], f"他答应过：{rest[0]['text']}{pacts.due_note(rest[0], now)}") if rest else None

    def _aside_note(self, now: datetime) -> str:
        if self._aside is None:
            return ""
        speak.mark_aside(self.conn, int(now.timestamp()), asked=False)
        return (
            "\n\n（可以顺带问一句——接完他的话之后，一句就够：" + self._aside.text
            + "。他这句话要是在问问题、交代事情、或者正说着要紧的事，就不要问。）"
        )

    def _watch(self, now: datetime) -> None:
        ts = int(now.timestamp())
        watched = self.memory.just_past(ts) + self.memory.open_loops(ts, limit=LOOPS_IN_CONTEXT + 2, quiet=False)
        mine = self._aside.ref if self._aside and self._aside.kind == "fact" else None
        self._loops = [f for f in watched if f.id == mine]
        self._hidden = [f for f in watched if f.id != mine][:6]
        self._pacts = [r for r in pacts.active(self.conn) if r["who"] != "alf" and not (r["who"] == "both" and r["standing"])][:6]

    def _take_back(self, turn: Turn, ts: int, episode: int, changes: Changes) -> list[str]:
        views = impressions.current(self.conn, ts)
        if not views or not DENIAL.search(turn.text):
            return []
        try:
            a = self.memory.decider.ask(
                "chat.dispute",
                {"assistant_previous_message": self.previous_reply(episode), "user_latest_message": turn.text},
                {f"disputes_{r['id']}": disputes_question(r["text"]) for r in views},
            )
        except DecisionError:
            return []
        gone = [r for r in views if a[f"disputes_{r['id']}"].noul >= DISPUTE_FLOOR]
        for r in gone:
            impressions.withdraw(self.conn, r["id"], ts, turn.text)
            changes.note(f"📝 这个印象我收回了：{r['text']}")
        return [r["text"] for r in gone]

    def _afterthoughts(self, conn: sqlite3.Connection, memory: Memory, job: _PostTurnJob) -> None:
        turn, reply, now, episode, ts = job.turn, job.reply_text, job.now, job.episode, job.ts
        questions = {}
        if affinity.worth_asking(turn.text):
            questions.update(fun=interesting_question(), annoyed=annoyed_question())
        for f in job.loops:
            questions[f"spoke_{f.id}"], questions[f"raised_{f.id}"] = spoke_of_question(f.text), raised_question(f.text)
        for f in job.hidden:
            questions[f"spoke_{f.id}"] = spoke_of_question(f.text)
        for r in job.pacts_rows:
            questions[f"spoke_p{r['id']}"], questions[f"raised_p{r['id']}"] = spoke_of_question(r["text"]), raised_question(r["text"])
            if not r["standing"]:
                questions[f"kept_p{r['id']}"] = kept_question(r["text"])
        if not questions:
            return
        try:
            a = memory.decider.ask(
                "chat.afterthoughts",
                {
                    "assistant_previous_message": timeline.previous_reply(conn, episode),
                    "user_latest_message": turn.text,
                    "assistant_reply": reply[:600],
                },
                questions,
            )
            if "fun" in a:
                if a["fun"].noul >= affinity.INTEREST_FLOOR:
                    mood.cheer(conn, ts)
                before = affinity.tier(affinity.score(conn))[0]
                affinity.add(conn, turn.text, a["fun"].noul, episode, ts)
                after = affinity.tier(affinity.score(conn))[0]
                if after != before:
                    memory.write(
                        f"{now.month}月{now.day}日，和 {persona.name(job.prefs_snapshot)} 从「{before}」熟成了「{after}」",
                        MOMENT, now=ts, source="text", episode_id=episode, ours=True, importance=6,
                    )
                if a["annoyed"].noul >= ANNOYED_FLOOR and not job.rated:
                    mood.strain(conn, ts, turn.text)
                    log.info("他对 Alf 不太满意（把握 %.2f）：%s", a["annoyed"].noul, turn.text[:40])
            for f in job.loops + job.hidden:
                if a[f"spoke_{f.id}"].noul >= LOOP_FLOOR:
                    memory.settle(f.id) if f.aftermath == "open" else memory.touch(f.id, ts, by_user=True)
                elif f"raised_{f.id}" in a and a[f"raised_{f.id}"].noul >= LOOP_FLOOR:
                    memory.touch(f.id, ts, by_user=False)
                    if job.aside and job.aside.kind == "fact" and job.aside.ref == f.id:
                        speak.mark_aside(conn, ts, asked=True)
            for r in job.pacts_rows:
                if f"kept_p{r['id']}" in a and a[f"kept_p{r['id']}"].noul >= KEPT_FLOOR and (pacts.get(conn, r["id"]) or {"status": ""})["status"] == "active":
                    pacts.settle(conn, r["id"], "kept", ts, turn.text)
                    log.info("他说做完了，约定了结：%s", r["text"])
                elif a[f"spoke_p{r['id']}"].noul >= LOOP_FLOOR:
                    pacts.touch(conn, r["id"], ts, by_user=True)
                elif a[f"raised_p{r['id']}"].noul >= LOOP_FLOOR and not pacts.quiet(r, ts):
                    pacts.touch(conn, r["id"], ts, by_user=False)
                    if job.aside and job.aside.kind == "pact" and job.aside.ref == r["id"]:
                        speak.mark_aside(conn, ts, asked=True)
        except DecisionError as e:
            log.info("回复之后的判断没做成：%s", e)
        except Exception:
            log.exception("回复之后的判断出错")


def make_agent(
    conn: sqlite3.Connection,
    cfg: Settings,
    backend: Backend,
    llm_backend: LLMBackend | None = None,
    **kwargs,
) -> ChatAgent | Agent:
    decider = Decider(backend, conn)
    if llm_backend is None:
        kwargs.pop("async_postprocess", None)
        return Agent(conn, decider, cfg, **kwargs)
    return ChatAgent(conn, LLM(llm_backend, conn), decider, cfg, **kwargs)
