"""记忆、印象、约定、人设笔记、个人要求与检索统计路由。"""
from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from alf import prefs
from alf.companion import affinity, impressions, pacts, persona
from alf.media import heard_days, people
from alf.memory import embed, hybrid, lessons, retrieve
from alf.memory.store import CATEGORY_LABELS, FEEDBACK, MOMENT, Memory
from alf.models.decide import Decider
from alf.text import clean
from alf.tools import search

if TYPE_CHECKING:
    from .server import ServerContext


class FactIn(BaseModel):
    text: str | None = Field(default=None, min_length=1, max_length=200)
    scope: str | None = None


class ProposalIn(BaseModel):
    accept: bool


class ImpressionIn(BaseModel):
    text: str = Field(min_length=1, max_length=impressions.TEXT_CHARS)


class PactIn(BaseModel):
    outcome: str = Field(pattern="^(kept|dropped)$")


def fact_view(f, alf_quote: str | None = None) -> dict:
    layer = "rule" if f.category == FEEDBACK else "moment" if f.category == MOMENT else "topic" if f.topic else "core"
    return {
        "id": f.id,
        "category": f.category,
        "label": CATEGORY_LABELS.get(f.category, "其他"),
        "text": f.text,
        "recorded_at": f.recorded_at,
        "source": f.source,
        "unconfirmed": f.needs_confirmation,
        "current": f.valid_to is None,
        "superseded_by": f.superseded_by,
        "layer": layer,
        "topic": f.topic,
        "expires_at": f.expires_at,
        "past": f.aftermath is not None,
        "quote": f.quote,
        "open_loop": f.valid_to is None and f.category != MOMENT and (f.follow_up or f.expires_at is not None),
        "ours": f.ours,
        "feeling": f.feeling,
        **({"alf_quote": alf_quote} if alf_quote else {}),
        "importance": f.importance if f.category == MOMENT else None,
    }


def make_router(ctx: ServerContext) -> APIRouter:
    router = APIRouter()

    def memory() -> Memory:
        return Memory(ctx.conn, Decider(ctx.backend, ctx.conn), ctx.cfg.decision_threshold)

    @router.get("/api/memory")
    def get_memory(all: bool = False) -> dict:
        now = int(datetime.now(ctx.cfg.tz).timestamp())
        with ctx.lock:
            mem = memory()
            mem.expire(now)
            facts = mem.history(limit=500) if all else mem.current(limit=500)
            quotes = mem.shared_quotes(facts)
            warmth = affinity.view(ctx.conn, now)
            learned = lessons.view(ctx.conn, now)
            who = persona.view(ctx.conn, prefs.load(ctx.conn, ctx.cfg))
            seen = impressions.view(ctx.conn, now)
            agreed = pacts.view(ctx.conn, now)
            around, heard = people.view(ctx.conn), heard_days.view(ctx.conn)
        return {
            "facts": [fact_view(f, quotes.get(f.id)) for f in facts],
            "affinity": warmth,
            "lessons": learned,
            "persona": who,
            "impressions": seen,
            "pacts": agreed,
            "people": around,
            "days": heard,
        }

    @router.get("/api/memory/hybrid")
    def get_hybrid_memory() -> dict:
        mem_dir = ctx.cfg.resolved_memory_dir
        if not hybrid.is_initialized(mem_dir):
            return {"initialized": False}
        with ctx.lock:
            return {
                "initialized": True,
                "domains": [d.name for d in hybrid.list_domain_docs(mem_dir)],
                "pending_threads": hybrid.load_pending_threads(mem_dir),
                "relation_graph": hybrid.load_relation_graph(mem_dir),
            }

    @router.patch("/api/memory/{fact_id}")
    def edit_fact(fact_id: int, body: FactIn) -> dict:
        if body.text is None and body.scope is None:
            raise HTTPException(422, "没说要改什么")
        with ctx.lock:
            if body.scope is not None and not lessons.set_scope(ctx.conn, fact_id, body.scope):
                raise HTTPException(404, "没有这条要求")
            if body.text is None:
                return {"fact": fact_view(memory().get(fact_id))}
            revised = memory().revise(fact_id, clean(body.text), now=int(datetime.now(ctx.cfg.tz).timestamp()))
        if not revised:
            raise HTTPException(404, "没有这条记忆")
        return {"fact": fact_view(revised[1])}

    @router.delete("/api/memory/{fact_id}")
    def forget_fact(fact_id: int) -> dict:
        with ctx.lock:
            old = memory().forget(fact_id, now=int(datetime.now(ctx.cfg.tz).timestamp()))
        if not old:
            raise HTTPException(404, "没有这条记忆")
        return {"forgot": old.text}

    @router.delete("/api/lessons/examples/{example_id}")
    def drop_example(example_id: int) -> dict:
        with ctx.lock:
            if not lessons.remove_example(ctx.conn, example_id, int(datetime.now(ctx.cfg.tz).timestamp())):
                raise HTTPException(404, "没有这个例子")
        return {"ok": True}

    @router.post("/api/lessons/settings/{change_id}/undo")
    def undo_setting(change_id: int) -> dict:
        with ctx.lock:
            problem = lessons.undo_setting(ctx.conn, ctx.cfg, change_id, int(datetime.now(ctx.cfg.tz).timestamp()))
        if problem:
            raise HTTPException(409, problem)
        return {"ok": True}

    @router.post("/api/lessons/proposals/{proposal_id}")
    def answer_proposal(proposal_id: int, body: ProposalIn) -> dict:
        now = int(datetime.now(ctx.cfg.tz).timestamp())
        with ctx.lock:
            proposal = next((p for p in lessons.open_proposals(ctx.conn, now) if p["id"] == proposal_id), None)
            if not proposal:
                raise HTTPException(404, "没有这条提议")
            rule = None
            if body.accept:
                rule = memory().write(proposal["text"], FEEDBACK, now=now, scope=lessons.scope_of(proposal["scope"])).fact.id
            lessons.settle_proposal(ctx.conn, proposal_id, rule_id=rule)
        return {"ok": True, "rule_id": rule}

    @router.get("/api/retrieval")
    def retrieval_status() -> dict:
        found = embed.status()
        with ctx.lock:
            return {**found, "coverage": retrieve.coverage(ctx.conn, found["model"] if found["present"] else None)}

    @router.get("/api/search/recent")
    def recent_searches() -> dict:
        with ctx.lock:
            return {"searches": search.view(ctx.conn)}

    @router.delete("/api/persona/notes/{note_id}")
    def drop_persona_note(note_id: int) -> dict:
        with ctx.lock:
            if not persona.remove_note(ctx.conn, note_id, int(datetime.now(ctx.cfg.tz).timestamp())):
                raise HTTPException(404, "没有这一条")
        return {"ok": True}

    @router.patch("/api/impressions/{impression_id}")
    def edit_impression(impression_id: int, body: ImpressionIn) -> dict:
        with ctx.lock:
            if not impressions.rewrite(ctx.conn, impression_id, body.text):
                raise HTTPException(404, "没有这条印象")
        return {"ok": True}

    @router.delete("/api/impressions/{impression_id}")
    def drop_impression(impression_id: int) -> dict:
        with ctx.lock:
            if not impressions.withdraw(ctx.conn, impression_id, int(datetime.now(ctx.cfg.tz).timestamp()), "在记忆页上删掉的"):
                raise HTTPException(404, "没有这条印象")
        return {"ok": True}

    @router.post("/api/pacts/{pact_id}")
    def settle_pact(pact_id: int, body: PactIn) -> dict:
        with ctx.lock:
            if not pacts.settle(ctx.conn, pact_id, body.outcome, int(datetime.now(ctx.cfg.tz).timestamp()), "在记忆页上了结的"):
                raise HTTPException(404, "没有这条约定")
        return {"ok": True}

    return router
