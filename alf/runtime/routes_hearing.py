"""手表录音状态、配对口、声纹人物与每日听闻管理路由。"""
from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from alf import prefs
from alf.media import heard_days, hearing, people

if TYPE_CHECKING:
    from .server import ServerContext


class PersonIn(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=people.NAME_CHARS)
    is_me: bool | None = None
    ignored: bool | None = None


def make_router(ctx: ServerContext) -> APIRouter:
    router = APIRouter()

    @router.get("/api/hearing")
    def hearing_status() -> dict:
        with ctx.lock:
            current = prefs.load(ctx.conn, ctx.cfg)
            now = datetime.now(prefs.active_tz(ctx.cfg, current))
            return {
                "enabled": bool(current.get("hearing.enabled", True)),
                **hearing.status(ctx.conn, ctx.cfg, now),
            }

    @router.get("/api/intake")
    def intake_status() -> dict:
        if ctx.gate is None:
            return {"available": False}
        return {"available": True, **ctx.gate.status()}

    @router.post("/api/intake/pair")
    def intake_pair() -> dict:
        if ctx.gate is None or not ctx.gate.running:
            raise HTTPException(409, "先打开「接收手表传来的录音」")
        return {"available": True, **ctx.gate.begin_pairing(), **ctx.gate.status()}

    @router.delete("/api/intake/pairing")
    def intake_unpair() -> dict:
        if ctx.gate is None:
            raise HTTPException(409, "这次启动没有带收录音的端口")
        ctx.gate.unpair()
        return {"ok": True}

    @router.patch("/api/people/{person_id}")
    def edit_person(person_id: int, body: PersonIn) -> dict:
        now = int(datetime.now(ctx.cfg.tz).timestamp())
        with ctx.lock:
            if people.get(ctx.conn, person_id) is None:
                raise HTTPException(404, "没有这个人")
            if body.ignored:
                if not people.ignore(ctx.conn, person_id):
                    raise HTTPException(422, "已经有名字的人不能标成不用记")
                return {"ok": True}
            if not body.is_me and not body.name:
                raise HTTPException(422, "没说这是谁")
            kept = hearing.name_voice(ctx.conn, person_id, body.name, now, is_me=bool(body.is_me))
        return {"ok": True, "id": kept["id"] if kept else person_id, "merged": bool(kept) and kept["id"] != person_id}

    @router.delete("/api/people/{person_id}")
    def drop_person(person_id: int) -> dict:
        with ctx.lock:
            if not hearing.forget_voice(ctx.conn, person_id):
                raise HTTPException(404, "没有这个人")
        return {"ok": True}

    @router.delete("/api/days/events/{event_id}")
    def drop_day_event(event_id: int) -> dict:
        with ctx.lock:
            if heard_days.remove(ctx.conn, event_id, int(datetime.now(ctx.cfg.tz).timestamp())) is None:
                raise HTTPException(404, "没有这一条")
        return {"ok": True}

    @router.delete("/api/days/{day}")
    def drop_day(day: str) -> dict:
        try:
            datetime.strptime(day, "%Y-%m-%d")
        except ValueError:
            raise HTTPException(422, "日期写成 2026-11-18 这种格式") from None
        with ctx.lock:
            return {"ok": True, "lines": hearing.forget_day(ctx.conn, day)}

    return router
