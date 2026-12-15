"""设置、环境配置、自检、邮箱连通性、iMessage 排查与系统权限路由。"""
from __future__ import annotations

import os
import sys
from datetime import datetime
from typing import TYPE_CHECKING

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from alf import connectors, prefs
from alf.channels.imessage import CHANNEL as IMESSAGE, ChannelError
from alf.config import MAIL_PROVIDERS, normalize_handle, read_dotenv, update_dotenv
from alf.connectors import email_smtp
from alf.memory import hybrid
from alf.storage import timeline
from alf.storage.state import load_state
from . import doctor

if TYPE_CHECKING:
    from .server import ServerContext

MAIL_KEYS = tuple(f"ALF_{name.upper()}_{part}" for name in MAIL_PROVIDERS for part in ("USER", "PASSWORD"))
SECRET_KEYS = ("DEEPSEEK_API_KEY", "TYPESAFE_API_KEY", *(k for k in MAIL_KEYS if k.endswith("PASSWORD")))
ENV_KEYS = ("DEEPSEEK_API_KEY", "TYPESAFE_API_KEY", "ALF_IMESSAGE_OWNER", *MAIL_KEYS)


class SetupIn(BaseModel):
    DEEPSEEK_API_KEY: str | None = Field(default=None, max_length=300)
    TYPESAFE_API_KEY: str | None = Field(default=None, max_length=300)
    ALF_IMESSAGE_OWNER: str | None = Field(default=None, max_length=300)
    ALF_GMAIL_USER: str | None = Field(default=None, max_length=200)
    ALF_GMAIL_PASSWORD: str | None = Field(default=None, max_length=200)
    ALF_163_USER: str | None = Field(default=None, max_length=200)
    ALF_163_PASSWORD: str | None = Field(default=None, max_length=200)
    ALF_QQ_USER: str | None = Field(default=None, max_length=200)
    ALF_QQ_PASSWORD: str | None = Field(default=None, max_length=200)


def make_router(ctx: ServerContext) -> APIRouter:
    router = APIRouter()

    @router.get("/api/prefs")
    def get_prefs() -> dict:
        with ctx.lock:
            return {"prefs": prefs.load(ctx.conn, ctx.cfg), "defaults": prefs.defaults(ctx.cfg)}

    @router.patch("/api/prefs")
    def patch_prefs(changes: dict) -> dict:
        try:
            with ctx.lock:
                saved = prefs.save(ctx.conn, ctx.cfg, changes)
                mem_dir = ctx.cfg.resolved_memory_dir
                if hybrid.is_initialized(mem_dir):
                    if any(k.startswith("persona.") or k in ("style.preset", "style.emoji") for k in changes):
                        hybrid.refresh_agent_persona_from_db(ctx.conn, ctx.cfg, mem_dir)
                    if any(k.startswith("location.") or k in ("style.user_name", "style.extra") for k in changes):
                        hybrid.refresh_index_from_db(ctx.conn, ctx.cfg, mem_dir)
        except ValueError as e:
            raise HTTPException(422, str(e)) from e
        if ctx.gate is not None and "hearing.intake" in changes:
            ctx.gate.sync(bool(saved["hearing.intake"]))
        return {"prefs": saved}

    def setup_view() -> dict:
        on_disk = read_dotenv(ctx.env_path)
        env = {}
        for key in ENV_KEYS:
            value = on_disk.get(key, "")
            env[key] = {"set": bool(value), "length": len(value)} if key in SECRET_KEYS else {"set": bool(value), "value": value}
        return {
            "env": env,
            "python": os.path.realpath(sys.executable),
            "env_path": str(ctx.env_path),
            "pending_restart": any(on_disk.get(k, "") != ctx.loaded_env.get(k, "") for k in ENV_KEYS),
        }

    @router.get("/api/setup")
    def get_setup() -> dict:
        return setup_view()

    @router.post("/api/setup")
    def post_setup(body: SetupIn) -> dict:
        changes = {k: v.strip() for k, v in body.model_dump().items() if v is not None}
        for key, value in changes.items():
            if "\n" in value or "\r" in value:
                raise HTTPException(422, f"{key} 里不能有换行")
        if owner := changes.get("ALF_IMESSAGE_OWNER"):
            for part in owner.split(","):
                handle = normalize_handle(part)
                if "@" not in handle and not (handle.startswith("+") and len(handle) >= 9):
                    raise HTTPException(422, "手机号要带国家码，写成 +61412345678 这种；或者填 Apple ID 邮箱")
            changes["ALF_IMESSAGE_OWNER"] = ",".join(normalize_handle(p) for p in owner.split(",") if p.strip())
        for key in MAIL_KEYS:
            if key.endswith("USER") and changes.get(key) and not email_smtp.ADDRESS.fullmatch(changes[key]):
                raise HTTPException(422, f"{changes[key]} 不像一个邮箱地址")
        if changes:
            update_dotenv(ctx.env_path, changes)
        return setup_view()

    @router.post("/api/email/test")
    def test_email() -> dict:
        return {
            "mailboxes": connectors.check_mailboxes(
                ctx.cfg, check_inbox=ctx.check_inbox, check_outbox=ctx.check_outbox,
            )
        }

    @router.post("/api/restart", status_code=202)
    def post_restart() -> dict:
        ctx.restart()
        return {"restarting": True}

    @router.get("/api/doctor")
    def get_doctor() -> dict:
        return {"checks": doctor.as_dicts(doctor.collect(ctx.cfg, ctx.status_payload()))}

    @router.get("/api/imessage/recent")
    def imessage_recent(limit: int = Query(8, ge=1, le=30)) -> dict:
        if ctx.imessage is None:
            raise HTTPException(409, "还没接入 iMessage：先填 iMessage 地址并重启")
        try:
            rows = ctx.imessage.chatdb.recent(ctx.imessage.im.owners, limit)
        except ChannelError as e:
            raise HTTPException(503, str(e)) from e
        with ctx.lock:
            cursor = load_state(ctx.conn, IMESSAGE).cursor
        return {"cursor": int(cursor) if cursor else None, "messages": rows}

    @router.post("/api/test-message", status_code=202)
    def test_message() -> dict:
        if ctx.imessage is None:
            raise HTTPException(409, "还没接入 iMessage：先填 iMessage 地址并重启")
        with ctx.lock:
            timeline.post(ctx.conn, "chat", doctor.TEST_MESSAGE, int(datetime.now(ctx.cfg.tz).timestamp()), IMESSAGE)
        return {"queued": True}

    @router.post("/api/calendar/connect")
    def connect_calendar() -> dict:
        result = ctx.read_calendar(2, ask=True)
        todos = ctx.read_reminders(7, ask=True)
        ctx.background.request("sources")
        ctx.background.request("calendar")
        return {
            "ok": "events" in result,
            "error": result.get("error"),
            "events": len(result.get("events", [])),
            "reminders_ok": "reminders" in todos,
            "reminders_error": todos.get("error"),
        }

    @router.post("/api/open-privacy-settings", status_code=202)
    def open_privacy() -> dict:
        ctx.open_settings()
        return {"opened": True}

    return router
