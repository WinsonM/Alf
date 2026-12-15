"""常驻服务装配：HTTP 接口（仅监听 127.0.0.1）、多车道心跳调度与多渠道网关协同。"""
from __future__ import annotations

import logging
import os
import sqlite3
import subprocess
import sys
import threading
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable
from urllib.parse import urlparse

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware

from alf import connectors, prefs
from alf.agent.chat import make_agent
from alf.agenda import apple
from alf.channels import ChannelRouter
from alf.channels.imessage import IMessageChannel
from alf.channels.telegram import TelegramChannel
from alf.config import Settings, env_file, read_dotenv
from alf.connectors import email_smtp
from alf.connectors.email_imap import ImapEmail
from alf.media import asr, intake
from alf.models.decide import Backend, Decider
from alf.models.llm import LLM, LLMBackend, make_llm_routes
from alf.scheduler.heartbeat import Heartbeat, job_status
from alf.scheduler.jobs import FAST_JOBS, HEAVY_JOBS, build_jobs
from alf.storage import db
from alf.types import Reply, Turn
from . import routes_chat, routes_hearing, routes_memory, routes_settings
from .routes_chat import INDEX as INDEX

log = logging.getLogger("alf.server")

PRIVACY_URL = "x-apple.systempreferences:com.apple.settings.PrivacySecurity.extension?Privacy_AllFiles"


def reexec() -> None:
    """用启动时的同一条命令原地重启自己，使 .env 变更生效。"""
    args = [sys.executable, "-m", "alf", *sys.argv[1:]]
    threading.Timer(0.5, lambda: os.execv(sys.executable, args)).start()


def open_privacy_settings() -> None:
    if sys.platform == "darwin":
        subprocess.run(["open", PRIVACY_URL], capture_output=True, timeout=10, check=False)


def _check_inbox(box) -> None:
    ImapEmail(box).preview(1)


@dataclass
class ServerContext:
    cfg: Settings
    backend: Backend
    llm_backend: LLMBackend | None
    conn: sqlite3.Connection
    lock: threading.Lock
    handle_turn: Callable[[Turn], Reply]
    active_connectors: list
    heartbeat: Heartbeat
    background: Heartbeat
    listening: Heartbeat
    recognizer: asr.Recognizer
    imessage: IMessageChannel | None
    channels: ChannelRouter
    gate: intake.Gate | None
    env_path: Path
    loaded_env: dict[str, str]
    restart: Callable[[], None]
    open_settings: Callable[[], None]
    read_calendar: Callable[..., dict]
    read_reminders: Callable[..., dict]
    check_inbox: Callable
    check_outbox: Callable

    def status_payload(self) -> dict:
        with self.lock:
            current = prefs.load(self.conn, self.cfg)
            tz = prefs.active_tz(self.cfg, current)
            now = datetime.now(tz)
            job_rows = job_status(self.conn, build_jobs(self.cfg, self.active_connectors, current), now)
            counts = {
                "reminders": self.conn.execute("SELECT COUNT(*) FROM reminders WHERE status = 'pending'").fetchone()[0],
                "facts": self.conn.execute("SELECT COUNT(*) FROM facts WHERE valid_to IS NULL").fetchone()[0],
                "inbox": self.conn.execute("SELECT COUNT(*) FROM inbox_items").fetchone()[0],
            }
        last = self.heartbeat.last_tick
        alive = last is not None and (now - last).total_seconds() < max(self.cfg.heartbeat_tick * 3, 90)
        channel_rows = self.channels.statuses()
        if self.imessage is None:
            channel_rows.insert(0, {"name": "imessage", "label": "iMessage", "configured": False})
        place_label = str(current.get("location.place") or "").strip()
        return {
            "brain": self.llm_backend.name if self.llm_backend else self.backend.name,
            "model": self.llm_backend.model if self.llm_backend else None,
            "backend": self.backend.name,
            "tz": tz.key,
            "place": place_label,
            "now": int(now.timestamp()),
            "heartbeat": {
                "alive": alive,
                "tick": self.cfg.heartbeat_tick,
                "last_tick": int(last.timestamp()) if last else None,
            },
            "jobs": job_rows,
            "counts": counts,
            "connectors": [
                {"name": m.name, "label": m.label, "configured": True, "user": m.user, "can_send": bool(m.smtp_host)}
                for m in self.cfg.mailboxes
            ] or [{"name": "email", "label": "邮箱", "configured": False}],
            "channels": channel_rows,
        }


def create_app(
    cfg: Settings,
    backend: Backend,
    *,
    llm_backend: LLMBackend | None = None,
    recognizer: asr.Recognizer | None = None,
    start_heartbeat: bool = True,
    imessage: IMessageChannel | None = None,
    env_path: Path | None = None,
    restart: Callable[[], None] = reexec,
    open_settings: Callable[[], None] = open_privacy_settings,
    read_calendar: Callable[..., dict] = apple.read_events,
    read_reminders: Callable[..., dict] = apple.read_reminders,
    check_inbox: Callable = _check_inbox,
    check_outbox: Callable = email_smtp.check,
    gate: intake.Gate | None = None,
) -> FastAPI:
    env_path = env_path or env_file()
    conn = db.connect(cfg.db_path, check_same_thread=False)
    lock = threading.Lock()
    llm_routes = make_llm_routes(cfg) if llm_backend else {}
    agent = make_agent(
        db.connect(cfg.db_path, check_same_thread=False),
        cfg,
        backend,
        llm_backend,
        llm_routes=llm_routes,
        async_postprocess=True,
    )
    turn_lock = threading.Lock()
    active_connectors = connectors.build(cfg)

    def lane(current: dict, which: str) -> list:
        def of(name: str) -> str:
            return "fast" if name in FAST_JOBS else "heavy" if name in HEAVY_JOBS else "slow"

        return [j for j in build_jobs(cfg, active_connectors, current) if of(j.name) == which]

    heartbeat = Heartbeat(cfg, lambda current: lane(current, "fast"), make_decider=lambda c: Decider(backend, c))
    background = Heartbeat(
        cfg, lambda current: lane(current, "slow"),
        make_decider=lambda c: Decider(backend, c),
        make_llm=(lambda c: LLM(llm_backend, c, routes=llm_routes)) if llm_backend else None,
        name="alf-background",
    )
    listening = Heartbeat(cfg, lambda current: lane(current, "heavy"), make_decider=lambda c: Decider(backend, c), name="alf-listening")
    recognizer = recognizer or asr.Recognizer(cfg.asr_model, cfg.asr_language)
    loaded_env = read_dotenv(env_path)

    def handle_turn(turn: Turn, on_reply=None) -> Reply:
        with turn_lock:
            return agent.handle(turn, on_reply)

    if imessage is None and cfg.imessage is not None:
        imessage = IMessageChannel(cfg, handle_turn, recognizer=recognizer)
    elif imessage is not None:
        imessage.handle = handle_turn
        imessage.recognizer = imessage.recognizer or recognizer

    channel_list = [imessage] if imessage is not None else []
    if cfg.telegram is not None:
        channel_list.append(TelegramChannel(cfg, cfg.telegram, handle_turn, recognizer=recognizer))
    router = ChannelRouter(channel_list)

    ctx = ServerContext(
        cfg=cfg, backend=backend, llm_backend=llm_backend, conn=conn, lock=lock,
        handle_turn=handle_turn, active_connectors=active_connectors,
        heartbeat=heartbeat, background=background, listening=listening,
        recognizer=recognizer, imessage=imessage, channels=router, gate=gate,
        env_path=env_path, loaded_env=loaded_env, restart=restart,
        open_settings=open_settings, read_calendar=read_calendar,
        read_reminders=read_reminders, check_inbox=check_inbox, check_outbox=check_outbox,
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if start_heartbeat:
            heartbeat.start()
            background.start()
            listening.start()
            router.start_all()
            if gate is not None:
                gate.sync(bool(prefs.load(conn, cfg).get("hearing.intake")))
        yield
        if gate is not None:
            gate.stop()
        heartbeat.stop()
        background.stop()
        listening.stop()
        router.stop_all()
        agent.shutdown(wait=True)

    app = FastAPI(title="Alf", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
    app.state.agent = agent
    app.state.heartbeat = heartbeat
    app.state.background = background
    app.state.listening = listening
    app.state.channels = router

    @app.middleware("http")
    async def same_origin_only(request: Request, call_next):
        if request.method not in ("GET", "HEAD", "OPTIONS"):
            origin = request.headers.get("origin")
            if origin and urlparse(origin).netloc != request.headers.get("host"):
                return JSONResponse({"detail": "只接受 Alf 自己页面的请求"}, status_code=403)
        return await call_next(request)

    app.include_router(routes_chat.make_router(ctx))
    app.include_router(routes_settings.make_router(ctx))
    app.include_router(routes_memory.make_router(ctx))
    app.include_router(routes_hearing.make_router(ctx))
    return app


def serve(cfg: Settings, backend: Backend, port: int, llm_backend: LLMBackend | None = None) -> None:
    import uvicorn

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s", datefmt="%m-%d %H:%M:%S", force=True)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    app = create_app(cfg, backend, llm_backend=llm_backend, gate=intake.Gate(cfg))
    log.info(
        "Alf 启动中 http://127.0.0.1:%d  对话=%s  判断=%s  iMessage=%s  Telegram=%s  时区=%s  数据=%s",
        port, llm_backend.name if llm_backend else "模板", backend.name,
        "开" if cfg.imessage else "未配置", "开" if cfg.telegram else "未配置", cfg.tz.key, cfg.db_path,
    )
    uvicorn.run(app, host="127.0.0.1", port=port, access_log=False, log_level="warning")
