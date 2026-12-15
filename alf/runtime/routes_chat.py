"""聊天、时间线、语音与服务状态接口路由。"""
from __future__ import annotations

import logging
import tempfile
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from alf import prefs
from alf.companion import feedback
from alf.media import asr
from alf.scheduler import proactive
from alf.scheduler.jobs import source_errors
from alf.storage import timeline
from alf.storage.state import load_snapshot
from alf.text import bubbles
from alf.types import Turn

if TYPE_CHECKING:
    from .server import ServerContext

log = logging.getLogger("alf.server")

INDEX = Path(__file__).resolve().parents[1] / "web" / "index.html"
MAX_AUDIO_BYTES = 25 * 1024 * 1024
AUDIO_EXT = {
    "audio/webm": ".webm", "audio/mp4": ".m4a", "audio/x-m4a": ".m4a",
    "audio/aac": ".m4a", "audio/wav": ".wav", "audio/x-wav": ".wav",
    "audio/ogg": ".ogg", "audio/mpeg": ".mp3",
}


class ChatIn(BaseModel):
    text: str = Field(min_length=1, max_length=2000)


def make_router(ctx: ServerContext) -> APIRouter:
    router = APIRouter()

    @router.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse(INDEX.read_text(encoding="utf-8"), headers={"Cache-Control": "no-store"})

    @router.get("/api/timeline")
    def get_timeline(after: int = Query(0, ge=0), limit: int = Query(50, ge=1, le=200)) -> dict:
        with ctx.lock:
            return {"items": timeline.fetch(ctx.conn, after, limit)}

    @router.post("/api/chat")
    def chat(body: ChatIn) -> dict:
        text = body.text.strip()
        if not text:
            raise HTTPException(422, "消息是空的")
        reply = ctx.handle_turn(Turn(text))
        return {
            "reply": reply.text,
            "parts": bubbles("chat", reply.text),
            "intent": reply.intent,
            "confidence": reply.confidence,
        }

    def handle_voice(data: bytes, ext: str) -> dict:
        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as f:
            f.write(data)
            tmp = Path(f.name)
        try:
            with ctx.lock:
                attachment_id, stored = asr.store(ctx.conn, tmp, ctx.cfg.attachment_dir)
                vocabulary = asr.vocabulary(ctx.conn)
        finally:
            tmp.unlink(missing_ok=True)
        try:
            t = ctx.recognizer.transcribe(stored, vocabulary)
        except Exception as e:
            log.exception("语音识别失败")
            raise HTTPException(503, f"语音识别失败：{e}") from e
        with ctx.lock:
            asr.save_transcript(ctx.conn, attachment_id, t)
        if not t.text:
            return {"transcript": "", "confidence": t.confidence, "reply": None}
        reply = ctx.handle_turn(Turn(t.text, source="voice", attachment_id=attachment_id, asr_confidence=t.confidence))
        return {"transcript": t.text, "confidence": t.confidence, "reply": reply.text}

    @router.post("/api/voice")
    async def voice(request: Request) -> dict:
        content_type = request.headers.get("content-type", "").split(";")[0].strip().lower()
        if not content_type.startswith("audio/"):
            raise HTTPException(415, "需要 audio/* 类型的录音")
        data = await request.body()
        if not data:
            raise HTTPException(422, "录音是空的")
        if len(data) > MAX_AUDIO_BYTES:
            raise HTTPException(413, "录音太大了")
        return await run_in_threadpool(handle_voice, data, AUDIO_EXT.get(content_type, ".webm"))

    @router.get("/api/status")
    def status() -> dict:
        return ctx.status_payload()

    @router.post("/api/jobs/{name}/run", status_code=202)
    def run_job(name: str) -> dict:
        if not (ctx.heartbeat.request(name) or ctx.background.request(name) or ctx.listening.request(name)):
            raise HTTPException(404, "没有这个任务")
        return {"queued": name}

    @router.get("/api/proactive")
    def get_proactive() -> dict:
        with ctx.lock:
            current = prefs.load(ctx.conn, ctx.cfg)
            now = datetime.now(prefs.active_tz(ctx.cfg, current))
            entries = proactive.recent(ctx.conn)
            stats = feedback.stats(ctx.conn, now)
            snapshot = load_snapshot(ctx.conn)
        errors = source_errors(snapshot)
        level = proactive.LEVELS.get(current["proactive.level"], proactive.LEVELS["active"])
        return {
            "level": {
                "key": current["proactive.level"], "label": level.label, "per_day": level.per_day,
                "gap_minutes": level.gap, "wake_minutes": level.wake, "threshold": level.threshold,
            },
            "levels": {k: {"label": v.label, "per_day": v.per_day, "gap_minutes": v.gap} for k, v in proactive.LEVELS.items()},
            "quiet_now": prefs.in_quiet_hours(now, current),
            "gated_by_jev": ctx.backend.name == "jev",
            "feedback": stats,
            "log": entries,
            "sources": {
                "at": snapshot.get("at"),
                "state": {name: errors.get(name, "ok") for name in snapshot.get("sources", {})},
            },
        }

    return router
