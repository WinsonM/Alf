"""Telegram Bot 渠道适配器：基于 BaseChannel 通过 Bot API 轮询收发消息。"""
from __future__ import annotations

import logging
import tempfile
import time
from pathlib import Path
from typing import Callable

import httpx

from alf.config import Settings, TelegramConfig as TelegramConfig
from alf.media import attachments as media
from alf.types import Reply, Turn
from .base import BaseChannel, ChannelError

log = logging.getLogger("alf.telegram")

CHANNEL = "telegram"


class TelegramChannel(BaseChannel):
    name = CHANNEL
    label = "Telegram"

    def __init__(
        self,
        cfg: Settings,
        tg_cfg: TelegramConfig,
        handle: Callable[[Turn, Callable[[Reply], None]], Reply] | None,
        *,
        client: httpx.Client | None = None,
        clock: Callable[[], float] = time.time,
        recognizer=None,
        pause: Callable[[float], None] = time.sleep,
    ) -> None:
        super().__init__(cfg, handle, poll=tg_cfg.poll, clock=clock, recognizer=recognizer, pause=pause, log=log)
        self.tg = tg_cfg
        self._client = client or httpx.Client(timeout=httpx.Timeout(30.0, connect=10.0))

    def stop(self) -> None:
        super().stop()
        self._client.close()

    def _api(self, method: str, payload: dict | None = None) -> dict:
        url = f"{self.tg.api_base}/bot{self.tg.bot_token}/{method}"
        try:
            r = self._client.post(url, json=payload or {})
        except httpx.HTTPError as e:
            raise ChannelError(f"连不上 Telegram：{type(e).__name__}") from e
        if r.status_code != 200:
            raise ChannelError(f"Telegram 返回 {r.status_code}：{r.text[:160]}")
        try:
            data = r.json()
        except ValueError as e:
            raise ChannelError("Telegram 返回了非 JSON 响应") from e
        if not data.get("ok"):
            raise ChannelError(f"Telegram 错误：{data.get('description', '未知错误')}")
        return data

    def _download_file(self, file_id: str, suffix: str) -> Path | None:
        info = self._api("getFile", {"file_id": file_id}).get("result") or {}
        file_path = info.get("file_path")
        if not file_path:
            return None
        url = f"{self.tg.api_base}/file/bot{self.tg.bot_token}/{file_path}"
        try:
            r = self._client.get(url)
            r.raise_for_status()
        except httpx.HTTPError as e:
            log.warning("下载 Telegram 附件失败：%s", e)
            return None
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
            f.write(r.content)
            return Path(f.name)

    def _inbound(self) -> None:
        state = self._load_state()
        offset = int(state.cursor) + 1 if state.cursor is not None else None
        payload: dict = {"limit": 20, "timeout": 0, "allowed_updates": ["message"]}
        if offset is not None:
            payload["offset"] = offset
        updates = self._api("getUpdates", payload).get("result") or []
        if state.cursor is None and updates:
            self._save_cursor(state, updates[-1]["update_id"])
            return
        for upd in updates:
            uid = int(upd["update_id"])
            self._save_cursor(state, uid)
            msg = upd.get("message")
            if not isinstance(msg, dict):
                continue
            chat_id = str((msg.get("chat") or {}).get("id", ""))
            if chat_id not in self.tg.allowed_chat_ids:
                continue
            self.status["last_inbound"] = int(self.clock())
            reply_msg = msg.get("reply_to_message")
            qtext = (reply_msg.get("text") or reply_msg.get("caption") or "").strip() if isinstance(reply_msg, dict) else ""
            self._dispatch_turn(self._turn_for(msg), quoted_text=qtext or None)

    def _turn_for(self, msg: dict) -> Turn | str | None:
        text = (msg.get("text") or msg.get("caption") or "").strip()
        voice = msg.get("voice") or msg.get("audio")
        if isinstance(voice, dict) and voice.get("file_id"):
            if self.recognizer is None:
                return "语音我现在听不了，先打字跟我说吧。"
            tmp = self._download_file(voice["file_id"], ".ogg")
            if tmp is None:
                return "这条语音没下载下来，再发一次试试？"
            try:
                return self._transcribe_voice(tmp, text)
            except media.MediaError as e:
                return f"{e}，换一种方式发给我试试？"
            finally:
                tmp.unlink(missing_ok=True)
        photos = msg.get("photo")
        if isinstance(photos, list) and photos:
            best = photos[-1]
            tmp = self._download_file(best["file_id"], ".jpg")
            if tmp is None:
                return "图片没下载下来，再发一次试试？"
            try:
                attachment_id, stored = media.store(self._conn, tmp, self.cfg.attachment_dir, "image")
                view = media.to_jpeg(stored)
            except media.MediaError as e:
                return f"{e}，换一种方式发给我试试？"
            finally:
                tmp.unlink(missing_ok=True)
            return Turn(text, attachment_id=attachment_id, channel=CHANNEL, images=[view])
        if text:
            return Turn(text, channel=CHANNEL)
        return None

    def _send_part(self, part: str, *, index: int) -> None:
        target_chat = self.tg.allowed_chat_ids[0]
        if index:
            try:
                self._api("sendChatAction", {"chat_id": target_chat, "action": "typing"})
            except ChannelError:
                pass
            self.pause(self.typing_delay(part))
        self._api("sendMessage", {"chat_id": target_chat, "text": part})
