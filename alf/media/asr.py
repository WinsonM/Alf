"""本地语音转写（faster-whisper）：词表偏置与置信度记录。"""
from __future__ import annotations

import json
import math
import os
import re
import sqlite3
import threading
import time
import wave
from dataclasses import dataclass
from pathlib import Path

from . import attachments

SAMPLE_RATE = 16_000
IDLE = 600.0


@dataclass
class Transcript:
    text: str
    confidence: float        # exp(duration-weighted mean avg_logprob), 0..1
    language: str | None
    segments: list[dict]


class Recognizer:
    def __init__(self, model_size: str = "small", language: str | None = None):
        self.model_size = model_size
        self.language = language
        self._lock = threading.Lock()
        self._model = None
        self._used = 0.0

    def _load(self):
        if self._model is None:
            from faster_whisper import WhisperModel

            self._model = WhisperModel(self.model_size, device="cpu", compute_type="int8")
        self._used = time.monotonic()
        return self._model

    def cached(self) -> bool:
        """识别模型在不在本机。不在的话第一次识别要先下载几百 MB，调用方可以提前跟用户说一声。"""
        if self._model is not None or Path(self.model_size).exists():
            return True
        hub = Path(os.getenv("HF_HUB_CACHE") or Path(os.getenv("HF_HOME") or Path.home() / ".cache" / "huggingface") / "hub")
        return any((hub / f"models--Systran--faster-whisper-{self.model_size}").glob("snapshots/*/model.bin"))

    def transcribe(self, path: Path, vocab: list[str]) -> Transcript:
        with self._lock:
            segments, info = self._load().transcribe(
                str(path),
                language=self.language,
                initial_prompt=build_prompt(vocab),
                vad_filter=True,
                beam_size=5,
            )
            segs = list(segments)
        return Transcript(
            text=canonical("".join(s.text for s in segs).strip(), vocab),
            confidence=confidence(segs),
            language=info.language,
            segments=[
                {
                    "start": round(s.start, 2), "end": round(s.end, 2), "text": s.text,
                    "avg_logprob": round(s.avg_logprob, 3), "no_speech_prob": round(s.no_speech_prob, 3),
                }
                for s in segs
            ],
        )

    def release_if_idle(self, idle: float = IDLE) -> bool:
        with self._lock:
            if self._model is not None and time.monotonic() - self._used > idle:
                self._model = None
                return True
        return False


def build_prompt(vocab: list[str]) -> str:
    prompt = "以下是普通话和英语混合的日常对话，使用简体中文。"
    if vocab:
        prompt += "可能提到：" + "、".join(vocab[:40]) + "。"
    return prompt


def canonical(text: str, vocab: list[str]) -> str:
    """恢复已知拉丁词条大小写（如 Whisper 把 COMP5999 听成 comP5999）。"""
    for term in vocab:
        if term.isascii() and len(term) >= 3:
            text = re.sub(rf"(?<![A-Za-z0-9]){re.escape(term)}(?![A-Za-z0-9])", term, text, flags=re.I)
    return text


def confidence(segments) -> float:
    if not segments:
        return 0.0
    weights = [max(s.end - s.start, 0.01) for s in segments]
    mean_logprob = sum(s.avg_logprob * w for s, w in zip(segments, weights)) / sum(weights)
    return round(math.exp(mean_logprob), 3)


NOT_NAMES = {"the", "and", "for", "with", "kgs", "lbs", "reps", "sets", "max", "min"}


def vocabulary(conn: sqlite3.Connection, limit: int = 40) -> list[str]:
    """合并用户自添热词、记忆主题/条目名，以及当前记忆和待办提醒中的英文专名。"""
    terms = [r["term"] for r in conn.execute("SELECT term FROM vocabulary ORDER BY created_at DESC")]
    filed = conn.execute("SELECT topic, slot FROM facts WHERE valid_to IS NULL AND topic IS NOT NULL ORDER BY recorded_at DESC").fetchall()
    terms += [r["topic"] for r in filed] + [r["slot"] for r in filed if r["slot"]]
    rows = conn.execute(
        "SELECT text FROM facts WHERE valid_to IS NULL"
        " UNION ALL SELECT title FROM reminders WHERE status = 'pending'"
    )
    for (text,) in rows:
        terms += [w for w in re.findall(r"[A-Za-z]{3,}\d*|[A-Za-z]+\d+", text) if w.lower() not in NOT_NAMES]
    return list(dict.fromkeys(terms))[:limit]


def store(conn: sqlite3.Connection, src: Path, attachment_dir: Path) -> tuple[str, Path]:
    """将音频文件存入附件库并登记。"""
    return attachments.store(conn, src, attachment_dir, "audio")


def save_transcript(conn: sqlite3.Connection, attachment_id: str, t: Transcript) -> None:
    with conn:
        conn.execute(
            "UPDATE attachments SET transcript = ?, confidence = ?, extracted = ? WHERE id = ?",
            (t.text, t.confidence, json.dumps({"language": t.language, "segments": t.segments}, ensure_ascii=False), attachment_id),
        )


def transcribe_voice(
    conn: sqlite3.Connection,
    recognizer: Recognizer,
    src: Path,
    attachment_dir: Path,
    *,
    convert_wav: bool = False,
) -> tuple[str, Transcript]:
    """统一的语音入库 + 可选 WAV 转换 + 识别 + 落库流水线。"""
    attachment_id, stored = attachments.store(conn, src, attachment_dir, "audio")
    target = attachments.to_wav(stored) if convert_wav else stored
    heard = recognizer.transcribe(target, vocabulary(conn))
    save_transcript(conn, attachment_id, heard)
    return attachment_id, heard


def record(dest: Path) -> Path:
    """从默认麦克风录音，按回车结束并保存为 16 kHz 单声道 WAV。"""
    import numpy as np
    import sounddevice as sd

    frames: list = []
    with sd.InputStream(
        samplerate=SAMPLE_RATE, channels=1, dtype="int16",
        callback=lambda data, *_: frames.append(data.copy()),
    ):
        input("🎙  录音中…说完按回车 ")
    audio = np.concatenate(frames) if frames else np.zeros((0, 1), dtype="int16")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(dest), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(audio.tobytes())
    return dest
