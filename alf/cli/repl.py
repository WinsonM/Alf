"""终端交互式会话（REPL）：文字与语音输入、待办/记忆/热词管理及模型用量统计。"""
from __future__ import annotations

import os
import sqlite3
import tempfile
import time
import uuid
from pathlib import Path

from alf.agent.chat import make_agent
from alf.agenda.reminders import format_reminders
from alf.config import Settings
from alf.media import asr
from alf.models.decide import Decider, DecisionError, make_backend
from alf.models.llm import make_llm_backend
from alf.scheduler.heartbeat import Heartbeat, Job
from alf.scheduler.jobs import reminders_job
from alf.storage import db
from alf.types import Turn

JEV_PRICE_PER_MTOK = 0.042
ICONS = {"reminder": "🔔", "email": "📧", "briefing": "☀️", "digest": "📝", "nudge": "💬"}

COMMANDS = """命令：
  /rec              录音（按回车结束），识别后当作一句话发给 Alf
  /voice <文件>     识别音频文件（wav/m4a/mp3…）
  /list             待办提醒
  /cancel <编号>    取消提醒
  /facts [all]      当前记忆；all 连同被更新掉的旧版本一起看
  /confirm <编号>   确认一条语音来源的记忆
  /vocab [add <词>] 语音识别热词（人名、课程代码…）
  /usage            模型调用次数、延迟、token 和费用
  /help  /quit"""


def llm_for(cfg: Settings, offline: bool):
    if offline or not cfg.llm:
        return None
    return make_llm_backend(cfg.llm)


def chat(cfg: Settings, offline: bool) -> int:
    conn = db.connect(cfg.db_path)
    llm_backend = llm_for(cfg, offline)
    if not offline and llm_backend is None and not os.getenv("TYPESAFE_API_KEY"):
        print(
            "还没有可用的模型：在 .env 里填 DEEPSEEK_API_KEY（或只填 TYPESAFE_API_KEY 用模板模式）；"
            "也可以加 --offline 先试流程。"
        )
        return 1
    backend = make_backend(offline, llm_backend)
    agent = make_agent(conn, cfg, backend, llm_backend)
    recognizer = asr.Recognizer(cfg.asr_model, cfg.asr_language)

    def on_post(kind: str, text: str) -> None:
        print(f"\n{ICONS.get(kind, '•')} {text}\n你 › ", end="", flush=True)

    Heartbeat(
        cfg,
        [Job("reminders", "到期提醒", reminders_job, every=cfg.reminder_every)],
        make_decider=lambda c: Decider(backend, c),
        on_post=on_post,
    ).start()

    mode = (
        "离线规则模式（不是真的模型）" if offline
        else f"{llm_backend.name} · {llm_backend.model}" if llm_backend
        else f"Jev · {os.getenv('TYPESAFE_DEFAULT_MODEL', 'jev-latest')}（模板回复）"
    )
    print(f"Alf 已启动 [{mode}]  时区 {cfg.tz.key}  数据 {cfg.db_path}\n直接打字对话，/help 看命令。")

    def say(turn: Turn) -> None:
        print("Alf ›", agent.handle(turn).text)

    def voice(path: Path | None) -> None:
        try:
            if path is None:
                path = asr.record(Path(tempfile.gettempdir()) / f"alf-{uuid.uuid4().hex[:8]}.wav")
            elif not path.exists():
                print(f"找不到文件：{path}")
                return
            print(f"识别中…（Whisper {cfg.asr_model}，首次使用会下载模型）")
            attachment_id, t = asr.transcribe_voice(conn, recognizer, path, cfg.attachment_dir)
        except Exception as e:
            print(f"语音识别失败：{e}")
            return
        if not t.text:
            print("没听清，再说一次？")
            return
        print(f"🎙  「{t.text}」（置信度 {t.confidence:.2f}，语言 {t.language}）")
        say(Turn(t.text, source="voice", attachment_id=attachment_id, asr_confidence=t.confidence))

    while True:
        try:
            line = input("你 › ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not line:
            continue
        cmd, _, arg = line.partition(" ")
        arg = arg.strip()
        try:
            if not line.startswith("/"):
                say(Turn(line))
            elif cmd in ("/quit", "/exit"):
                return 0
            elif cmd == "/help":
                print(COMMANDS)
            elif cmd == "/rec":
                voice(None)
            elif cmd == "/voice":
                if arg:
                    voice(Path(arg).expanduser())
                else:
                    print("用法：/voice <音频文件>")
            elif cmd == "/list":
                items = agent.reminders.pending()
                print(format_reminders(items, agent.clock()) if items else "现在没有待办提醒。")
            elif cmd == "/cancel":
                r = agent.reminders.cancel(int(arg)) if arg.isdigit() else None
                print(f"已取消：{r.title}" if r else "没有这个待办提醒编号。")
            elif cmd == "/facts":
                show_facts(agent, everything=arg == "all")
            elif cmd == "/confirm":
                if arg.isdigit():
                    agent.memory.confirm(int(arg))
                    print("已确认。")
                else:
                    print("用法：/confirm <编号>")
            elif cmd == "/vocab":
                vocab(conn, arg)
            elif cmd == "/usage":
                usage(conn)
            else:
                print("不认识这个命令，/help 看全部。")
        except DecisionError as e:
            print(f"Alf › 抱歉，现在做不了判断：{e}")


def show_facts(agent, everything: bool) -> None:
    facts = agent.memory.history() if everything else agent.memory.current()
    if not facts:
        print("还没有记忆。")
    for f in facts:
        flags = "".join([
            f" [旧版本→#{f.superseded_by}]" if f.superseded_by else "",
            " [语音·未确认]" if f.needs_confirmation else "",
        ])
        print(f"  #{f.id}  [{f.category}] {f.text}  ({f.recorded(agent.cfg.tz)}){flags}")


def vocab(conn: sqlite3.Connection, arg: str) -> None:
    if arg.startswith("add "):
        term = arg[4:].strip()
        with conn:
            conn.execute("INSERT OR IGNORE INTO vocabulary(term, created_at) VALUES (?, ?)", (term, int(time.time())))
        print(f"已加入热词：{term}")
    else:
        terms = asr.vocabulary(conn)
        print("识别热词：" + ("、".join(terms) if terms else "（无）用 /vocab add <词> 添加"))


def usage(conn: sqlite3.Connection) -> None:
    rows = conn.execute(
        "SELECT purpose, COUNT(*) n, SUM(1 - ok) failed, AVG(latency_ms) avg_ms, MAX(latency_ms) max_ms,"
        " SUM(COALESCE(input_tokens, 0)) in_tokens, SUM(COALESCE(output_tokens, 0)) out_tokens"
        " FROM model_calls GROUP BY purpose ORDER BY n DESC"
    ).fetchall()
    if not rows:
        print("还没有模型调用。")
        return
    jev_tokens = conn.execute(
        "SELECT COALESCE(SUM(input_tokens), 0) FROM model_calls WHERE LOWER(COALESCE(model, '')) LIKE 'jev%'"
    ).fetchone()[0]
    total_in = sum(r["in_tokens"] for r in rows)
    total_out = sum(r["out_tokens"] for r in rows)
    print(f"{'用途':<18}{'次数':>6}{'失败':>6}{'平均ms':>9}{'最大ms':>9}{'输入tokens':>12}{'输出tokens':>12}")
    for r in rows:
        print(
            f"{r['purpose']:<18}{r['n']:>6}{r['failed']:>6}{r['avg_ms']:>9.0f}"
            f"{r['max_ms']:>9}{r['in_tokens']:>12}{r['out_tokens']:>12}"
        )
    line = f"合计输入 {total_in} tokens，输出 {total_out} tokens"
    if jev_tokens:
        line += f"（其中 Jev 输入 {jev_tokens} tokens ≈ ${jev_tokens / 1e6 * JEV_PRICE_PER_MTOK:.6f}）"
    print(line)
