"""命令行入口：分发 serve / doctor / app / check-email / organize / index / hear / service / 交互会话。"""
from __future__ import annotations

import argparse
import subprocess
import time
from datetime import datetime
from pathlib import Path

from alf.config import ROOT, Settings, load_dotenv, settings
from alf.connectors import ConnectorError, email_smtp
from alf.connectors.email_imap import ImapEmail
from alf.media import hearing, people, voice
from alf.memory import embed, retrieve
from alf.memory.organize import organize
from alf.models.decide import Decider, make_backend
from alf.models.llm import LLM, LLMError
from alf.runtime import doctor, service
from alf.storage import db
from .repl import chat, llm_for


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="alf", description="Alf 个人助手")
    offline_help = "用关键词规则代替在线判断，只用来试流程（没有真正的判断能力）"
    parser.add_argument("--offline", action="store_true", help=offline_help)
    sub = parser.add_subparsers(dest="command")
    p = sub.add_parser("serve", help="启动常驻服务：聊天网页 + 心跳")
    p.add_argument("--port", type=int, help="监听端口（默认取 ALF_WEB_PORT，再默认 8765）")
    p.add_argument("--offline", action="store_true", default=argparse.SUPPRESS, help=offline_help)
    p = sub.add_parser("doctor", help="检查 key、iMessage 权限和后台服务")
    p.add_argument("--send-test", action="store_true", help="顺便给你自己发一条测试 iMessage")
    sub.add_parser("app", help="打开 Alf.app（原生窗口；第一次会先编译）")
    sub.add_parser("check-email", help="自检邮箱配置（只读）")
    sub.add_parser("organize", help="整理旧记忆：补上主题和到期日（只改归类，不改内容）")
    sub.add_parser("index", help="下载按意思检索用的嵌入模型（约 490 MB），并给已有的记忆、对话、邮件建好索引")
    p = sub.add_parser("hear", help="听录音：下载语音模型（--setup），或者导入几段录音让它听")
    p.add_argument("files", nargs="*", help="要导入的录音文件（m4a、wav、mp3）；几个文件按顺序算是连着录的")
    p.add_argument("--setup", action="store_true", help="下载语音模型（约 200 MB，存到 ~/.cache/alf/voice）")
    p.add_argument("--at", help="第一个文件是什么时候开始录的，写成「2026-11-18 14:05」；不写就按文件的修改时间往前推")
    p.add_argument("--show", action="store_true", help="听完把转出来的话打印出来（默认只报数目）")
    p = sub.add_parser("service", help="把 Alf 注册成登录自启的后台服务（macOS）")
    p.add_argument("action", choices=["install", "uninstall", "status"])
    p.add_argument("--port", type=int)
    p.add_argument("--offline", action="store_true", default=argparse.SUPPRESS, help=offline_help)
    p.add_argument("--keep-awake", action="store_true", help="接着电源时不让 Mac 睡眠")
    args = parser.parse_args(argv)

    load_dotenv()
    cfg = settings()
    if args.command == "serve":
        from alf.runtime.server import serve

        llm_backend = llm_for(cfg, args.offline)
        serve(cfg, make_backend(args.offline, llm_backend, cfg=cfg), args.port or cfg.web_port, llm_backend)
        return 0
    if args.command == "doctor":
        return doctor.run(cfg, send_test=args.send_test)
    if args.command == "app":
        return open_app(cfg)
    if args.command == "check-email":
        return check_email(cfg)
    if args.command == "organize":
        return organize_memory(cfg, offline=args.offline)
    if args.command == "index":
        return build_index(cfg)
    if args.command == "hear":
        return hear(cfg, args.files, setup=args.setup, at=args.at, show=args.show)
    if args.command == "service":
        if args.action == "install":
            return service.install(args.port or cfg.web_port, offline=args.offline, keep_awake=args.keep_awake)
        return service.uninstall() if args.action == "uninstall" else service.status()
    return chat(cfg, offline=args.offline)


def build_index(cfg: Settings) -> int:
    if embed.files() is None:
        print(f"下载嵌入模型 {embed.MODEL}（约 490 MB，存到 ~/.cache/huggingface）……")
        try:
            embed.files(download=True)
        except Exception as e:
            print(f"没下载成：{e}")
            return 1
    embedder = embed.default()
    if embedder is None:
        print("嵌入模型用不了（缺 onnxruntime？运行 uv sync 试试）。")
        return 1
    conn = db.connect(cfg.db_path)
    try:
        while True:
            done = retrieve.sync(conn, embedder, int(datetime.now(cfg.tz).timestamp()))
            if done["embedded"]:
                print(f"  算了 {done['embedded']} 条，还剩 {done['left']} 条")
            if not done["left"]:
                break
        label = {"fact": "记忆", "chunk": "对话片段", "mail": "邮件", "heard": "听到的话", "event": "每天的事"}
        print("索引好了：" + "，".join(f"{label[k]} {v['embedded']}/{v['total']}" for k, v in retrieve.coverage(conn, embedder.name).items()))
    finally:
        conn.close()
    return 0


def hear(cfg: Settings, files: list[str], *, setup: bool, at: str | None, show: bool) -> int:
    if setup:
        try:
            voice.download()
        except Exception as e:
            print(f"没下载成：{e}")
            return 1
    ears = voice.default()
    conn = db.connect(cfg.db_path)
    try:
        now = datetime.now(cfg.tz)
        if not files:
            s = hearing.status(conn, cfg, now)
            print(
                ("语音模型在本机。" if s["models"] else "语音模型还没下载，运行 uv run alf hear --setup。")
                + f"今天听了 {s['today_minutes']} 分钟（人声 {s['today_speech_minutes']} 分钟），记下 {s['today_lines']} 句；"
                + f"还有 {s['waiting']} 段没听；认识 {s['people']} 个人，另有 {s['unnamed']} 个没名字的声音。"
            )
            return 0
        if ears is None:
            print("语音模型还没下载，先运行 uv run alf hear --setup。")
            return 1
        try:
            start = datetime.strptime(at, "%Y-%m-%d %H:%M").replace(tzinfo=cfg.tz).timestamp() if at else None
        except ValueError:
            print("--at 写成「2026-11-18 14:05」这种格式。")
            return 1
        before = conn.execute("SELECT COALESCE(MAX(id), 0) FROM utterances").fetchone()[0]
        for name in files:
            path = Path(name).expanduser()
            seconds = voice.duration(path) if path.is_file() else None
            if not seconds:
                print(f"{path.name}：读不出来，跳过")
                continue
            began = start if start is not None else path.stat().st_mtime - seconds
            try:
                got = hearing.receive(conn, cfg, path, began, "import", int(now.timestamp()))
            except voice.VoiceError as e:
                print(f"{path.name}：{e}")
                continue
            print(f"{path.name}：{'收下了' if got else '以前收过，跳过'}（{seconds / 60:.1f} 分钟）")
            start = began + seconds if start is not None else None
        done = hearing.hear_pending(conn, cfg, ears, budget=3600, clock=lambda: time.time() + hearing.SETTLE)
        print(
            f"听了 {done['seconds'] / 60:.1f} 分钟（人声 {done['speech'] / 60:.1f} 分钟），记下 {done['lines']} 句。"
            "后台会在对话说完二十分钟后把它们整理成「每天的事」。"
        )
        if show:
            names = people.labels(conn)
            for u in conn.execute("SELECT * FROM utterances WHERE id > ? ORDER BY started_at", (before,)):
                print(f"  {datetime.fromtimestamp(u['started_at'], cfg.tz):%m-%d %H:%M:%S} {names.get(u['person_id'], '有人')}：{u['text']}")
    finally:
        conn.close()
    return 0


def organize_memory(cfg: Settings, offline: bool) -> int:
    backend = llm_for(cfg, offline)
    if backend is None:
        print("整理记忆要用到生成式模型：先在设置里填好 key。")
        return 1
    conn = db.connect(cfg.db_path)
    try:
        changes = organize(conn, LLM(backend, conn), Decider(make_backend(offline, backend, cfg=cfg), conn), cfg, datetime.now(cfg.tz))
    except LLMError as e:
        print(f"没整理成：{e}")
        return 1
    finally:
        conn.close()
    print("\n".join(changes) if changes else "没有需要整理的：记忆都已经归好类了。")
    return 0


def open_app(cfg: Settings | None = None) -> int:
    bundle = ROOT / "Alf.app"
    port = cfg.web_port if cfg else 8765
    if not bundle.exists():
        print("第一次使用，先编译 Alf.app（需要 Xcode 或命令行工具）…")
        if subprocess.run([str(ROOT / "app" / "build.sh")], check=False).returncode != 0:
            print(f"编译失败。可以先用浏览器打开 http://127.0.0.1:{port}")
            return 1
    cmd = ["open", str(bundle)]
    if port != 8765:
        cmd += ["--args", "--url", f"http://127.0.0.1:{port}/"]
    return subprocess.run(cmd, check=False).returncode


def check_email(cfg: Settings) -> int:
    if not cfg.mailboxes:
        print("还没接入邮箱：在 Alf 的设置页「邮箱」里填地址和授权码，或在 .env 里填 ALF_GMAIL_USER / ALF_GMAIL_PASSWORD 等（见 .env.example）。")
        return 1
    problems = 0
    for box in cfg.mailboxes:
        try:
            items = ImapEmail(box).preview(3)
        except ConnectorError as e:
            print(f"✗ {box.label}（{box.user}）：{e}")
            problems += 1
            continue
        print(f"✓ {box.label}（{box.user}）收信正常。最新 {len(items)} 封（只读，没有标成已读，也没有发给模型）：")
        for item in items:
            print(f"    · {item.title}\n      {item.sender}")
        try:
            email_smtp.check(box)
            print("  ✓ 发信登录正常（没有发出任何邮件）")
        except ConnectorError as e:
            print(f"  ✗ 发信：{e}")
            problems += 1
    return 1 if problems else 0
