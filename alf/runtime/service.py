"""让 Alf 常驻：注册成 macOS 的 LaunchAgent。"""
from __future__ import annotations

import os
import plistlib
import subprocess
import sys
import time
from pathlib import Path

from alf.config import ROOT
from . import doctor

LABEL = "com.alf.agent"
PLIST = Path.home() / "Library" / "LaunchAgents" / f"{LABEL}.plist"
PROTECTED = ("Desktop", "Documents", "Downloads")


def build_plist(python: Path, root: Path, port: int, *, offline: bool = False, keep_awake: bool = False) -> dict:
    args = [str(python), "-m", "alf", "serve", "--port", str(port)]
    if offline:
        args.append("--offline")
    if keep_awake:
        args = ["/usr/bin/caffeinate", "-s", *args]
    log = str(root / "data" / "alf.log")
    return {
        "Label": LABEL,
        "ProgramArguments": args,
        "WorkingDirectory": str(root),
        "RunAtLoad": True,
        "KeepAlive": True,
        "ThrottleInterval": 30,
        "StandardOutPath": log,
        "StandardErrorPath": log,
        "EnvironmentVariables": {"PYTHONUNBUFFERED": "1"},
    }


def _domain() -> str:
    return f"gui/{os.getuid()}"


def _launchctl(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["launchctl", *args], capture_output=True, text=True, check=False)


def _replace_service(sleep=time.sleep) -> subprocess.CompletedProcess:
    target = f"{_domain()}/{LABEL}"
    _launchctl("bootout", target)
    for _ in range(20):
        if _launchctl("print", target).returncode != 0:
            break
        sleep(0.5)
    r = _launchctl("bootstrap", _domain(), str(PLIST))
    for _ in range(5):
        if r.returncode == 0:
            return r
        sleep(1.0)
        r = _launchctl("bootstrap", _domain(), str(PLIST))
    if r.returncode != 0 and _launchctl("print", target).returncode == 0:
        return _launchctl("kickstart", "-k", target)
    return r


def wait_ready(port: int, timeout: float = 40.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if doctor.fetch_status(port, timeout=2.0) is not None:
            return True
        time.sleep(0.5)
    return False


def install(port: int, *, offline: bool, keep_awake: bool) -> int:
    if sys.platform != "darwin":
        print("常驻安装目前只支持 macOS（launchd）。其他系统请用 systemd 之类跑 `alf serve`。")
        return 1
    (ROOT / "data").mkdir(exist_ok=True)
    PLIST.parent.mkdir(parents=True, exist_ok=True)
    PLIST.write_bytes(plistlib.dumps(build_plist(Path(sys.executable), ROOT, port, offline=offline, keep_awake=keep_awake)))
    r = _replace_service()
    if r.returncode != 0:
        print(f"注册失败：{r.stderr.strip() or r.stdout.strip()}")
        return 1
    print(f"已注册为登录自启服务：{PLIST}")
    print(f"界面：http://127.0.0.1:{port}    日志：{ROOT / 'data' / 'alf.log'}")
    if wait_ready(port):
        print("服务已就绪。")
        return 0
    print("服务还没有响应，用 `alf service status` 看日志。")
    try:
        inside = ROOT.relative_to(Path.home()).parts[:1]
    except ValueError:
        inside = ()
    if inside and inside[0] in PROTECTED:
        print(
            f"项目在 ~/{inside[0]} 里：macOS 可能弹窗问是否允许 python 访问该文件夹，请点允许。\n"
            "如果日志里有 Operation not permitted，把项目移出这个文件夹再装一次。"
        )
    return 1


def uninstall() -> int:
    _launchctl("bootout", f"{_domain()}/{LABEL}")
    PLIST.unlink(missing_ok=True)
    print("已停止并取消登录自启。数据和日志都还在 data/ 里。")
    return 0


def parse_print(output: str) -> dict[str, str]:
    fields: dict[str, str] = {}
    for line in output.splitlines():
        key, sep, value = line.partition(" = ")
        if sep:
            fields.setdefault(key.strip(), value.strip())
    return fields


def status() -> int:
    r = _launchctl("print", f"{_domain()}/{LABEL}")
    if r.returncode != 0:
        print("没有注册常驻服务。用 `alf service install` 注册。")
        return 1
    fields = parse_print(r.stdout)
    print(f"状态：{fields.get('state', '未知')}    pid：{fields.get('pid', '—')}    上次退出码：{fields.get('last exit code', '—')}")
    log = ROOT / "data" / "alf.log"
    if log.exists():
        print(f"--- {log} 最后 10 行")
        print("\n".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-10:]))
    return 0
