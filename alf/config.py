"""运行配置，全部来自环境变量：同一份代码既能当终端程序跑，也能当常驻服务跑。"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import time
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from alf.text import clean

ROOT = Path(__file__).resolve().parents[1]


def _initial_tz(data_dir: Path) -> ZoneInfo:
    """启动时读取初始时区：优先 <data_dir>/prompts/location.md 或 ALF_TZ，回退至内置 location.md。"""
    for candidate in (data_dir / "prompts" / "location.md", ROOT / "alf" / "prompts" / "location.md"):
        if not candidate.is_file():
            continue
        if candidate.parent.parent == ROOT / "alf" and os.getenv("ALF_TZ"):
            break
        try:
            lines = candidate.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        in_tz = False
        for raw in lines:
            s = raw.strip()
            if s.startswith("## "):
                in_tz = s[3:].strip() == "时区"
                continue
            if in_tz and s and not s.startswith("<!--"):
                try:
                    return ZoneInfo(clean(s))
                except (ZoneInfoNotFoundError, KeyError, ValueError):
                    break
    try:
        return ZoneInfo(os.getenv("ALF_TZ", "Australia/Sydney"))
    except (ZoneInfoNotFoundError, KeyError, ValueError):
        return ZoneInfo("Australia/Sydney")


def env_file() -> Path:
    """配置文件的位置。默认是项目里的 .env；ALF_ENV_FILE 可以指到别处（比如起一个隔离的演示实例）。"""
    return Path(os.getenv("ALF_ENV_FILE") or ROOT / ".env").expanduser()


def read_dotenv(path: Path | None = None) -> dict[str, str]:
    """解析 .env 键值，不改动当前进程的 os.environ。"""
    path = path or env_file()
    values: dict[str, str] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, _, value = line.partition("=")
                values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def load_dotenv(path: Path | None = None) -> None:
    """读取 .env 写入 os.environ：环境里已有的变量优先，空值当作没写。"""
    for key, value in read_dotenv(path).items():
        if value:
            os.environ.setdefault(key, value)


def update_dotenv(path: Path, changes: dict[str, str]) -> None:
    """把几项配置写进 .env：已有的行原地改，没有的追加在末尾，注释和其他行不动。写完收紧权限至 0600。"""
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    pending = dict(changes)
    for i, line in enumerate(lines):
        key = line.partition("=")[0].strip()
        if key in pending and not line.lstrip().startswith("#"):
            lines[i] = f"{key}={pending.pop(key)}"
    lines += [f"{key}={value}" for key, value in pending.items()]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    path.chmod(0o600)


@dataclass(frozen=True)
class EmailConfig:
    host: str
    user: str
    password: str = field(repr=False)
    port: int = 993
    ssl: bool = True
    mailbox: str = "INBOX"
    every: float = 300
    triage: bool = True
    notify_threshold: float = 0.6
    max_per_run: int = 30
    name: str = "email"
    label: str = "邮箱"
    smtp_host: str = ""
    smtp_port: int = 465
    smtp_ssl: bool = True


MAIL_PROVIDERS = {
    "gmail": ("Gmail", "imap.gmail.com", "smtp.gmail.com"),
    "163": ("163 邮箱", "imap.163.com", "smtp.163.com"),
    "qq": ("QQ 邮箱", "imap.qq.com", "smtp.qq.com"),
}


@dataclass(frozen=True)
class LLMConfig:
    api_key: str = field(repr=False)
    base_url: str = "https://api.deepseek.com"
    model: str = "deepseek-flash"
    timeout: float = 40.0
    provider: str = "deepseek"
    extra_headers: tuple[tuple[str, str], ...] = field(default=(), repr=False)
    thinking: bool | None = None


@dataclass(frozen=True)
class IMessageConfig:
    owners: tuple[str, ...]
    db_path: Path = Path.home() / "Library" / "Messages" / "chat.db"
    poll: float = 1.5
    attachments_root: Path = Path.home() / "Library" / "Messages" / "Attachments"


@dataclass(frozen=True)
class TelegramConfig:
    bot_token: str = field(repr=False)
    allowed_chat_ids: tuple[str, ...]
    poll: float = 2.0
    api_base: str = "https://api.telegram.org"


@dataclass(frozen=True)
class Settings:
    tz: ZoneInfo
    db_path: Path
    attachment_dir: Path
    decision_threshold: float
    fact_side_threshold: float
    default_hour: int
    asr_model: str
    asr_language: str | None
    asr_low_confidence: float
    web_port: int = 8765
    heartbeat_tick: float = 5.0
    reminder_every: float = 10.0
    briefing_at: time | None = None
    email: EmailConfig | None = None
    emails: tuple[EmailConfig, ...] = ()
    llm: LLMConfig | None = None
    extract_llm: LLMConfig | None = None
    imessage: IMessageConfig | None = None
    telegram: TelegramConfig | None = None
    digest_at: time | None = None
    memory_dir: Path | None = None

    @property
    def resolved_memory_dir(self) -> Path:
        if self.memory_dir is not None:
            return self.memory_dir
        if env := os.getenv("ALF_MEMORY_DIR", "").strip():
            return Path(env).expanduser()
        return self.db_path.parent / "memory"

    @property
    def mailboxes(self) -> tuple[EmailConfig, ...]:
        return (*self.emails, *((self.email,) if self.email else ()))

    @property
    def push_channel(self) -> str | None:
        if self.imessage:
            return "imessage"
        if self.telegram:
            return "telegram"
        return None


def _hhmm(value: str) -> time | None:
    value = value.strip().lower()
    if value in ("", "off", "none", "no"):
        return None
    hour, _, minute = value.partition(":")
    return time(int(hour), int(minute or 0))


def _flag(name: str, default: bool) -> bool:
    value = os.getenv(name)
    return default if value is None else value.strip().lower() not in ("0", "false", "no", "off")


def _mail_common() -> dict:
    return {"every": float(os.getenv("ALF_EMAIL_EVERY", "300")), "triage": _flag("ALF_EMAIL_TRIAGE", True),
            "notify_threshold": float(os.getenv("ALF_EMAIL_NOTIFY_THRESHOLD", "0.6"))}


def _email() -> EmailConfig | None:
    host, user, password = (os.getenv(f"ALF_EMAIL_{k}") for k in ("HOST", "USER", "PASSWORD"))
    if not (host and user and password):
        return None
    return EmailConfig(
        host=host, user=user, password=password,
        port=int(os.getenv("ALF_EMAIL_PORT", "993")),
        ssl=_flag("ALF_EMAIL_SSL", True),
        mailbox=os.getenv("ALF_EMAIL_MAILBOX", "INBOX"),
        smtp_host=os.getenv("ALF_EMAIL_SMTP_HOST", ""),
        smtp_port=int(os.getenv("ALF_EMAIL_SMTP_PORT", "465")),
        smtp_ssl=_flag("ALF_EMAIL_SMTP_SSL", True),
        **_mail_common(),
    )


def _emails() -> tuple[EmailConfig, ...]:
    out = []
    for key, (label, imap_host, smtp_host) in MAIL_PROVIDERS.items():
        user, password = os.getenv(f"ALF_{key.upper()}_USER", "").strip(), os.getenv(f"ALF_{key.upper()}_PASSWORD", "")
        if user and password:
            out.append(EmailConfig(host=imap_host, user=user, password=password.replace(" ", "") if key == "gmail" else password.strip(),
                                   name=f"email.{key}", label=label, smtp_host=smtp_host, **_mail_common()))
    return tuple(out)


def normalize_handle(handle: str) -> str:
    """iMessage 地址的统一写法：邮箱小写；电话去掉空格、横线和括号。"""
    handle = handle.strip()
    if "@" in handle:
        return handle.lower()
    return "".join(ch for ch in handle if ch.isdigit() or ch == "+")


def _llm() -> LLMConfig | None:
    provider = (os.getenv("ALF_LLM_PROVIDER") or ("anthropic" if os.getenv("ANTHROPIC_API_KEY") and not os.getenv("DEEPSEEK_API_KEY") else "deepseek")).strip().lower()
    if provider == "ollama":
        return LLMConfig(
            api_key=os.getenv("ALF_LLM_API_KEY", ""),
            base_url=os.getenv("ALF_LLM_BASE_URL", "http://127.0.0.1:11434/v1").rstrip("/"),
            model=os.getenv("ALF_LLM_MODEL", "qwen2.5:14b"),
            provider="ollama",
        )
    if provider == "anthropic":
        key = os.getenv("ALF_LLM_API_KEY") or os.getenv("ANTHROPIC_API_KEY")
        if not key:
            return None
        return LLMConfig(
            api_key=key,
            base_url=os.getenv("ALF_LLM_BASE_URL") or os.getenv("ANTHROPIC_BASE_URL", "https://api.anthropic.com"),
            model=os.getenv("ALF_LLM_MODEL", "claude-sonnet-4-20250514"),
            provider="anthropic",
        )
    key = os.getenv("ALF_LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY")
    if not key:
        return None
    default_url = "https://api.deepseek.com" if provider == "deepseek" else "https://api.openai.com/v1"
    return LLMConfig(
        api_key=key,
        base_url=(os.getenv("ALF_LLM_BASE_URL") or os.getenv("DEEPSEEK_BASE_URL") or default_url).rstrip("/"),
        model=os.getenv("ALF_LLM_MODEL") or os.getenv("DEEPSEEK_MODEL", "deepseek-flash"),
        provider=provider,
    )


def _extract_llm(primary: LLMConfig | None) -> LLMConfig | None:
    """可选的后台记忆抽取专用模型配置（如 deepseek-reasoner）：未配置 ALF_EXTRACT_MODEL 时返回 None，保持默认行为。"""
    model = (os.getenv("ALF_EXTRACT_MODEL") or os.getenv("ALF_LLM_EXTRACT_MODEL") or "").strip()
    if not model:
        return None
    provider = (os.getenv("ALF_EXTRACT_PROVIDER") or (primary.provider if primary else "deepseek")).strip().lower()
    raw_thinking = os.getenv("ALF_EXTRACT_THINKING")
    thinking = None if raw_thinking is None else (raw_thinking.strip().lower() not in ("0", "false", "no", "off"))
    timeout = float(os.getenv("ALF_EXTRACT_TIMEOUT", "90"))
    if provider == "ollama":
        base = os.getenv("ALF_EXTRACT_BASE_URL") or (primary.base_url if primary and primary.provider == "ollama" else "http://127.0.0.1:11434/v1")
        return LLMConfig(
            api_key=os.getenv("ALF_EXTRACT_API_KEY", ""),
            base_url=base.rstrip("/"),
            model=model,
            timeout=timeout,
            provider="ollama",
            thinking=thinking,
        )
    if provider == "anthropic":
        key = os.getenv("ALF_EXTRACT_API_KEY") or (primary.api_key if primary and primary.provider == "anthropic" else os.getenv("ANTHROPIC_API_KEY") or os.getenv("ALF_LLM_API_KEY"))
        if not key:
            return None
        base = os.getenv("ALF_EXTRACT_BASE_URL") or (primary.base_url if primary and primary.provider == "anthropic" else os.getenv("ANTHROPIC_BASE_URL", "https://api.anthropic.com"))
        return LLMConfig(api_key=key, base_url=base.rstrip("/"), model=model, timeout=timeout, provider="anthropic", thinking=thinking)
    key = os.getenv("ALF_EXTRACT_API_KEY") or (primary.api_key if primary else None) or os.getenv("ALF_LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY")
    if not key:
        return None
    default_url = "https://api.deepseek.com" if provider == "deepseek" else "https://api.openai.com/v1"
    base = os.getenv("ALF_EXTRACT_BASE_URL") or (primary.base_url if primary and primary.provider == provider else None) or os.getenv("DEEPSEEK_BASE_URL") or default_url
    return LLMConfig(api_key=key, base_url=base.rstrip("/"), model=model, timeout=timeout, provider=provider, thinking=thinking)


def _imessage() -> IMessageConfig | None:
    owners = tuple(h for h in (normalize_handle(x) for x in os.getenv("ALF_IMESSAGE_OWNER", "").split(",")) if h)
    if not owners:
        return None
    db_path = os.getenv("ALF_IMESSAGE_DB")
    return IMessageConfig(owners=owners, **({"db_path": Path(db_path).expanduser()} if db_path else {}))


def _telegram() -> TelegramConfig | None:
    token = os.getenv("ALF_TELEGRAM_BOT_TOKEN", "").strip()
    chats = tuple(c.strip() for c in os.getenv("ALF_TELEGRAM_ALLOWED_CHATS", "").split(",") if c.strip())
    if not (token and chats):
        return None
    return TelegramConfig(bot_token=token, allowed_chat_ids=chats)


def settings() -> Settings:
    data = Path(os.getenv("ALF_DATA_DIR", ROOT / "data"))
    mem_env = os.getenv("ALF_MEMORY_DIR", "").strip()
    primary_llm = _llm()
    return Settings(
        tz=_initial_tz(data),
        db_path=data / "alf.db",
        attachment_dir=data / "attachments",
        memory_dir=Path(mem_env).expanduser() if mem_env else data / "memory",
        decision_threshold=float(os.getenv("ALF_DECISION_THRESHOLD", "0.6")),
        fact_side_threshold=float(os.getenv("ALF_FACT_SIDE_THRESHOLD", "0.8")),
        default_hour=int(os.getenv("ALF_DEFAULT_HOUR", "9")),
        asr_model=os.getenv("ALF_ASR_MODEL", "small"),
        asr_language=os.getenv("ALF_ASR_LANGUAGE") or None,
        asr_low_confidence=float(os.getenv("ALF_ASR_LOW_CONFIDENCE", "0.6")),
        web_port=int(os.getenv("ALF_WEB_PORT", "8765")),
        heartbeat_tick=float(os.getenv("ALF_HEARTBEAT_TICK", "5")),
        reminder_every=float(os.getenv("ALF_REMINDER_EVERY", "10")),
        briefing_at=_hhmm(os.getenv("ALF_BRIEFING_AT", "08:00")),
        email=_email(),
        emails=_emails(),
        llm=primary_llm,
        extract_llm=_extract_llm(primary_llm),
        imessage=_imessage(),
        telegram=_telegram(),
        digest_at=_hhmm(os.getenv("ALF_DIGEST_AT", "21:30")),
    )
