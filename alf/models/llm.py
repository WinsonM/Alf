"""模型无关的生成式模型层：底座只依赖 LLMBackend 协议，不绑定单一厂商。

支持 OpenAI 兼容协议（DeepSeek、OpenAI、OpenRouter 等）、Anthropic Messages API、本机 Ollama，以及按角色路由。
"""
from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass, field, replace
from typing import Any, Protocol

import httpx

from alf.config import LLMConfig, Settings

RETRYABLE = {408, 429, 500, 503, 504}
RETRY_WAITS = (1.0, 3.0)

PURPOSE_ROLES = {
    "judge.route": "judge",
    "judge.evidence": "judge",
    "judge.self": "judge",
    "judge.sharing": "judge",
    "chat": "act",
    "chat.style_review": "say",
    "proactive.think": "say",
    "briefing": "say",
    "followup.word": "say",
    "reword": "say",
    "search": "act",
    "memory.compact": "compact",
    "memory.extract": "compact",
    "memory.moments": "compact",
    "memory.organize": "compact",
    "skill.distill": "compact",
    "inbox.assess": "act",
    "inbox.digest": "compact",
    "heard.days": "compact",
    "impressions.form": "compact",
    "lessons.propose": "compact",
}


class LLMError(RuntimeError):
    """模型这次没答上来。消息是给用户看的。"""


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict | None


@dataclass
class LLMReply:
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    message: dict = field(default_factory=dict)
    usage: dict = field(default_factory=dict)
    finish_reason: str | None = None


class LLMBackend(Protocol):
    name: str
    model: str

    def complete(
        self,
        messages: list[dict],
        *,
        tools: list[dict] | None = None,
        json_mode: bool = False,
        max_tokens: int = 1024,
        temperature: float | None = None,
        presence_penalty: float | None = None,
    ) -> LLMReply: ...


def _error_message(r: httpx.Response) -> str:
    try:
        return str(r.json()["error"]["message"])[:200]
    except Exception:
        return r.text[:200]


def _post_with_retry(
    client: httpx.Client,
    url: str,
    headers: dict[str, str],
    body: dict[str, Any],
    *,
    label: str,
    key_hint: str,
    sleep=time.sleep,
) -> dict:
    """统一的 HTTP POST + 重试与错误转换状态机。"""
    last = "没有响应"
    for attempt in range(len(RETRY_WAITS) + 1):
        try:
            r = client.post(url, headers=headers, json=body)
        except httpx.TimeoutException:
            last = f"{label} 响应超时"
        except httpx.HTTPError as e:
            last = f"连不上 {label}（{type(e).__name__}）"
        else:
            if r.status_code == 200:
                try:
                    return r.json()
                except ValueError as e:
                    raise LLMError(f"{label} 返回的不是 JSON") from e
            detail = _error_message(r)
            if r.status_code == 401:
                raise LLMError(f"{label} 的 API key 无效，检查 .env 里的 {key_hint}")
            if r.status_code == 402:
                raise LLMError(f"{label} 账户余额不足，需要充值")
            if r.status_code not in RETRYABLE:
                raise LLMError(f"{label} 拒绝了请求（{r.status_code}）：{detail}")
            last = f"{label} 限流了" if r.status_code == 429 else f"{label} 服务端出错（{r.status_code}）"
        if attempt < len(RETRY_WAITS):
            sleep(RETRY_WAITS[attempt])
    raise LLMError(last)


def is_reasoning_model(model: str) -> bool:
    """识别原生推理/思考模型（如 deepseek-reasoner、o1/o3/o4、qwq、*-r1），避免对其强制关闭 thinking。"""
    m = (model or "").strip().lower()
    return "reasoner" in m or m.startswith(("o1", "o3", "o4", "qwq")) or "-r1" in m or m.endswith("/r1")


class OpenAICompatBackend:
    """通用 OpenAI Chat Completions 兼容适配器。"""

    def __init__(self, cfg: LLMConfig, client: httpx.Client | None = None, sleep=time.sleep,
                 *, disable_thinking: bool = False, thinking_mode: str | None = None):
        self.name = getattr(cfg, "provider", None) or "openai_compat"
        self.model = cfg.model
        self._provider = self.name
        self._thinking_mode = thinking_mode if thinking_mode is not None else ("disabled" if disable_thinking else None)
        self._url = f"{cfg.base_url.rstrip('/')}/chat/completions"
        headers = dict(getattr(cfg, "extra_headers", ()) or ())
        if cfg.api_key:
            headers.setdefault("Authorization", f"Bearer {cfg.api_key}")
        self._headers = headers
        self._client = client or httpx.Client(timeout=httpx.Timeout(cfg.timeout, connect=10.0))
        self._sleep = sleep

    @property
    def _label(self) -> str:
        return "DeepSeek" if self._provider == "deepseek" else self._provider

    def complete(
        self,
        messages,
        *,
        tools=None,
        json_mode=False,
        max_tokens=1024,
        temperature=None,
        presence_penalty: float | None = None,
    ) -> LLMReply:
        body: dict[str, Any] = {"model": self.model, "messages": messages, "max_tokens": max_tokens, "stream": False}
        if self._thinking_mode is not None:
            body["thinking"] = {"type": self._thinking_mode}
        if tools:
            body["tools"] = tools
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        if temperature is not None:
            body["temperature"] = temperature
        if presence_penalty is not None:
            body["presence_penalty"] = presence_penalty
        hint = "DEEPSEEK_API_KEY" if self._provider == "deepseek" else "ALF_LLM_API_KEY"
        data = _post_with_retry(self._client, self._url, self._headers, body, label=self._label, key_hint=hint, sleep=self._sleep)
        if isinstance(data.get("error"), dict) and not data.get("choices"):
            raise LLMError(f"{self._label} 出错了：{str(data['error'].get('message') or data['error'])[:120]}")
        try:
            choice = data["choices"][0]
            message = choice["message"]
        except (KeyError, IndexError, TypeError) as e:
            raise LLMError(f"{self._label} 返回了看不懂的内容") from e
        if choice.get("finish_reason") == "content_filter":
            raise LLMError(f"这条内容被 {self._label} 的内容审核拦下了")
        calls = []
        for c in message.get("tool_calls") or []:
            fn = c.get("function") or {}
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except json.JSONDecodeError:
                args = None
            calls.append(ToolCall(c.get("id", ""), fn.get("name", ""), args if isinstance(args, dict) else None))
        usage = data.get("usage") or {}
        prompt_details = usage.get("prompt_tokens_details") or {}
        cached = usage.get("prompt_cache_hit_tokens")
        if cached is None and isinstance(prompt_details, dict):
            cached = prompt_details.get("cached_tokens")
        return LLMReply(
            content=message.get("content") or "",
            tool_calls=calls,
            message=message,
            usage={"model": data.get("model", self.model), "input_tokens": usage.get("prompt_tokens"),
                   "output_tokens": usage.get("completion_tokens"), "cached_tokens": cached},
            finish_reason=choice.get("finish_reason"),
        )


class DeepSeek(OpenAICompatBackend):
    """DeepSeek 适配器（常规对话默认关闭思考模式；deepseek-reasoner 或显式开启 thinking 时保留思考能力）。"""

    name = "deepseek"

    def __init__(self, cfg: LLMConfig, client: httpx.Client | None = None, sleep=time.sleep):
        explicit = getattr(cfg, "thinking", None)
        reasoner = is_reasoning_model(cfg.model)
        if explicit is True:
            mode = None if reasoner else "enabled"
        elif explicit is False:
            mode = "disabled"
        else:
            mode = None if reasoner else "disabled"
        super().__init__(cfg, client=client, sleep=sleep, thinking_mode=mode)
        self.name = "deepseek"
        self._provider = "deepseek"


class OllamaBackend(OpenAICompatBackend):
    """本机 Ollama 适配器（无需 API key）。"""

    name = "ollama"

    def __init__(self, cfg: LLMConfig, client: httpx.Client | None = None, sleep=time.sleep):
        super().__init__(cfg, client=client, sleep=sleep, disable_thinking=False)
        self.name = "ollama"
        self._provider = "ollama"


class AnthropicBackend:
    """Anthropic 原生 Messages API 适配器。"""

    name = "anthropic"
    API_VERSION = "2023-06-01"

    def __init__(self, cfg: LLMConfig, client: httpx.Client | None = None, sleep=time.sleep):
        self.model = cfg.model
        base = cfg.base_url.rstrip("/")
        self._url = base if base.endswith("/messages") else f"{base}/v1/messages"
        self._headers = {
            "x-api-key": cfg.api_key,
            "anthropic-version": self.API_VERSION,
            "content-type": "application/json",
            **dict(cfg.extra_headers),
        }
        self._client = client or httpx.Client(timeout=httpx.Timeout(cfg.timeout, connect=10.0))
        self._sleep = sleep

    def complete(
        self,
        messages,
        *,
        tools=None,
        json_mode=False,
        max_tokens=1024,
        temperature=None,
        presence_penalty: float | None = None,
    ) -> LLMReply:
        _ = presence_penalty
        system_parts: list[str] = []
        converted: list[dict] = []
        for msg in messages:
            role = msg.get("role")
            content = msg.get("content")
            if role == "system":
                system_parts.append(str(content or ""))
                continue
            if role == "tool":
                block = {"type": "tool_result", "tool_use_id": msg.get("tool_call_id", ""), "content": str(content or "")}
                if converted and converted[-1]["role"] == "user" and isinstance(converted[-1]["content"], list) \
                        and all(b.get("type") == "tool_result" for b in converted[-1]["content"]):
                    converted[-1]["content"].append(block)
                else:
                    converted.append({"role": "user", "content": [block]})
                continue
            if role == "assistant" and msg.get("tool_calls"):
                blocks: list[dict] = []
                if content:
                    blocks.append({"type": "text", "text": str(content)})
                for tc in msg["tool_calls"]:
                    fn = tc.get("function") or {}
                    try:
                        parsed = json.loads(fn.get("arguments") or "{}")
                    except json.JSONDecodeError:
                        parsed = {}
                    blocks.append({"type": "tool_use", "id": tc.get("id", ""), "name": fn.get("name", ""), "input": parsed})
                converted.append({"role": "assistant", "content": blocks})
                continue
            converted.append({"role": role, "content": _anthropic_content(content)})

        if json_mode:
            system_parts.append("Respond with a single valid JSON object only, with no markdown code fences.")
        body: dict[str, Any] = {"model": self.model, "max_tokens": max_tokens, "messages": converted}
        if system_parts:
            body["system"] = "\n\n".join(p for p in system_parts if p)
        if temperature is not None:
            body["temperature"] = temperature
        if tools:
            body["tools"] = [
                {"name": t["function"]["name"], "description": t["function"].get("description", ""),
                 "input_schema": t["function"].get("parameters", {"type": "object", "properties": {}})}
                for t in tools
            ]
        data = _post_with_retry(
            self._client, self._url, self._headers, body,
            label="Anthropic", key_hint="ANTHROPIC_API_KEY", sleep=self._sleep,
        )
        text_chunks: list[str] = []
        calls: list[ToolCall] = []
        openai_tool_calls: list[dict] = []
        for block in data.get("content") or []:
            if block.get("type") == "text":
                text_chunks.append(block.get("text") or "")
            elif block.get("type") == "tool_use":
                args = block.get("input") if isinstance(block.get("input"), dict) else None
                call_id, name = str(block.get("id", "")), str(block.get("name", ""))
                calls.append(ToolCall(call_id, name, args))
                openai_tool_calls.append({
                    "id": call_id, "type": "function",
                    "function": {"name": name, "arguments": json.dumps(args or {}, ensure_ascii=False)},
                })
        content_text = "\n".join(t for t in text_chunks if t).strip()
        if json_mode:
            content_text = strip_json_fence(content_text)
        usage = data.get("usage") or {}
        assistant_msg: dict[str, Any] = {"role": "assistant", "content": content_text}
        if openai_tool_calls:
            assistant_msg["tool_calls"] = openai_tool_calls
        return LLMReply(
            content=content_text,
            tool_calls=calls,
            message=assistant_msg,
            usage={"model": data.get("model", self.model), "input_tokens": usage.get("input_tokens"),
                   "output_tokens": usage.get("output_tokens"), "cached_tokens": usage.get("cache_read_input_tokens")},
            finish_reason=data.get("stop_reason"),
        )


def _anthropic_content(content: Any) -> Any:
    if not isinstance(content, list):
        return str(content or "")
    out = []
    for part in content:
        if part.get("type") == "text":
            out.append({"type": "text", "text": part.get("text", "")})
        elif part.get("type") == "image_url":
            url = (part.get("image_url") or {}).get("url", "")
            if url.startswith("data:") and ";base64," in url:
                header, _, b64 = url.partition(";base64,")
                media_type = header.removeprefix("data:") or "image/jpeg"
                out.append({"type": "image", "source": {"type": "base64", "media_type": media_type, "data": b64}})
    return out or ""


def strip_json_fence(text: str) -> str:
    s = text.strip()
    if s.startswith("```"):
        s = s.split("\n", 1)[1] if "\n" in s else s[3:]
        if s.endswith("```"):
            s = s[:-3]
    return s.strip()


def record_model_call(
    conn: sqlite3.Connection,
    purpose: str,
    model: str | None,
    latency_ms: int,
    ok: bool,
    error: str | None,
    *,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
    cached_tokens: int | None = None,
) -> None:
    """统一写入 model_calls 遥测表（LLM 与 Decider 共用）。"""
    with conn:
        conn.execute(
            "INSERT INTO model_calls(ts, purpose, model, input_tokens, output_tokens, cached_tokens,"
            " latency_ms, ok, error) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (int(time.time()), purpose, model, input_tokens, output_tokens, cached_tokens, latency_ms, ok, error),
        )


def make_llm_backend(cfg: LLMConfig, client: httpx.Client | None = None, sleep=time.sleep) -> LLMBackend:
    """按 LLMConfig.provider 实例化对应的模型适配器。"""
    provider = (cfg.provider or "deepseek").strip().lower()
    if provider == "deepseek":
        return DeepSeek(cfg, client=client, sleep=sleep)
    if provider == "anthropic":
        return AnthropicBackend(cfg, client=client, sleep=sleep)
    if provider == "ollama":
        return OllamaBackend(cfg, client=client, sleep=sleep)
    return OpenAICompatBackend(cfg, client=client, sleep=sleep, disable_thinking=False)


def judge_backend(cfg: Settings, primary=None, *, client=None, sleep=time.sleep):
    """DeepSeek 独立判断默认使用 Flash。其他供应商保持在原有凭据和端点内。"""
    if not cfg.llm:
        return primary
    model = cfg.judge_model or ("deepseek-flash" if cfg.llm.provider == "deepseek" else cfg.llm.model)
    if primary is not None and primary.model == model and cfg.llm.thinking is not True:
        return primary
    target = replace(cfg.llm, model=model, thinking=False)
    return make_llm_backend(target, client=client, sleep=sleep)


def make_llm_routes(cfg: Settings, client: httpx.Client | None = None, sleep=time.sleep) -> dict[str, LLMBackend]:
    """根据 Settings 构建按 purpose / role 路由的辅助模型字典（如 memory.extract 独立推理模型）。"""
    routes: dict[str, LLMBackend] = {}
    if cfg.llm and (cfg.judge_model or cfg.llm.thinking or (
        cfg.llm.provider == "deepseek" and cfg.llm.model != "deepseek-flash"
    )):
        routes["judge"] = judge_backend(cfg, client=client, sleep=sleep)
    extract_cfg = getattr(cfg, "extract_llm", None)
    if extract_cfg is not None:
        routes["memory.extract"] = make_llm_backend(extract_cfg, client=client, sleep=sleep)
    return routes


class LLM:
    """把后端和一个数据库连接绑在一起：每次调用都记一行 model_calls，支持按 purpose 或角色路由。"""

    def __init__(self, backend: LLMBackend, conn: sqlite3.Connection,
                 routes: dict[str, LLMBackend] | None = None):
        self.backend = backend
        self.conn = conn
        self.routes = dict(routes or {})

    def _backend_for(self, purpose: str) -> LLMBackend:
        if not self.routes:
            return self.backend
        if purpose in self.routes:
            return self.routes[purpose]
        role = PURPOSE_ROLES.get(purpose)
        return self.routes[role] if role and role in self.routes else self.backend

    def chat(self, purpose: str, messages: list[dict], **kwargs) -> LLMReply:
        target = self._backend_for(purpose)
        started = time.monotonic()
        usage: dict = {}
        ok, error = False, None
        try:
            reply = target.complete(messages, **kwargs)
            usage, ok = reply.usage, True
            return reply
        except Exception as e:
            error = str(e) if isinstance(e, LLMError) else repr(e)
            raise
        finally:
            record_model_call(
                self.conn, purpose, usage.get("model", target.model),
                int((time.monotonic() - started) * 1000), ok, error,
                input_tokens=usage.get("input_tokens"),
                output_tokens=usage.get("output_tokens"),
                cached_tokens=usage.get("cached_tokens"),
            )

    def json(self, purpose: str, messages: list[dict], **kwargs) -> dict:
        for _ in range(2):
            reply = self.chat(purpose, messages, json_mode=True, **kwargs)
            try:
                data = json.loads(strip_json_fence(reply.content))
            except json.JSONDecodeError:
                continue
            if isinstance(data, dict):
                return data
        raise LLMError("模型没有按要求输出 JSON")
