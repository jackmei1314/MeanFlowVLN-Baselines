"""Minimal OpenAI-compatible chat client shared by the three PromptVLM backends.

No vendor SDK is required: every provider exposes
``POST {base_url}/chat/completions`` with the OpenAI message schema, so a plain
``requests`` call is enough and avoids pinning an SDK version in this repo.
"""

from __future__ import annotations

import json
import os
import random
import threading
import time
from typing import Any, Dict, List, Optional

import requests


class VLMRequestError(RuntimeError):
    """Raised when a provider call fails after all retries."""


# --------------------------------------------------------------------------- #
# API key registry: keyed by canonical model name, overridable by env vars.
# Set keys via environment variables (DEEPSEEK_API_KEY, DASHSCOPE_API_KEY, etc.)
# or pass --vlm_api_key at runtime.
# --------------------------------------------------------------------------- #

API_KEYS: Dict[str, str] = {
    "deepseek": "",
    "glm": "",
    "qwen": "",
}

API_KEY_ENV_VARS: Dict[str, tuple] = {
    "deepseek": ("DEEPSEEK_API_KEY", "VLM_API_KEY_DEEPSEEK"),
    "glm": ("GLM_API_KEY", "ZHIPU_API_KEY", "BIGMODEL_API_KEY", "VLM_API_KEY_GLM"),
    "qwen": ("QWENCLOUD_API_KEY", "DASHSCOPE_API_KEY", "QWEN_API_KEY", "ALIYUN_API_KEY",
             "VLM_API_KEY_QWEN"),
}


def resolve_api_key(model_name: str, explicit_key: Optional[str] = None) -> Optional[str]:
    """Return the API key for ``model_name`` (explicit > env > built-in table)."""
    if explicit_key:
        return explicit_key.strip()
    for env_name in API_KEY_ENV_VARS.get(model_name, ()):
        val = os.environ.get(env_name, "").strip()
        if val:
            return val
    return API_KEYS.get(model_name, "").strip() or None


def mask_key(key: Optional[str]) -> str:
    if not key:
        return "<unset>"
    key = str(key)
    if len(key) <= 8:
        return key[:2] + "***"
    return key[:6] + "..." + key[-4:]


class BasePromptVLM:
    """One chat-completion backend. Subclasses only change config attributes."""

    NAME: str = "base"
    DISPLAY_NAME: str = "Base"
    MODEL_ID: str = ""
    BASE_URL: str = ""
    SUPPORTS_IMAGES: bool = True
    DEFAULT_TEMPERATURE: float = 0.3
    DEFAULT_MAX_TOKENS: int = 512
    DEFAULT_TIMEOUT: int = 120
    DEFAULT_MAX_RETRIES: int = 3
    # Whether the provider accepts an OpenAI-compatible ``seed`` field.  Only
    # enable after checking the provider docs / endpoint; sending an unknown
    # field can turn a valid request into a 400.
    SUPPORTS_SEED: bool = False
    EXTRA_PAYLOAD: Dict[str, Any] = {}

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_id: Optional[str] = None,
        base_url: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        timeout: Optional[int] = None,
        max_retries: Optional[int] = None,
        seed: Optional[int] = None,
        reasoning_effort: Optional[str] = None,
        extra_payload: Optional[Dict[str, Any]] = None,
        extra_headers: Optional[Dict[str, str]] = None,
        **kwargs: Any,
    ) -> None:
        self.api_key = resolve_api_key(self.NAME, api_key)
        self.model_id = model_id or self.MODEL_ID
        self.base_url = (base_url or self.BASE_URL).rstrip("/")
        self.temperature = self.DEFAULT_TEMPERATURE if temperature is None else float(temperature)
        self.max_tokens = self.DEFAULT_MAX_TOKENS if max_tokens is None else int(max_tokens)
        self.timeout = self.DEFAULT_TIMEOUT if timeout is None else int(timeout)
        self.max_retries = self.DEFAULT_MAX_RETRIES if max_retries is None else int(max_retries)
        self.seed = None if seed is None else int(seed)
        self.reasoning_effort = reasoning_effort
        self.extra_headers = dict(extra_headers or {})
        self.extra_payload = dict(self.EXTRA_PAYLOAD)
        if extra_payload:
            self.extra_payload.update(extra_payload)
        self._session = requests.Session()
        self._lock = threading.Lock()
        self.call_count = 0
        self.total_latency = 0.0
        self.last_usage: Dict[str, Any] = {}
        self.model_name = self.NAME

    # -- payloads ---------------------------------------------------------- #
    def build_payload(self, messages: List[dict], **overrides: Any) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "model": self.model_id,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if self.seed is not None and self.SUPPORTS_SEED:
            payload["seed"] = int(self.seed)
        if self.reasoning_effort:
            payload["reasoning_effort"] = self.reasoning_effort
        payload.update(self.extra_payload)
        payload.update(overrides)
        return payload

    def _headers(self) -> Dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "Authorization": "Bearer {}".format(self.api_key or ""),
        }
        headers.update(self.extra_headers)
        return headers

    # -- transport --------------------------------------------------------- #
    def chat(self, messages: List[dict], **overrides: Any) -> Dict[str, Any]:
        if not self.api_key:
            raise VLMRequestError(
                "No API key configured for model '{}'. Pass --vlm_api_key, or set one of the "
                "environment variables {}, or edit API_KEYS in PromptVLMBase.py.".format(
                    self.NAME, "/".join(API_KEY_ENV_VARS.get(self.NAME, ("<none>",)))))
        url = "{}/chat/completions".format(self.base_url)
        payload = self.build_payload(messages, **overrides)
        last_error: Optional[Exception] = None
        started = time.time()

        for attempt in range(self.max_retries + 1):
            try:
                t0 = time.time()
                resp = self._session.post(url, headers=self._headers(), data=json.dumps(payload),
                                          timeout=self.timeout)
                latency = time.time() - t0
                if resp.status_code == 200:
                    body = resp.json()
                    text = self._extract_text(body)
                    usage = body.get("usage") or {}
                    with self._lock:
                        self.call_count += 1
                        self.total_latency += latency
                        self.last_usage = usage
                    choice = (body.get("choices") or [{}])[0]
                    message = choice.get("message") or {}
                    return {
                        "text": text,
                        "reasoning": (message.get("reasoning_content") or "").strip(),
                        "finish_reason": choice.get("finish_reason"),
                        "raw": body,
                        "usage": usage,
                        "latency": latency,
                        "attempts": attempt + 1,
                        "model": body.get("model", self.model_id),
                    }
                if resp.status_code in (400, 401, 403, 404, 422):
                    # non-retryable configuration / request error
                    raise VLMRequestError(
                        "{} HTTP {} from {}: {}".format(self.NAME, resp.status_code, url,
                                                        _short(resp.text)))
                last_error = VLMRequestError("{} HTTP {}: {}".format(
                    self.NAME, resp.status_code, _short(resp.text)))
            except VLMRequestError:
                raise
            except Exception as exc:  # timeout, connection reset, invalid JSON, ...
                last_error = exc
            if attempt < self.max_retries:
                sleep_s = min(20.0, (2.0 ** attempt) + random.random())
                time.sleep(sleep_s)

        raise VLMRequestError("{} call failed after {} attempts ({:.1f}s total): {}".format(
            self.NAME, self.max_retries + 1, time.time() - started, last_error))

    @staticmethod
    def _extract_text(body: Dict[str, Any]) -> str:
        choices = body.get("choices") or []
        if not choices:
            raise VLMRequestError("provider returned no choices: {}".format(_short(json.dumps(body))))
        message = choices[0].get("message") or {}
        content = message.get("content")
        if isinstance(content, str) and content.strip():
            return content.strip()
        if isinstance(content, list):
            chunks = []
            for part in content:
                if isinstance(part, dict):
                    if part.get("type") in (None, "text") and part.get("text"):
                        chunks.append(str(part["text"]))
                elif isinstance(part, str):
                    chunks.append(part)
            return "\n".join(chunks).strip()
        # reasoning models may hit the token budget before emitting content;
        # keep thinking text as a last resort so the policy can still parse a
        # trailing "Dx-Ly" instead of blindly defaulting.
        reasoning = message.get("reasoning_content")
        if isinstance(reasoning, str) and reasoning.strip():
            return reasoning.strip()
        # some gateways put the answer in text/completion fields
        for key in ("text", "completion"):
            if isinstance(body.get(key), str):
                return body[key].strip()
        raise VLMRequestError("cannot find text in provider response: {}".format(_short(json.dumps(body))))

    # -- diagnostics ------------------------------------------------------- #
    def describe(self) -> str:
        return "{} ({}) @ {} | key={} | images={}".format(
            self.DISPLAY_NAME, self.model_id, self.base_url, mask_key(self.api_key),
            self.SUPPORTS_IMAGES)

    def health_check(self) -> Dict[str, Any]:
        """One tiny text-only call, useful to validate a key before an episode."""
        return self.chat([{"role": "user", "content": "Reply with the single word OK."}],
                         temperature=0.0, max_tokens=8)


def _short(text: str, limit: int = 500) -> str:
    text = str(text).replace("\n", " ")
    return text if len(text) <= limit else text[:limit] + "...(truncated)"
