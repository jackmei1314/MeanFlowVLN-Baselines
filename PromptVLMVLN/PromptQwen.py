"""Qwen flash prompt-VLM backend.

Two OpenAI-compatible deployments are supported:

* China DashScope:  https://dashscope.aliyuncs.com/compatible-mode/v1
* QwenCloud (intl):  https://ap-southeast-1.maas.qwencloudapi.com/compatible-mode/v1

QwenCloud pay-as-you-go keys start with ``sk-ws-`` and only work with the
QwenCloud regional endpoint (see docs.qwencloud.com/developer-guides/getting-started/regions).
DashScope keys are ``sk-...``.  The endpoint is therefore chosen from the key
prefix unless ``--vlm_base_url`` is supplied explicitly.

Model id: the user-facing name "qwen-38-flash" is emitted by the console as the
model code ``qwen3.8-flash``.  The exact code changes between Qwen releases, so
it is a configurable default here: pass ``--vlm_model_id`` (or the
``QWEN_MODEL_ID`` env var) if your account exposes a different alias.

Images use the same ``image_url`` data-URL blocks as OpenAI.  Qwen3 hybrid models
default to thinking mode, which is much slower for a 30+ step navigation loop, so
``enable_thinking=False`` is sent by default; override with
``--vlm_extra_payload '{"enable_thinking": true}'`` if you want the long CoT.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from PromptVLMBase import BasePromptVLM, resolve_api_key

DASHSCOPE_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
QWENCLOUD_BASE_URL = "https://ap-southeast-1.maas.qwencloudapi.com/compatible-mode/v1"


def infer_base_url(api_key: Optional[str]) -> str:
    """Pick the QwenCloud endpoint for ``sk-ws-`` keys, DashScope otherwise."""
    if api_key and api_key.strip().startswith("sk-ws-"):
        return QWENCLOUD_BASE_URL
    return DASHSCOPE_BASE_URL


class QwenPromptModel(BasePromptVLM):
    NAME = "qwen"
    DISPLAY_NAME = "Qwen3.8-Flash (qwen3.8-flash)"
    MODEL_ID = "qwen3.8-flash"
    BASE_URL = DASHSCOPE_BASE_URL
    SUPPORTS_IMAGES = True
    DEFAULT_TEMPERATURE = 0.3
    DEFAULT_MAX_TOKENS = 1024  # JSON mode still writes a long reason; 512 truncated it
    DEFAULT_TIMEOUT = 120
    EXTRA_PAYLOAD = {"enable_thinking": False}
    # Qwen loves to wrap the action in prose ("D8-L2 looks good, then stop...").
    # The QwenCloud/DashScope OpenAI-compatible endpoint supports JSON mode;
    # forcing it removes that failure mode at the source (tested 2026-11-14).
    DEFAULT_RESPONSE_FORMAT = {"type": "json_object"}

    def __init__(self, api_key: Optional[str] = None, base_url: Optional[str] = None,
                 **kwargs) -> None:
        if base_url is None:
            key = resolve_api_key(self.NAME, api_key)
            base_url = infer_base_url(key)
        super().__init__(api_key=api_key, base_url=base_url, **kwargs)

    def build_payload(self, messages, **overrides: Any) -> Dict[str, Any]:
        payload = super().build_payload(messages, **overrides)
        payload.setdefault("top_p", 0.95)
        # An explicit --vlm_extra_payload response_format (e.g. a json_schema)
        # wins because BasePromptVLM already merged it into payload.  Only ask
        # for JSON mode when the prompt actually asks for JSON; otherwise the
        # provider rejects the request ("messages must contain 'json'"), which
        # would also break the plain-text health check.
        if "json" in str(messages).lower():
            payload.setdefault("response_format", dict(self.DEFAULT_RESPONSE_FORMAT))
        return payload


def create(api_key: Optional[str] = None, **kwargs) -> QwenPromptModel:
    return QwenPromptModel(api_key=api_key, **kwargs)


promptmodel = QwenPromptModel
