"""DeepSeek prompt-VLM backend (DeepSeek-V4.1-Flash, a.k.a. ``deepseek-flash``).

Verified against the account key supplied with the task:
    GET  https://api.deepseek.com/v1/models  -> deepseek-flash, input_modalities [text, image]
    POST https://api.deepseek.com/v1/chat/completions -> 200 OK
"""

from __future__ import annotations

from typing import Optional

from PromptVLMBase import BasePromptVLM


class DeepSeekPromptModel(BasePromptVLM):
    NAME = "deepseek"
    DISPLAY_NAME = "DeepSeek V4.1 Flash (deepseek-flash)"
    MODEL_ID = "deepseek-flash"
    BASE_URL = "https://api.deepseek.com/v1"
    SUPPORTS_IMAGES = True
    DEFAULT_TEMPERATURE = 0.3
    DEFAULT_MAX_TOKENS = 512
    DEFAULT_TIMEOUT = 120
    # ``reasoning_effort`` is supported (low / high / max); keep it low for
    # navigation latency, the model still receives the full visual context.
    DEFAULT_REASONING_EFFORT = "low"
    # Verified against api.deepseek.com: an extra ``seed`` field is accepted.
    SUPPORTS_SEED = True
    # Navigation answers are short; disabling the thinking pass avoids burning
    # the whole completion budget on reasoning tokens (observed: 512/512 tokens
    # were reasoning and ``content`` came back empty).  Override with
    # ``--vlm_extra_payload '{"thinking": {"type": "enabled"}}'``.
    EXTRA_PAYLOAD = {"thinking": {"type": "disabled"}}

    def __init__(self, api_key: Optional[str] = None, reasoning_effort: Optional[str] = None,
                 **kwargs) -> None:
        kwargs.setdefault("reasoning_effort", reasoning_effort or self.DEFAULT_REASONING_EFFORT)
        super().__init__(api_key=api_key, **kwargs)


def create(api_key: Optional[str] = None, **kwargs) -> DeepSeekPromptModel:
    return DeepSeekPromptModel(api_key=api_key, **kwargs)


#: back-compat alias used by the legacy agent skeleton
promptmodel = DeepSeekPromptModel
