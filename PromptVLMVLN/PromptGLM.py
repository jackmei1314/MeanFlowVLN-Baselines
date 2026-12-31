"""GLM-5.3-FlashX prompt-VLM backend.

Docs: https://docs.bigmodel.cn/cn/guide/models/vlm/glm-5.3-flash
    Model code: ``glm-5.3-flashx`` (user-facing "GLM-5.3-FlashX")
    Endpoint:   https://open.bigmodel.cn/api/paas/v4/chat/completions
    Images:     messages[].content[] blocks of type ``image_url`` (URL or base64
                data URL); several images can be supplied in one request.
    Recommended: temperature=1, top_p=0.95.  ``thinking.type`` only supports
                "enabled"; ``reasoning_effort`` is low / high / max.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from PromptVLMBase import BasePromptVLM


class GLMPromptModel(BasePromptVLM):
    NAME = "glm"
    DISPLAY_NAME = "GLM-5.3-FlashX (glm-5.3-flashx)"
    MODEL_ID = "glm-5.3-flashx"
    BASE_URL = "https://open.bigmodel.cn/api/paas/v4"
    SUPPORTS_IMAGES = True
    DEFAULT_TEMPERATURE = 1.0
    DEFAULT_TIMEOUT = 180
    DEFAULT_MAX_TOKENS = 2048  # thinking is forced on, leave room for the answer
    DEFAULT_REASONING_EFFORT = "low"
    # GLM requires thinking to stay enabled; low effort keeps the step fast.
    EXTRA_PAYLOAD = {"thinking": {"type": "enabled", "clear_thinking": False}}

    def build_payload(self, messages, **overrides: Any) -> Dict[str, Any]:
        payload = super().build_payload(messages, **overrides)
        payload.setdefault("top_p", 0.95)
        return payload

    def __init__(self, api_key: Optional[str] = None, reasoning_effort: Optional[str] = None,
                 **kwargs) -> None:
        kwargs.setdefault("reasoning_effort", reasoning_effort or self.DEFAULT_REASONING_EFFORT)
        super().__init__(api_key=api_key, **kwargs)


def create(api_key: Optional[str] = None, **kwargs) -> GLMPromptModel:
    return GLMPromptModel(api_key=api_key, **kwargs)


promptmodel = GLMPromptModel
