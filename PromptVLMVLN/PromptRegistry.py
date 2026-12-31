"""Model registry: maps the ``--nav_model`` hyper-parameter to a backend module.

Both the canonical short names (``deepseek`` / ``glm`` / ``qwen``) and the
user-facing model titles (``DeepSeek-V4.1-Flash``, ``GLM-5.3-FlashX``,
``qwen-38-flash`` ...) are accepted, and the API key is selected automatically
for the resolved model unless ``--vlm_api_key`` is given explicitly.
"""

from __future__ import annotations

import importlib
import os
from typing import Any, Dict, Optional, Tuple

from PromptVLMBase import API_KEY_ENV_VARS, BasePromptVLM, mask_key, resolve_api_key

# canonical name -> (module, class, aliases, default model id, env var for model id override)
MODEL_SPECS: Dict[str, Dict[str, Any]] = {
    "deepseek": {
        "module": "PromptDeepSeek",
        "class": "DeepSeekPromptModel",
        "aliases": ("deepseek", "deepseek-flash", "deepseek-v4.1-flash", "deepseek-v4-flash",
                    "deepseek-v4.1", "deepseek_vl", "deepseek-flashx"),
        "model_id": "deepseek-flash",
        "model_env": "DEEPSEEK_MODEL_ID",
    },
    "glm": {
        "module": "PromptGLM",
        "class": "GLMPromptModel",
        "aliases": ("glm", "glm-5.3", "glm-5.3-flash", "glm-5.3-flashx", "glm-5.3-flashx-legal",
                    "glm5.3", "glm-5.3-flash-x", "glm_5.3_flashx"),
        "model_id": "glm-5.3-flashx",
        "model_env": "GLM_MODEL_ID",
    },
    "qwen": {
        "module": "PromptQwen",
        "class": "QwenPromptModel",
        "aliases": ("qwen", "qwen-38-flash", "qwen3.8-flash", "qwen3.8", "qwen-3.8-flash",
                    "qwen3-8-flash", "qwen3.5-flash", "qwen-flash"),
        "model_id": "qwen3.8-flash",
        "model_env": "QWEN_MODEL_ID",
    },
}

_ALIAS_TO_CANONICAL: Dict[str, str] = {}
for _canon, _spec in MODEL_SPECS.items():
    _ALIAS_TO_CANONICAL[_canon] = _canon
    for _alias in _spec["aliases"]:
        _ALIAS_TO_CANONICAL[_alias.lower().replace(" ", "").replace("_", "-")] = _canon


def resolve_model_name(name: str) -> str:
    """Normalise an alias to ``deepseek`` / ``glm`` / ``qwen``."""
    if not name:
        raise ValueError("empty --nav_model")
    key = str(name).strip().lower().replace(" ", "").replace("_", "-")
    if key in _ALIAS_TO_CANONICAL:
        return _ALIAS_TO_CANONICAL[key]
    # tolerate suffixes such as "glm-5.3-flashx-legal" / "qwen3.8-flash-2026xx"
    for alias, canon in _ALIAS_TO_CANONICAL.items():
        if key.startswith(alias) or alias.startswith(key):
            return canon
    raise ValueError("unknown --nav_model {!r}; choose from {} (aliases: {})".format(
        name, sorted(MODEL_SPECS), sorted(_ALIAS_TO_CANONICAL)))


def list_models() -> Tuple[str, ...]:
    return tuple(MODEL_SPECS)


def build_prompt_model(
    nav_model: str,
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
) -> BasePromptVLM:
    """Instantiate the backend selected by ``nav_model`` with the matching key."""
    canonical = resolve_model_name(nav_model)
    spec = MODEL_SPECS[canonical]
    module = importlib.import_module(spec["module"])
    cls = getattr(module, spec["class"])
    resolved_model_id = model_id or os.environ.get(spec["model_env"], "").strip() or spec["model_id"]
    key = resolve_api_key(canonical, api_key)
    obj = cls(
        api_key=key,
        model_id=resolved_model_id,
        base_url=base_url,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=timeout,
        max_retries=max_retries,
        seed=seed,
        reasoning_effort=reasoning_effort,
        extra_payload=extra_payload,
    )
    obj.model_name = canonical
    if not key:
        print("[PromptRegistry] WARNING: no API key for {}; env vars checked: {}. "
              "Pass --vlm_api_key or set one of them.".format(
                  canonical, ", ".join(API_KEY_ENV_VARS.get(canonical, ()))))
    else:
        print("[PromptRegistry] {} -> {} @ {} (key {}, images={})".format(
            canonical, resolved_model_id, obj.base_url, mask_key(key), obj.SUPPORTS_IMAGES))
    return obj
