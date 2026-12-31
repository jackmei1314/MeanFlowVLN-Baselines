"""Generic, architecture-agnostic LoRA support for SatNav policies.

This module adds *optional* Low-Rank Adaptation (LoRA) fine-tuning on top of any
``torch.nn.Module`` a SatNav policy is built from.  Two usage patterns are
supported and tested:

1. Wrap a policy model with adapters before training::

       cfg = LoRAConfig.from_config(config)      # reads IL.LORA.*
       if cfg.enabled:
           policy = apply_lora(policy, cfg)

   The base weights are frozen and only ``lora_A`` / ``lora_B`` (plus the
   biases selected by ``IL.LORA.bias``) remain trainable, so a normal
   ``torch.optim.Adam(policy.parameters())`` only updates adapters.

2. Persist / restore adapters independent of the base weights::

       save_lora_adapter(policy, "adapter.pth")
       load_lora_adapter(policy, "adapter.pth")

The implementation is intentionally independent of SatNav internals (no
imports from ``satnav.models`` / ``satnav.training``) so it can wrap HF,
timm-style or hand-written ``nn.Module`` trees alike.

``peft`` is imported lazily: when LoRA is disabled this module can be imported
without paying the peft import cost, which keeps vanilla SatNav training
byte-for-byte unchanged.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

# Marker set on the wrapped module.  We deliberately do not rely on
# ``isinstance(model, PeftModel)`` alone: it keeps idempotence cheap and works
# even if a caller re-wraps a sub-module.
LORA_MARKER_ATTR = "_satnav_lora_applied"

# Keys that identify a mapping as a LoRA config node (rather than a full config).
_LORA_KEYS = {
    "enabled",
    "r",
    "alpha",
    "lora_alpha",
    "dropout",
    "lora_dropout",
    "target_modules",
    "bias",
    "task_type",
    "freeze_base",
    "save_adapter_only",
    "gradient_checkpointing",
    "include_conv",
}

# ``task_type`` sentinel: ``None`` means "generic nn.Module" for peft.
_TASK_TYPE_NONE = {None, "", "none", "None", "generic", "GENERIC"}


# ---------------------------------------------------------------------------
# Small helpers that work with DictConfig, plain dicts and namespace objects.
# ---------------------------------------------------------------------------
def _get(node: Any, key: str, default: Any = None) -> Any:
    if node is None:
        return default
    if isinstance(node, dict):
        return node.get(key, default)
    try:
        value = getattr(node, key)
    except (AttributeError, KeyError):
        return default
    return default if value is None and default is not None else value


def _has_key(node: Any, key: str) -> bool:
    if node is None:
        return False
    if isinstance(node, dict):
        return key in node
    try:
        return hasattr(node, key)
    except Exception:  # pragma: no cover - defensive
        return False


def _select(config: Any, dotted: str) -> Any:
    """Read ``dotted`` from a DictConfig/dict/namespace without importing omegaconf."""
    node = config
    for part in dotted.split("."):
        if node is None:
            return None
        if isinstance(node, dict):
            node = node.get(part)
        else:
            try:
                node = getattr(node, part)
            except (AttributeError, KeyError):
                return None
    return node


def _as_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return bool(value)


def _as_optional_int(value: Any) -> Optional[int]:
    return None if value is None else int(value)


def _normalize_modules(value: Any) -> Optional[List[str]]:
    """Normalize ``target_modules`` to ``None`` or a list of module names."""
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        if text.lower() in {"", "auto", "all", "all-linear", "all_linear"}:
            return None
        return [part.strip() for part in text.split(",") if part.strip()]
    # Accept plain lists/tuples, OmegaConf ``ListConfig`` and other string
    # iterables (e.g. sets) so config nodes need no conversion by the caller.
    if not isinstance(value, str) and hasattr(value, "__iter__"):
        names: List[str] = []
        for item in value:
            if isinstance(item, str) and item.strip():
                names.append(item.strip())
        return names or None
    raise TypeError(f"Unsupported target_modules specification: {value!r}")


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
@dataclass
class LoRAConfig:
    """Configuration for generic LoRA fine-tuning (``IL.LORA.*``)."""

    enabled: bool = False
    r: int = 8
    alpha: int = 16
    dropout: float = 0.05
    target_modules: Optional[Sequence[str]] = None
    bias: str = "none"
    task_type: Optional[str] = None
    freeze_base: bool = True
    save_adapter_only: bool = False
    gradient_checkpointing: bool = False
    include_conv: bool = False

    # -- construction -----------------------------------------------------
    @classmethod
    def from_config(cls, config: Any) -> "LoRAConfig":
        """Build a :class:`LoRAConfig` from ``config.IL.LORA``.

        Also accepts the LoRA node itself (a ``DictConfig``/``dict`` holding
        keys such as ``enabled``/``r``/``target_modules``), which makes loading
        the config persisted inside a checkpoint trivial.
        """
        node = _select(config, "IL.LORA")
        if node is None and config is not None and any(_has_key(config, k) for k in _LORA_KEYS):
            node = config
        if node is None:
            return cls(enabled=False)

        alpha = _get(node, "alpha", None)
        if alpha is None:
            alpha = _get(node, "lora_alpha", 16)
        dropout = _get(node, "dropout", None)
        if dropout is None:
            dropout = _get(node, "lora_dropout", 0.05)

        task_type = _get(node, "task_type", None)
        if isinstance(task_type, str) and task_type.strip() in _TASK_TYPE_NONE:
            task_type = None

        bias = str(_get(node, "bias", "none") or "none").lower()
        if bias not in {"none", "all", "lora_only"}:
            raise ValueError(
                f"IL.LORA.bias must be one of 'none'/'all'/'lora_only', got {bias!r}"
            )

        r = int(_get(node, "r", 8))
        if r <= 0:
            raise ValueError(f"IL.LORA.r must be > 0, got {r}")

        return cls(
            enabled=_as_bool(_get(node, "enabled", False)),
            r=r,
            alpha=int(alpha),
            dropout=float(dropout),
            target_modules=_normalize_modules(_get(node, "target_modules", None)),
            bias=bias,
            task_type=None if task_type is None else str(task_type),
            freeze_base=_as_bool(_get(node, "freeze_base", True), default=True),
            save_adapter_only=_as_bool(_get(node, "save_adapter_only", False)),
            gradient_checkpointing=_as_bool(_get(node, "gradient_checkpointing", False)),
            include_conv=_as_bool(_get(node, "include_conv", False)),
        )

    @classmethod
    def from_dict(cls, values: Optional[Dict[str, Any]]) -> "LoRAConfig":
        values = dict(values or {})
        values.setdefault("enabled", True)
        return cls.from_config(values)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    # -- convenience ------------------------------------------------------
    @property
    def resolved_target_modules(self) -> Optional[List[str]]:
        return _normalize_modules(self.target_modules)

    def __post_init__(self) -> None:
        self.r = int(self.r)
        self.alpha = int(self.alpha)
        self.dropout = float(self.dropout)
        self.target_modules = _normalize_modules(self.target_modules)
        self.bias = str(self.bias).lower()
        if self.task_type is not None and str(self.task_type).strip() in _TASK_TYPE_NONE:
            self.task_type = None
        for name in ("enabled", "freeze_base", "save_adapter_only",
                     "gradient_checkpointing", "include_conv"):
            setattr(self, name, _as_bool(getattr(self, name)))


# ---------------------------------------------------------------------------
# Query helpers
# ---------------------------------------------------------------------------
def is_lora_enabled(config: Any) -> bool:
    """Return True when ``IL.LORA.enabled`` is set (does not import peft)."""
    return LoRAConfig.from_config(config).enabled


def is_lora_model(model: nn.Module) -> bool:
    """Return True if ``model`` is a peft model or carries our adapter marker."""
    if model is None:
        return False
    if getattr(model, LORA_MARKER_ATTR, False):
        return True
    # Marker attributes are not preserved by ``torch.save(model)`` / deepcopy of
    # the inner tuner, but the ``peft_config`` attribute is.  Treating it as
    # evidence of an existing wrapper keeps application idempotent.
    if hasattr(model, "peft_config"):
        return True
    try:
        from peft import PeftModel  # local import: only when asked
    except Exception:  # pragma: no cover - peft missing
        return False
    return isinstance(model, PeftModel)


def detect_target_modules(
    model: nn.Module,
    include_conv: bool = False,
    exclude: Optional[Iterable[str]] = None,
) -> List[str]:
    """Auto-detect adapter target modules (all Linear, optionally Conv2d).

    Fully-qualified module names are returned; peft matches exact names before
    falling back to suffix matching, so this is unambiguous even for models
    that reuse leaf names (e.g. many ``fc`` layers).
    """
    excluded = tuple(exclude or ())
    targets: List[str] = []
    for name, module in model.named_modules():
        if not name or name.startswith("_satnav_lora"):
            continue
        if ".lora_" in name or name.endswith(".lora_A") or name.endswith(".lora_B"):
            continue
        if excluded and any(name == ex or name.startswith(ex + ".") for ex in excluded):
            continue
        if isinstance(module, nn.Linear):
            targets.append(name)
        elif include_conv and isinstance(module, nn.Conv2d):
            targets.append(name)
    return targets


def lora_trainable_parameters(model: nn.Module) -> Tuple[int, int, float]:
    """Return ``(trainable, total, trainable/total)`` parameter counts."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    ratio = (trainable / total) if total else 0.0
    return trainable, total, ratio


# ---------------------------------------------------------------------------
# Apply / freeze / gradient checkpointing
# ---------------------------------------------------------------------------
def _freeze_base_parameters(model: nn.Module, cfg: LoRAConfig) -> None:
    """Freeze everything except LoRA adapters (and selected biases)."""
    for name, param in model.named_parameters():
        is_adapter = "lora_" in name
        is_selected_bias = cfg.bias in {"all", "lora_only"} and name.endswith("bias")
        param.requires_grad_(is_adapter or is_selected_bias)


def _enable_gradient_checkpointing(model: nn.Module) -> None:
    """Best-effort gradient checkpointing for wrapped modules.

    Works for HF ``PreTrainedModel`` and for plain ``nn.Module`` trees that
    expose ``gradient_checkpointing_enable``.  Silently degrades to a warning
    for architectures that do not support it: the adapters still train.
    """
    enabled = False
    if hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable()
            enabled = True
        except Exception as exc:  # pragma: no cover - model dependent
            print(f"[LoRA] gradient checkpointing not enabled: {exc}")
    if not enabled:
        print("[LoRA] WARNING: model does not expose gradient_checkpointing_enable(); "
              "continuing without gradient checkpointing")


def apply_lora(model: nn.Module, cfg: LoRAConfig) -> nn.Module:
    """Wrap ``model`` with LoRA adapters according to ``cfg``.

    * Disabled config returns ``model`` untouched (no peft import).
    * Applying twice is a no-op: the existing adapter wrapper is returned.
    * ``target_modules=None`` auto-detects every ``nn.Linear`` (plus ``nn.Conv2d``
      when ``include_conv`` is true).
    """
    if model is None:
        raise ValueError("apply_lora() received model=None")
    if cfg is None or not cfg.enabled:
        return model

    if is_lora_model(model):
        print("[LoRA] model already has LoRA adapters applied; skipping (idempotent)")
        return model

    try:
        from peft import LoraConfig as PeftLoraConfig, get_peft_model
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ImportError(
            "IL.LORA.enabled is true but 'peft' is not installed. "
            "Install it with `pip install peft` (SatNav expects peft>=0.10)."
        ) from exc

    targets = cfg.resolved_target_modules
    if targets is None:
        targets = detect_target_modules(model, include_conv=cfg.include_conv)
    if not targets:
        raise ValueError(
            "LoRA auto-detection found no target modules. "
            "Set IL.LORA.target_modules explicitly (or enable IL.LORA.include_conv)."
        )

    peft_config = PeftLoraConfig(
        r=cfg.r,
        lora_alpha=cfg.alpha,
        lora_dropout=cfg.dropout,
        target_modules=list(targets),
        bias=cfg.bias,
        task_type=cfg.task_type,
        inference_mode=False,
    )

    print(f"[LoRA] Applying adapters: r={cfg.r} alpha={cfg.alpha} "
          f"dropout={cfg.dropout} bias={cfg.bias} target_modules={len(targets)}")
    if len(targets) <= 12:
        for name in targets:
            print(f"[LoRA]   target: {name}")

    wrapped = get_peft_model(model, peft_config)

    if cfg.freeze_base:
        _freeze_base_parameters(wrapped, cfg)
    else:
        for param in wrapped.parameters():
            param.requires_grad_(True)
        print("[LoRA] WARNING: IL.LORA.freeze_base=false -> training base weights too; "
              "this is full fine-tuning with adapters, not pure LoRA")

    # Persist concrete settings on the wrapper for checkpointing / debugging.
    setattr(wrapped, LORA_MARKER_ATTR, True)
    setattr(wrapped, "satnav_lora_config", cfg.to_dict())

    if cfg.gradient_checkpointing:
        _enable_gradient_checkpointing(wrapped)

    trainable, total, ratio = lora_trainable_parameters(wrapped)
    print(f"[LoRA] Adapter parameters: {trainable:,} trainable / {total:,} total "
          f"({100.0 * ratio:.4f}% of model trainable)")
    return wrapped


# ---------------------------------------------------------------------------
# Checkpoint helpers
# ---------------------------------------------------------------------------
def adapter_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    """Extract only the LoRA adapter weights (CPU tensors, detached)."""
    if not is_lora_model(model):
        raise ValueError("adapter_state_dict() requires a LoRA-wrapped model")
    from peft import get_peft_model_state_dict

    state = get_peft_model_state_dict(model)
    return {key: value.detach().cpu() for key, value in state.items()}


def peft_config_dict(model: nn.Module) -> Dict[str, Dict[str, Any]]:
    """Serialize the peft adapter configuration(s) of a wrapped model."""
    if not is_lora_model(model):
        return {}
    peft_config = getattr(model, "peft_config", None) or {}
    result: Dict[str, Dict[str, Any]] = {}
    for name, adapter_cfg in peft_config.items():
        try:
            result[name] = adapter_cfg.to_dict()
        except Exception:  # pragma: no cover - peft version differences
            result[name] = {"repr": repr(adapter_cfg)}
    return result


def save_lora_adapter(model: nn.Module, path: str, extra: Optional[Dict[str, Any]] = None) -> str:
    """Save adapters (plus peft config) to a single ``torch.save`` file."""
    if not is_lora_model(model):
        raise ValueError("save_lora_adapter() requires a LoRA-wrapped model")
    payload: Dict[str, Any] = {
        "format": "satnav-lora",
        "adapter_state_dict": adapter_state_dict(model),
        "peft_config": peft_config_dict(model),
        "satnav_lora_config": getattr(model, "satnav_lora_config", None),
    }
    if extra:
        payload.update(extra)
    directory = os.path.dirname(os.path.abspath(path))
    if directory:
        os.makedirs(directory, exist_ok=True)
    torch.save(payload, path)
    print(f"[LoRA] Saved adapter weights to {path}")
    return path


def load_lora_adapter(
    model: nn.Module,
    path: Optional[str] = None,
    state_dict: Optional[Dict[str, torch.Tensor]] = None,
    adapter_name: str = "default",
) -> Any:
    """Load adapter weights into an already-wrapped model.

    Either ``path`` (a file written by :func:`save_lora_adapter`, or a peft
    adapter directory) or an in-memory ``state_dict`` may be supplied.
    """
    if not is_lora_model(model):
        raise ValueError("load_lora_adapter() requires a LoRA-wrapped model")

    payload: Dict[str, Any]
    if state_dict is None:
        if path is None:
            raise ValueError("load_lora_adapter() needs either path or state_dict")
        loaded = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(loaded, dict) and "adapter_state_dict" in loaded:
            payload = loaded
        else:  # a raw state_dict
            payload = {"adapter_state_dict": loaded}
    else:
        payload = {"adapter_state_dict": state_dict}

    weights = payload["adapter_state_dict"]
    from peft import set_peft_model_state_dict

    result = set_peft_model_state_dict(model, weights, adapter_name=adapter_name)
    printed = 0
    for part in ("missing_keys", "unexpected_keys"):
        values = result.get(part) if isinstance(result, dict) else None
        if values and printed < 10:
            print(f"[LoRA] {part} while loading adapter: {values[:10]}")
            printed += 1
    print(f"[LoRA] Loaded {len(weights)} adapter tensors into {type(model).__name__}")
    return model


def merge_and_unload(model: nn.Module) -> nn.Module:
    """Merge adapters into base weights and return the unwrapped model."""
    if not is_lora_model(model):
        return model
    if not hasattr(model, "merge_and_unload"):
        raise ValueError(
            f"{type(model).__name__} is not a peft model; cannot merge adapters"
        )
    merged = model.merge_and_unload()
    try:
        setattr(merged, LORA_MARKER_ATTR, False)
    except Exception:  # pragma: no cover - defensive
        pass
    print(f"[LoRA] Merged adapters into base weights -> {type(merged).__name__}")
    return merged


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
def describe_lora(model: nn.Module) -> Dict[str, Any]:
    """Return a JSON-serializable description of the adapter setup."""
    info: Dict[str, Any] = {
        "is_lora": is_lora_model(model),
        "model_class": type(model).__name__,
    }
    if not info["is_lora"]:
        info["base_trainable_params"] = sum(
            p.numel() for p in model.parameters() if p.requires_grad
        ) if model is not None else 0
        return info

    trainable, total, ratio = lora_trainable_parameters(model)
    info.update(
        {
            "trainable_params": trainable,
            "total_params": total,
            "trainable_ratio": ratio,
            "adapter_weights": sum(
                1 for name, _ in model.named_parameters() if "lora_" in name
            ),
        }
    )
    peft_config = getattr(model, "peft_config", None) or {}
    adapters: Dict[str, Any] = {}
    for name, adapter_cfg in peft_config.items():
        adapters[name] = {
            "r": getattr(adapter_cfg, "r", None),
            "lora_alpha": getattr(adapter_cfg, "lora_alpha", None),
            "lora_dropout": getattr(adapter_cfg, "lora_dropout", None),
            "bias": getattr(adapter_cfg, "bias", None),
            "task_type": str(getattr(adapter_cfg, "task_type", None)),
            "target_modules": list(getattr(adapter_cfg, "target_modules", []) or []),
        }
    info["adapters"] = adapters
    info["satnav_lora_config"] = getattr(model, "satnav_lora_config", None)
    return info
