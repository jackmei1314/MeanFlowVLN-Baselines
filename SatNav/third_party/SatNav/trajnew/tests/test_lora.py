#!/usr/bin/env python3
"""CPU-only tests for generic LoRA support (satnav.training.lora).

Run from the repository root with:

    CUDA_VISIBLE_DEVICES="" python -m pytest trajnew/tests/test_lora.py -q

The suite is intentionally tiny and fast (<60 s) and never touches CUDA.
"""

import copy
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from omegaconf import OmegaConf

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from satnav.training.lora import (  # noqa: E402
    LoRAConfig,
    adapter_state_dict,
    apply_lora,
    describe_lora,
    detect_target_modules,
    is_lora_enabled,
    is_lora_model,
    lora_trainable_parameters,
    load_lora_adapter,
    merge_and_unload,
    peft_config_dict,
    save_lora_adapter,
)


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------
class TinyNet(nn.Module):
    """Small architecture covering Linear, nested Sequential and Conv2d."""

    def __init__(self, seed: int = 0):
        super().__init__()
        torch.manual_seed(seed)
        self.fc1 = nn.Linear(8, 16)
        self.block = nn.Sequential(nn.Linear(16, 16), nn.ReLU(), nn.Linear(16, 4))
        self.conv = nn.Conv2d(3, 4, kernel_size=3, padding=1)
        self.head = nn.Linear(4, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = torch.relu(self.fc1(x))
        hidden = self.block(hidden)
        return self.head(hidden)


class TinyPolicy(nn.Module):
    """Policy-like wrapper mirroring ILPolicy's ``net`` / distribution layout."""

    def __init__(self, seed: int = 0):
        super().__init__()
        self.net = TinyNet(seed)
        self.action_distribution = nn.Linear(4, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.action_distribution(self.net(x))


def make_cfg(**overrides) -> LoRAConfig:
    values = dict(
        enabled=True,
        r=4,
        alpha=8,
        dropout=0.0,  # deterministic for output-equivalence checks
        target_modules=None,
        bias="none",
        task_type=None,
        freeze_base=True,
        save_adapter_only=False,
        gradient_checkpointing=False,
        include_conv=False,
    )
    values.update(overrides)
    return LoRAConfig(**values)


@pytest.fixture()
def inputs() -> torch.Tensor:
    generator = torch.Generator().manual_seed(123)
    return torch.randn(6, 8, generator=generator)


# ---------------------------------------------------------------------------
# Config parsing
# ---------------------------------------------------------------------------
def test_from_config_reads_il_lora_node():
    config = OmegaConf.create(
        {
            "IL": {
                "LORA": {
                    "enabled": True,
                    "r": 16,
                    "alpha": 32,
                    "dropout": 0.1,
                    "target_modules": ["block.0", "head"],
                    "bias": "lora_only",
                    "task_type": None,
                    "freeze_base": True,
                    "save_adapter_only": True,
                    "gradient_checkpointing": True,
                    "include_conv": True,
                }
            }
        }
    )
    cfg = LoRAConfig.from_config(config)
    assert cfg.enabled is True
    assert cfg.r == 16
    assert cfg.alpha == 32
    assert cfg.dropout == pytest.approx(0.1)
    assert cfg.target_modules == ["block.0", "head"]
    assert cfg.bias == "lora_only"
    assert cfg.task_type is None
    assert cfg.save_adapter_only is True
    assert cfg.include_conv is True
    assert is_lora_enabled(config) is True


def test_from_config_defaults_and_disabled():
    assert LoRAConfig.from_config(OmegaConf.create({})).enabled is False
    assert LoRAConfig.from_config(OmegaConf.create({"IL": {}})).enabled is False
    cfg = LoRAConfig.from_config(OmegaConf.create({"IL": {"LORA": {"enabled": False}}}))
    assert cfg.enabled is False
    assert cfg.r == 8 and cfg.alpha == 16
    assert cfg.target_modules is None
    assert is_lora_enabled({"IL": {"LORA": {"enabled": False}}}) is False


def test_from_config_accepts_persisted_dict_and_rejects_bad_bias():
    saved = make_cfg(r=8, alpha=16, target_modules=None).to_dict()
    restored = LoRAConfig.from_dict(saved)
    assert restored.enabled is True
    assert restored.r == 8 and restored.alpha == 16

    with pytest.raises(ValueError):
        LoRAConfig.from_config(
            OmegaConf.create({"IL": {"LORA": {"enabled": True, "bias": "nonsense"}}})
        )


def test_from_config_accepts_string_target_modules():
    cfg = LoRAConfig.from_config(
        OmegaConf.create({"IL": {"LORA": {"enabled": True, "target_modules": " a , b "}}})
    )
    assert cfg.target_modules == ["a", "b"]
    cfg_auto = LoRAConfig.from_config(
        OmegaConf.create({"IL": {"LORA": {"enabled": True, "target_modules": "all-linear"}}})
    )
    assert cfg_auto.target_modules is None


# ---------------------------------------------------------------------------
# Disabled path / target detection
# ---------------------------------------------------------------------------
def test_disabled_returns_same_model_without_adapters(inputs):
    model = TinyNet()
    wrapped = apply_lora(model, LoRAConfig(enabled=False))
    assert wrapped is model
    assert is_lora_model(model) is False
    assert not any("lora_" in name for name, _ in model.named_parameters())


def test_detect_target_modules_finds_all_linears_and_optional_convs():
    model = TinyNet()
    targets = detect_target_modules(model)
    assert "fc1" in targets
    assert "block.0" in targets
    assert "block.2" in targets
    assert "head" in targets
    assert "conv" not in targets

    targets_with_conv = detect_target_modules(model, include_conv=True)
    assert "conv" in targets_with_conv
    assert "fc1" in targets_with_conv


# ---------------------------------------------------------------------------
# Wrapping semantics
# ---------------------------------------------------------------------------
def _adapted_modules(model: nn.Module) -> set:
    """Fully-qualified names of the modules that received an adapter."""
    prefix = "base_model.model."
    names = set()
    for name, _ in model.named_parameters():
        if "lora_" not in name:
            continue
        target = name.rsplit(".lora_", 1)[0]
        if target.startswith(prefix):
            target = target[len(prefix):]
        names.add(target)
    return names


def test_only_adapter_parameters_are_trainable(inputs):
    model = TinyPolicy()
    wrapped = apply_lora(model, make_cfg())
    assert is_lora_model(wrapped) is True

    trainable_names = [name for name, p in wrapped.named_parameters() if p.requires_grad]
    assert trainable_names, "expected at least one trainable adapter parameter"
    assert all("lora_" in name for name in trainable_names), trainable_names

    trainable, total, ratio = lora_trainable_parameters(wrapped)
    assert trainable == sum(
        p.numel() for name, p in wrapped.named_parameters() if p.requires_grad
    )
    assert total == sum(p.numel() for p in wrapped.parameters())
    assert 0.0 < ratio < 0.5


def test_zero_initialised_adapters_preserve_outputs(inputs):
    base = TinyPolicy()
    reference = copy.deepcopy(base).eval()
    wrapped = apply_lora(base, make_cfg()).eval()
    with torch.no_grad():
        expected = reference(inputs)
        actual = wrapped(inputs)
    assert torch.allclose(expected, actual, atol=1e-6)


def test_apply_lora_is_idempotent(inputs):
    model = TinyPolicy()
    once = apply_lora(model, make_cfg())
    adapter_count = sum(1 for name, _ in once.named_parameters() if "lora_" in name)
    twice = apply_lora(once, make_cfg())
    assert twice is once
    assert sum(1 for name, _ in twice.named_parameters() if "lora_" in name) == adapter_count


def test_explicit_target_modules_limits_wrapping():
    model = TinyNet()
    wrapped = apply_lora(model, make_cfg(target_modules=["block.0"]))
    assert _adapted_modules(wrapped) == {"block.0"}


def test_include_conv_wraps_conv_layers():
    model = TinyNet()
    wrapped = apply_lora(model, make_cfg(include_conv=True))
    assert "conv" in _adapted_modules(wrapped)


def test_describe_lora_reports_configuration():
    model = TinyPolicy()
    wrapped = apply_lora(model, make_cfg(r=4, alpha=8))
    info = describe_lora(wrapped)
    assert info["is_lora"] is True
    assert info["trainable_params"] > 0
    assert info["total_params"] > info["trainable_params"]
    adapter = info["adapters"]["default"]
    assert adapter["r"] == 4
    assert adapter["lora_alpha"] == 8
    assert "lora_" not in str(describe_lora(TinyPolicy()))  # disabled-style report


# ---------------------------------------------------------------------------
# Persistence / merging
# ---------------------------------------------------------------------------
def _randomize_adapters(model: nn.Module) -> None:
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_" in name:
                param.add_(0.05 * torch.randn_like(param))


def test_save_load_adapter_roundtrip(tmp_path, inputs):
    torch.manual_seed(7)
    base = TinyPolicy()
    reference_base = copy.deepcopy(base)

    trained = apply_lora(base, make_cfg())
    _randomize_adapters(trained)
    trained.eval()
    with torch.no_grad():
        expected = trained(inputs)

    adapter_path = tmp_path / "adapter.pth"
    save_lora_adapter(trained, str(adapter_path))
    assert adapter_path.exists()
    assert peft_config_dict(trained)

    fresh = apply_lora(reference_base, make_cfg()).eval()
    load_lora_adapter(fresh, str(adapter_path))
    with torch.no_grad():
        actual = fresh(inputs)
    assert torch.allclose(expected, actual, atol=1e-6)


def test_load_adapter_from_in_memory_state_dict(inputs):
    torch.manual_seed(11)
    base = TinyPolicy()
    trained = apply_lora(base, make_cfg())
    _randomize_adapters(trained)
    trained.eval()
    # ``adapter_state_dict`` emits peft's canonical (adapter-name-free) keys;
    # raw ``named_parameters`` keys already contain ".default." and would be
    # re-mapped a second time by peft's loader.
    state = adapter_state_dict(trained)
    fresh = apply_lora(TinyPolicy(), make_cfg()).eval()  # same seed/weights, unwrapped
    load_lora_adapter(fresh, state_dict=state)
    with torch.no_grad():
        assert torch.allclose(trained(inputs), fresh(inputs), atol=1e-6)


def test_merge_and_unload_matches_adapter_model(inputs):
    torch.manual_seed(3)
    base = TinyPolicy()
    wrapped = apply_lora(base, make_cfg()).eval()
    _randomize_adapters(wrapped)
    with torch.no_grad():
        expected = wrapped(inputs)

    merged = merge_and_unload(wrapped)
    merged.eval()
    assert is_lora_model(merged) is False
    assert not any("lora_" in name for name, _ in merged.named_parameters())
    with torch.no_grad():
        actual = merged(inputs)
    assert torch.allclose(expected, actual, atol=1e-5)


def test_checkpoint_style_roundtrip_restores_full_state_dict(inputs):
    """Mirror what BaseILTrainer.save_checkpoint stores for LoRA runs."""
    torch.manual_seed(5)
    base = TinyPolicy()
    trained = apply_lora(base, make_cfg())
    _randomize_adapters(trained)
    trained.eval()
    with torch.no_grad():
        expected = trained(inputs)

    checkpoint = {
        "state_dict": trained.state_dict(),
        "lora": True,
        "lora_config": make_cfg().to_dict(),
        "peft_config": peft_config_dict(trained),
    }
    fresh_cfg = LoRAConfig.from_dict(checkpoint["lora_config"])
    fresh = apply_lora(TinyPolicy(), fresh_cfg)
    fresh.load_state_dict(checkpoint["state_dict"])
    fresh.eval()
    with torch.no_grad():
        assert torch.allclose(expected, fresh(inputs), atol=1e-6)


def test_apply_full_finetune_disables_lora_and_unfreezes_frozen_parts():
    """--full-finetune must flip the three flags that make training ``full``."""
    from trajnew.train import apply_full_finetune

    config = OmegaConf.create(
        {
            "IL": {"LORA": {"enabled": True, "r": 8}},
            "MODEL": {
                "RGB_ENCODER": {"trainable": False},
                "INSTRUCTION_ENCODER": {"fine_tune_embeddings": False},
            },
        }
    )

    apply_full_finetune(config)

    assert config.IL.LORA.enabled is False
    assert config.MODEL.RGB_ENCODER.trainable is True
    assert config.MODEL.INSTRUCTION_ENCODER.fine_tune_embeddings is True
    # Idempotent: applying it twice keeps the same state.
    apply_full_finetune(config)
    assert config.IL.LORA.enabled is False


def test_apply_full_finetune_creates_missing_nodes():
    from trajnew.train import apply_full_finetune

    config = OmegaConf.create({"IL": {"LORA": {"enabled": True}}})
    apply_full_finetune(config)

    assert config.MODEL.RGB_ENCODER.trainable is True
    assert config.MODEL.INSTRUCTION_ENCODER.fine_tune_embeddings is True
