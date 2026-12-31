#!/usr/bin/env python3
"""Standalone LoRA fine-tuning driver for SatNav policies on TrajNew data.

Three modes:

1. ``python trajnew/train.py --smoke``
   GPU smoke test for the generic LoRA plumbing: builds the real SatNav
   ``seq2seq`` policy, wraps it with peft adapters, and runs >=30 optimizer
   steps on a fixed synthetic batch while reporting loss / memory / step rate.
   Runs on GPU1 (``CUDA_VISIBLE_DEVICES=1``) and falls back 8 -> 4 -> 2 -> 1
   batch size on CUDA OOM.

2. ``python trajnew/train.py --dataset --config configs/trajnew_lora_train.yaml``
   Explicit-trajectory imitation learning on :class:`trajnew.dataset.TrajNewDataset`
   (CONTRACT.md section 3).  Ground-truth corners are rendered through
   :class:`trajnew.simulator.TrajNewSimulator` (CONTRACT.md section 4) and the
   teacher actions are derived from consecutive GT quad poses.  Both imports
   are lazy: this mode fails with a precise message when the TrajNew modules
   are not available yet.

3. ``python trajnew/train.py --prepare-smoke-data``
   Writes a tiny offline trajectory dataset (JPEG frames + annotations +
   vocab) used by ``run.py --exp-config configs/trajnew_lora_train.yaml``.
   This keeps the config-driven end-to-end LoRA check independent of the
   (unavailable in this environment) satsim / rasterio stack.

Nothing here modifies SatNav training internals: it reuses
``satnav.training.lora``, ``satnav.training.utils.collate_fn`` and the
``ModelRegistry`` exactly like the real trainers do.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from omegaconf import OmegaConf

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from satnav.models import ModelRegistry  # noqa: E402  (registers baselines)
from satnav.training.lora import (  # noqa: E402
    LoRAConfig,
    apply_lora,
    describe_lora,
    lora_trainable_parameters,
    save_lora_adapter,
)
from satnav.training.utils import collate_fn, tokenize_instruction  # noqa: E402
from satnav.utils.build_vocab import VocabDict, tokenize  # noqa: E402

ACTION_NAMES = ["STOP", "MOVE_FORWARD", "TURN_LEFT", "TURN_RIGHT"]
STOP, FORWARD, TURN_LEFT, TURN_RIGHT = 0, 1, 2, 3

# CONTRACT.md: 1 degree of latitude/longitude ~= 11.13e4 metres for the
# traj_new satellite scene grid.
M_PER_DEG = 11.13e4


# ---------------------------------------------------------------------------
# Generic config helpers (DictConfig / dict / namespace)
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
    return default if value is None else value


def _select(config: Any, dotted: str, default: Any = None) -> Any:
    node = config
    for part in dotted.split("."):
        if node is None:
            return default
        if isinstance(node, dict):
            node = node.get(part)
        else:
            try:
                node = getattr(node, part)
            except (AttributeError, KeyError):
                return default
    return default if node is None else node


def resolve_device(gpu: int) -> torch.device:
    """Pick a visible CUDA device, falling back to 0 when ``gpu`` is out of range.

    SatNav configs are written with host GPU ids (e.g. TORCH_GPU_ID=1) while
    ``CUDA_VISIBLE_DEVICES`` may expose that card as index 0; this mirrors the
    same defensive fallback used by BaseILTrainer.
    """
    if not torch.cuda.is_available():
        print("[train] WARNING: CUDA unavailable -> running on CPU")
        return torch.device("cpu")
    count = torch.cuda.device_count()
    if gpu < 0 or gpu >= count:
        print(f"[train] WARNING: requested GPU {gpu} but only {count} visible "
              f"(CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}); using 0")
        gpu = 0
    torch.cuda.set_device(gpu)
    return torch.device("cuda", gpu)


def _load_experiment_config(path: str):
    """Mirror run.py's merge order: ``_base_`` -> task config -> experiment."""
    cfg = OmegaConf.load(path)
    base = cfg.get("_base_", None) if hasattr(cfg, "get") else None
    if base:
        base_path = Path(base)
        if not base_path.is_absolute() and not base_path.exists():
            base_path = Path(path).resolve().parent / base
        if base_path.exists():
            cfg = OmegaConf.merge(OmegaConf.load(str(base_path)), cfg)
        if "_base_" in cfg:
            del cfg["_base_"]
    task_path = cfg.get("BASE_TASK_CONFIG_PATH", None)
    if task_path and Path(task_path).exists():
        cfg = OmegaConf.merge(OmegaConf.load(task_path), cfg)
    return cfg


# ---------------------------------------------------------------------------
# Policy construction
# ---------------------------------------------------------------------------
def _observation_space(rgb_size: int, instruction_len: int) -> Dict[str, Any]:
    return {
        "rgb": {"shape": (rgb_size, rgb_size, 3), "dtype": "uint8",
                "description": "Satellite RGB view"},
        "instruction": {"shape": (instruction_len,), "dtype": "int64",
                        "description": "Tokenized navigation instruction"},
    }


def build_policy(config, device: torch.device, rgb_size: int, instruction_len: int):
    model_cfg = config.MODEL
    policy_name = str(_get(model_cfg, "policy_name", "seq2seq"))
    print(f"[train] Building policy '{policy_name}' "
          f"(rgb={rgb_size}px, instruction_len={instruction_len})")
    policy_class = ModelRegistry.get_model(policy_name)
    policy = policy_class.from_config(
        config=config,
        observation_space=_observation_space(rgb_size, instruction_len),
        action_space={"actions": list(ACTION_NAMES)},
    )
    policy.to(device)
    return policy


def wrap_with_lora(policy, config):
    """Apply IL.LORA.* adapters to ``policy`` (no-op when disabled)."""
    lora_cfg = LoRAConfig.from_config(config)
    if not lora_cfg.enabled:
        print("[train] IL.LORA.enabled is false -> plain fine-tuning (no adapters)")
        return policy, None
    wrapped = apply_lora(policy, lora_cfg)
    return wrapped, lora_cfg


# ---------------------------------------------------------------------------
# Training step (same math as BaseILTrainer._update_agent, no scheduled sampling)
# ---------------------------------------------------------------------------
def train_step(
    policy,
    optimizer,
    batch: Sequence[Any],
    device: torch.device,
    max_grad_norm: float = 5.0,
) -> Tuple[float, float]:
    observations, prev_actions, not_done_masks, teacher_actions = batch[:4]
    observations = {key: value.to(device, non_blocking=True)
                    for key, value in observations.items()}
    prev_actions = prev_actions.to(device, non_blocking=True)
    not_done_masks = not_done_masks.to(device, non_blocking=True)
    teacher_actions = teacher_actions.to(device, non_blocking=True)

    T, N = teacher_actions.size()
    states = policy.net.get_initial_state(N, device)
    distribution = policy.build_distribution(
        observations, states, prev_actions, not_done_masks
    )
    logits = distribution.logits.view(T, N, -1)
    loss = torch.nn.functional.cross_entropy(
        logits.permute(0, 2, 1), teacher_actions
    )

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    trainable = [p for p in policy.parameters() if p.requires_grad]
    grad_norm = torch.nn.utils.clip_grad_norm_(trainable, max_grad_norm)
    optimizer.step()
    return float(loss.detach()), float(grad_norm)


# ---------------------------------------------------------------------------
# Mode 1: --smoke
# ---------------------------------------------------------------------------
SMOKE_MODEL = {
    "policy_name": "seq2seq",
    "normalize_rgb": False,
    "INSTRUCTION_ENCODER": {
        "sensor_uuid": "instruction",
        "embedding_size": 32,
        "hidden_size": 64,
        "rnn_type": "LSTM",
        "bidirectional": False,
        "final_state_only": True,
        "use_pretrained_embeddings": False,
        "fine_tune_embeddings": False,
        "vocab_size": 32,
    },
    "RGB_ENCODER": {
        "cnn_type": "TorchVisionResNet18",
        "output_size": 64,
        "trainable": False,
        "pretrained": False,
        "normalize_visual_inputs": False,
    },
    "SEQ2SEQ": {
        "hidden_size": 128,
        "rnn_type": "GRU",
        "num_layers": 1,
        "use_prev_action": True,
    },
}


def smoke_config(args) -> Any:
    return OmegaConf.create(
        {
            "TORCH_GPU_ID": args.gpu,
            "IL": {
                "lr": args.lr,
                "batch_size": args.batch_size or 8,
                "epochs": 1,
                "use_inflection_weighting": False,
                "use_class_weighting": False,
                "LORA": {
                    "enabled": True,
                    "r": args.lora_r,
                    "alpha": args.lora_alpha,
                    "dropout": 0.05,
                    "target_modules": None,
                    "bias": "none",
                    "task_type": None,
                    "freeze_base": True,
                    "save_adapter_only": False,
                    "gradient_checkpointing": False,
                    "include_conv": args.include_conv,
                },
            },
            "MODEL": SMOKE_MODEL,
        }
    )


def make_synthetic_batch(
    batch_size: int,
    traj_len: int,
    rgb_size: int,
    instruction_len: int,
    vocab_size: int,
    seed: int = 0,
) -> Tuple[Any, ...]:
    """A fully deterministic synthetic batch in collate_fn's (T*N) format."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    T, N = traj_len, batch_size
    rgb = torch.randint(0, 256, (T * N, rgb_size, rgb_size, 3),
                        generator=generator, dtype=torch.uint8)
    instruction = torch.randint(2, vocab_size, (T * N, instruction_len),
                                generator=generator, dtype=torch.long)
    teacher = torch.randint(0, len(ACTION_NAMES), (T, N), generator=generator)
    prev_actions = torch.zeros(T * N, 1, dtype=torch.long)
    # Collate convention: mask row 0 is 0 (episode start), rest are 1.
    masks = torch.ones(T * N, 1, dtype=torch.float32)
    masks.view(T, N)[0, :] = 0.0
    return (
        {"rgb": rgb, "instruction": instruction},
        prev_actions,
        masks,
        teacher,
    )


def run_smoke_attempt(policy, batch, device, steps: int, lr: float, log_every: int):
    """Run ``steps`` optimizer steps; returns loss trace and timing."""
    optimizer = torch.optim.Adam(
        [p for p in policy.parameters() if p.requires_grad], lr=lr
    )
    losses: List[float] = []
    grad_norms: List[float] = []
    torch.cuda.synchronize(device) if device.type == "cuda" else None
    start = time.time()
    for step in range(1, steps + 1):
        loss, grad_norm = train_step(policy, optimizer, batch, device)
        losses.append(loss)
        grad_norms.append(grad_norm)
        if step == 1 or step == steps or step % log_every == 0:
            print(f"[smoke] step {step:03d}/{steps}  loss={loss:.4f}  "
                  f"grad_norm={grad_norm:.3f}")
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.time() - start
    return losses, grad_norms, elapsed


def apply_full_finetune(config) -> None:
    """Switch a LoRA experiment config to plain full-parameter fine-tuning.

    ``IL.LORA.enabled=false`` makes the trainer/LoRA wrapper a no-op, and the two
    frozen sub-modules of the default recipe are unfrozen so that "full" really
    means every weight (RGB backbone + instruction embedding + RNN + heads).
    """
    from omegaconf import open_dict

    with open_dict(config):
        config.IL.LORA.enabled = False
        if "MODEL" not in config:
            config.MODEL = {}
        if "RGB_ENCODER" not in config.MODEL:
            config.MODEL.RGB_ENCODER = {}
        config.MODEL.RGB_ENCODER.trainable = True
        if "INSTRUCTION_ENCODER" not in config.MODEL:
            config.MODEL.INSTRUCTION_ENCODER = {}
        config.MODEL.INSTRUCTION_ENCODER.fine_tune_embeddings = True
    print("[train] full-parameter fine-tuning: LoRA disabled, "
          "RGB backbone + instruction embeddings unfrozen")


def run_smoke(args) -> int:
    device = resolve_device(args.gpu)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print("=" * 80)
    mode = "full-parameter fine-tuning" if args.full_finetune else "LoRA"
    print(f"SatNav {mode} smoke test | device={device} | steps={args.steps}")
    print("=" * 80)

    config = smoke_config(args)
    if args.full_finetune:
        apply_full_finetune(config)
    rgb_size = args.rgb_size
    instruction_len = 16
    vocab_size = 32

    base_batch_size = args.batch_size or 8
    candidate_batch_sizes = [base_batch_size]
    for smaller in (8, 4, 2, 1):
        if smaller < base_batch_size and smaller not in candidate_batch_sizes:
            candidate_batch_sizes.append(smaller)
    # de-duplicate while keeping order, guarantee 1 as last resort
    seen = set()
    candidate_batch_sizes = [b for b in candidate_batch_sizes
                             if not (b in seen or seen.add(b))]
    if candidate_batch_sizes[-1] != 1:
        candidate_batch_sizes.append(1)

    results = None
    chosen_bs = None
    for bs in candidate_batch_sizes:
        print("\n" + "-" * 80)
        print(f"[smoke] Attempting batch_size={bs} (traj_len={args.seq_len})")
        print("-" * 80)
        try:
            if device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
            torch.manual_seed(0)
            policy = build_policy(config, device, rgb_size, instruction_len)
            policy, lora_cfg = wrap_with_lora(policy, config)
            if lora_cfg is None and not args.full_finetune:
                raise RuntimeError("smoke test requires IL.LORA.enabled=true or --full-finetune")
            trainable, total, ratio = lora_trainable_parameters(policy)
            print(f"[smoke] Trainable params: {trainable:,}/{total:,} "
                  f"({100.0 * ratio:.4f}%)")
            batch = make_synthetic_batch(
                bs, args.seq_len, rgb_size, instruction_len, vocab_size
            )
            losses, grad_norms, elapsed = run_smoke_attempt(
                policy, batch, device, args.steps, args.lr, args.log_every
            )
            peak_mib = (
                torch.cuda.max_memory_allocated(device) / (1024 ** 2)
                if device.type == "cuda" else 0.0
            )
            results = {
                "losses": losses,
                "grad_norms": grad_norms,
                "elapsed": elapsed,
                "peak_mib": peak_mib,
                "trainable": trainable,
                "total": total,
                "ratio": ratio,
                "policy": policy,
                "lora_cfg": lora_cfg,
            }
            chosen_bs = bs
            break
        except torch.cuda.OutOfMemoryError as exc:  # type: ignore[attr-defined]
            print(f"[smoke] CUDA OOM at batch_size={bs}: {exc}")
            if device.type == "cuda":
                torch.cuda.empty_cache()
            try:
                del policy  # noqa: F821 - defined in try
            except Exception:
                pass
            if bs == 1:
                print("[smoke] FATAL: batch_size=1 still OOM")
                return 1
            print(f"[smoke] Falling back: {bs} -> next smaller batch size")
        finally:
            if device.type == "cuda":
                torch.cuda.empty_cache()

    if results is None:
        print("[smoke] FATAL: no attempt completed")
        return 1

    losses = results["losses"]
    steps_per_s = args.steps / max(results["elapsed"], 1e-9)
    print("\n" + "=" * 80)
    print("SMOKE SUMMARY")
    print("=" * 80)
    print(f"  batch_size_used        : {chosen_bs} (requested {args.batch_size})")
    print(f"  traj_len              : {args.seq_len}")
    print(f"  optimizer_steps       : {len(losses)}")
    print(f"  loss_first            : {losses[0]:.4f}")
    print(f"  loss_last             : {losses[-1]:.4f}")
    print(f"  loss_min              : {min(losses):.4f}")
    print(f"  trainable/total       : {results['trainable']:,}/{results['total']:,} "
          f"({100.0 * results['ratio']:.4f}%)")
    print(f"  peak_gpu_mib          : {results['peak_mib']:.1f}")
    print(f"  wall_time_s           : {results['elapsed']:.2f}")
    print(f"  steps_per_s           : {steps_per_s:.2f}")
    print(f"  final_grad_norm       : {results['grad_norms'][-1]:.3f}")
    print(f"  lora                  : {json.dumps(describe_lora(results['policy']), default=str)[:400]}")

    if results["lora_cfg"] is not None:
        adapter_path = "output/trajnew_lora_smoke/smoke_adapter.pth"
        save_lora_adapter(results["policy"], adapter_path,
                          extra={"smoke": {"batch_size": chosen_bs,
                                           "steps": len(losses),
                                           "loss_first": losses[0],
                                           "loss_last": losses[-1]}})
    else:
        print("[smoke] full-parameter run: no adapter file written")

    if not (len(losses) >= args.min_steps and losses[-1] < losses[0]):
        print(f"[smoke] FAILED: steps={len(losses)} (need >= {args.min_steps}) "
              f"loss {losses[0]:.4f} -> {losses[-1]:.4f} (need decrease)")
        return 1
    kind = "adapters trained" if results["lora_cfg"] is not None else "full parameters trained"
    print(f"[smoke] PASS: {kind}, loss decreased, steps >= {args.min_steps}")
    return 0


# ---------------------------------------------------------------------------
# Mode 2: --dataset (TrajNew CONTRACT.md sections 3 & 4)
# ---------------------------------------------------------------------------
def _episode_instruction(episode) -> str:
    def _text(value):
        if isinstance(value, str):
            return value
        if value is None:
            return None
        for attr in ("instruction_text", "text"):
            text = getattr(value, attr, None)
            if isinstance(text, str) and text.strip():
                return text
        if isinstance(value, dict):
            for key in ("instruction_text", "text"):
                if isinstance(value.get(key), str):
                    return value[key]
        return None

    if isinstance(episode, dict):
        for key in ("instruction", "instruction_text"):
            text = _text(episode.get(key))
            if text:
                return text
        aux = episode.get("aux_info") or {}
    else:
        for attr in ("instruction", "instruction_text"):
            text = _text(getattr(episode, attr, None))
            if text:
                return text
        aux = getattr(episode, "aux_info", {}) or {}
    text = _text(aux.get("instruction") if isinstance(aux, dict) else None)
    return text or "go to the destination"


def _episode_aux(episode) -> Dict[str, Any]:
    aux = episode.get("aux_info") if isinstance(episode, dict) else getattr(episode, "aux_info", None)
    return dict(aux or {})


def _path_corners(aux: Dict[str, Any]) -> np.ndarray:
    corners = aux.get("gt_path_corners")
    if corners is None:
        corners = aux.get("path_corners")
    if corners is None:
        raise KeyError(
            "episode.aux_info['gt_path_corners'] missing; TrajNewDataset must follow "
            "trajnew/CONTRACT.md section 3"
        )
    array = np.asarray(corners, dtype=np.float64)
    if array.ndim == 3:
        # (K, 4, 2); a few sources use a flat (4K, 2) layout.
        if array.shape[1:] != (4, 2):
            raise ValueError(f"Unsupported gt_path_corners shape {array.shape}")
        return array
    if array.ndim == 2 and array.shape[0] % 4 == 0:
        return array.reshape(-1, 4, 2)
    raise ValueError(f"Unsupported gt_path_corners shape {array.shape}")


def _quad_center(quad: np.ndarray) -> np.ndarray:
    return quad.mean(axis=0)


def _heading_between(start: np.ndarray, end: np.ndarray) -> float:
    """CONTRACT.md section 2 heading in degrees (compass, clockwise from north)."""
    delta = np.asarray(end, dtype=np.float64) - np.asarray(start, dtype=np.float64)
    dlat, dlon = float(delta[0]), float(delta[1])
    if abs(dlat) < 1e-9 and abs(dlon) < 1e-9:
        return 0.0
    return (360.0 - math.degrees(math.atan2(dlat, dlon)) + 90.0) % 360.0


def _quad_heading(quad: np.ndarray) -> float:
    center = _quad_center(quad)
    front_mid = (np.asarray(quad[0]) + np.asarray(quad[1])) / 2.0
    return _heading_between(center, front_mid)


def _wrap_degrees(angle: float) -> float:
    return (angle + 180.0) % 360.0 - 180.0


def _altitude(aux: Dict[str, Any]) -> float:
    for key in ("altitude", "gps_altitude", "des_altitude", "camera_altitude"):
        value = aux.get(key)
        if value is not None:
            try:
                return float(value)
            except (TypeError, ValueError):
                continue
    return 200.0


def _set_sim_corners(sim, quad: np.ndarray) -> bool:
    """Feed exact GT corners to the simulator (preferred supervision path)."""
    quad = np.asarray(quad, dtype=np.float64)
    if hasattr(sim, "set_corners"):
        try:
            sim.set_corners(quad)
            return True
        except Exception as exc:
            print(f"[dataset] sim.set_corners failed ({exc}); trying attribute access")
    for attr in ("_corners", "corners", "_quad"):
        if hasattr(sim, attr):
            try:
                setattr(sim, attr, quad.copy())
                return True
            except Exception:
                continue
    return False


def _teacher_actions(
    centers: np.ndarray,
    headings: np.ndarray,
    forward_step: float,
    turn_angle: float,
) -> List[int]:
    """Derive discrete teacher actions from consecutive GT quad poses."""
    actions: List[int] = []
    for k in range(len(centers) - 1):
        dlat = float(centers[k + 1][0] - centers[k][0])
        dlon = float(centers[k + 1][1] - centers[k][1])
        heading = math.radians(headings[k])
        # (north, east) unit vectors; compass heading clockwise from north.
        forward_m = dlat * math.cos(heading) + dlon * math.sin(heading)
        right_m = dlon * math.cos(heading) - dlat * math.sin(heading)
        turn = _wrap_degrees(headings[k + 1] - headings[k])
        if turn >= (turn_angle / 2.0):
            actions.append(TURN_RIGHT)
        elif turn <= -(turn_angle / 2.0):
            actions.append(TURN_LEFT)
        elif forward_m >= (forward_step / 2.0):
            actions.append(FORWARD)
        elif right_m >= (forward_step / 2.0):
            actions.append(FORWARD)  # sideways GT segments fall back to forward
        else:
            actions.append(STOP)
    if not actions:
        actions = [STOP]
    # A trajectory terminates on STOP only.
    actions[-1] = STOP
    return actions


def _resize_rgb(rgb: np.ndarray, size: int) -> np.ndarray:
    if rgb.shape[0] == size and rgb.shape[1] == size:
        return rgb
    import torch.nn.functional as F

    tensor = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1)
    tensor = F.interpolate(tensor.unsqueeze(0).float(), size=(size, size),
                           mode="bilinear", align_corners=False)
    return tensor.squeeze(0).permute(1, 2, 0).clamp(0, 255).to(torch.uint8).numpy()


def build_vocab_from_texts(texts: Sequence[str]) -> VocabDict:
    counter: Counter = Counter()
    for text in texts:
        counter.update(tokenize(text))
    word2idx = {"<pad>": 0, "<unk>": 1}
    for idx, (word, _count) in enumerate(counter.most_common(), start=2):
        word2idx[word] = idx
    return VocabDict(word2idx)


def _create_dataset_simulator(config, scenes_dir):
    """Instantiate the TrajNew simulator (CONTRACT.md section 4).

    A teammate simulator may expose its own ``create_simulator``; otherwise fall
    back to SatNav's registry factory, which instantiates
    ``SIMULATOR.CLASS=trajnew.simulator.TrajNewSimulator``.
    """
    try:
        from trajnew.simulator import create_simulator as trajnew_factory  # type: ignore
    except Exception:
        trajnew_factory = None
    if trajnew_factory is not None:
        return trajnew_factory(config, scenes_dir)

    from omegaconf import open_dict

    with open_dict(config):
        if "SIMULATOR" not in config:
            config.SIMULATOR = {}
        sim_node = config.SIMULATOR
        sim_node.CLASS = sim_node.get("CLASS") or "trajnew.simulator.TrajNewSimulator"
        if str(sim_node.get("TYPE", "")).lower() in ("", "satsim"):
            sim_node.TYPE = "trajnew"
    try:
        from satnav.sims import create_simulator as satnav_factory
    except Exception as exc:  # pragma: no cover - defensive
        raise SystemExit(
            "trajnew.train --dataset cannot create a simulator: neither "
            "trajnew.simulator.create_simulator nor satnav.sims.create_simulator "
            f"is available ({type(exc).__name__}: {exc}). See CONTRACT.md section 4."
        )
    print(f"[dataset] using satnav.sims.create_simulator with "
          f"SIMULATOR.CLASS={config.SIMULATOR.CLASS}")
    return satnav_factory(config, scenes_dir)


def build_trajnew_items(config, limit: Optional[int] = None):
    """Render GT-corner trajectories through the TrajNew simulator."""
    try:
        from trajnew.dataset import TrajNewDataset  # type: ignore
    except Exception as exc:
        raise SystemExit(
            "trajnew.train --dataset requires trajnew/dataset.py implementing "
            "TrajNewDataset per trajnew/CONTRACT.md section 3. Import failed: "
            f"{type(exc).__name__}: {exc}"
        )
    dataset = TrajNewDataset(config.DATASET)
    episodes = list(dataset.get_episode_iterator()) if hasattr(
        dataset, "get_episode_iterator") else list(dataset.episodes)
    if limit is not None:
        episodes = episodes[:limit]
    scenes_dir = getattr(dataset, "scenes_dir", _get(config.DATASET, "SCENES_DIR", None))
    sim = _create_dataset_simulator(config, scenes_dir)

    forward_step = float(_select(config, "SIMULATOR.FORWARD_STEP_SIZE", 10.0))
    turn_angle = float(_select(config, "SIMULATOR.TURN_ANGLE", 15.0))
    rgb_size = int(_select(config, "SIMULATOR.VIEW_SIZE", 224))
    instruction_len = int(_select(config, "IL.OFFLINE.max_instruction_len", 32))

    texts = [_episode_instruction(ep) for ep in episodes]
    vocab = build_vocab_from_texts(texts)
    print(f"[dataset] {len(episodes)} episodes | vocab={len(vocab)} | "
          f"scenes_dir={scenes_dir}")

    items = []
    for index, episode in enumerate(episodes):
        aux = _episode_aux(episode)
        quads = _path_corners(aux)
        scene_id = aux.get("map_name") or getattr(episode, "scene_id", None) or "scene"
        try:
            sim.reset(scene_id)
        except Exception:
            pass
        if hasattr(sim, "set_episode"):
            sim.set_episode(episode)

        centers = np.stack([_quad_center(q) for q in quads])
        headings = np.array([_quad_heading(q) for q in quads])
        altitude = _altitude(aux)
        frames: List[np.ndarray] = []
        for k, quad in enumerate(quads):
            exact = _set_sim_corners(sim, quad)
            if hasattr(sim, "set_agent_state"):
                try:
                    sim.set_agent_state(
                        position=centers[k].tolist(),
                        rotation=float(headings[k]),
                    )
                except TypeError:
                    sim.set_agent_state(centers[k].tolist(), float(headings[k]))
            if not exact:
                # No corner API: the center/heading agent state is the best we
                # can do; warn once per episode so results are interpretable.
                if k == 0:
                    print(f"[dataset] WARNING episode {index}: simulator exposes no "
                          "corner setter; using agent position/heading only")
            try:
                obs = sim.get_observations()
            except Exception as exc:
                raise SystemExit(
                    f"trajnew simulator get_observations() failed for episode {index} "
                    f"({type(exc).__name__}: {exc}); check trajnew/CONTRACT.md section 4"
                )
            rgb = obs["rgb"] if isinstance(obs, dict) else obs
            rgb = np.asarray(rgb)
            if rgb.dtype != np.uint8:
                rgb = np.clip(rgb, 0, 255).astype(np.uint8)
            rgb = _resize_rgb(rgb[:, :, :3], rgb_size)
            frames.append(rgb)

        if len(frames) < 2:
            continue
        actions = _teacher_actions(centers, headings, forward_step, turn_angle)
        traj_len = len(actions)  # one observation per supervised action
        frames = frames[:traj_len]
        if len(frames) < traj_len:
            continue
        prev_actions = [0] + [int(a) for a in actions[:-1]]
        instr = tokenize_instruction(texts[index], vocab, instruction_len)
        instruction = instr.unsqueeze(0).repeat(traj_len, 1)
        items.append(
            (
                {"rgb": torch.from_numpy(np.stack(frames, axis=0)),
                 "instruction": instruction},
                torch.tensor(prev_actions, dtype=torch.long),
                torch.tensor(actions, dtype=torch.long),
                torch.ones(traj_len, dtype=torch.float32),
            )
        )
        print(f"[dataset] episode {index}: {traj_len} steps | "
              f"instruction='{texts[index][:60]}' | quads={len(quads)}")

    if hasattr(sim, "close"):
        sim.close()
    if not items:
        raise SystemExit("No usable TrajNew trajectories were rendered")
    return items, vocab


def apply_dataset_defaults(config, args) -> None:
    """Point the DATASET node at the real traj_new release for --dataset runs.

    ``configs/trajnew_lora_train.yaml`` is tuned for the offline_trainer, so its
    DATASET node carries the example episodes / vocab paths.  In --dataset mode
    the node must describe ``TrajNewDataset`` instead (CONTRACT.md section 3);
    missing keys fall back to the dataset module's release defaults.
    """
    from trajnew.dataset import (  # type: ignore
        DEFAULT_ANNO_DIR,
        DEFAULT_SCENES_DIR,
    )
    from omegaconf import open_dict

    with open_dict(config):
        node = config.DATASET
        was_trajnew = node.get("TYPE") == "TrajNew"
        node.TYPE = "TrajNew"
        node.SPLIT = args.split or node.get("SPLIT") or "train"
        node.ANNO_DIR = args.anno_dir or node.get("ANNO_DIR") or DEFAULT_ANNO_DIR
        # The offline example-episodes file must not shadow <split>_data.json.
        node.DATA_PATH = None
        # An offline-trainer config points SCENES_DIR at its example resources;
        # only trust it when the config already described a TrajNew node.
        node.SCENES_DIR = (
            args.scenes_dir
            or (node.get("SCENES_DIR") if was_trajnew else None)
            or DEFAULT_SCENES_DIR
        )
        if args.limit is not None:
            node.LIMIT = int(args.limit)


def run_dataset(args) -> int:
    config = _load_experiment_config(args.config)
    apply_dataset_defaults(config, args)
    if args.full_finetune:
        apply_full_finetune(config)
    device = resolve_device(args.gpu)
    print("=" * 80)
    mode = "full-parameter fine-tuning" if args.full_finetune else "LoRA"
    print(f"TrajNew {mode} | config={args.config} | device={device}")
    print("=" * 80)
    print(f"[dataset] DATASET: TYPE={config.DATASET.get('TYPE')} "
          f"SPLIT={config.DATASET.get('SPLIT')} "
          f"ANNO_DIR={config.DATASET.get('ANNO_DIR')} "
          f"SCENES_DIR={config.DATASET.get('SCENES_DIR')}")

    items, vocab = build_trajnew_items(config, limit=args.limit)
    # The experiment config ships the 32-word smoke vocabulary; the real traj_new
    # instructions are far larger, so the embedding table has to be resized before
    # the policy is built (otherwise nn.Embedding raises "device-side assert").
    from omegaconf import open_dict

    with open_dict(config):
        if "INSTRUCTION_ENCODER" not in config.MODEL:
            config.MODEL.INSTRUCTION_ENCODER = {}
        config.MODEL.INSTRUCTION_ENCODER.vocab_size = int(len(vocab))
    print(f"[dataset] instruction vocab: {len(vocab)} tokens "
          f"(MODEL.INSTRUCTION_ENCODER.vocab_size)")
    rgb_size = int(_select(config, "SIMULATOR.VIEW_SIZE", 224))
    instruction_len = int(_select(config, "IL.OFFLINE.max_instruction_len", 32))
    policy = build_policy(config, device, rgb_size, instruction_len)
    policy, lora_cfg = wrap_with_lora(policy, config)

    batch_size = int(args.batch_size or _select(config, "IL.batch_size", 8))
    max_steps = int(args.max_steps)
    epochs = int(_select(config, "IL.epochs", 1))
    lr = float(_select(config, "IL.lr", 3e-4))
    optimizer = torch.optim.Adam(
        [p for p in policy.parameters() if p.requires_grad], lr=lr
    )

    # Drop the final batch if it is a singleton (RNN state is fine, but keep it simple).
    batches = [items[i:i + batch_size] for i in range(0, len(items), batch_size)]
    batches = [b for b in batches if b]
    print(f"[dataset] {len(batches)} batch(es) of <= {batch_size} trajectories per epoch")

    global_step = 0
    losses: List[float] = []
    for epoch in range(epochs):
        for batch_items in batches:
            batch = collate_fn(batch_items)
            loss, _grad_norm = train_step(policy, optimizer, batch, device)
            losses.append(loss)
            global_step += 1
            print(f"[dataset] epoch {epoch + 1}/{epochs} step {global_step} "
                  f"loss={loss:.4f}")
            if global_step >= max_steps:
                break
        if global_step >= max_steps:
            break

    trainable, total, ratio = lora_trainable_parameters(policy)
    if device.type == "cuda":
        print(f"[dataset] peak GPU memory: "
              f"{torch.cuda.max_memory_allocated(device) / 2 ** 20:.1f} MiB "
              f"(batch_size={batch_size})")
    print(f"[dataset] steps={len(losses)} loss {losses[0]:.4f} -> {losses[-1]:.4f} "
          f"| trainable {trainable:,}/{total:,} ({100.0 * ratio:.4f}%)")
    out_dir = Path(_select(config, "CHECKPOINT_FOLDER",
                           "output/trajnew_lora_smoke/checkpoints"))
    out_dir.mkdir(parents=True, exist_ok=True)
    if lora_cfg is not None:
        save_lora_adapter(policy, str(out_dir / "lora_adapter.pth"),
                          extra={"steps": len(losses), "losses": losses})
    else:
        torch.save(policy.state_dict(), out_dir / "full_state_dict.pth")
    print("[dataset] finished")
    return 0


# ---------------------------------------------------------------------------
# Mode 3: --prepare-smoke-data (offline dataset for run.py end-to-end check)
# ---------------------------------------------------------------------------
SMOKE_INSTRUCTIONS = [
    "go east then turn right and stop",
    "move north along the road and stop",
    "turn left and go to the destination",
    "go south then turn right and stop",
    "move forward to the target building",
    "follow the river east and stop",
]
SMOKE_ACTIONS = [
    [-1, FORWARD, FORWARD, TURN_RIGHT, FORWARD, STOP],
    [-1, FORWARD, TURN_LEFT, FORWARD, STOP],
    [-1, TURN_LEFT, FORWARD, FORWARD, STOP],
    [-1, FORWARD, FORWARD, TURN_RIGHT, STOP],
    [-1, FORWARD, FORWARD, FORWARD, STOP],
    [-1, TURN_RIGHT, FORWARD, STOP],
]


def prepare_smoke_data(root: str = "output/trajnew_lora_smoke", seed: int = 0) -> Path:
    """Write tiny pre-rendered trajectory data for the offline trainer."""
    from PIL import Image

    data_root = Path(root) / "trajectory_data"
    images_root = data_root / "images"
    images_root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    annotations = []
    for index, (instruction, actions) in enumerate(
        zip(SMOKE_INSTRUCTIONS, SMOKE_ACTIONS)
    ):
        video = f"ep{index:02d}"
        frame_dir = images_root / video / "rgb"
        frame_dir.mkdir(parents=True, exist_ok=True)
        # Teacher targets = actions[1:], one pre-action frame each.
        num_frames = len(actions) - 1
        for frame_idx in range(num_frames):
            base = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
            # Add a deterministic stripe so frames are distinguishable.
            base[:, (frame_idx * 7) % 64] = 255
            Image.fromarray(base).save(
                frame_dir / f"{frame_idx:06d}.jpg", quality=90
            )
        annotations.append(
            {
                "id": f"traj{index}",
                "video": f"images/{video}",
                "instructions": [instruction],
                "actions": list(actions),
            }
        )

    annotations_path = data_root / "annotations.json"
    with open(annotations_path, "w", encoding="utf-8") as handle:
        json.dump(annotations, handle, indent=2)

    vocab = build_vocab_from_texts(SMOKE_INSTRUCTIONS)
    vocab_path = data_root / "vocab.json"
    vocab.save(str(vocab_path))

    print(f"[prepare-smoke-data] frames: {images_root}")
    print(f"[prepare-smoke-data] annotations: {annotations_path} "
          f"({len(annotations)} trajectories)")
    print(f"[prepare-smoke-data] vocab: {vocab_path} ({len(vocab)} words)")
    return data_root


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true",
                      help="Run the synthetic GPU LoRA smoke test")
    mode.add_argument("--dataset", action="store_true",
                      help="Train on trajnew.dataset.TrajNewDataset")
    mode.add_argument("--prepare-smoke-data", action="store_true",
                      help="Write the tiny offline dataset used by configs/trajnew_lora_train.yaml")
    parser.add_argument("--config", default="configs/trajnew_lora_train.yaml",
                        help="Experiment config for --dataset / --prepare-smoke-data")
    parser.add_argument("--prepare-root", default="output/trajnew_lora_smoke",
                        help="Output root for --prepare-smoke-data")
    parser.add_argument("--gpu", type=int, default=None,
                        help="CUDA index (defaults to TORCH_GPU_ID / 0)")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="batch size; --smoke defaults to 8, --dataset to IL.batch_size")
    parser.add_argument("--seq-len", type=int, default=6)
    parser.add_argument("--rgb-size", type=int, default=128)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--min-steps", type=int, default=30)
    parser.add_argument("--log-every", type=int, default=5)
    parser.add_argument("--lr", type=float, default=5e-3)
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--full-finetune", action="store_true",
                        help="Disable LoRA and train every weight (RGB backbone + embeddings unfrozen)")
    parser.add_argument("--include-conv", action="store_true",
                        help="Also adapt Conv2d layers (slower, more capacity)")
    parser.add_argument("--anno-dir", default=None,
                        help="--dataset: annotation directory (default: traj_new release)")
    parser.add_argument("--scenes-dir", default=None,
                        help="--dataset: satellite .tif directory (default: release)")
    parser.add_argument("--split", default=None,
                        help="--dataset: train|val_seen|val_unseen|t_unseen")
    parser.add_argument("--limit", type=int, default=None,
                        help="Trajectory limit for --dataset")
    parser.add_argument("--max-steps", type=int, default=50,
                        help="Optimizer step cap for --dataset")
    args = parser.parse_args(argv)

    if args.gpu is None:
        args.gpu = int(os.environ.get("TORCH_GPU_ID", 0))
        if args.dataset:
            config = _load_experiment_config(args.config)
            args.gpu = int(_select(config, "TORCH_GPU_ID", args.gpu))
    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.smoke:
        return run_smoke(args)
    if args.prepare_smoke_data:
        prepare_smoke_data(args.prepare_root)
        return 0
    return run_dataset(args)


if __name__ == "__main__":
    raise SystemExit(main())
