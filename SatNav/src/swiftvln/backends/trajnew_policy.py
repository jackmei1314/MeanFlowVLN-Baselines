# Copyright (c) Alibaba, Inc. and its affiliates.
"""SwiftVLN policy for the SatNav ``traj_new`` evaluation loop.

This module is the bridge between the two halves of the stack:

* **SatNav side** — :class:`satnav.evaluation.Evaluator` drives a
  ``trajnew.dataset.TrajNewDataset`` + ``satnav.core.env.Env`` rollout and asks a
  ``PolicyAdapter`` (``reset`` / ``act`` / ``close``) for one primitive action per
  step, where the observation is a ``(H, W, 3)`` uint8 RGB view rendered by
  ``trajnew.simulator.TrajNewSimulator`` (i.e. *exactly* the renderer the training
  frames came from).
* **SwiftVLN side** — :class:`swiftvln.evaluation.inference.SwiftVLNInferenceSession`
  owns the sliding-window prompt, history-memory injection, visual encoding and
  KV-cache bookkeeping; we reuse it verbatim so the inference prompt is
  bit-identical to the one used by SwiftVLN's own ``EvaluationRunner``.

Decoding (see ``EVAL_TRAJNEW.md`` for the long form):

``decode="logit"`` (default)
    One-forward constrained decoding: after the multimodal prompt is assembled we
    call ``model.generate`` with a logits processor that masks every vocabulary
    entry except the four action tokens (``STOP``/``↑``/``←``/``→``, one token
    each in the Qwen tokenizer).  The arg-max over those four ids *is* the SFT
    target distribution — the adapter was trained with cross-entropy on exactly
    those single tokens — so this cannot degenerate into free-text drift, and it
    also gives us a per-step confidence for the report.

``decode="text"``
    Upstream parity: free greedy generation (``max_new_tokens=64``) then regex
    parsing of the action symbols, identical to ``EvaluationBackend.parse_actions``
    and ``SwiftVLNInferenceSession.predict``.

Both modes emit at most ``num_future_steps`` actions per model call (the SFT label
chunk length); the adapter pops one action per environment step and re-queries the
model when the chunk is exhausted.

Window / padding
----------------
The window holds the *executed* turns only.  ``num_frames=32`` frames with
``num_future_steps=4`` means ``turns_per_window = 8``; a new turn is appended every
4 environment steps and the window slides once the 32nd step is reached.  There is
**no synthetic padding**: at step 0 the prompt contains one user turn (the first
frame) and one empty assistant slot, which is the same shape the training tail
window produces (``SwiftVLNDataset`` shifts ``start_idx`` back to
``actions_len - num_frames`` so the last training samples are also short) and the
same shape the released inference loop produces (``EnvironmentEpisodeLoop``).
Padding by repeating the first frame would require fabricating assistant action
labels for the duplicated turns — the "answer" would be invented, not observed —
so it is deliberately not implemented.  Consequences are documented in
``EVAL_TRAJNEW.md`` (short-prompt shift; at ``max_steps=15`` at most 4 turns
appear).
"""

from __future__ import annotations

import re
import time
from types import SimpleNamespace
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
import torch
from PIL import Image

from swiftvln.backends.specs import EnvironmentSpec, get_environment_spec

#: SatNav discrete action strings in the *index* order used by the SFT labels
#: (0=STOP, 1=forward, 2=left, 3=right).  This is the order of
#: ``EnvironmentSpec.action_symbols`` for every environment in this repo.
SATNAV_DISCRETE_ACTIONS: tuple[str, ...] = (
    "STOP",
    "MOVE_FORWARD",
    "TURN_LEFT",
    "TURN_RIGHT",
)

#: ``satnav7`` appends a 50 m forward stride and the two footprint-edge
#: channels; the order is the label order written by
#: ``SwiftVLN/output/make_trajnew_dataset.py --action-space 7``.
SATNAV7_DISCRETE_ACTIONS: tuple[str, ...] = SATNAV_DISCRETE_ACTIONS + (
    "MOVE_FORWARD_LARGE",
    "MOVE_ALTITUDE_UP_SMALL",
    "MOVE_ALTITUDE_DOWN_SMALL",
)

#: Prompt symbol -> SatNav action string (the specs print symbols, the
#: simulator expects the strings).
SATNAV_ACTION_BY_SYMBOL: Dict[str, str] = {
    "STOP": "STOP",
    "↑": "MOVE_FORWARD",
    "←": "TURN_LEFT",
    "→": "TURN_RIGHT",
    "⏩": "MOVE_FORWARD_LARGE",
    "⇧": "MOVE_ALTITUDE_UP_SMALL",
    "⇩": "MOVE_ALTITUDE_DOWN_SMALL",
}

_STOP_INDEX = 0


def action_index_to_satnav(index: int, spec: Optional[EnvironmentSpec] = None) -> str:
    """Map an SFT action index to the SatNav discrete action string.

    Four-action environments map 0..3 onto ``SATNAV_DISCRETE_ACTIONS``; the
    seven-action ``satnav7`` spec adds the coarse forward / footprint-edge
    channels at 4..6.  Passing ``spec`` keeps callers honest about which
    action space the model was decoded in.
    """

    index = int(index)
    if spec is not None:
        symbol = spec.action_map.get(index)
        if symbol is None:
            raise ValueError(
                f"action index out of range: {index} (spec={spec.name}, "
                f"actions={len(spec.action_symbols)})"
            )
        try:
            return SATNAV_ACTION_BY_SYMBOL[symbol]
        except KeyError as error:
            raise ValueError(f"unmapped action symbol: {symbol!r}") from error
    if not 0 <= index < len(SATNAV_DISCRETE_ACTIONS):
        raise ValueError(f"action index out of range: {index}")
    return SATNAV_DISCRETE_ACTIONS[index]


def build_actions2idx(spec: EnvironmentSpec) -> Dict[str, int]:
    """Inverse of ``spec.action_map`` (symbol -> index)."""

    return {symbol: index for index, symbol in spec.action_map.items()}


def parse_action_text(text: str, spec: Optional[EnvironmentSpec] = None) -> List[int]:
    """Parse action symbols out of free generation text (upstream semantics)."""

    spec = spec or get_environment_spec("satnav")
    actions2idx = build_actions2idx(spec)
    patterns = "|".join(re.escape(action) for action in actions2idx)
    return [actions2idx[item] for item in re.findall(patterns, str(text))]



def _symbol_token_ids(tokenizer, symbol: str) -> List[int]:
    """Return the token id(s) ``tokenizer`` produces for an action ``symbol``.

    Byte-level BPE tokenizers (Qwen2.5-VL is one) do not resolve ``↑`` through
    ``convert_tokens_to_ids`` (it expects the internal byte-encoded token and
    silently returns ``None`` for the printable text), so encode the symbol as
    text and require it to be exactly one token.
    """
    encode = getattr(tokenizer, "encode", None)
    if callable(encode):
        try:
            ids = encode(symbol, add_special_tokens=False)
        except TypeError:
            ids = encode(symbol)
        ids = [int(i) for i in ids or []]
        if len(ids) == 1:
            return ids
    convert = getattr(tokenizer, "convert_tokens_to_ids", None)
    if not callable(convert):
        return []
    converted = convert(symbol)
    if converted is None:
        return []
    if isinstance(converted, (list, tuple)):
        return [int(i) for i in converted]
    return [int(converted)]


def resolve_action_tokens(spec, tokenizer) -> Dict[str, int]:
    """Map every action symbol of ``spec`` to its single token id, validated.

    Baking this out here (rather than resolving lazily inside the decode loop)
    means a tokenizer change fails loudly at startup.  For each symbol we check
    that ``encode(symbol)`` is exactly one id and that ``decode([id])`` round
    trips back to a string containing the symbol (byte-level BPE tokenizers
    fail the naive ``convert_tokens_to_ids`` path, see ``_symbol_token_ids``).
    """
    symbols: Dict[str, int] = {}
    for symbol in spec.action_map.values():
        ids = _symbol_token_ids(tokenizer, symbol)
        if len(ids) != 1:
            raise ValueError(
                f"action symbol {symbol!r} does not encode to a single token "
                f"(got ids {ids}); the tokenizer's action vocabulary changed"
            )
        token_id = int(ids[0])
        if token_id in symbols.values():
            raise ValueError(
                f"action tokens collide: {symbols} then {symbol!r}->{token_id}"
            )
        decoded = tokenizer.decode([token_id]) if hasattr(tokenizer, "decode") else symbol
        if symbol not in str(decoded):
            raise ValueError(
                f"action token round-trip failed for {symbol!r}: encode -> "
                f"{ids}, decode -> {decoded!r}"
            )
        symbols[symbol] = token_id
    return symbols

def _next_window_start(
    *,
    step_id: int,
    window_start_step: int,
    num_frames: int,
    stride: int,
) -> Optional[int]:
    """Return the next aligned window start once its boundary is reached."""

    if step_id < window_start_step + num_frames:
        return None
    return window_start_step + stride


class SwiftVLNTrajNewPolicy:
    """``satnav.evaluation.PolicyAdapter`` backed by a SwiftVLN inference session.

    Args:
        session: a ``SwiftVLNInferenceSession``-compatible object (the real one,
            or a stub in the offline unit tests).
        spec: environment spec; defaults to ``"satnav"`` (10 m / 15°).
        num_frames / num_future_steps / stride: window geometry, must match the
            adapter's training recipe (defaults: 32 / 4 / 32).
        decode: ``"logit"`` (constrained) or ``"text"`` (free generation).
        max_actions_per_chunk: hard cap on actions consumed from one model call.
        verbose: print one line per model call.
    """

    def __init__(
        self,
        session: Any,
        *,
        spec: Optional[EnvironmentSpec] = None,
        num_frames: int = 32,
        num_future_steps: int = 4,
        stride: Optional[int] = None,
        decode: str = "logit",
        max_actions_per_chunk: Optional[int] = None,
        action_token_ids: Optional[Dict[str, int]] = None,
        legacy_prompt: bool = False,
        verbose: bool = False,
    ) -> None:
        decode = str(decode).lower()
        if decode not in ("logit", "text"):
            raise ValueError(f"unsupported decode mode: {decode!r}")

        self.session = session
        self.spec = spec or get_environment_spec("satnav")
        self.actions2idx = build_actions2idx(self.spec)
        self.actions2text = self.spec.action_map
        self.num_frames = int(num_frames)
        self.num_future_steps = int(num_future_steps)
        self.stride = int(stride if stride is not None else num_frames)
        self.decode = decode
        self.max_actions_per_chunk = int(
            max_actions_per_chunk or self.num_future_steps
        )
        self.verbose = bool(verbose)
        # Validated once at build time (see ``resolve_action_tokens``); when the
        # policy is constructed directly (tests) it is resolved lazily instead.
        self.action_token_ids: Optional[Dict[str, int]] = (
            dict(action_token_ids) if action_token_ids else None
        )

        # Per-episode state (filled by reset()).
        self._instruction = ""
        self.legacy_prompt = bool(legacy_prompt)
        self._episode: Any = None
        self._rgb_list: List[Image.Image] = []
        self._queue: List[int] = []
        self._step_id = 0
        self._model_calls = 0
        self._fallbacks = 0

        # Cross-episode telemetry (never reset; read by the runner's report).
        self.episodes = 0
        self.first_chunk_stop_total = 0
        self._first_chunk_done = False
        self.model_calls_total = 0
        self.predict_seconds_total = 0.0
        self.fallbacks_total = 0

    # -- telemetry --------------------------------------------------------- #
    @property
    def stats(self) -> Dict[str, Any]:
        """Aggregate decode statistics for the whole evaluation run."""

        calls = int(self.model_calls_total)
        seconds = float(self.predict_seconds_total)
        fallbacks = int(self.fallbacks_total)
        return {
            "episodes": int(self.episodes),
            "model_calls": calls,
            "predict_seconds": seconds,
            "seconds_per_call": (seconds / calls) if calls else 0.0,
            "fallbacks": fallbacks,
            "fallback_rate": (fallbacks / calls) if calls else 0.0,
            "first_chunk_stop_episodes": int(self.first_chunk_stop_total),
            "first_chunk_stop_rate": (
                self.first_chunk_stop_total / self.episodes
            ) if self.episodes else 0.0,
        }

    # -- PolicyAdapter ----------------------------------------------------- #
    def reset(self, context: Any) -> None:
        """Start a new episode: reset window state and read the instruction."""

        self._instruction = str(
            context.episode.instruction.instruction_text or ""
        )
        self._episode = context.episode
        self._max_steps = int(context.max_steps)
        self.session.reset()
        self._rgb_list = []
        self._queue = []
        self._step_id = 0
        self._model_calls = 0
        self._fallbacks = 0
        self._first_chunk_done = False
        self.episodes += 1

    @torch.inference_mode()
    def act(self, observation: Mapping[str, Any]) -> Any:
        """Consume one rendered observation and return one primitive action."""

        from satnav.evaluation import PolicyStep

        rgb = observation.get("rgb")
        if rgb is None:
            raise KeyError(
                "traj_new observation has no 'rgb' key; keys="
                f"{sorted(map(str, observation.keys()))}"
            )
        frame = Image.fromarray(np.asarray(rgb)).convert("RGB")
        self._rgb_list.append(frame)
        pose = self.session.observe_pose()

        if not self._queue:
            # Slide first (identical order to EnvironmentEpisodeLoop.run).
            next_start = _next_window_start(
                step_id=self._step_id,
                window_start_step=self.session.window_start_step,
                num_frames=self.num_frames,
                stride=self.stride,
            )
            while next_start is not None:
                self.session.slide_window(
                    self._rgb_list,
                    self.session.pose_history,
                    next_start,
                    self._episode,
                )
                next_start = _next_window_start(
                    step_id=self._step_id,
                    window_start_step=self.session.window_start_step,
                    num_frames=self.num_frames,
                    stride=self.stride,
                )
            if self._step_id == 0:
                self.session.start_first_window(self._rgb_list, self._episode)
            self._queue = self._predict(frame, pose)

        index = self._queue.pop(0)
        self.session.record_action(index)
        self._step_id += 1
        if self.verbose:
            print(
                f"[swiftvln] step={self._step_id} action={action_index_to_satnav(index, self.spec)} "
                f"queue_left={len(self._queue)} turns={len(getattr(self.session, 'window_turns', []))}",
                flush=True,
            )
        return PolicyStep(
            action=action_index_to_satnav(index, self.spec),
            info={
                "action_index": index,
                "step_id": self._step_id,
                "queue_remaining": len(self._queue),
                "model_calls": self._model_calls,
                "fallbacks": self._fallbacks,
            },
        )

    def close(self) -> None:  # pragma: no cover - nothing owned
        self._rgb_list = []
        self._queue = []

    # -- prediction -------------------------------------------------------- #
    def _predict(self, frame: Image.Image, pose: Optional[List[float]]) -> List[int]:
        self._model_calls += 1
        self.model_calls_total += 1
        started = time.perf_counter()
        try:
            if self.decode == "text":
                indices = self._predict_text(frame, pose)
            else:
                indices = self._predict_logits(frame, pose)
        finally:
            self.predict_seconds_total += time.perf_counter() - started
        if not indices:
            # Upstream falls back to STOP when nothing parses; keep that, but
            # count it so a silently degenerate model is visible in the report.
            self._fallbacks += 1
            self.fallbacks_total += 1
            indices = [_STOP_INDEX]
        if not self._first_chunk_done:
            # Degenerate-cap check: an adapter that stops on its very first
            # model call cannot score on any episode.
            self._first_chunk_done = True
            if indices[0] == _STOP_INDEX:
                self.first_chunk_stop_total += 1
        return indices[: self.max_actions_per_chunk]

    def _predict_text(self, frame: Image.Image, pose: Optional[List[float]]) -> List[int]:
        timing: Dict[str, float] = {
            key: 0.0
            for key in (
                "build_embeds",
                "model_generate",
                "decode",
                "parse_actions",
                "update_cache",
            )
        }
        output = self.session.predict(
            instruction=self._instruction,
            current_image=frame,
            current_pose=pose or [0.0, 0.0, 0.0, 1.0],
            step_id=self._step_id,
            parse_actions=lambda text: parse_action_text(text, self.spec),
            timing_stats=timing,
        )
        return list(output)

    def _predict_logits(
        self, frame: Image.Image, pose: Optional[List[float]]
    ) -> List[int]:
        session = self.session
        if getattr(session, "history_processor_type", "per_frame") != "per_frame":
            raise NotImplementedError(
                "decode='logit' currently supports history_processor_type='per_frame' "
                f"(got {getattr(session, 'history_processor_type', None)!r}); "
                "use --decode text for gtc/segment_gtc."
            )

        conjunction = session.conjunctions[0] if getattr(session, "conjunctions", None) else ""
        inputs_embeds, seq_len, current_vit, _grid = session._build_complete_prompt_embeds(
            instruction=self._instruction,
            current_image=frame,
            conjunction=conjunction,
            current_pose=pose,
        )

        tokenizer = session.processor.tokenizer
        # Map the action *symbols* to their (single-token) vocabulary ids; the
        # SFT labels are indices 0..3, the model emits token ids.
        symbol2id = self.action_token_ids
        if symbol2id is None:
            symbol2id = resolve_action_tokens(self.spec, tokenizer)
            self.action_token_ids = dict(symbol2id)
        id2index: Dict[int, int] = {
            int(token_id): int(self.actions2idx[symbol])
            for symbol, token_id in symbol2id.items()
        }
        allowed = torch.tensor(sorted(id2index), dtype=torch.long, device=inputs_embeds.device)

        def _restrict(_input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
            masked = torch.full_like(scores, float("-inf"))
            masked[:, allowed] = scores[:, allowed]
            return masked

        pad_id = tokenizer.pad_token_id
        if pad_id is None:
            pad_id = tokenizer.eos_token_id
        dummy_input_ids = torch.full(
            (1, seq_len),
            int(pad_id),
            dtype=torch.long,
            device=inputs_embeds.device,
        )
        attention_mask = torch.ones(
            (1, seq_len), dtype=torch.long, device=inputs_embeds.device
        )
        outputs = session.model.generate(
            input_ids=dummy_input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            max_new_tokens=self.num_future_steps,
            do_sample=False,
            use_cache=True,
            logits_processor=[_restrict],
            pad_token_id=int(pad_id),
            eos_token_id=int(pad_id),
        )
        generated = outputs[0][seq_len:]
        indices: List[int] = []
        for token in generated.tolist():
            index = id2index.get(int(token))
            if index is None:
                continue
            indices.append(index)
            if index == _STOP_INDEX:
                break
        text = "".join(self.actions2text[index] for index in indices)
        session._save_turn_to_window(
            conjunction=conjunction,
            response=text,
            vit_features=current_vit,
        )
        return indices


def build_swiftvln_trajnew_policy(
    *,
    model_path: str,
    adapter: Optional[str] = None,
    device: str = "cuda",
    attn_impl: str = "sdpa",
    num_frames: int = 32,
    num_history: int = 8,
    num_future_steps: int = 4,
    num_overlap: int = 0,
    compress_stride: int = 2,
    decode: str = "logit",
    diagnostics_output: str = ".",
    merge_adapter: bool = False,
    legacy_prompt: bool = False,
    env_type: str = "satnav",
    verbose: bool = False,
) -> SwiftVLNTrajNewPolicy:
    """Load Qwen2.5-VL (+ optional LoRA adapter) and wrap it as a policy."""

    from swiftvln.evaluation.diagnostics import DiagnosticsObserver
    from swiftvln.evaluation.inference import SwiftVLNInferenceSession
    from swiftvln.modeling import register_swiftvln_models
    from swift.model import get_model_processor

    register_swiftvln_models()
    model, processor = get_model_processor(
        model_id_or_path=str(model_path),
        model_type="swiftvln_qwen2_5_vl",
        torch_dtype=torch.bfloat16,
        device_map="auto",
        attn_impl=str(attn_impl),
        embedding_mode="none",
        pose_norm_scale=100.0,
    )
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter))
        if merge_adapter:
            model = model.merge_and_unload()
    model.eval()
    if hasattr(model, "cuda") and "cuda" in str(device):
        model = model.to(device)

    session_args = SimpleNamespace(
        num_frames=int(num_frames),
        num_history=int(num_history),
        num_future_steps=int(num_future_steps),
        num_overlap=int(num_overlap),
        compress_stride=int(compress_stride),
        history_processor_type="per_frame",
        use_tome=False,
        log_base=1.0,
        use_random=False,
        gtc_output_tokens=512,
        gtc_temperature=0.1,
        gtc_num_iterations=1,
        system_prompt_setting="vanilla",
        memory_method="history",
        map_global_side_m=1000.0,
        map_local_side_m=400.0,
        map_render_px=448,
        map_mask_method="dilate20",
        embedding_mode="none",
        verbose=bool(verbose),
    )
    # ``config`` is only read for memory_method="map"; a stub is enough here.
    config = SimpleNamespace(DATASET=SimpleNamespace(DATA_PATH="", SCENES_DIR=""))
    device_obj = torch.device(device if torch.cuda.is_available() else "cpu")
    diagnostics = DiagnosticsObserver(session_args, diagnostics_output)
    session = SwiftVLNInferenceSession(
        model=model,
        processor=processor,
        args=session_args,
        config=config,
        environment_spec=get_environment_spec(env_type),
        device=device_obj,
        num_history=int(num_history),
        num_future_steps=int(num_future_steps),
        diagnostics=diagnostics,
    )
    if legacy_prompt:
        # Upstream parity only: per-turn tokenization keeps the template
        # prelude that training never sees (see EVAL_TRAJNEW.md).
        session.legacy_turn_tokenization = True
        print(
            "[eval] WARNING: legacy per-turn prompt tokenization enabled "
            "(upstream parity; differs from the training prompt)",
            flush=True,
        )
    num_overlap_frames = int(num_overlap)
    stride = int(num_frames) - num_overlap_frames
    environment_spec = get_environment_spec(env_type)
    action_token_ids = resolve_action_tokens(
        environment_spec, processor.tokenizer
    )
    print(
        "[eval] action tokens: "
        + " ".join(
            f"{symbol}={token_id}"
            for symbol, token_id in action_token_ids.items()
        ),
        flush=True,
    )
    return SwiftVLNTrajNewPolicy(
        session,
        spec=environment_spec,
        num_frames=int(num_frames),
        num_future_steps=int(num_future_steps),
        stride=stride,
        decode=decode,
        action_token_ids=action_token_ids,
        legacy_prompt=legacy_prompt,
        verbose=verbose,
    )


__all__ = [
    "SATNAV_DISCRETE_ACTIONS",
    "SATNAV7_DISCRETE_ACTIONS",
    "SATNAV_ACTION_BY_SYMBOL",
    "SwiftVLNTrajNewPolicy",
    "action_index_to_satnav",
    "build_actions2idx",
    "resolve_action_tokens",
    "build_swiftvln_trajnew_policy",
    "parse_action_text",
]
