"""Per-episode prompt-VLM policy: keeps the frame/action history and queries the model.

The policy is provider agnostic.  It owns the short-term memory that the shared
prompt template needs (last ``n`` frames + the actions that produced them) and
turns the model's answer into one discrete candidate from
:class:`PromptTemplate.ActionSpace`.
"""

from __future__ import annotations

import json
import os
import time
from collections import deque
from typing import Any, Deque, Dict, List, Optional

import cv2
import numpy as np

from PromptRegistry import build_prompt_model, resolve_model_name
from PromptTemplate import (
    ALTITUDE_FACTORS,
    ALTITUDE_IDS,
    ActionSpace,
    DEFAULT_LENGTH_RATIOS,
    STOP_ID,
    annotate_view,
    build_messages,
    build_observation,
    enhance_contrast,
    ensure_bgr_uint8,
    parse_altitude,
    parse_choice,
    text_only_messages,
)


class PromptVLMPolicy:
    """History-aware wrapper around one :class:`PromptVLMBase.BasePromptVLM`."""

    def __init__(
        self,
        args: Any = None,
        model: Any = None,
        action_space: Optional[ActionSpace] = None,
        history_len: int = 3,
        dry_run: bool = False,
        annotate: bool = True,
        annotate_style: str = "arrows",
        max_calls: int = 400,
        log_path: Optional[str] = None,
        keep_prompts: bool = False,
        frame_dir: Optional[str] = None,
        verbose: bool = True,
    ) -> None:
        self.args = args
        self.dry_run = bool(dry_run)
        self.annotate = bool(annotate)
        self.annotate_style = str(annotate_style or "arrows").lower()
        self.enhance = bool(int(getattr(args, "vlm_enhance", 1))) if args is not None else True
        self.history_len = int(history_len)
        self.max_calls = int(max_calls)
        self.log_path = log_path
        self.keep_prompts = bool(keep_prompts)
        self.frame_dir = frame_dir
        if self.frame_dir:
            os.makedirs(self.frame_dir, exist_ok=True)
        self.verbose = bool(verbose)
        self.altitude_mode = str(getattr(args, "vlm_altitude_mode", "auto")).lower()

        if action_space is not None:
            self.action_space = action_space
        else:
            num_dirs = int(getattr(args, "vlm_num_directions", 8) or 8)
            ratios = getattr(args, "vlm_length_ratios", DEFAULT_LENGTH_RATIOS)
            if isinstance(ratios, str):
                ratios = [float(x) for x in ratios.replace(";", ",").split(",") if x.strip()]
            self.action_space = ActionSpace(
                num_directions=num_dirs, length_ratios=tuple(ratios),
                include_l0=bool(getattr(args, "vlm_include_l0", True)))

        if model is not None:
            self.model = model
            self.model_name = getattr(model, "model_name", getattr(model, "NAME", "custom"))
        elif self.dry_run or str(getattr(args, "nav_model", "none")).lower() == "none":
            self.model = None
            self.model_name = "dry-run"
        else:
            self.model = build_prompt_model(
                nav_model=getattr(args, "nav_model", "deepseek"),
                api_key=getattr(args, "vlm_api_key", None),
                model_id=getattr(args, "vlm_model_id", None),
                base_url=getattr(args, "vlm_base_url", None),
                temperature=getattr(args, "vlm_temperature", None),
                max_tokens=getattr(args, "vlm_max_tokens", None),
                timeout=getattr(args, "vlm_timeout", None),
                max_retries=getattr(args, "vlm_max_retries", None),
                seed=getattr(args, "vlm_seed", None),
                reasoning_effort=getattr(args, "vlm_reasoning_effort", None),
                extra_payload=_json_or_none(getattr(args, "vlm_extra_payload", None)),
            )
            self.model_name = resolve_model_name(getattr(args, "nav_model", "deepseek"))

        self.history: Deque[dict] = deque(maxlen=max(1, self.history_len))
        self.step_records: List[dict] = []
        self.call_log: List[dict] = []
        self.n_calls = 0
        self.n_fallbacks = 0
        self.total_usage: Dict[str, int] = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        self._log_fh = open(self.log_path, "a", encoding="utf-8") if self.log_path else None

    # ------------------------------------------------------------------ #
    def reset(self) -> None:
        self.history.clear()
        self.step_records = []
        self.call_log = []
        self.n_calls = 0
        self.n_fallbacks = 0
        self.total_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

    def close(self) -> None:
        if self._log_fh is not None:
            self._log_fh.close()
            self._log_fh = None

    # ------------------------------------------------------------------ #
    def _dry_choice(self, step: int) -> str:
        """Deterministic scripted choice used to smoke-test the whole loop offline."""
        seq = ("D1-L2", "D1-L2", "D2-L2", "D1-L3", "D8-L2", "D1-L1", "D3-L2", "D6-L1")
        return seq[int(step) % len(seq)]

    # ------------------------------------------------------------------ #
    def act(
        self,
        ob: dict,
        step: int,
        heading_deg: float,
        max_steps: int,
        view_edge_m: float,
        initial_heading_deg: Optional[float] = None,
        traveled_m: float = 0.0,
        des_altitude: Optional[float] = None,
        altitude_mode: Optional[str] = None,
        start_edge_m: Optional[float] = None,
        last_action_blocked: bool = False,
        range_hint_m: Optional[float] = None,
        range_hint_kind: str = "map",
    ) -> dict:
        """Query the VLM for one decision and return the decoded action record."""
        alt_mode = str(altitude_mode or self.altitude_mode).lower()
        obs = build_observation(
            ob, step=step, max_steps=max_steps, heading_deg=heading_deg,
            initial_heading_deg=initial_heading_deg, traveled_m=traveled_m,
            view_edge_m=view_edge_m, des_altitude=des_altitude,
            altitude_mode=alt_mode, start_edge_m=start_edge_m,
            last_action_blocked=last_action_blocked,
            range_hint_m=range_hint_m, range_hint_kind=range_hint_kind,
        )
        history_images = [(h, h["image"]) for h in self.history]
        messages = build_messages(obs, self.action_space, history_images,
                                  ob["current_view"], annotate=self.annotate,
                                  enhance=self.enhance,
                                  annotate_style=self.annotate_style)

        if self.frame_dir:
            raw = ensure_bgr_uint8(ob["current_view"]).copy()
            cv2.imwrite(os.path.join(self.frame_dir, "step_{:02d}_raw.jpg".format(step + 1)), raw,
                        [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            shown = (annotate_view(raw, heading_deg, step, self.action_space,
                                   style=self.annotate_style) if self.annotate else raw)
            if self.enhance:
                shown = enhance_contrast(shown)
            cv2.imwrite(os.path.join(self.frame_dir, "step_{:02d}_view.jpg".format(step + 1)), shown,
                        [int(cv2.IMWRITE_JPEG_QUALITY), 92])

        started = time.time()
        raw_text = ""
        usage: Dict[str, Any] = {}
        latency = 0.0
        finish_reason: Optional[str] = None
        error: Optional[str] = None
        fallback = False
        method = "dry_run"
        altitude_choice = "A0"
        altitude_method = "hold"
        target_edge_m = float(view_edge_m)

        if self.dry_run or self.model is None:
            choice = self._dry_choice(step)
            method = "dry_run"
            if self.model is None and not self.dry_run:
                error = "no model configured"
                fallback = True
        elif self.n_calls >= self.max_calls:
            choice = self._dry_choice(step)
            method = "max_calls_fallback"
            fallback = True
            error = "vlm_max_calls={} reached".format(self.max_calls)
        else:
            try:
                result = self.model.chat(messages)
                raw_text = result.get("text", "")
                usage = result.get("usage") or {}
                finish_reason = result.get("finish_reason")
                latency = float(result.get("latency", time.time() - started))
                self.n_calls += 1
                choice, method = parse_choice(
                    raw_text, self.action_space.num_directions,
                    allow_zero=self.action_space.include_l0)
                if alt_mode == "vlm":
                    altitude_choice, altitude_method = parse_altitude(raw_text, default="A0")
            except Exception as exc:  # keep the episode alive: log and fly forward
                error = "{}: {}".format(type(exc).__name__, exc)
                choice, method = None, "request_error"
                latency = time.time() - started

            if choice is None:
                fallback = True
                self.n_fallbacks += 1
                choice = "D1-L2"
                method += "->default_forward"

        for k in self.total_usage:
            self.total_usage[k] += int(usage.get(k, 0) or 0)

        if choice == STOP_ID:
            decoded = {
                "choice": STOP_ID, "stop": True, "direction_deg": 0, "distance_ratio": 0.0,
                "distance_m": 0.0, "direction_index": None, "length_index": None,
            }
        else:
            cand = self.action_space.resolve(choice, view_edge_m)
            decoded = {
                "choice": cand.action_id, "stop": False,
                "direction_deg": cand.direction_deg,
                "distance_ratio": cand.distance_ratio,
                "distance_m": cand.distance_m,
                "direction_index": cand.direction_index,
                "length_index": cand.length_index,
            }

        if alt_mode == "vlm":
            try:
                alt_idx = ALTITUDE_IDS.index(altitude_choice)
            except ValueError:
                alt_idx = 0
            target_edge_m = float(np.clip(
                float(view_edge_m) * ALTITUDE_FACTORS[alt_idx], 10.0, 650.0))
        elif alt_mode == "hold":
            target_edge_m = float(view_edge_m)

        record = {
            "step": int(step),
            "heading_deg": float(heading_deg) % 360.0,
            "view_edge_m": float(view_edge_m),
            "choice": decoded["choice"],
            "stop": decoded["stop"],
            "direction_deg": decoded["direction_deg"],
            "distance_ratio": decoded["distance_ratio"],
            "distance_m": decoded["distance_m"],
            "method": method,
            "altitude_mode": alt_mode,
            "altitude_choice": altitude_choice if alt_mode == "vlm" else (
                "A0" if alt_mode == "hold" else "auto"),
            "altitude_method": altitude_method,
            "target_edge_m": float(target_edge_m),
            "fallback": fallback,
            "error": error,
            "latency_s": round(latency, 3),
            "usage": usage,
            "finish_reason": finish_reason,
            "model": self.model_name,
            "raw_text": raw_text[-2000:] if raw_text else "",
        }
        if self.keep_prompts:
            record["messages"] = text_only_messages(messages)

        # short-term memory: the frame at this step + the action we are about to take
        self.history.append({
            "step": int(step),
            "image": np.array(ob["current_view"], copy=True),
            "heading": float(heading_deg) % 360.0,
            "action_id": decoded["choice"],
            "direction_deg": decoded["direction_deg"],
            "distance_m": decoded["distance_m"],
            "altitude_choice": altitude_choice if alt_mode == "vlm" else "auto",
            "target_edge_m": float(target_edge_m),
            "blocked": None,
        })
        self.step_records.append(record)
        self.call_log.append(record)
        if self._log_fh is not None:
            self._log_fh.write(json.dumps(_jsonable(record), ensure_ascii=False) + "\n")
            self._log_fh.flush()
        if self.verbose:
            print("[VLM {:>8s}] step {:02d} heading {:6.1f} -> {:>7s} "
                  "({:.0f} m, {:.2f}s{}{})".format(
                      str(self.model_name)[:8], step + 1, float(heading_deg) % 360.0,
                      decoded["choice"], decoded["distance_m"], latency,
                      ", FALLBACK" if fallback else "",
                      ", ERROR" if error else ""))
        return record

    # ------------------------------------------------------------------ #
    def summary(self) -> dict:
        return {
            "model": self.model_name,
            "calls": self.n_calls,
            "fallbacks": self.n_fallbacks,
            "usage": dict(self.total_usage),
            "steps": len(self.step_records),
        }


def _json_or_none(text: Optional[str]) -> Optional[dict]:
    if not text:
        return None
    if isinstance(text, dict):
        return text
    return json.loads(text)


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj
