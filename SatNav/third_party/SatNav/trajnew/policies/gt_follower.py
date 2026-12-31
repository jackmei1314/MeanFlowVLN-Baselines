#!/usr/bin/env python3
"""Teacher-forced (GT-state) policy for ``traj_new`` metric sanity checks.

This policy does **not** navigate.  At every step it installs the ground-truth
footprint for that step through the simulator's ``set_corners`` API (an official
Simulator method meant for teacher forcing), then reports a *no-op* continuous
action so that ``Env.step`` leaves the installed state untouched:

    {"forward": 0.0, "right": 0.0, "altitude": <ratio of current edge length>}

The altitude ratio decodes back to exactly the current edge length in metres, so
MeanflowVLN's zoom stage is a no-op as well (``step_change_of_view_zoom == 0``).

On the final ground-truth footprint the policy returns ``"STOP"`` with
``info["gt_terminal"] = True``.  The metrics produced by this rollout are the
analytic values of the metric stack:

    iou              = 1.0                      (last footprint == GT goal)
    success          = 1.0                      (IoU >= 0.6 + containment)
    trajectory_lengths = GT polyline length     (teleports follow GT centres)
    gp               = gt_net_length            (final centre == goal centre)
    spl              = gt_net_length / max(gt_length, gt_net_length)

i.e. ``SR == 100 %``, ``GP == mean(gt_net_length)`` and
``SPL == mean(gt_net / gt_length)``.  Any deviation means the metric plumbing
(measure order, goal wiring, aggregation) is wrong, which is exactly what this
oracle is meant to catch.

Usage::

    python trajnew/scripts/evaluate.py --split val_unseen --policy gt \\
        --output-dir data/results/trajnew/gt_oracle_val_unseen
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

import numpy as np

from satnav.evaluation import EpisodeContext, PolicyStep
from satnav.task.actions import Action

from trajnew.measures import as_quad, get_direction, quad_edge_m

_MIN_ALTITUDE_M = 10.0
_MAX_ALTITUDE_M = 650.0
_ALTITUDE_RANGE_M = _MAX_ALTITUDE_M - _MIN_ALTITUDE_M


class GTPathFollowerPolicy:
    """Teleport along ``aux_info["gt_path_corners"]`` (metric oracle)."""

    def __init__(self, verbose: bool = False) -> None:
        self.verbose = bool(verbose)
        self._context: Optional[EpisodeContext] = None
        self._simulator: Any = None
        self._corners: List[np.ndarray] = []
        self._index = 0
        self._steps = 0
        self._stops = 0

    # -- PolicyAdapter ----------------------------------------------------- #
    def reset(self, context: EpisodeContext) -> None:
        aux = getattr(context.episode, "aux_info", None) or {}
        raw = aux.get("gt_path_corners")
        if not raw:
            raise ValueError(
                "GTPathFollowerPolicy needs episode.aux_info['gt_path_corners']"
            )
        self._context = context
        self._simulator = context.simulator
        self._corners = [as_quad(q) for q in raw]
        self._index = 0
        self._steps = 0
        self._stops = 0
        self._install(0)

    def act(self, observation: Dict[str, Any]) -> PolicyStep:
        del observation
        self._steps += 1
        last = len(self._corners) - 1
        if self._index >= last:
            self._stops += 1
            return PolicyStep(
                action=Action.STOP,
                info={"gt_step": self._index, "gt_steps": last + 1, "gt_terminal": True},
            )

        self._index += 1
        self._install(self._index)
        # ``hold`` is a simulator-level no-op: the installed GT footprint survives
        # the step bit-exactly.  (A ``{"forward": 0, "right": 0, "altitude": ...}``
        # no-op would still be quantised, because MeanflowVLN encodes the altitude
        # channel as ``round(ratio * 640) + 10`` whole metres.)
        return PolicyStep(
            action={"hold": True},
            info={"gt_step": self._index, "gt_steps": last + 1, "gt_terminal": False},
        )

    def close(self) -> None:  # pragma: no cover - nothing to release
        self._context = None
        self._simulator = None

    # -- helpers ----------------------------------------------------------- #
    def _install(self, index: int) -> None:
        quad = self._corners[index]
        heading = get_direction(quad.mean(axis=0), (quad[0] + quad[1]) / 2.0)
        self._simulator.set_corners(quad, heading=float(heading) % 360.0)
        if self.verbose:
            print(
                f"[gt] step {index + 1}/{len(self._corners)} "
                f"centre=({quad[:, 0].mean():.7f}, {quad[:, 1].mean():.7f}) "
                f"edge={quad_edge_m(quad):.3f}m heading={heading:.3f}",
                flush=True,
            )


__all__ = ["GTPathFollowerPolicy"]
