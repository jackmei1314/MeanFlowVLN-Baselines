#!/usr/bin/env python3
"""Goal-following smoke policy for the ``traj_new`` evaluation.

The policy is deliberately simple and model-free: it reads the goal footprint
from ``episode.aux_info["gt_path_corners"][-1]`` and steers the agent towards
its centre, matching the goal footprint size through the continuous
altitude channel.  It stops only once MeanflowVLN's success condition holds
(inscribed-circle IoU over the threshold *and* bidirectional centre
containment), which makes it a useful end-to-end sanity check for the
simulator / task / metrics stack.

Continuous action semantics (settled with the simulator owner, CONTRACT §4)::

    theta_deg   = degrees(atan2(right, forward)) % 360
    distance_deg = hypot(forward, right) * 0.5 * norm(corners[0] - corners[1])
    altitude_m  = clamp(10 + 640 * altitude_ratio, 10, 650)

so ``{"forward": 1.0, "right": 0.0}`` moves straight along the current heading
and the rotation is applied before the translation.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional

import numpy as np

from satnav.core.utils import wrap_heading_deg
from satnav.evaluation import EpisodeContext, PolicyStep
from satnav.task.actions import Action

from trajnew.measures import (
    DEFAULT_IOU_THRESHOLD,
    as_quad,
    build_square_quad,
    contains_point,
    distance_m,
    get_direction,
    inscribed_circle_iou,
    quad_centre,
    quad_edge_m,
)

_MIN_ALTITUDE_M = 10.0
_MAX_ALTITUDE_M = 650.0
_ALTITUDE_RANGE_M = _MAX_ALTITUDE_M - _MIN_ALTITUDE_M


class GoalFollowerPolicy:
    """Turn-towards-goal, move-forward policy with footprint-size matching."""

    def __init__(
        self,
        iou_threshold: float = DEFAULT_IOU_THRESHOLD,
        mode: str = "continuous",
        turn_angle: float = 15.0,
        altitude_step: float = 50.0,
        max_altitude_m: float = _MAX_ALTITUDE_M,
        forward_gain: float = 1.0,
        verbose: bool = False,
    ) -> None:
        if mode not in ("continuous", "discrete"):
            raise ValueError(f"unsupported mode {mode!r}; use 'continuous' or 'discrete'")
        self.iou_threshold = float(iou_threshold)
        self.mode = mode
        self.turn_angle = float(turn_angle)
        self.altitude_step = float(altitude_step)
        self.max_altitude_m = float(max_altitude_m)
        self.forward_gain = float(forward_gain)
        self.verbose = bool(verbose)

        self._context: Optional[EpisodeContext] = None
        self._goal_quad: Optional[np.ndarray] = None
        self._goal_centre: Optional[np.ndarray] = None
        self._goal_edge_m = 0.0
        self._start_alt_m = _MIN_ALTITUDE_M
        self._initial_dist_m: Optional[float] = None
        self._last_centre: Optional[np.ndarray] = None
        self._stalls = 0
        self._steps = 0
        self._finished = False
        self._last_action: Any = None
        self._last_info: Dict[str, Any] = {}

    # -- PolicyAdapter protocol -------------------------------------------
    def reset(self, context: EpisodeContext) -> None:
        self._context = context
        episode = context.episode
        aux_info = getattr(episode, "aux_info", None) or {}
        gt_corners = aux_info.get("gt_path_corners") if isinstance(aux_info, dict) else None

        if gt_corners:
            self._goal_quad = as_quad(gt_corners[-1])
        else:  # pragma: no cover - datasets without aux_info
            goal = episode.goals[0].position
            altitude = float(goal[2]) if len(goal) > 2 else 10.0
            self._goal_quad = build_square_quad(
                (float(goal[1]), float(goal[0])),
                altitude,
                float(getattr(episode, "start_rotation", 0.0) or 0.0),
            )
        self._goal_centre = quad_centre(self._goal_quad)
        self._goal_edge_m = quad_edge_m(self._goal_quad)
        if gt_corners:
            self._start_alt_m = quad_edge_m(as_quad(gt_corners[0]))
        else:  # pragma: no cover - datasets without aux_info
            start = episode.start_position
            self._start_alt_m = float(start[2]) if len(start) > 2 else _MIN_ALTITUDE_M
        self._initial_dist_m = None
        self._last_centre = None
        self._stalls = 0
        self._steps = 0
        self._finished = False
        self._last_action = None
        self._last_info = {}

    def act(self, observation: Dict[str, Any]) -> PolicyStep:
        if self._context is None:
            raise RuntimeError("GoalFollowerPolicy.act() called before reset()")
        if self._finished or self._goal_quad is None:
            return PolicyStep(Action.STOP, info={"reason": "finished"})

        simulator = self._context.simulator
        current_quad = as_quad(simulator.get_corners())
        current_centre = quad_centre(current_quad)
        iou = inscribed_circle_iou(current_quad, self._goal_quad)
        containment = bool(
            contains_point(current_quad, self._goal_centre)
            and contains_point(self._goal_quad, current_centre)
        )

        if iou >= self.iou_threshold and containment:
            self._finished = True
            return PolicyStep(
                Action.STOP,
                info={"reason": "success", "iou": iou, "steps": self._steps},
            )

        self._steps += 1
        if self._steps >= int(self._context.max_steps):
            self._finished = True
            return PolicyStep(Action.STOP, info={"reason": "max_steps", "iou": iou})

        state = simulator.get_agent_state()
        position = state.position.tolist() if hasattr(state.position, "tolist") else list(state.position)
        heading = float(state.rotation)
        bearing = get_direction(current_centre, self._goal_centre)
        delta = float(wrap_heading_deg(bearing - heading))
        dist_m = distance_m(current_centre, self._goal_centre)
        current_edge_m = quad_edge_m(current_quad)

        # Progress-based altitude schedule (mirrors meanflow VLN's teacher action:
        # ``alpha = distance_travelled / total_distance``).  Requesting the goal
        # footprint in a single step deadlocks whenever that zoom leaves the map
        # bbox, because the reference ``move_view_corners`` rejects the whole
        # action on the zoom stage and returns the original corners.
        if self._initial_dist_m is None:
            self._initial_dist_m = max(dist_m, 1e-9)
        progress = max(0.0, min(1.0, 1.0 - dist_m / self._initial_dist_m))
        target_alt_m = self._start_alt_m + progress * (self._goal_edge_m - self._start_alt_m)

        # Stall recovery: if the previous motion request did not move the agent at
        # all, drop the zoom request (altitude := current) so rotation/translation
        # stages can run, then wiggle the heading, then back off.
        stalled = (
            self._last_centre is not None
            and float(np.linalg.norm(current_centre - self._last_centre)) < 1e-9
        )
        self._stalls = self._stalls + 1 if stalled else 0
        if stalled:
            target_alt_m = current_edge_m

        if self.mode == "continuous":
            half_edge_m = max(current_edge_m * 0.5, 1e-6)
            magnitude = max(0.0, min(1.0, self.forward_gain * dist_m / half_edge_m))
            theta_rad = math.radians(delta)
            forward = magnitude * math.cos(theta_rad)
            right = magnitude * math.sin(theta_rad)
            if stalled:
                forward = 1.0 if self._stalls < 3 else -1.0
                right = 0.0 if self._stalls < 2 else (0.35 if self._stalls % 2 else -0.35)
            action: Any = {
                "forward": forward,
                "right": right,
                "altitude": self._altitude_ratio(target_alt_m),
            }
        else:
            action = self._discrete_action(
                delta=delta,
                dist_m=dist_m,
                current_altitude_m=(
                    current_edge_m if stalled else float(position[2]) if len(position) > 2 else _MIN_ALTITUDE_M
                ),
                target_altitude_m=target_alt_m,
            )

        self._last_centre = current_centre
        self._last_action = action
        self._last_info = {
            "iou": iou,
            "containment": containment,
            "distance_to_goal": dist_m,
            "delta_heading": delta,
            "step": self._steps,
        }
        if self.verbose:
            print(
                f"[goal_follower] step={self._steps} iou={iou:.4f} "
                f"dist={dist_m:.1f}m delta={delta:.1f}deg action={action}"
            )
        return PolicyStep(action, info=self._last_info)

    def close(self) -> None:
        """Nothing to release."""

    # -- helpers -----------------------------------------------------------
    def _altitude_ratio(self, altitude_m: float) -> float:
        ratio = (float(altitude_m) - _MIN_ALTITUDE_M) / _ALTITUDE_RANGE_M
        return max(0.0, min(1.0, ratio))

    def _discrete_action(
        self,
        delta: float,
        dist_m: float,
        current_altitude_m: float,
        target_altitude_m: Optional[float] = None,
    ) -> str:
        if abs(delta) > self.turn_angle * 0.5:
            return Action.TURN_RIGHT if delta > 0.0 else Action.TURN_LEFT
        goal_altitude_m = (
            self._goal_edge_m if target_altitude_m is None else float(target_altitude_m)
        )
        altitude_error = goal_altitude_m - current_altitude_m
        if abs(altitude_error) > self.altitude_step * 0.5:
            return "MOVE_ALTITUDE_UP" if altitude_error > 0.0 else "MOVE_ALTITUDE_DOWN"
        if dist_m > max(1.0, self.altitude_step * 0.1):
            return Action.MOVE_FORWARD
        return Action.STOP


__all__ = ["GoalFollowerPolicy"]
