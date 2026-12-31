#!/usr/bin/env python3
"""Discrete teacher policy: replay the SwiftVLN-style GT teacher in the env.

``trajnew.policies.gt_follower`` answers "are the metrics wired correctly?" by
*teleporting* along the GT quads (2-9 macro steps, each a 100-270 m jump).
This policy answers a different question:

    "what is the upper bound of this pipeline when the agent may only use
    SwiftVLN's four discrete actions (MOVE_FORWARD 10 m / TURN_LEFT 15 deg /
    TURN_RIGHT 15 deg / STOP)?"

It is the *same* greedy planner that renders the SwiftVLN SFT trajectories
(``SwiftVLN/output/make_trajnew_smoke.py::build_episode``), but driven through
``Env.step`` instead of being pre-rendered offline: every action really moves the
simulator, so the footprints, path length, IoU and SPL are produced by the
simulator + metric stack rather than by construction.

Because the teacher is an oracle (it reads ``aux_info["gt_path_corners"]``), the
resulting SR is the ceiling under the discrete action space; the gap between it
and the GT-teleport oracle (SR 100 %, SPL 99.74 %) is exactly the cost of the
10 m / 15 deg discretisation.  Episodes where the greedy planner deadlocks (the
footprint sits on the map-edge and every rotation is rejected, or the bearing to
a waypoint oscillates) end with ``STOP`` and ``info["teacher_stalled"] = True``
after ``stall_actions`` blocked moves, so they are counted as reachable-failures
instead of silently burning the step cap.

Usage::

    python trajnew/scripts/evaluate.py --split val_unseen --policy teacher \\
        --max-steps 200 --output-dir data/results/trajnew/teacher_val_unseen
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

import numpy as np

from satnav.evaluation import EpisodeContext, PolicyStep
from satnav.task.actions import Action

from trajnew.geometry import M_PER_DEG, move_view_corners
from trajnew.measures import as_quad, distance_m, get_direction, quad_centre, quad_edge_m


def _wrap180(deg: float) -> float:
    return ((deg + 180.0) % 360.0) - 180.0


class DiscreteTeacherFollowerPolicy:
    """Greedy waypoint follower with the discrete action set (oracle)."""

    def __init__(
        self,
        forward_step_m: float = 10.0,
        turn_angle_deg: float = 15.0,
        reach_tolerance_factor: float = 0.5,
        stall_actions: int = 3,
        no_gain_limit: int = 5,
        no_gain_best_m: float = 20.0,
        verbose: bool = False,
    ) -> None:
        self.forward_step_m = float(forward_step_m)
        self.turn_angle_deg = float(turn_angle_deg)
        self.reach_tol_m = float(reach_tolerance_factor) * self.forward_step_m
        self.stall_actions = int(stall_actions)
        self.no_gain_limit = int(no_gain_limit)
        self.no_gain_best_m = float(no_gain_best_m)
        self.verbose = bool(verbose)

        self._context: Optional[EpisodeContext] = None
        self._simulator: Any = None
        self._corners: List[np.ndarray] = []
        self._waypoints: List[np.ndarray] = []
        self._waypoint_index = 1
        self._best = math.inf
        self._no_gain = 0
        self._stall = 0
        self._steps = 0
        self._stalled = False
        self._finished = False
        self._last_quad: Optional[np.ndarray] = None

    # -- PolicyAdapter ----------------------------------------------------- #
    def reset(self, context: EpisodeContext) -> None:
        aux = getattr(context.episode, "aux_info", None) or {}
        raw = aux.get("gt_path_corners")
        if not raw:
            raise ValueError(
                "DiscreteTeacherFollowerPolicy needs episode.aux_info['gt_path_corners']"
            )
        self._context = context
        self._simulator = context.simulator
        self._corners = [as_quad(q) for q in raw]
        self._waypoints = [quad_centre(q) for q in self._corners]
        self._waypoint_index = 1
        self._best = (
            distance_m(quad_centre(self._simulator.get_corners()), self._waypoints[1])
            if len(self._waypoints) > 1
            else 0.0
        )
        self._no_gain = 0
        self._stall = 0
        self._steps = 0
        self._stalled = False
        self._finished = False
        self._last_quad = None

    def act(self, observation: Dict[str, Any]) -> PolicyStep:
        del observation
        self._steps += 1
        simulator = self._simulator
        if simulator is None:  # pragma: no cover - defensive
            return PolicyStep(action=Action.STOP, info={"teacher_error": "no simulator"})

        corners = np.asarray(simulator.get_corners(), dtype=np.float64)
        heading = float(simulator.heading)
        current = quad_centre(corners)

        # Advance waypoints that are already reached / stalled without spending
        # an action (the offline renderer does the same via ``continue``).
        while self._waypoint_index < len(self._waypoints):
            target = self._waypoints[self._waypoint_index]
            distance = distance_m(current, target)
            if distance < self._best - 0.5:
                self._best = distance
                self._no_gain = 0
            else:
                self._no_gain += 1
            reached = distance <= self.reach_tol_m
            given_up = self._no_gain >= self.no_gain_limit and self._best <= self.no_gain_best_m
            if not (reached or given_up):
                break
            self._waypoint_index += 1
            self._no_gain = 0
            if self._waypoint_index < len(self._waypoints):
                self._best = distance_m(current, self._waypoints[self._waypoint_index])
            if self.verbose:
                print(
                    f"[teacher] waypoint {self._waypoint_index}/{len(self._waypoints)} "
                    f"(d={distance:.2f}m) at step {self._steps}",
                    flush=True,
                )

        if self._waypoint_index >= len(self._waypoints):
            self._finished = True
            return PolicyStep(
                action=Action.STOP,
                info={
                    "teacher_steps": self._steps,
                    "teacher_waypoints": len(self._waypoints),
                    "teacher_finished": True,
                },
            )

        target = self._waypoints[self._waypoint_index]
        want = get_direction(current, target)
        delta = _wrap180(want - heading)
        if abs(delta) >= self.turn_angle_deg * 0.5:
            action = Action.TURN_LEFT if delta < 0 else Action.TURN_RIGHT
        else:
            action = Action.MOVE_FORWARD

        # Blocked-move detection: only turns/moves that actually change the
        # footprint count as progress (the simulator rejects out-of-bounds
        # zoom/rotate/move stages).
        if self._last_quad is not None and np.array_equal(self._last_quad, corners):
            self._stall += 1
        else:
            self._stall = 0
        self._last_quad = corners.copy()
        if self._stall >= self.stall_actions:
            self._stalled = True
            return PolicyStep(
                action=Action.STOP,
                info={
                    "teacher_steps": self._steps,
                    "teacher_stalled": True,
                    "teacher_waypoint_index": self._waypoint_index,
                },
            )

        if self.verbose:
            print(
                f"[teacher] step {self._steps}: {action} "
                f"wp {self._waypoint_index}/{len(self._waypoints)} "
                f"d={distance_m(current, target):.2f}m heading={heading:.1f} "
                f"delta={delta:+.1f}",
                flush=True,
            )
        return PolicyStep(
            action=action,
            info={
                "teacher_steps": self._steps,
                "teacher_waypoint_index": self._waypoint_index,
                "teacher_distance_m": distance_m(current, target),
            },
        )

    def close(self) -> None:  # pragma: no cover - nothing to release
        self._context = None
        self._simulator = None


__all__ = ["DiscreteTeacherFollowerPolicy", "SevenActionTeacherFollowerPolicy"]


class SevenActionTeacherFollowerPolicy:
    """Greedy oracle teacher with three extra actions (``teacher7``).

    Action space (7): ``MOVE_FORWARD`` (10 m), ``MOVE_FORWARD_LARGE`` (50 m),
    ``TURN_LEFT`` / ``TURN_RIGHT`` (15 deg), ``MOVE_ALTITUDE_UP_SMALL`` /
    ``MOVE_ALTITUDE_DOWN_SMALL`` (10 m of footprint edge) and ``STOP``.

    The altitude pair is what the four upstream actions lack: the footprint edge
    (the "altitude") can be driven, so the agent can match the *size* of the GT
    footprint at the goal, not only its centre.  This policy follows the GT
    waypoint centres (oracle) and drives its edge towards the current waypoint's
    GT edge, which is the ceiling of this action space.
    """

    def __init__(
        self,
        forward_step_m: float = 10.0,
        forward_step_large_m: float = 50.0,
        turn_angle_deg: float = 15.0,
        altitude_step_m: float = 10.0,
        min_altitude_m: float = 10.0,
        max_altitude_m: float = 650.0,
        reach_tolerance_factor: float = 0.5,
        stall_actions: int = 3,
        no_gain_limit: int = 5,
        no_gain_best_m: float = 15.0,
        edge_tolerance_factor: float = 0.5,
        verbose: bool = False,
    ) -> None:
        self.forward_step_m = float(forward_step_m)
        self.forward_step_large_m = float(forward_step_large_m)
        self.turn_angle_deg = float(turn_angle_deg)
        self.altitude_step_m = float(altitude_step_m)
        self.min_altitude_m = float(min_altitude_m)
        self.max_altitude_m = float(max_altitude_m)
        self.reach_tol_m = float(reach_tolerance_factor) * self.forward_step_m
        self.edge_tol_m = float(edge_tolerance_factor) * self.altitude_step_m
        self.stall_actions = int(stall_actions)
        self.no_gain_limit = int(no_gain_limit)
        self.no_gain_best_m = float(no_gain_best_m)
        self.verbose = bool(verbose)

        self._simulator: Any = None
        self._quads: List[np.ndarray] = []
        self._waypoints: List[np.ndarray] = []
        self._edges: List[float] = []
        self._waypoint_index = 1
        self._initial_dist = 1.0
        self._best = math.inf
        self._no_gain = 0
        self._stall = 0
        self._steps = 0
        self._altitude_blocked = 0
        self._last_quad: Optional[np.ndarray] = None

    def reset(self, context: EpisodeContext) -> None:
        aux = getattr(context.episode, "aux_info", None) or {}
        raw = aux.get("gt_path_corners")
        if not raw:
            raise ValueError(
                "SevenActionTeacherFollowerPolicy needs episode.aux_info['gt_path_corners']"
            )
        self._simulator = context.simulator
        self._bl = np.asarray(aux["gps_botm_left"], dtype=np.float64)
        self._tr = np.asarray(aux["gps_top_right"], dtype=np.float64)
        self._quads = [as_quad(q) for q in raw]
        self._waypoints = [quad_centre(q) for q in self._quads]
        self._edges = [quad_edge_m(q) for q in self._quads]
        self._waypoint_index = min(1, len(self._waypoints) - 1)
        current = quad_centre(self._simulator.get_corners())
        self._initial_dist = max(
            distance_m(current, self._waypoints[-1]), 1e-6
        )
        self._best = (
            distance_m(current, self._waypoints[self._waypoint_index])
            if self._waypoint_index < len(self._waypoints)
            else 0.0
        )
        self._no_gain = 0
        self._stall = 0
        self._steps = 0
        self._align_steps = 0
        self._altitude_cooldown_until = 0
        self._last_quad = None

    # -- helpers ----------------------------------------------------------- #
    def _target_edge(self, current_edge_m: float) -> float:
        if self._waypoint_index < len(self._edges):
            return self._edges[self._waypoint_index]
        return self._edges[-1]

    def _edge_action(self, current_edge_m: float, target_edge_m: float) -> Optional[str]:
        delta = target_edge_m - current_edge_m
        if abs(delta) <= self.edge_tol_m:
            return None
        if delta > 0.0 and current_edge_m < self.max_altitude_m:
            return "MOVE_ALTITUDE_UP_SMALL"
        if delta < 0.0 and current_edge_m > self.min_altitude_m:
            return "MOVE_ALTITUDE_DOWN_SMALL"
        return None

    # -- PolicyAdapter ----------------------------------------------------- #
    def _probe(self, corners: np.ndarray, heading: float, angle: float, distance_m: float, altitude_m: float):
        """Return ``(feasible, corners, heading)`` for a candidate motion."""
        moved, new_heading = move_view_corners(
            corners,
            float(angle),
            float(distance_m) / M_PER_DEG,
            float(altitude_m),
            self._bl,
            self._tr,
            current_heading=float(heading),
        )
        return (not np.array_equal(moved, corners)), moved, new_heading

    def act(self, observation: Dict[str, Any]) -> PolicyStep:
        del observation
        self._steps += 1
        simulator = self._simulator
        if simulator is None:  # pragma: no cover - defensive
            return PolicyStep(action=Action.STOP, info={"teacher_error": "no simulator"})

        corners = np.asarray(simulator.get_corners(), dtype=np.float64)
        heading = float(simulator.heading)
        current = quad_centre(corners)
        current_edge = quad_edge_m(corners)

        # --- advance waypoints that are reached / hopeless ----------------- #
        while self._waypoint_index < len(self._waypoints):
            target = self._waypoints[self._waypoint_index]
            distance = distance_m(current, target)
            if distance < self._best - 0.5:
                self._best = distance
                self._no_gain = 0
            else:
                self._no_gain += 1
            reached = distance <= self.reach_tol_m
            given_up = (
                self._no_gain >= self.no_gain_limit and self._best <= self.no_gain_best_m
            ) or (self._no_gain >= 2 * self.no_gain_limit and self._best <= 40.0)
            if not (reached or given_up):
                break
            self._waypoint_index += 1
            self._no_gain = 0
            if self._waypoint_index < len(self._waypoints):
                self._best = distance_m(current, self._waypoints[self._waypoint_index])

        finished = self._waypoint_index >= len(self._waypoints)
        if finished:
            self._align_steps += 1

        target_edge = self._target_edge(current_edge)
        edge_delta = target_edge - current_edge
        want_edge = (
            abs(edge_delta) > self.edge_tol_m
            and self._steps >= self._altitude_cooldown_until
        )

        if finished and not want_edge:
            return PolicyStep(
                action=Action.STOP,
                info={
                    "teacher_steps": self._steps,
                    "teacher_finished": True,
                    "teacher_final_edge_m": current_edge,
                    "teacher_target_edge_m": target_edge,
                },
            )
        if finished and self._align_steps > 60:
            return PolicyStep(
                action=Action.STOP,
                info={
                    "teacher_steps": self._steps,
                    "teacher_finished": True,
                    "teacher_align_gave_up": True,
                    "teacher_final_edge_m": current_edge,
                    "teacher_target_edge_m": target_edge,
                },
            )

        candidates: List[Tuple[str, float, float, float]] = []
        if want_edge:
            step_sign = 1.0 if edge_delta > 0 else -1.0
            target_alt = float(
                np.clip(
                    current_edge + step_sign * self.altitude_step_m,
                    self.min_altitude_m,
                    self.max_altitude_m,
                )
            )
            candidates.append(
                (
                    "MOVE_ALTITUDE_UP_SMALL" if edge_delta > 0 else "MOVE_ALTITUDE_DOWN_SMALL",
                    0.0,
                    0.0,
                    target_alt,
                )
            )

        if not finished:
            target = self._waypoints[self._waypoint_index]
            distance = distance_m(current, target)
            delta = _wrap180(get_direction(current, target) - heading)
            if abs(delta) >= self.turn_angle_deg * 0.5:
                turn = Action.TURN_LEFT if delta < 0 else Action.TURN_RIGHT
                candidates.append(
                    (turn, -self.turn_angle_deg if delta < 0 else self.turn_angle_deg, 0.0, current_edge)
                )
            elif distance > self.forward_step_large_m * 1.2:
                candidates.append(
                    ("MOVE_FORWARD_LARGE", 0.0, self.forward_step_large_m, current_edge)
                )
            elif distance > self.reach_tol_m:
                candidates.append((Action.MOVE_FORWARD, 0.0, self.forward_step_m, current_edge))

        # Fallbacks that un-stick a footprint pinned to the map edge.
        candidates.append((Action.MOVE_FORWARD, 0.0, self.forward_step_m, current_edge))
        candidates.append((Action.TURN_LEFT, -self.turn_angle_deg, 0.0, current_edge))
        candidates.append((Action.TURN_RIGHT, self.turn_angle_deg, 0.0, current_edge))
        candidates.append(
            (
                "MOVE_ALTITUDE_UP_SMALL",
                0.0,
                0.0,
                min(current_edge + self.altitude_step_m, self.max_altitude_m),
            )
        )
        candidates.append(
            (
                "MOVE_ALTITUDE_DOWN_SMALL",
                0.0,
                0.0,
                max(current_edge - self.altitude_step_m, self.min_altitude_m),
            )
        )

        chosen = None
        desired_altitude_feasible = False
        for index, (action, angle, move_m, altitude_m) in enumerate(candidates):
            feasible, _, _ = self._probe(corners, heading, angle, move_m, altitude_m)
            if feasible:
                chosen = action
                desired_altitude_feasible = index == 0 and want_edge
                break

        if chosen is None:
            return PolicyStep(
                action=Action.STOP,
                info={
                    "teacher_steps": self._steps,
                    "teacher_stalled": True,
                    "teacher_waypoint_index": self._waypoint_index,
                },
            )

        if want_edge and not desired_altitude_feasible:
            # The zoom needed for the current footprint is rejected by the map
            # bounds: moving away from the edge first usually frees it, so only
            # pause the request briefly instead of latching it off forever.
            self._altitude_cooldown_until = self._steps + 3

        if self.verbose:
            print(
                f"[teacher7] step {self._steps}: {chosen} wp "
                f"{self._waypoint_index}/{len(self._waypoints)} edge={current_edge:.1f}m"
                f"->{target_edge:.1f}m heading={heading:.1f}",
                flush=True,
            )
        return PolicyStep(
            action=chosen,
            info={
                "teacher_steps": self._steps,
                "teacher_waypoint_index": self._waypoint_index,
                "teacher_edge_m": current_edge,
                "teacher_target_edge_m": target_edge,
            },
        )

    def close(self) -> None:  # pragma: no cover - nothing to release
        self._simulator = None
