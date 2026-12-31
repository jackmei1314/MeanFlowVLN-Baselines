#!/usr/bin/env python3
"""traj_new evaluation measures.

This module is a faithful port of MeanflowVLN's metric computation for the
RemoteUAV ``traj_new`` dataset:

* footprints live in ``(lat, lon)`` degrees;
* the metre conversion is ``M_PER_DEG = 11.13e4`` (MeanflowVLN's constant);
* overlap is the *inscribed-circle* IoU from
  ``MeanflowVLN/utils/compute_iou.py`` (convex hull -> largest circle inscribed
  in each hull -> intersection / union of the two circles);
* success requires ``iou >= TASK.IOU_THRESHOLD`` **and** centre containment in
  both directions (goal centre inside the predicted quad and predicted centre
  inside the goal quad), exactly like ``SimulatorBatchMap._eval_item``.

The single source of truth for the formulas is :func:`evaluate_path`.  The
``satnav.task.measures.Measure`` subclasses in this module are thin wrappers
around it so SatNav's task/evaluator plumbing keeps working unchanged.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:  # Shapely >= 2: ``TopologicalError`` no longer exists, ``GEOSException`` does.
    from shapely.errors import GEOSException
    from shapely.geometry import Point, Polygon
except ImportError as exc:  # pragma: no cover - misconfigured environment
    # Do NOT degrade to "IoU == 0.0": a silent 0 here looks like a model failure
    # (SR 0 %, IoU 0.0) while the real cause is a missing wheel. Fail at import.
    raise ImportError(
        "trajnew measures require shapely>=2 for the inscribed-circle IoU. "
        "Install it into the active environment: pip install 'shapely>=2'."
    ) from exc

from satnav.core.episode import VLNEpisode
from satnav.core.simulator import Simulator
from satnav.task.actions import Action
from satnav.task.measures import Measure

# MeanflowVLN's degree -> metre factor, used for altitude, path length and SPL.
M_PER_DEG = 11.13e4

# MeanflowVLN's success threshold for traj_new.
DEFAULT_IOU_THRESHOLD = 0.6

# Keys returned by TrajNewTask.get_metrics(), in contract order.
METRIC_KEYS: Tuple[str, ...] = (
    "distance_to_goal",
    "iou",
    "success",
    "sr",
    "oracle_success",
    "oracle_sr",
    "spl",
    "spl_percent",
    "gp",
    "oracle_gp",
    "path_length",
    "gt_length",
    "gt_net_length",
)


# ---------------------------------------------------------------------------
# Geometry primitives (ported from CONTRACT.md section 2 / MeanflowVLN)
# ---------------------------------------------------------------------------


def as_quad(value: Any) -> np.ndarray:
    """Return ``value`` as a ``(4, 2) float64`` ``[lat, lon]`` array."""

    quad = np.asarray(value, dtype=np.float64)
    if quad.shape != (4, 2):
        raise ValueError(f"expected a (4, 2) [lat, lon] quad, got shape {quad.shape}")
    return quad


def quad_centre(quad: Any) -> np.ndarray:
    """Arithmetic mean of the four footprint corners (``[lat, lon]``)."""

    return as_quad(quad).mean(axis=0)


def centroid_deg(quad: Any) -> np.ndarray:
    """Mean of the four corners; alias kept for readability in call sites."""

    return quad_centre(quad)


def displacement_deg(point_a: Sequence[float], point_b: Sequence[float]) -> float:
    """Euclidean distance in degrees between two ``[lat, lon]`` points."""

    return float(np.linalg.norm(np.asarray(point_a, dtype=np.float64) - np.asarray(point_b, dtype=np.float64)))


def distance_m(point_a: Sequence[float], point_b: Sequence[float]) -> float:
    """Centre-to-centre distance in metres (degrees * ``M_PER_DEG``)."""

    return displacement_deg(point_a, point_b) * M_PER_DEG


def get_direction(start: Sequence[float], end: Sequence[float]) -> float:
    """Compass heading of ``start -> end`` (0 = +lat/north, 90 = +lon/east)."""

    vector = np.asarray(end, dtype=np.float64) - np.asarray(start, dtype=np.float64)
    angle = math.degrees(math.atan2(float(vector[0]), float(vector[1])))
    return (360.0 - angle + 90.0) % 360.0


def quad_heading(quad: Any) -> float:
    """Heading of a footprint, from its centre to its front-edge midpoint."""

    points = as_quad(quad)
    return get_direction(points.mean(axis=0), (points[0] + points[1]) / 2.0)


def quad_edge_m(quad: Any) -> float:
    """Mean front/back edge length of a footprint in metres (CONTRACT section 2)."""

    points = as_quad(quad)
    front = float(np.linalg.norm(points[1] - points[0]))
    back = float(np.linalg.norm(points[2] - points[3]))
    return 0.5 * (front + back) * M_PER_DEG


def build_square_quad(
    centre_lat_lon: Sequence[float],
    edge_m: float,
    heading_deg: float = 0.0,
) -> np.ndarray:
    """Build a square footprint ``[lat, lon]`` centred at ``centre_lat_lon``.

    Corner order matches the dataset convention: ``0, 1`` are the front edge and
    ``3, 2`` the back edge, so ``get_direction`` over the front midpoint yields
    ``heading_deg``.
    """

    centre = np.asarray(centre_lat_lon, dtype=np.float64)
    half_edge_deg = 0.5 * max(float(edge_m), 1e-9) / M_PER_DEG
    heading = math.radians(float(heading_deg))
    forward = np.array([math.cos(heading), math.sin(heading)], dtype=np.float64)
    right = np.array([-math.sin(heading), math.cos(heading)], dtype=np.float64)
    return np.stack(
        (
            centre + forward * half_edge_deg - right * half_edge_deg,
            centre + forward * half_edge_deg + right * half_edge_deg,
            centre - forward * half_edge_deg + right * half_edge_deg,
            centre - forward * half_edge_deg - right * half_edge_deg,
        )
    )


def _largest_inscribed_circle(polygon: Any) -> Optional[Any]:
    """MeanflowVLN's largest-inscribed-circle approximation.

    ``centroid + centroid.distance(nearest_points(centroid, boundary)[1])``.
    Returns ``None`` for empty/degenerate polygons whose radius is zero.
    """

    centroid = polygon.centroid
    if centroid.is_empty:
        return None
    nearest = polygon.boundary.interpolate(polygon.boundary.project(centroid))
    radius = centroid.distance(nearest)
    if radius <= 0.0:
        return None
    return centroid.buffer(radius)


def inscribed_circle_iou(quad_a: Any, quad_b: Any) -> float:
    """Inscribed-circle IoU of two footprints.

    Port of ``MeanflowVLN.utils.compute_iou.compute_inscribed_circle_iou``:
    convex hulls, largest inscribed circle per hull, ``intersection / union``;
    invalid polygons return ``0.0``.
    """

    try:
        poly_a = Polygon([(float(x), float(y)) for x, y in as_quad(quad_a)]).convex_hull
        poly_b = Polygon([(float(x), float(y)) for x, y in as_quad(quad_b)]).convex_hull
        if poly_a.is_empty or poly_b.is_empty:
            return 0.0
        if not poly_a.is_valid or not poly_b.is_valid:
            return 0.0
        circle_a = _largest_inscribed_circle(poly_a)
        circle_b = _largest_inscribed_circle(poly_b)
        if circle_a is None or circle_b is None:
            return 0.0
        union = circle_a.union(circle_b)
        union_area = float(union.area)
        if union_area <= 0.0:
            return 0.0
        return float(circle_a.intersection(circle_b).area) / union_area
    except (ValueError, TypeError, GEOSException):
        return 0.0


def contains_point(quad: Any, point_lat_lon: Sequence[float]) -> bool:
    """True when ``point_lat_lon`` is strictly inside ``Polygon(quad)``."""

    try:
        polygon = Polygon([(float(x), float(y)) for x, y in as_quad(quad)])
        if polygon.is_empty:
            return False
        return bool(polygon.contains(Point(float(point_lat_lon[0]), float(point_lat_lon[1]))))
    except (ValueError, TypeError, GEOSException):
        return False


# ---------------------------------------------------------------------------
# The single implementation of MeanflowVLN's `_eval_item`
# ---------------------------------------------------------------------------


def evaluate_path(
    path_corners: Sequence[Any],
    gt_corners: Sequence[Any],
    iou_threshold: float = DEFAULT_IOU_THRESHOLD,
    require_stop: bool = False,
    stop_called: Optional[bool] = None,
) -> Dict[str, float]:
    """Pure function mirroring MeanflowVLN's ``SimulatorBatchMap._eval_item``.

    Args:
        path_corners: chronological predicted footprints including the initial
            pose; each item is a ``(4, 2)`` ``[lat, lon]`` array/list.
        gt_corners: full ground-truth footprint sequence.
        iou_threshold: success IoU threshold (``TASK.IOU_THRESHOLD``, 0.6).
        require_stop: when true, success additionally requires ``stop_called``.
        stop_called: whether the policy emitted STOP during the episode.

    Returns:
        ``trajectory_lengths, iou, gp, oracle_gp, success, oracle_success,
        gt_length, spl, gt_net_length`` (all floats).
    """

    path = [as_quad(item) for item in path_corners]
    gt = [as_quad(item) for item in gt_corners]
    if not path:
        raise ValueError("path_corners must contain at least the initial pose")
    if not gt:
        raise ValueError("gt_corners must contain at least one footprint")

    path_centres = np.stack([item.mean(axis=0) for item in path])
    gt_centres = np.stack([item.mean(axis=0) for item in gt])

    trajectory_lengths = float(
        sum(
            np.linalg.norm(path_centres[index] - path_centres[index - 1])
            for index in range(1, len(path_centres))
        )
        * M_PER_DEG
    )
    gt_length = float(
        sum(
            np.linalg.norm(gt_centres[index] - gt_centres[index - 1])
            for index in range(1, len(gt_centres))
        )
        * M_PER_DEG
    )
    # Straight-line distance between the first and the destination footprint
    # centres (MeanflowVLN's `gt_net_lengths`).
    gt_net_length = float(np.linalg.norm(gt_centres[0] - gt_centres[-1]) * M_PER_DEG)

    goal_quad = gt[-1]
    goal_centre = gt_centres[-1]
    final_quad = path[-1]
    final_centre = path_centres[-1]

    # MeanflowVLN computes `progress` at every recorded footprint, then uses
    # the LAST value as the episode IoU (the path already includes the pose for
    # which that progress was computed).
    progress = [inscribed_circle_iou(item, goal_quad) for item in path]
    iou = float(progress[-1])

    success = 1.0 if iou >= float(iou_threshold) else 0.0
    if success:
        # Bidirectional centre containment (MeanflowVLN `_eval_item`).
        if not (
            contains_point(final_quad, goal_centre)
            and contains_point(goal_quad, final_centre)
        ):
            success = 0.0
    if require_stop and not bool(stop_called):
        success = 0.0

    # Oracle success mirrors MeanflowVLN exactly: any recorded footprint over
    # the threshold, without the containment check.
    oracle_success = 1.0 if any(value >= float(iou_threshold) for value in progress) else 0.0

    distance_to_goal = distance_m(final_centre, goal_centre)
    gp = float(gt_net_length - distance_to_goal)
    oracle_distance = min(distance_m(centre, goal_centre) for centre in path_centres)
    oracle_gp = float(gt_net_length - oracle_distance)

    spl = float(
        success * gt_net_length / max(trajectory_lengths, gt_net_length, 0.01)
    )

    return {
        "trajectory_lengths": trajectory_lengths,
        "iou": iou,
        "gp": gp,
        "oracle_gp": oracle_gp,
        "success": float(success),
        "oracle_success": float(oracle_success),
        "gt_length": gt_length,
        "spl": spl,
        "gt_net_length": gt_net_length,
    }


# ---------------------------------------------------------------------------
# Episode state shared by the Measure wrappers
# ---------------------------------------------------------------------------


def _is_stop_action(action: Any) -> bool:
    """True for SatNav ``"STOP"`` and the continuous ``{"stop": True}`` form."""

    if isinstance(action, str):
        return action == Action.STOP
    if isinstance(action, dict):
        if action.get("stop") is True:
            return True
        return str(action.get("action", "")) == Action.STOP
    return False


def _episode_gt_corners(episode: Optional[VLNEpisode]) -> List[np.ndarray]:
    """Read the exact source footprints from ``episode.aux_info``."""

    if episode is None:
        return []
    aux_info = getattr(episode, "aux_info", None) or {}
    raw = aux_info.get("gt_path_corners") if isinstance(aux_info, dict) else None
    if not raw:
        return []
    return [as_quad(item) for item in raw]


def _fallback_gt_corners(episode: Optional[VLNEpisode]) -> List[np.ndarray]:
    """Best-effort start/goal footprints when ``aux_info`` is unavailable."""

    if episode is None:
        return []
    heading = float(getattr(episode, "start_rotation", 0.0) or 0.0)
    start_position = getattr(episode, "start_position", None)
    goals = getattr(episode, "goals", None) or []
    if start_position is None or not goals:
        return []
    start_lon, start_lat, start_alt = (float(value) for value in start_position[:3])
    goal_lon, goal_lat = float(goals[0].position[0]), float(goals[0].position[1])
    goal_alt = float(goals[0].position[2]) if len(goals[0].position) > 2 else start_alt
    return [
        build_square_quad((start_lat, start_lon), start_alt, heading),
        build_square_quad((goal_lat, goal_lon), goal_alt, heading),
    ]


def _current_quad(
    simulator: Optional[Simulator], episode: Optional[VLNEpisode]
) -> Optional[np.ndarray]:
    """Current footprint from ``sim.get_corners()`` (or a pose fallback)."""

    if simulator is not None:
        get_corners = getattr(simulator, "get_corners", None)
        if callable(get_corners):
            try:
                return as_quad(get_corners())
            except (ValueError, TypeError):
                pass
        get_agent_state = getattr(simulator, "get_agent_state", None)
        if callable(get_agent_state):
            try:
                state = get_agent_state()
                position = state.position.tolist() if hasattr(state.position, "tolist") else list(state.position)
                lon, lat = float(position[0]), float(position[1])
                altitude = float(position[2]) if len(position) > 2 else 10.0
                return build_square_quad((lat, lon), altitude, float(state.rotation))
            except (AttributeError, TypeError, ValueError, IndexError):
                pass

    if episode is not None:
        start_position = getattr(episode, "start_position", None)
        if start_position is not None:
            lon, lat = float(start_position[0]), float(start_position[1])
            altitude = float(start_position[2]) if len(start_position) > 2 else 10.0
            return build_square_quad(
                (lat, lon), altitude, float(getattr(episode, "start_rotation", 0.0) or 0.0)
            )
    return None


class TrajNewMetricsState:
    """Accumulates a predicted footprint path and evaluates it on demand.

    The state records the initial pose at ``reset`` (so ``get_metrics`` is valid
    before the first ``step``) and one footprint after every simulator step.
    Consecutive identical footprints are collapsed: MeanflowVLN appends them,
    but duplicated centres contribute zero path length and identical IoU, so
    the metrics are unchanged while the bookkeeping stays small.
    """

    def __init__(
        self,
        iou_threshold: float = DEFAULT_IOU_THRESHOLD,
        require_stop: bool = False,
    ) -> None:
        self.iou_threshold = float(iou_threshold)
        self.require_stop = bool(require_stop)
        self._episode: Optional[VLNEpisode] = None
        self._simulator: Optional[Simulator] = None
        self._gt_corners: List[np.ndarray] = []
        self._path_corners: List[np.ndarray] = []
        self._stop_called = False
        self._cache: Optional[Dict[str, float]] = None

    # -- lifecycle ---------------------------------------------------------
    def reset(self, episode: Optional[VLNEpisode], simulator: Optional[Simulator] = None) -> None:
        self._episode = episode
        self._simulator = simulator if simulator is not None else self._simulator
        self._gt_corners = _episode_gt_corners(episode)
        if not self._gt_corners:
            self._gt_corners = _fallback_gt_corners(episode)
        self._path_corners = []
        self._stop_called = False
        self._cache = None
        initial = _current_quad(self._simulator, episode)
        if initial is not None:
            self._path_corners.append(initial)

    def update(
        self,
        simulator: Optional[Simulator],
        action: Any = None,
        episode: Optional[VLNEpisode] = None,
    ) -> None:
        if self._episode is None and episode is not None:
            self.reset(episode, simulator)
        if self._simulator is None and simulator is not None:
            self._simulator = simulator
        if _is_stop_action(action):
            if not self._stop_called:
                self._stop_called = True
                self._cache = None
        if not self._gt_corners:
            return
        current = _current_quad(simulator, self._episode)
        if current is None:
            return
        if self._path_corners and np.array_equal(current, self._path_corners[-1]):
            return
        self._path_corners.append(current)
        self._cache = None

    # -- results -----------------------------------------------------------
    def metrics(self) -> Dict[str, float]:
        """Return the 13 contract metrics as flat floats (never ``None``)."""

        if self._cache is not None:
            return self._cache
        if not self._gt_corners or not self._path_corners:
            self._cache = {key: 0.0 for key in METRIC_KEYS}
            return self._cache

        result = evaluate_path(
            self._path_corners,
            self._gt_corners,
            iou_threshold=self.iou_threshold,
            require_stop=self.require_stop,
            stop_called=self._stop_called,
        )
        final_centre = self._path_corners[-1].mean(axis=0)
        goal_centre = self._gt_corners[-1].mean(axis=0)
        self._cache = {
            "distance_to_goal": float(distance_m(final_centre, goal_centre)),
            "iou": float(result["iou"]),
            "success": float(result["success"]),
            "sr": float(100.0 * result["success"]),
            "oracle_success": float(result["oracle_success"]),
            "oracle_sr": float(100.0 * result["oracle_success"]),
            "spl": float(result["spl"]),
            "spl_percent": float(100.0 * result["spl"]),
            "gp": float(result["gp"]),
            "oracle_gp": float(result["oracle_gp"]),
            "path_length": float(result["trajectory_lengths"]),
            "gt_length": float(result["gt_length"]),
            "gt_net_length": float(result["gt_net_length"]),
        }
        return self._cache

    # -- inspection (tests / debugging) ------------------------------------
    @property
    def path_corners(self) -> List[np.ndarray]:
        return list(self._path_corners)

    @property
    def gt_corners(self) -> List[np.ndarray]:
        return list(self._gt_corners)

    @property
    def stop_called(self) -> bool:
        return self._stop_called

    def progress(self) -> List[float]:
        if not self._gt_corners:
            return []
        goal_quad = self._gt_corners[-1]
        return [inscribed_circle_iou(item, goal_quad) for item in self._path_corners]


# ---------------------------------------------------------------------------
# SatNav `Measure` wrappers (thin views over TrajNewMetricsState)
# ---------------------------------------------------------------------------


class _InscribedCircleMeasure(Measure):
    """Base class: a named view over a :class:`TrajNewMetricsState`."""

    metric_key: str = ""

    def __init__(
        self,
        simulator: Optional[Simulator] = None,
        iou_threshold: float = DEFAULT_IOU_THRESHOLD,
        require_stop: bool = False,
        state: Optional[TrajNewMetricsState] = None,
    ) -> None:
        super().__init__()
        self._sim = simulator
        self._state = state if state is not None else TrajNewMetricsState(
            iou_threshold=iou_threshold, require_stop=require_stop
        )

    @property
    def state(self) -> TrajNewMetricsState:
        return self._state

    def reset(self, episode: VLNEpisode, simulator: Optional[Simulator] = None) -> None:
        if simulator is not None:
            self._sim = simulator
        self._state.reset(episode, self._sim)
        self._metric = self.get_metric()

    def update(
        self,
        simulator: Simulator,
        action: Optional[Any] = None,
        episode: Optional[VLNEpisode] = None,
    ) -> None:
        if simulator is not None:
            self._sim = simulator
        self._state.update(self._sim, action, episode)

    def get_metric(self) -> float:
        return float(self._state.metrics()[self.metric_key])


class InscribedCircleProgress(_InscribedCircleMeasure):
    """Inscribed-circle IoU of the final footprint vs the goal footprint."""

    metric_key = "iou"


class InscribedCircleDistanceToGoal(_InscribedCircleMeasure):
    """Centre-to-centre distance to the goal footprint in metres."""

    metric_key = "distance_to_goal"


class InscribedCircleSuccess(_InscribedCircleMeasure):
    """MeanflowVLN success: IoU threshold + bidirectional centre containment."""

    metric_key = "success"


class InscribedCircleSuccessRate(_InscribedCircleMeasure):
    """``100 * success`` (MeanflowVLN reporting scale)."""

    metric_key = "sr"


class OracleInscribedCircleSuccess(_InscribedCircleMeasure):
    """``1.0`` when any recorded footprint reaches the IoU threshold."""

    metric_key = "oracle_success"


class OracleInscribedCircleSuccessRate(_InscribedCircleMeasure):
    """``100 * oracle_success``."""

    metric_key = "oracle_sr"


class InscribedCircleSPL(_InscribedCircleMeasure):
    """Success weighted by inverse path length (0..1)."""

    metric_key = "spl"


class InscribedCircleSPLPercent(_InscribedCircleMeasure):
    """``100 * spl`` (MeanflowVLN reporting scale)."""

    metric_key = "spl_percent"


class GoalProgress(_InscribedCircleMeasure):
    """GP: ``gt_net_length - distance_to_goal`` (can be negative)."""

    metric_key = "gp"


class OracleGoalProgress(_InscribedCircleMeasure):
    """Oracle GP: ``gt_net_length - min distance over the trajectory``."""

    metric_key = "oracle_gp"


class InscribedCirclePathLength(_InscribedCircleMeasure):
    """Sum of predicted centre-to-centre displacements in metres."""

    metric_key = "path_length"


class GroundTruthLength(_InscribedCircleMeasure):
    """Sum of ground-truth centre-to-centre displacements in metres."""

    metric_key = "gt_length"


class GroundTruthNetLength(_InscribedCircleMeasure):
    """Straight-line start-centre to goal-centre distance in metres."""

    metric_key = "gt_net_length"


# Public name -> class, in the order `TrajNewTask` instantiates them.
TRAJNEW_MEASURES: Tuple[Tuple[str, type], ...] = (
    ("IOU", InscribedCircleProgress),
    ("DISTANCE_TO_GOAL", InscribedCircleDistanceToGoal),
    ("SUCCESS", InscribedCircleSuccess),
    ("SR", InscribedCircleSuccessRate),
    ("ORACLE_SUCCESS", OracleInscribedCircleSuccess),
    ("ORACLE_SR", OracleInscribedCircleSuccessRate),
    ("SPL", InscribedCircleSPL),
    ("SPL_PERCENT", InscribedCircleSPLPercent),
    ("GP", GoalProgress),
    ("ORACLE_GP", OracleGoalProgress),
    ("PATH_LENGTH", InscribedCirclePathLength),
    ("GT_LENGTH", GroundTruthLength),
    ("GT_NET_LENGTH", GroundTruthNetLength),
)


__all__ = [
    "DEFAULT_IOU_THRESHOLD",
    "M_PER_DEG",
    "METRIC_KEYS",
    "TRAJNEW_MEASURES",
    "GoalProgress",
    "GroundTruthLength",
    "GroundTruthNetLength",
    "InscribedCircleDistanceToGoal",
    "InscribedCirclePathLength",
    "InscribedCircleProgress",
    "InscribedCircleSPL",
    "InscribedCircleSPLPercent",
    "InscribedCircleSuccess",
    "InscribedCircleSuccessRate",
    "OracleGoalProgress",
    "OracleInscribedCircleSuccess",
    "OracleInscribedCircleSuccessRate",
    "TrajNewMetricsState",
    "as_quad",
    "build_square_quad",
    "centroid_deg",
    "contains_point",
    "displacement_deg",
    "distance_m",
    "evaluate_path",
    "get_direction",
    "inscribed_circle_iou",
    "quad_centre",
    "quad_edge_m",
    "quad_heading",
]
