#!/usr/bin/env python3
"""SatNav simulator for the RemoteUAV ``traj_new`` top-down footprint task.

The simulator state is the agent's footprint: four ``[lat, lon]`` corners in
MeanflowVLN order (front-right, front-left, back-left, back-right).  Every
observation is produced by warping that footprint out of the native-resolution
``.tif`` map into a ``VIEW_SIZE x VIEW_SIZE`` RGB image, exactly like
``MeanflowVLN.env_mapdataset.SimulatorBatchMap._get_obs`` (see
:func:`trajnew.geometry.render_corners`).  Heading and edge length (altitude) are
derived views of the quad; they are never stored as the primary state.

Motion follows ``MeanflowVLN.agent.move_view_corners``: a step first re-zooms the
footprint to the commanded altitude, then rotates about its centre, then
translates along the front-edge normal; any stage that would leave the map
bounding box is rejected and the corners are left untouched.

Integration
-----------
``satnav.sims.create_simulator`` instantiates ``<SIMULATOR.CLASS>(config,
scenes_dir)``; use::

    SIMULATOR:
      TYPE: trajnew
      CLASS: trajnew.simulator.TrajNewSimulator

``satnav.task.vln_task.VLNTask.reset`` calls ``reset(scene_id)`` and then
``set_agent_state(episode.start_position, episode.start_rotation)``.  Episodes are
installed with :meth:`TrajNewSimulator.set_episode` first; ``reset`` restores the
episode's exact GT corner quad and ``set_agent_state`` detects that the request
matches the current state and keeps that quad bit-for-bit (so the simulator never
silently squares off the annotation).  Exact quads can also be installed directly
with :meth:`TrajNewSimulator.set_corners` (teacher forcing / metric parity).

Kinds of action accepted by :meth:`TrajNewSimulator.step`:

* discrete: ``"STOP"``, ``"MOVE_FORWARD"``, ``"TURN_LEFT"``, ``"TURN_RIGHT"``,
  ``"MOVE_ALTITUDE_UP"``, ``"MOVE_ALTITUDE_DOWN"``, or their index in
  ``Action.ALL_ACTIONS`` (STOP=0, MOVE_FORWARD=1, TURN_LEFT=2, TURN_RIGHT=3);
* named continuous: ``{"forward": f, "right": r, "altitude": a}`` where
  ``forward=1`` keeps the heading, ``right=1`` turns +90 deg;
* raw MeanflowVLN continuous sequence: ``[v0, v1]`` or ``[v0, v1, altitude]``
  with ``v0`` the lateral and ``v1`` the forward component.

All observations are RGB ``uint8`` arrays of shape ``(VIEW_SIZE, VIEW_SIZE, 3)``.
Map images are cached in a small LRU (``MAP_CACHE_SIZE``, default 4) keyed by
scene id and released on eviction and on :meth:`TrajNewSimulator.close`.
"""

from __future__ import annotations

import math
import os
from collections import OrderedDict
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

from satnav.core.simulator import AgentState, Observations, Simulator
from satnav.task.actions import Action

from trajnew.dataset import DEFAULT_SCENES_DIR
from trajnew.geometry import (
    DEFAULT_VIEW_SIZE,
    M_PER_DEG,
    MAX_ALTITUDE,
    MIN_ALTITUDE,
    decode_continuous_action,
    edge_deg,
    edge_m,
    heading,
    move_view_corners,
    render_corners,
)

#: Discrete actions understood by :meth:`TrajNewSimulator.step` in extra to Action.ALL_ACTIONS.
ALTITUDE_UP = "MOVE_ALTITUDE_UP"
ALTITUDE_DOWN = "MOVE_ALTITUDE_DOWN"
#: Optional coarse-grained actions (sizes from ``SIMULATOR.FORWARD_STEP_SIZE_LARGE``
#: and ``SIMULATOR.ALTITUDE_STEP_SMALL``); they let a discrete policy trade
#: resolution for speed and, with the altitude pair, *change the footprint size*
#: - which the four upstream actions cannot do at all.
FORWARD_LARGE = "MOVE_FORWARD_LARGE"
ALTITUDE_UP_SMALL = "MOVE_ALTITUDE_UP_SMALL"
ALTITUDE_DOWN_SMALL = "MOVE_ALTITUDE_DOWN_SMALL"
ALL_ACTIONS: Tuple[str, ...] = tuple(Action.ALL_ACTIONS) + (
    ALTITUDE_UP,
    ALTITUDE_DOWN,
    FORWARD_LARGE,
    ALTITUDE_UP_SMALL,
    ALTITUDE_DOWN_SMALL,
)
_ACTION_ALIASES = {
    "FORWARD_LARGE": FORWARD_LARGE,
    "FORWARD_50": FORWARD_LARGE,
    "MOVE_FORWARD_50": FORWARD_LARGE,
    "ASCEND": ALTITUDE_UP_SMALL,
    "ASCEND_10": ALTITUDE_UP_SMALL,
    "MOVE_UP_10": ALTITUDE_UP_SMALL,
    "DESCEND": ALTITUDE_DOWN_SMALL,
    "DESCEND_10": ALTITUDE_DOWN_SMALL,
    "MOVE_DOWN_10": ALTITUDE_DOWN_SMALL,
}

# Tolerances used to recognise "the caller is re-setting the current state" so
# that VLNTask.reset()'s reset()+set_agent_state() pair preserves the exact GT
# quad instead of rebuilding a square.
_POSITION_TOL = 1e-9  # degrees / metres
_HEADING_TOL = 1e-6  # degrees

__all__ = [
    "TrajNewSimulator",
    "ALTITUDE_UP",
    "ALTITUDE_DOWN",
    "FORWARD_LARGE",
    "ALTITUDE_UP_SMALL",
    "ALTITUDE_DOWN_SMALL",
    "ALL_ACTIONS",
]


def _cfg_get(config: Any, key: str, default: Any = None) -> Any:
    """Read ``key`` from a DictConfig, a mapping, or an attribute container."""
    if config is None:
        return default
    if isinstance(config, Mapping):
        return config.get(key, default)
    return getattr(config, key, default)


def _simulator_config(config: Any) -> Any:
    """Return the ``SIMULATOR`` node when given a full SatNav config."""
    nested = _cfg_get(config, "SIMULATOR", None)
    return nested if nested is not None else config


def _square_corners(
    latitude: float,
    longitude: float,
    altitude_m: float,
    rotation: float,
) -> np.ndarray:
    """Build the annotation-style quad for a ``[lon, lat, alt]`` pose.

    Corner order and winding match the ``traj_new`` GT quads::

        q0 = c + hf*f - hp*p   (front-right)
        q1 = c + hf*f + hp*p   (front-left)
        q2 = c - hf*f + hp*p   (back-left)
        q3 = c - hf*f - hp*p   (back-right)

    with ``f = (cos h, sin h)``, ``p = (-sin h, cos h)`` and ``hf = hp = edge/2``.
    """
    half_edge_deg = 0.5 * float(altitude_m) / float(11.13 * 1e4)
    radians = math.radians(float(rotation) % 360.0)
    forward = np.array([math.cos(radians), math.sin(radians)]) * half_edge_deg
    side = np.array([-math.sin(radians), math.cos(radians)]) * half_edge_deg
    centre = np.array([float(latitude), float(longitude)])
    return np.array(
        [
            centre + forward - side,
            centre + forward + side,
            centre - forward + side,
            centre - forward - side,
        ],
        dtype=np.float64,
    )


class TrajNewSimulator(Simulator):
    """Footprint-warp simulator for the ``traj_new`` satellite VLN task.

    Args:
        config: Full SatNav config (with a ``SIMULATOR`` node) or the
            ``SIMULATOR`` node itself.
        scenes_dir: Optional map directory; overrides ``SCENES_DIR`` from the
            config (falling back to :data:`trajnew.dataset.DEFAULT_SCENES_DIR`).

    Config keys (``SIMULATOR`` node):
        ``VIEW_SIZE`` (224), ``FORWARD_STEP_SIZE`` (10 m), ``TURN_ANGLE`` (15 deg),
        ``MIN_ALTITUDE`` (10 m), ``MAX_ALTITUDE`` (650 m),
        ``MAP_CACHE_SIZE`` (4), ``ALTITUDE_STEP`` (50 m).
    """

    def __init__(self, config: Any, scenes_dir: Optional[str] = None) -> None:
        sim_config = _simulator_config(config)

        view_size = _cfg_get(sim_config, "VIEW_SIZE", DEFAULT_VIEW_SIZE)
        if isinstance(view_size, (int, np.integer)):
            view_size = (int(view_size), int(view_size))
        else:
            view_size = tuple(int(value) for value in view_size)
            if len(view_size) != 2:
                raise ValueError(f"SIMULATOR.VIEW_SIZE must be an int or (w, h), got {view_size!r}")
        self.view_size: Tuple[int, int] = (int(view_size[0]), int(view_size[1]))

        self.forward_step_size = float(_cfg_get(sim_config, "FORWARD_STEP_SIZE", 10.0))
        self.turn_angle = float(_cfg_get(sim_config, "TURN_ANGLE", 15.0))
        self.min_altitude = float(_cfg_get(sim_config, "MIN_ALTITUDE", MIN_ALTITUDE))
        self.max_altitude = float(_cfg_get(sim_config, "MAX_ALTITUDE", MAX_ALTITUDE))
        self.map_cache_size = max(1, int(_cfg_get(sim_config, "MAP_CACHE_SIZE", 64)))
        self.altitude_step = float(_cfg_get(sim_config, "ALTITUDE_STEP", 50.0))
        self.forward_step_size_large = float(
            _cfg_get(sim_config, "FORWARD_STEP_SIZE_LARGE", 50.0)
        )
        self.altitude_step_small = float(_cfg_get(sim_config, "ALTITUDE_STEP_SMALL", 10.0))

        resolved_scenes_dir = scenes_dir
        if resolved_scenes_dir is None:
            resolved_scenes_dir = _cfg_get(sim_config, "SCENES_DIR", None)
        if resolved_scenes_dir is None:
            dataset_config = _cfg_get(config, "DATASET", None)
            resolved_scenes_dir = _cfg_get(dataset_config, "SCENES_DIR", None)
        self.scenes_dir: str = str(resolved_scenes_dir or DEFAULT_SCENES_DIR)

        # --- runtime state -------------------------------------------------- #
        self._scene_id: Optional[str] = None
        self._scene_path: Optional[str] = None
        self._scene_paths: Dict[str, str] = {}
        self._scene_metas: Dict[str, Dict[str, Any]] = {}

        self._corners: Optional[np.ndarray] = None  # (4, 2) [lat, lon], authoritative
        self._altitude: Optional[float] = None  # commanded footprint edge in metres
        self._heading_override: Optional[float] = None  # only for exact reporting

        self._episode: Optional[Any] = None
        self._episode_corners: Optional[np.ndarray] = None

        self._map_cache: "OrderedDict[str, np.ndarray]" = OrderedDict()
        self._closed = False

    # ------------------------------------------------------------------ #
    # scene / episode installation
    # ------------------------------------------------------------------ #
    def register_scene_path(self, scene_id: str, scene_path: str) -> None:
        """Register the map file of a logical scene id (``map_name``)."""
        scene_id = str(scene_id)
        self._scene_paths[scene_id] = str(scene_path)
        if self._scene_id == scene_id:
            self._scene_path = str(scene_path)

    def register_scene_meta(self, scene_id: str, meta: Mapping[str, Any]) -> None:
        """Register georeferencing (bbox + pixel ratio) for a scene.

        Optional convenience for standalone use; :meth:`set_episode` registers the
        episode's ``aux_info`` automatically.
        """
        scene_id = str(scene_id)
        self._scene_metas[scene_id] = {
            "gps_botm_left": [float(value) for value in meta["gps_botm_left"]],
            "gps_top_right": [float(value) for value in meta["gps_top_right"]],
            "lat_ratio": float(meta.get("lat_ratio", meta.get("lng_ratio"))),
            "lng_ratio": float(meta.get("lng_ratio", meta.get("lat_ratio"))),
            "map_name": str(meta.get("map_name", scene_id)),
        }

    def set_episode(self, episode: Any) -> None:
        """Install an episode and place the agent exactly on its first GT quad.

        The GT quad (``aux_info["gt_path_corners"][0]``) becomes the simulator
        state verbatim; ``start_position``/``start_rotation`` are only used as
        consistency checks/fallbacks.  No map file is opened here.
        """
        self._episode = episode
        scene_id = str(episode.scene_id)
        self._scene_id = scene_id

        scene_path = getattr(episode, "scene_path", None)
        if scene_path:
            self.register_scene_path(scene_id, scene_path)
        else:
            self._scene_paths.setdefault(scene_id, self._default_scene_path(scene_id))
        self._scene_path = self._scene_paths[scene_id]

        aux_info = getattr(episode, "aux_info", None) or {}
        self.register_scene_meta(scene_id, aux_info)

        gt_corners = aux_info.get("gt_path_corners")
        if not gt_corners:
            raise ValueError(
                f"episode {getattr(episode, 'episode_id', '?')!r} has no "
                "aux_info['gt_path_corners']; TrajNewSimulator needs the GT quad"
            )
        corners = np.array(gt_corners[0], dtype=np.float64, copy=True)
        if corners.shape != (4, 2):
            raise ValueError(f"gt_path_corners[0] must be (4, 2), got {corners.shape}")
        self._episode_corners = corners.copy()
        self._corners = corners
        self._altitude = self._initial_altitude(episode, corners)
        self._heading_override = None

    def _initial_altitude(self, episode: Any, corners: np.ndarray) -> float:
        """Prefer ``start_position[2]`` (== edge_m(gt0)), fall back to edge_m."""
        start_position = getattr(episode, "start_position", None)
        if start_position is not None and len(start_position) >= 3:
            altitude = float(start_position[2])
            if math.isfinite(altitude):
                return altitude
        return float(edge_m(corners))

    def set_corners(self, corners: Any, heading: Optional[float] = None) -> None:
        """Install an exact ``(4, 2)`` ``[lat, lon]`` quad as the current state.

        Args:
            corners: Four ``[lat, lon]`` corners in MeanflowVLN order; they become
                the state verbatim (used for teacher forcing / metric parity).
            heading: Optional heading in degrees to report from
                :meth:`get_agent_state`; derived from the quad when omitted.  Any
                subsequent successful motion clears the override.

        Raises:
            ValueError: on wrong shape, non-finite values, or a degenerate quad.
        """
        quad = np.array(corners, dtype=np.float64, copy=True)
        if quad.shape != (4, 2):
            raise ValueError(f"corners must have shape (4, 2), got {quad.shape}")
        if not np.isfinite(quad).all():
            raise ValueError("corners contain a non-finite value")
        if float(np.linalg.norm(quad[1] - quad[0])) <= 0.0:
            raise ValueError("degenerate quad: front edge has zero length")
        if float(edge_m(quad)) <= 0.0:
            raise ValueError("degenerate quad: zero edge length")
        self._corners = quad
        self._altitude = float(edge_m(quad))
        self._heading_override = None if heading is None else float(heading) % 360.0

    # ------------------------------------------------------------------ #
    # Simulator interface
    # ------------------------------------------------------------------ #
    def reset(self, scene_id: str) -> Dict[str, Any]:
        """Select a scene and restore its installed episode state.

        Returns an empty dict: observations are produced on demand by
        :meth:`get_observations` (SatNav's ``VLNTask`` asks for them after
        ``set_agent_state``).  ``reset`` never opens the ``.tif``.
        """
        scene_id = str(scene_id)
        self._scene_id = scene_id
        self._scene_paths.setdefault(scene_id, self._default_scene_path(scene_id))
        self._scene_path = self._scene_paths[scene_id]

        if self._episode is not None and str(self._episode.scene_id) == scene_id:
            self._corners = self._episode_corners.copy()
            self._altitude = self._initial_altitude(self._episode, self._corners)
            self._heading_override = None
            self.register_scene_meta(scene_id, self._episode.aux_info)
        return {}

    def set_agent_state(self, position: Sequence[float], rotation: float) -> None:
        """Place the agent at ``[lon, lat, altitude]`` with a compass heading.

        If the request matches the current state (within numerical tolerance) the
        exact quad is preserved -- this is what keeps ``VLNTask.reset``'s
        ``reset()`` + ``set_agent_state(episode.start_position, ...)`` sequence
        from replacing the annotation quad with a reconstructed square.
        Otherwise a square footprint of edge ``altitude`` metres is built.
        """
        values = [float(value) for value in position]
        if len(values) < 2:
            raise ValueError(f"position must be [lon, lat, altitude], got {position!r}")
        longitude, latitude = values[0], values[1]
        if not (math.isfinite(longitude) and math.isfinite(latitude)):
            raise ValueError(f"position has a non-finite value: {position!r}")
        if len(values) >= 3 and math.isfinite(values[2]):
            altitude = float(values[2])
        elif self._altitude is not None:
            altitude = float(self._altitude)
        else:
            altitude = float(self.min_altitude)
        rotation = float(rotation) % 360.0

        if self._matches_current_state(latitude, longitude, altitude, rotation):
            self._altitude = altitude
            self._heading_override = rotation
            return

        self._require_meta()
        self._corners = _square_corners(latitude, longitude, altitude, rotation)
        self._altitude = altitude
        self._heading_override = rotation

    def _matches_current_state(
        self, latitude: float, longitude: float, altitude: float, rotation: float
    ) -> bool:
        """True if the requested pose describes the current quad within tolerance."""
        if self._corners is None or self._altitude is None:
            return False
        centre = self._corners.mean(axis=0)
        if abs(float(centre[0]) - latitude) > _POSITION_TOL:
            return False
        if abs(float(centre[1]) - longitude) > _POSITION_TOL:
            return False
        if abs(float(self._altitude) - altitude) > _POSITION_TOL:
            return False
        delta = ((self._rotation() - rotation + 180.0) % 360.0) - 180.0
        return abs(delta) <= _HEADING_TOL

    def get_agent_state(self) -> AgentState:
        """Return ``AgentState(position=[lon, lat, altitude], rotation=heading)``."""
        self._require_state()
        centre = self._corners.mean(axis=0)
        return AgentState(
            position=[float(centre[1]), float(centre[0]), float(self._altitude)],
            rotation=float(self._rotation()),
        )

    def geodesic_distance(
        self,
        position_a: Sequence[float],
        position_b: Sequence[float],
    ) -> float:
        """Haversine distance in metres between ``[lon, lat, altitude]`` poses."""
        lon_a, lat_a = float(position_a[0]), float(position_a[1])
        lon_b, lat_b = float(position_b[0]), float(position_b[1])
        lat_a_rad, lon_a_rad = math.radians(lat_a), math.radians(lon_a)
        lat_b_rad, lon_b_rad = math.radians(lat_b), math.radians(lon_b)
        delta_lon = lon_b_rad - lon_a_rad
        delta_lat = lat_b_rad - lat_a_rad
        haversine = (
            math.sin(delta_lat / 2.0) ** 2
            + math.cos(lat_a_rad) * math.cos(lat_b_rad) * math.sin(delta_lon / 2.0) ** 2
        )
        central_angle = 2.0 * math.asin(math.sqrt(haversine))
        return 6371000.0 * central_angle

    def is_navigable(self, position: Sequence[float]) -> bool:
        """True if ``[lon, lat, altitude]`` lies inside the map bounding box."""
        if self._meta is None:
            return False
        bottom_left = self._meta["gps_botm_left"]
        top_right = self._meta["gps_top_right"]
        latitude, longitude = float(position[1]), float(position[0])
        return bool(
            bottom_left[0] <= latitude <= top_right[0]
            and bottom_left[1] <= longitude <= top_right[1]
        )

    # ------------------------------------------------------------------ #
    # stepping
    # ------------------------------------------------------------------ #
    def step(self, action: Union[int, str, Dict[str, Any], Sequence[float]]) -> Dict[str, Any]:
        """Apply one action and return the resulting observation dict.

        See the module docstring for the accepted action forms.  A rejected
        map-edge stage leaves the footprint unchanged (the step still returns a
        valid observation).
        """
        self._require_state()
        if isinstance(action, Mapping):
            self._step_mapping(dict(action))
        elif isinstance(action, (int, np.integer)) and not isinstance(action, bool):
            index = int(action)
            if index < 0 or index >= len(Action.ALL_ACTIONS):
                raise ValueError(f"action index {index} out of range [0, {len(Action.ALL_ACTIONS)})")
            self._step_discrete(Action.ALL_ACTIONS[index])
        elif isinstance(action, str):
            self._step_discrete(action)
        elif isinstance(action, (list, tuple, np.ndarray)):
            values = np.asarray(action, dtype=np.float64).reshape(-1)
            self._step_continuous(values)
        else:
            raise TypeError(f"unsupported action type: {type(action)!r}")
        return self.get_observations()

    def _step_discrete(self, action: str) -> None:
        """Apply a discrete action name."""
        name = str(action).strip()
        upper = _ACTION_ALIASES.get(name.upper(), name.upper())
        if upper == "STOP":
            return
        if upper in ("MOVE_FORWARD", "FORWARD"):
            self._apply_motion(0.0, self.forward_step_size / M_PER_DEG, self._altitude)
            return
        if upper in ("TURN_LEFT", "LEFT"):
            self._apply_motion(-self.turn_angle, 0.0, self._altitude)
            return
        if upper in ("TURN_RIGHT", "RIGHT"):
            self._apply_motion(self.turn_angle, 0.0, self._altitude)
            return
        if upper == ALTITUDE_UP:
            target = min(float(self._altitude) + self.altitude_step, self.max_altitude)
            self._apply_motion(0.0, 0.0, target)
            return
        if upper == ALTITUDE_DOWN:
            target = max(float(self._altitude) - self.altitude_step, self.min_altitude)
            self._apply_motion(0.0, 0.0, target)
            return
        if upper == FORWARD_LARGE:
            self._apply_motion(
                0.0, self.forward_step_size_large / M_PER_DEG, self._altitude
            )
            return
        if upper == ALTITUDE_UP_SMALL:
            target = min(float(self._altitude) + self.altitude_step_small, self.max_altitude)
            self._apply_motion(0.0, 0.0, target)
            return
        if upper == ALTITUDE_DOWN_SMALL:
            target = max(float(self._altitude) - self.altitude_step_small, self.min_altitude)
            self._apply_motion(0.0, 0.0, target)
            return
        raise ValueError(f"unknown discrete action {action!r}; expected one of {list(ALL_ACTIONS)}")

    def _step_mapping(self, action: Dict[str, Any]) -> None:
        """Dispatch a dict action (named continuous, stop flag, or wrapped discrete)."""
        if action.get("stop") is True:
            return
        if action.get("hold") is True:
            # Explicit no-op that does NOT set ``is_stop_called``: lets a policy
            # (or teacher forcing) install an exact state via ``set_corners`` and
            # advance one step without perturbing it.  Continuous actions cannot
            # do this because the reference encodes altitude in whole metres.
            return
        if "action" in action:
            self._step_discrete(str(action["action"]))
            return
        if not any(key in action for key in ("forward", "right", "altitude")):
            raise ValueError(
                f"dict action must contain 'forward'/'right'/'altitude', 'stop' or "
                f"'action', got keys {sorted(action)}"
            )
        forward = float(action.get("forward", 0.0) or 0.0)
        right = float(action.get("right", 0.0) or 0.0)
        raw_altitude = action.get("altitude", None)
        values: List[float] = [right, forward]  # MeanflowVLN order: (lateral, forward)
        if raw_altitude is not None:
            values.append(float(raw_altitude))
        self._step_continuous(values)

    def _step_continuous(self, values: Sequence[float]) -> None:
        """Decode and apply a MeanflowVLN continuous action vector."""
        angle, distance_deg, altitude = decode_continuous_action(
            values,
            edge_deg(self._corners),
            min_altitude=self.min_altitude,
            max_altitude=self.max_altitude,
        )
        if altitude is None:
            altitude = float(self._altitude)
        self._apply_motion(angle, distance_deg, altitude)

    def _apply_motion(self, angle: float, distance_deg: float, altitude: float) -> None:
        """Advance the footprint through zoom -> rotate -> move.

        ``distance_deg`` is the translation in *degrees* along the front-edge
        normal, exactly like ``MeanflowVLN.agent.move_view_corners``.
        """
        self._require_state()
        meta = self._require_meta()
        altitude = min(max(float(altitude), self.min_altitude), self.max_altitude)
        # Probe the zoom stage alone so the reported altitude follows the real
        # footprint: a bounds-rejected zoom leaves both corners and altitude frozen.
        zoomed, _ = move_view_corners(
            self._corners,
            0.0,
            0.0,
            altitude,
            meta["gps_botm_left"],
            meta["gps_top_right"],
            current_heading=float(self._rotation()),
        )
        zoom_accepted = not np.array_equal(zoomed, self._corners)
        moved, _new_heading = move_view_corners(
            self._corners,
            float(angle),
            float(distance_deg),
            altitude,
            meta["gps_botm_left"],
            meta["gps_top_right"],
            current_heading=float(self._rotation()),
        )
        changed = not np.array_equal(moved, self._corners)
        self._corners = np.array(moved, dtype=np.float64, copy=True)
        if zoom_accepted:
            self._altitude = altitude
        if changed:
            self._heading_override = None

    # ------------------------------------------------------------------ #
    # observations
    # ------------------------------------------------------------------ #
    def get_observations(self) -> Dict[str, Any]:
        """Render the current footprint as ``{"rgb": uint8 (H, W, 3) RGB}``."""
        self._require_state()
        meta = self._require_meta()
        scene_image = self._get_map(self._scene_id)
        rgb = render_corners(scene_image, self._corners, meta, self.view_size)
        return {"rgb": rgb}

    @property
    def sensor_suite(self) -> Dict[str, Dict[str, int]]:
        """Sensor description consumed by ``satnav.core.env.Env``."""
        return {"rgb": {"width": self.view_size[0], "height": self.view_size[1]}}

    @property
    def action_space(self) -> List[str]:
        """List of discrete action names (continuous actions are also accepted)."""
        return list(ALL_ACTIONS)

    # ------------------------------------------------------------------ #
    # public state helpers
    # ------------------------------------------------------------------ #
    def get_corners(self) -> np.ndarray:
        """Return a copy of the current ``(4, 2)`` ``[lat, lon]`` footprint."""
        self._require_state()
        return np.array(self._corners, dtype=np.float64, copy=True)

    @property
    def heading(self) -> float:
        """Current compass heading in degrees (derived from the quad)."""
        self._require_state()
        return float(self._rotation())

    @property
    def altitude(self) -> float:
        """Current commanded footprint edge length in metres."""
        self._require_state()
        return float(self._altitude)

    @property
    def scene_id(self) -> Optional[str]:
        """Currently selected logical scene id."""
        return self._scene_id

    @property
    def episode(self) -> Optional[Any]:
        """Episode installed by :meth:`set_episode`, if any."""
        return self._episode

    @property
    def cached_scene_ids(self) -> List[str]:
        """Scene ids currently held in the map cache, least-recently used first."""
        return list(self._map_cache.keys())

    def clear_cache(self) -> None:
        """Drop every cached map image (releasing the arrays)."""
        for scene_id in list(self._map_cache.keys()):
            del self._map_cache[scene_id]
        self._map_cache.clear()

    def close(self) -> None:
        """Release cached maps and mark the simulator closed."""
        self.clear_cache()
        self._closed = True

    # ------------------------------------------------------------------ #
    # internals
    # ------------------------------------------------------------------ #
    @property
    def _meta(self) -> Optional[Dict[str, Any]]:
        """Meta of the current scene, if known."""
        if self._scene_id is None:
            return None
        return self._scene_metas.get(self._scene_id)

    def _rotation(self) -> float:
        """Reported heading: an explicit override, else derived from the quad."""
        if self._heading_override is not None:
            return float(self._heading_override)
        return float(heading(self._corners))

    def _default_scene_path(self, scene_id: str) -> str:
        """``<scenes_dir>/<scene_id>.tif`` for a logical scene id."""
        scene_id = str(scene_id)
        if scene_id.lower().endswith(".tif") or os.sep in scene_id:
            return scene_id
        return os.path.join(self.scenes_dir, f"{scene_id}.tif")

    def _require_state(self) -> None:
        """Raise if no footprint is installed yet."""
        if self._closed:
            raise RuntimeError("TrajNewSimulator has been closed")
        if self._corners is None:
            raise RuntimeError(
                "no agent state: call set_episode(episode) (or set_corners / "
                "set_agent_state after registering scene meta) first"
            )

    def _require_meta(self) -> Dict[str, Any]:
        """Return the current scene meta or raise a helpful error."""
        meta = self._meta
        if meta is None:
            raise RuntimeError(
                f"no georeferencing meta for scene {self._scene_id!r}: call "
                "set_episode (or register_scene_meta) before moving/rendering"
            )
        return meta

    def _get_map(self, scene_id: Optional[str]) -> np.ndarray:
        """Load ``<scenes_dir>/<scene_id>.tif`` with an LRU cache, BGR uint8."""
        if self._closed:
            raise RuntimeError("TrajNewSimulator has been closed")
        if scene_id is None:
            raise RuntimeError("no scene selected: call reset(scene_id) or set_episode() first")
        scene_id = str(scene_id)

        cached = self._map_cache.get(scene_id)
        if cached is not None:
            self._map_cache.move_to_end(scene_id)
            return cached

        path = (
            self._scene_paths.get(scene_id)
            if scene_id != self._scene_id
            else (self._scene_path or self._scene_paths.get(scene_id))
        )
        if not path:
            path = self._default_scene_path(scene_id)
        image = cv2.imread(path, 1)
        if image is None:
            raise FileNotFoundError(f"could not read map image for scene {scene_id!r}: {path}")

        self._map_cache[scene_id] = image
        while len(self._map_cache) > self.map_cache_size:
            evicted_id, evicted = self._map_cache.popitem(last=False)
            del evicted  # release the (large) evicted image immediately
            del evicted_id
        return image

    def __repr__(self) -> str:
        return (
            f"TrajNewSimulator(scene_id={self._scene_id!r}, view_size={self.view_size}, "
            f"cached={len(self._map_cache)})"
        )
