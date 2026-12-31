#!/usr/bin/env python3
"""Geometry, observation rendering and success-IoU for the RemoteUAV ``traj_new`` task.

This module is a faithful port of the observation model of MeanflowVLN
(``MeanflowVLN/agent.py`` and ``MeanflowVLN/env_mapdataset.py``).  A footprint is
an ordered quad of four ``[lat, lon]`` corners laid out in MeanflowVLN's order::

    q0 = front-right, q1 = front-left, q2 = back-left, q3 = back-right

so that ``(q0 + q1) / 2`` is the front edge midpoint and :func:`heading` is the
direction of the quad's front edge.  The quad (not a scalar pose) is the
authoritative state: :func:`heading` and :func:`edge_m` are derived views of it.

Coordinate conventions
----------------------
* A geographic point is ``[lat, lon]`` in degrees (the annotation convention).
* A pose position is ``[lon, lat, altitude]`` (the SatNav convention).
* ``x`` is the map column (east), ``y`` the map row (south); the pixel origin is
  the map's south-west corner (``gps_botm_left``).
* ``heading`` is a compass bearing in degrees: 0 = north (increasing latitude),
  90 = east (increasing longitude), i.e. it increases clockwise.

Public API (stable, imported by other SatNav/trajnew modules)
------------------------------------------------------------
``M_PER_DEG``, ``get_direction``, ``heading``, ``edge_m``, ``edge_deg``,
``centre``, ``gps_to_img_coords``, ``render_corners``, ``render_corners_bgr``,
``move_view_corners``, ``decode_continuous_action``,
``compute_inscribed_circle_iou``, ``corners_inside_bounds``.
"""

from __future__ import annotations

import math
from typing import Any, Iterable, Mapping, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

#: Metres per degree used by MeanflowVLN for both latitude and longitude
#: (11.13 km/deg).  Kept as the exact expression from the reference code.
M_PER_DEG: float = 11.13 * 1e4

#: Default observation size ``(width, height)`` in pixels (MeanflowVLN default).
DEFAULT_VIEW_SIZE: Tuple[int, int] = (224, 224)

#: MeanflowVLN's altitude range in metres (``round(ratio * 640) + 10``).
MIN_ALTITUDE: float = 10.0
MAX_ALTITUDE: float = 650.0
ALTITUDE_SPAN: float = 640.0

_Point = Sequence[float]
_Quad = Sequence[_Point]

__all__ = [
    "M_PER_DEG",
    "DEFAULT_VIEW_SIZE",
    "MIN_ALTITUDE",
    "MAX_ALTITUDE",
    "get_direction",
    "heading",
    "edge_m",
    "edge_deg",
    "centre",
    "gps_to_img_coords",
    "render_corners",
    "render_corners_bgr",
    "move_view_corners",
    "decode_continuous_action",
    "compute_inscribed_circle_iou",
    "corners_inside_bounds",
]


# --------------------------------------------------------------------------- #
# basic conversions
# --------------------------------------------------------------------------- #
def _as_point(point: Any) -> np.ndarray:
    """Return ``point`` as a contiguous float64 array of length 2."""
    array = np.asarray(point, dtype=np.float64).reshape(-1)
    if array.size != 2:
        raise ValueError(f"expected a 2D point [lat, lon], got shape {np.shape(point)}")
    if not np.isfinite(array).all():
        raise ValueError(f"point contains a non-finite value: {point!r}")
    return array


def _as_quad(corners: Any) -> np.ndarray:
    """Return a validated ``(4, 2)`` float64 copy of ``corners``."""
    array = np.array(corners, dtype=np.float64, copy=True)
    if array.shape != (4, 2):
        raise ValueError(f"expected corners with shape (4, 2), got {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError("corners contain a non-finite value")
    return array


def centre(quad: Any) -> np.ndarray:
    """Return the quad centre ``[lat, lon]`` as a float64 array."""
    return _as_quad(quad).mean(axis=0)


def get_direction(start: _Point, end: _Point) -> float:
    """Compass bearing (degrees, 0 = north, clockwise) of ``end - start``.

    Faithful port of ``MeanflowVLN/agent.py::get_direction``::

        vec = end - start
        angle = degrees(atan2(vec[0], vec[1]))
        return (360 - angle + 90) % 360

    ``start`` and ``end`` are ``[lat, lon]`` points.
    """
    start_array = _as_point(start)
    end_array = _as_point(end)
    vector = end_array - start_array
    angle = math.degrees(math.atan2(float(vector[0]), float(vector[1])))
    return float((360.0 - angle + 90.0) % 360.0)


def heading(quad: Any) -> float:
    """Front-edge heading (degrees) of a footprint quad.

    Faithful port of ``MeanflowVLN/agent.py::get_view_area_corners``::

        get_direction(quad.mean(axis=0), (quad[0] + quad[1]) / 2)

    Because the annotation encodes the episode heading as ``int(round(heading))``
    this may differ from ``aux_info["heading"]`` by up to 0.5 degrees.
    """
    corners = _as_quad(quad)
    return get_direction(corners.mean(axis=0), (corners[0] + corners[1]) / 2.0)


def edge_deg(quad: Any) -> float:
    """Front-edge length of the quad in degrees (``|q1 - q0|``)."""
    corners = _as_quad(quad)
    return float(np.linalg.norm(corners[1] - corners[0]))


def edge_m(quad: Any) -> float:
    """Mean front/back edge length of the quad in metres.

    ``0.5 * (|q1 - q0| + |q2 - q3|) * M_PER_DEG`` as specified by CONTRACT.md §1.
    For the annotated (parallelogram) footprints both edges are equal.
    """
    corners = _as_quad(quad)
    front = float(np.linalg.norm(corners[1] - corners[0]))
    back = float(np.linalg.norm(corners[2] - corners[3]))
    return 0.5 * (front + back) * M_PER_DEG


def _meta_value(meta: Any, name: str, default: Any = None) -> Any:
    """Read ``name`` from a mapping-like or attribute-like meta container."""
    if meta is None:
        return default
    if isinstance(meta, Mapping):
        return meta.get(name, default)
    return getattr(meta, name, default)


def _meta_ratio(meta: Any) -> float:
    """Return the degrees-per-pixel ratio (``lat_ratio`` for both axes)."""
    ratio = _meta_value(meta, "lat_ratio")
    if ratio is None:
        # Fall back to lng_ratio only if lat_ratio is absent: the reference uses
        # the latitude ratio for *both* axes, which is what the annotations store
        # (lat_ratio == lng_ratio in every traj_new item).
        ratio = _meta_value(meta, "lng_ratio")
    if ratio is None:
        raise KeyError("meta must provide 'lat_ratio' (and normally 'lng_ratio')")
    ratio = float(ratio)
    if not math.isfinite(ratio) or ratio <= 0.0:
        raise ValueError(f"invalid lat_ratio: {ratio!r}")
    return ratio


def gps_to_img_coords(point: _Point, meta: Any) -> Tuple[int, int]:
    """Convert a ``[lat, lon]`` point to integer map pixel ``(x, y)``.

    Faithful port of ``MeanflowVLN/agent.py::gps_to_img_coords``::

        x = int(round((lon - gps_botm_left[1]) / lat_ratio))
        y = int(round((gps_top_right[0] - lat) / lat_ratio))

    ``meta`` is a mapping (or object) holding ``gps_botm_left``, ``gps_top_right``
    and ``lat_ratio`` -- normally ``episode.aux_info`` or the simulator's meta
    dict.  The pixel origin is the south-west (bottom-left) corner.
    """
    lat, lon = (float(value) for value in _as_point(point))
    bottom_left = _meta_value(meta, "gps_botm_left")
    top_right = _meta_value(meta, "gps_top_right")
    if bottom_left is None or top_right is None:
        raise KeyError("meta must provide 'gps_botm_left' and 'gps_top_right'")
    ratio = _meta_ratio(meta)
    x = int(round((lon - float(bottom_left[1])) / ratio))
    y = int(round((float(top_right[0]) - lat) / ratio))
    return x, y


def corners_inside_bounds(
    corners: Any,
    gps_botm_left: _Point,
    gps_top_right: _Point,
    strict: bool = True,
) -> bool:
    """Return True if every corner lies inside the map bounding box.

    ``strict=True`` reproduces MeanflowVLN's boundary test (strict inequalities,
    so a corner exactly on the map edge counts as outside).
    """
    quad = _as_quad(corners)
    bottom_left = _as_point(gps_botm_left)
    top_right = _as_point(gps_top_right)
    if strict:
        return bool(
            np.all(bottom_left[0] < quad[:, 0])
            and np.all(quad[:, 0] < top_right[0])
            and np.all(bottom_left[1] < quad[:, 1])
            and np.all(quad[:, 1] < top_right[1])
        )
    return bool(
        np.all(bottom_left[0] <= quad[:, 0])
        and np.all(quad[:, 0] <= top_right[0])
        and np.all(bottom_left[1] <= quad[:, 1])
        and np.all(quad[:, 1] <= top_right[1])
    )


# --------------------------------------------------------------------------- #
# observation rendering (MeanflowVLN env_mapdataset.SimulatorBatchMap._get_obs)
# --------------------------------------------------------------------------- #
def _view_wh(view_size: Union[int, Sequence[int]]) -> Tuple[int, int]:
    """Normalise ``view_size`` to ``(width, height)`` ints."""
    if isinstance(view_size, (int, np.integer)):
        size = (int(view_size), int(view_size))
    else:
        values = tuple(int(value) for value in view_size)
        if len(values) != 2:
            raise ValueError(f"view_size must be an int or (width, height), got {view_size!r}")
        size = (values[0], values[1])
    if size[0] <= 0 or size[1] <= 0:
        raise ValueError(f"invalid view_size: {view_size!r}")
    return size


def _warp_view(
    scene_image_bgr: np.ndarray,
    corners: Any,
    meta: Any,
    view_size: Union[int, Sequence[int]],
) -> np.ndarray:
    """Warp the footprint out of the map -- exact port of ``_get_obs`` step 1."""
    if scene_image_bgr is None:
        raise ValueError("scene_image_bgr is None (map image was not loaded)")
    width, height = _view_wh(view_size)
    dst = np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
        dtype="float32",
    )
    quad = _as_quad(corners)
    src = np.array([gps_to_img_coords(point, meta) for point in quad], dtype="float32")
    matrix = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(scene_image_bgr, matrix, (width, height))


def render_corners_bgr(
    scene_image_bgr: np.ndarray,
    corners: Any,
    meta: Any,
    view_size: Union[int, Sequence[int]] = DEFAULT_VIEW_SIZE,
) -> np.ndarray:
    """Render a footprint as a ``(H, W, 3)`` uint8 **BGR** image."""
    return _warp_view(scene_image_bgr, corners, meta, view_size)


def render_corners(
    scene_image_bgr: np.ndarray,
    corners: Any,
    meta: Any,
    view_size: Union[int, Sequence[int]] = DEFAULT_VIEW_SIZE,
) -> np.ndarray:
    """Render a footprint as a ``(H, W, 3)`` uint8 **RGB** observation.

    Args:
        scene_image_bgr: Native-resolution map as returned by
            ``cv2.imread(path, 1)`` (BGR, no resizing).
        corners: ``(4, 2)`` footprint of ``[lat, lon]`` corners in MeanflowVLN
            order (front-right, front-left, back-left, back-right).
        meta: Mapping/object with ``gps_botm_left``, ``gps_top_right`` and
            ``lat_ratio`` (e.g. ``episode.aux_info``).
        view_size: Observation ``(width, height)`` or a single int.

    Returns:
        ``uint8`` array of shape ``(height, width, 3)`` in RGB channel order.
    """
    view = _warp_view(scene_image_bgr, corners, meta, view_size)
    return cv2.cvtColor(view, cv2.COLOR_BGR2RGB)


# --------------------------------------------------------------------------- #
# footprint motion (MeanflowVLN agent.move_view_corners)
# --------------------------------------------------------------------------- #
def _move_view_corner_forward(corners: np.ndarray, change: float) -> np.ndarray:
    """Translate the quad ``change`` degrees along its front-edge normal."""
    new_corners = np.zeros((4, 2))
    norm_30 = np.linalg.norm(corners[3] - corners[0])
    norm_21 = np.linalg.norm(corners[2] - corners[1])
    new_corners[0] = corners[0] + (corners[0] - corners[3]) / norm_30 * change
    new_corners[1] = corners[1] + (corners[1] - corners[2]) / norm_21 * change
    new_corners[2] = corners[2] + (corners[1] - corners[2]) / norm_21 * change
    new_corners[3] = corners[3] + (corners[0] - corners[3]) / norm_30 * change
    return new_corners


def _rotation_anticlock(theta: float, point: np.ndarray) -> np.ndarray:
    """Rotate ``point`` counter-clockwise by ``theta`` degrees (reference matrix)."""
    radians = np.radians(theta)
    rotation_matrix = np.array(
        [[np.cos(radians), np.sin(radians)], [-np.sin(radians), np.cos(radians)]]
    )
    return np.dot(rotation_matrix, point)


def _change_corner(corners: np.ndarray, change: float) -> np.ndarray:
    """Grow the quad by ``change`` degrees along both edges at every corner."""
    new_corners = np.zeros((4, 2))
    norm_10 = np.linalg.norm(corners[1] - corners[0])
    norm_21 = np.linalg.norm(corners[2] - corners[1])
    norm_32 = np.linalg.norm(corners[2] - corners[3])
    norm_30 = np.linalg.norm(corners[3] - corners[0])

    new_corners[0] = corners[0] + (corners[0] - corners[1]) / norm_10 * change
    new_corners[0] += (corners[0] - corners[3]) / norm_30 * change

    new_corners[1] = corners[1] + (corners[1] - corners[0]) / norm_10 * change
    new_corners[1] += (corners[1] - corners[2]) / norm_21 * change

    new_corners[2] = corners[2] + (corners[2] - corners[3]) / norm_32 * change
    new_corners[2] += (corners[2] - corners[1]) / norm_21 * change

    new_corners[3] = corners[3] + (corners[3] - corners[2]) / norm_32 * change
    new_corners[3] += (corners[3] - corners[0]) / norm_30 * change
    return new_corners


def move_view_corners(
    corners: Any,
    angle: float,
    distance_deg: float,
    altitude_m: float,
    gps_botm_left: _Point,
    gps_top_right: _Point,
    current_heading: Optional[float] = None,
) -> Tuple[np.ndarray, float]:
    """Apply zoom -> rotate -> move to a footprint, rejecting map-edge exits.

    Faithful port of ``MeanflowVLN/agent.py::move_view_corners``.

    Args:
        corners: ``(4, 2)`` footprint of ``[lat, lon]`` corners (front-right,
            front-left, back-left, back-right).
        angle: Clockwise rotation in degrees (heading delta).
        distance_deg: Forward translation in degrees along the front-edge normal.
        altitude_m: Desired footprint edge length in metres (zoom target).
        gps_botm_left: Map south-west ``[lat, lon]`` corner.
        gps_top_right: Map north-east ``[lat, lon]`` corner.
        current_heading: Optional heading the caller believes the quad has.  If
            it disagrees with the quad-derived heading by more than 2 degrees the
            reference implementation adds it to ``angle`` as a correction; the
            comparison here is circular so 359.9 deg vs 0.1 deg does not misfire.

    Returns:
        ``(new_corners, new_heading)``.  A stage whose result would leave the map
        bounding box (strict comparison) is rejected: the corners are returned as
        they were before that stage and no later stage is applied.  Heading
        bookkeeping mirrors the reference asymmetries: zoom rejection returns the
        old heading, rotation rejection keeps the *zoomed* corners but also the
        old heading, move rejection returns the *rotated* corners and
        ``(heading_before + angle) % 360``.

    Notes:
        A zero-``angle``/zero-``distance_deg`` call with
        ``altitude_m == edge_m(corners)`` returns a bit-identical quad, which lets
        discrete MOVE_FORWARD/TURN steps reuse one code path.
    """
    quad = _as_quad(corners)
    bottom_left = _as_point(gps_botm_left)
    top_right = _as_point(gps_top_right)
    angle = float(angle)
    distance_deg = float(distance_deg)
    altitude_m = float(altitude_m)

    def inside(candidate: np.ndarray) -> bool:
        return corners_inside_bounds(candidate, bottom_left, top_right, strict=True)

    current_direction = round(get_direction(quad.mean(axis=0), (quad[0] + quad[1]) / 2.0)) % 360
    if current_heading is not None:
        delta = ((float(current_heading) - float(current_direction) + 180.0) % 360.0) - 180.0
        if abs(delta) > 2.0:
            angle = angle + float(current_heading)

    # Zoom: both the measured edge and the delta keep the reference op order
    # (CONTRACT.md §3) so altitude == edge_m yields delta == 0.0 exactly.
    current_edge_m = float(np.linalg.norm(quad[1] - quad[0])) * M_PER_DEG
    step_change = 0.5 * (altitude_m - current_edge_m) / 11.13 / 1e4
    zoomed = _change_corner(quad, step_change)
    if not inside(zoomed):
        return np.array(quad), current_direction
    quad = zoomed

    # Rotate about the centroid.
    mean_coords = np.mean(quad, axis=0)
    centered = quad - mean_coords
    rotated = mean_coords + np.array([_rotation_anticlock(-angle, corner) for corner in centered])
    if not inside(rotated):
        # Reference asymmetry (agent.py:306): the zoomed quad is kept, but the
        # heading is NOT advanced because the rotation never happened.
        return np.array(quad), current_direction
    quad = rotated

    # Move forward along the front-edge normal.
    moved = _move_view_corner_forward(quad, distance_deg)
    if inside(moved):
        return moved, (current_direction + angle) % 360
    return np.array(quad), (current_direction + angle) % 360


# --------------------------------------------------------------------------- #
# continuous action decoding (MeanflowVLN agent.py:914-927)
# --------------------------------------------------------------------------- #
def decode_continuous_action(
    values: Sequence[float],
    edge_deg_now: float,
    min_altitude: float = MIN_ALTITUDE,
    max_altitude: float = MAX_ALTITUDE,
) -> Tuple[float, float, Optional[float]]:
    """Decode a MeanflowVLN continuous action into ``(angle, distance_deg, altitude)``.

    The reference formula is::

        a_direction = ((atan2(a[0], a[1]) / pi) + 2) / 2 % 1
        angle_deg    = round(a_direction * 360)          # == degrees(atan2(a[0], a[1])) % 360
        distance_deg = norm(a) * (|c0 - c1| / 2)
        altitude_m   = round(a[2] * 640) + 10

    Mathematically the first two components are ``(lateral, forward)``: ``(0, 1)``
    means "keep heading", ``(1, 0)`` means "+90 deg" (turn right), ``(-1, 0)``
    means 270 deg.  Callers using the named dict form should build
    ``values = [right, forward, altitude]``; callers replaying a MeanflowVLN
    network output should pass the raw two/three-vector unchanged.

    ``altitude`` is ``None`` when no third component is supplied (or it is NaN),
    meaning "keep the current altitude".
    """
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    if array.size < 2:
        raise ValueError(f"continuous action needs at least 2 values, got {array.size}")
    lateral, forward = float(array[0]), float(array[1])
    direction = ((math.atan2(lateral, forward) / math.pi) + 2.0) / 2.0 % 1.0
    angle_deg = float(round(direction * 360.0))
    distance_deg = float(math.hypot(lateral, forward) * (float(edge_deg_now) / 2.0))

    altitude_m: Optional[float] = None
    if array.size >= 3 and np.isfinite(array[2]):
        altitude_m = float(round(float(array[2]) * ALTITUDE_SPAN)) + MIN_ALTITUDE
        altitude_m = min(max(altitude_m, float(min_altitude)), float(max_altitude))
    return angle_deg, distance_deg, altitude_m


# --------------------------------------------------------------------------- #
# success metric (MeanflowVLN utils/compute_iou.py)
# --------------------------------------------------------------------------- #
def compute_inscribed_circle_iou(quad_a: Any, quad_b: Any) -> float:
    """IoU of the two quads' maximum inscribed circles (MeanflowVLN definition).

    Faithful port of ``MeanflowVLN/utils/compute_iou.py::compute_inscribed_circle_iou``:

    1. take the convex hull of each quad,
    2. place a circle at the polygon centroid with radius = distance from the
       centroid to the nearest boundary point (this is the *centroid-centred*
       inscribed circle, not the true Chebyshev circle),
    3. return ``intersection.area / union.area`` (``0.0`` when the union is empty).

    Invalid or degenerate input returns ``0.0`` instead of raising, matching the
    reference intent (the reference catches ``shapely.geos.TopologicalError``,
    which no longer exists in shapely >= 2, so the broad catch also keeps the
    evaluation loop alive).

    Args:
        quad_a, quad_b: ``(4, 2)`` polygons, in any vertex order.

    Returns:
        IoU in ``[0, 1]``; ``1.0`` for identical quads, ``0.0`` for disjoint ones.
    """
    try:
        from shapely.geometry import Polygon
        from shapely.ops import nearest_points

        polygon_a = Polygon(np.asarray(quad_a, dtype=np.float64)).convex_hull
        polygon_b = Polygon(np.asarray(quad_b, dtype=np.float64)).convex_hull
        if not polygon_a.is_valid or not polygon_b.is_valid:
            return 0.0

        def largest_inscribed_circle(polygon):
            centroid = polygon.centroid
            nearest_point = nearest_points(centroid, polygon.boundary)[1]
            radius = centroid.distance(nearest_point)
            return centroid.buffer(radius)

        circle_a = largest_inscribed_circle(polygon_a)
        circle_b = largest_inscribed_circle(polygon_b)
        intersection = circle_a.intersection(circle_b).area
        union = circle_a.union(circle_b).area
        if union <= 0.0:
            return 0.0
        return float(intersection / union)
    except Exception:  # pragma: no cover - defensive, mirrors the reference
        return 0.0
