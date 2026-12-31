"""Egocentric orthophoto crops for the RemoteUAV dataset (HETT adaptation).

Public API
----------
load_tif(map_name)                            -> (H, W, 3) uint8 RGB, LRU-cached (6)
crop_view(map_name, pose, shape=(224, 224))   -> (224, 224, 3) uint8 RGB heading-up crop
crop_patch_debug(map_name, pose, shape=(224,224)) -> dict describing src/dst pixels, bbox
self_test_orientation()                       -> dict proving the crop is not mirrored

`pose` is anything with .x, .y, .z, .yaw (e.g. HETT's `multiagent.space.Pose4D`) or a
plain (x, y, z, yaw) sequence. x/y/z are metres in geom's world frame (y points SOUTH,
i.e. towards larger rows), yaw is radians with 0 = east (+col).

Footprint (HETT `space.view_area_corners` order, ground level 0):
    f = (cos yaw, sin yaw);  l = (-sin yaw, cos yaw);  h = pose.z - ground_level
    c0 = center + h*(f + l)   c1 = center + h*(f - l)
    c2 = center + h*(-f - l)  c3 = center + h*(-f + l)
i.e. footprint side = 2 * pose.z metres, exactly like HETT's CityNav view area.

MIRRORING NOTE (important, see HETT_LITERAL_DST below)
------------------------------------------------------
HETT's cropclient maps those four corners to (0,0), (w-1,0), (w-1,h-1), (0,h-1) and its
world frame is y-UP.  RemoteUAV's world frame is y-DOWN (y == row direction), which is
left-handed w.r.t. HETT's.  Applying the literal dst order in a y-down frame makes
cv2.getPerspectiveTransform return a *reflecting* homography, so every crop comes out
mirrored (the map looks locally plausible but is flipped, which silently corrupts
learning).  With HETT_LITERAL_DST = False (default) the dst columns are swapped, which
keeps a proper rotation: heading = up, ego-left = image left, ego-right = image right.
Run self_test_orientation() to see the proof; set HETT_LITERAL_DST = True only to
reproduce HETT's literal (mirrored in this frame) behaviour.
"""
from __future__ import annotations

import functools
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

try:  # normal package import
    from . import geom
except ImportError:  # direct script execution (python crop.py)
    import os as _os
    import sys as _sys

    _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))
    from multiagent.remoteuav import geom

# map the 4 footprint corners (HETT order) to the crop's corners.
# False = non-mirrored (correct for geom's y-down frame); True = literal HETT dst order.
HETT_LITERAL_DST = False

# patch slicing for speed: never warp the whole 4983x3180 tif
MARGIN_PX = 32
MARGIN_FRAC = 0.10

DEFAULT_SHAPE = (224, 224)  # (rows, cols), like HETT's crop_image(shape=...)


# --------------------------------------------------------------------------------------
# image cache
# --------------------------------------------------------------------------------------
@functools.lru_cache(maxsize=6)
def load_tif(map_name: str) -> np.ndarray:
    """Load one orthophoto as an RGB uint8 array, cached (LRU, max 6 maps)."""
    path = geom.tif_path(str(map_name))
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"cannot read orthophoto {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def clear_cache() -> None:
    load_tif.cache_clear()


# --------------------------------------------------------------------------------------
# pose / footprint helpers
# --------------------------------------------------------------------------------------
def unpack_pose(pose) -> Tuple[float, float, float, float]:
    """Accept Pose4D/NamedTuple/sequence -> (x, y, z, yaw) floats."""
    if all(hasattr(pose, k) for k in ("x", "y", "z", "yaw")):
        return float(pose.x), float(pose.y), float(pose.z), float(pose.yaw)
    x, y, z, yaw = pose
    return float(x), float(y), float(z), float(yaw)


def footprint_corners_world(pose, ground_level: float = 0.0) -> np.ndarray:
    """(4, 2) metres: HETT `view_area_corners` [front+left, front-left, -front-left, -front+left]."""
    x, y, z, yaw = unpack_pose(pose)
    cos, sin = np.cos(yaw), np.sin(yaw)
    front = np.array([cos, sin], dtype=np.float64)
    left = np.array([-sin, cos], dtype=np.float64)
    center = np.array([x, y], dtype=np.float64)
    h = max(z - ground_level, 1e-3)
    return np.stack([
        center + h * (front + left),
        center + h * (front - left),
        center + h * (-front - left),
        center + h * (-front + left),
    ])


def dst_corners(shape: Tuple[int, int]) -> np.ndarray:
    """(4, 2) destination (col, row) pixels in the output crop."""
    rows, cols = int(shape[0]), int(shape[1])
    if HETT_LITERAL_DST:
        dst = [(0, 0), (cols - 1, 0), (cols - 1, rows - 1), (0, rows - 1)]
    else:  # columns swapped -> proper rotation in geom's y-down world frame
        dst = [(cols - 1, 0), (0, 0), (0, rows - 1), (cols - 1, rows - 1)]
    return np.array(dst, dtype=np.float32)


def _slice_bounds(src_px: np.ndarray, width: int, height: int) -> Tuple[int, int, int, int]:
    """Integer patch bbox (c0, r0, c1, r1) inclusive, with margin, clamped to the image."""
    cols, rows = src_px[:, 0], src_px[:, 1]
    span = max(float(cols.max() - cols.min()), float(rows.max() - rows.min()))
    margin = int(max(MARGIN_PX, MARGIN_FRAC * span))
    c0 = int(np.clip(np.floor(cols.min()) - margin, 0, width - 1))
    c1 = int(np.clip(np.ceil(cols.max()) + margin, 0, width - 1))
    r0 = int(np.clip(np.floor(rows.min()) - margin, 0, height - 1))
    r1 = int(np.clip(np.ceil(rows.max()) + margin, 0, height - 1))
    if c1 <= c0:
        c1 = min(c0 + 1, width - 1)
    if r1 <= r0:
        r1 = min(r0 + 1, height - 1)
    return c0, r0, c1, r1


def _warp_from_image(image: np.ndarray, info: "geom.MapInfo", pose, shape: Tuple[int, int],
                     ground_level: float = 0.0) -> Tuple[np.ndarray, dict]:
    """Core warp used by crop_view (separated so it can be unit-tested on synthetic images)."""
    rows, cols = int(shape[0]), int(shape[1])
    height, width = image.shape[:2]

    corners_xy = footprint_corners_world(pose, ground_level)
    src_px = np.array([geom.world_to_pixel(cx, cy, info) for cx, cy in corners_xy], dtype=np.float64)

    c0, r0, c1, r1 = _slice_bounds(src_px, width, height)
    patch = image[r0:r1 + 1, c0:c1 + 1]
    src_local = (src_px - np.array([c0, r0], dtype=np.float64)).astype(np.float32)
    dst = dst_corners((rows, cols))

    transform = cv2.getPerspectiveTransform(src_local, dst)
    out = cv2.warpPerspective(patch, transform, (cols, rows),
                              flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    dbg = {
        "src_px": src_px,
        "src_local": src_local,
        "dst_px": dst,
        "patch_bbox_c0r0c1r1": (c0, r0, c1, r1),
        "patch_shape": tuple(int(v) for v in patch.shape[:2]),
        "image_shape": (int(height), int(width)),
        "out_shape": tuple(int(v) for v in out.shape),
        "homography": transform,
    }
    return out, dbg


# --------------------------------------------------------------------------------------
# public api
# --------------------------------------------------------------------------------------
def crop_view(map_name: str, pose, shape: Tuple[int, int] = DEFAULT_SHAPE,
              ground_level: float = 0.0) -> np.ndarray:
    """Heading-up RGB crop of the footprint `center=(x, y), half_side=z-ground_level`."""
    image = load_tif(str(map_name))
    info = geom.map_info(str(map_name))
    out, _ = _warp_from_image(image, info, pose, shape, ground_level)
    return out


def crop_patch_debug(map_name: str, pose, shape: Tuple[int, int] = DEFAULT_SHAPE,
                     ground_level: float = 0.0) -> Dict:
    """Debug info for one crop: footprint size (m / px), src & dst pixels, patch bbox."""
    image = load_tif(str(map_name))
    info = geom.map_info(str(map_name))
    out, dbg = _warp_from_image(image, info, pose, shape, ground_level)
    x, y, z, yaw = unpack_pose(pose)
    h = max(z - ground_level, 1e-3)
    src_px = dbg["src_px"]
    side_px = float(np.mean([np.linalg.norm(src_px[i] - src_px[(i + 1) % 4]) for i in range(4)]))
    dbg.update({
        "map_name": str(map_name),
        "pose_xyzyaw": (x, y, z, yaw),
        "ground_level": float(ground_level),
        "half_side_m": h,
        "footprint_side_m": 2.0 * h,
        "footprint_side_px_mean": side_px,
        "mpp": (info.mpp_x, info.mpp_y),
        "image_shape": (int(image.shape[0]), int(image.shape[1])),
        "crop_shape": tuple(int(v) for v in out.shape),
        "tif_pixel_per_crop_pixel": side_px / float(shape[1]),
        "outside_tif": bool(src_px[:, 0].min() < 0 or src_px[:, 1].min() < 0
                            or src_px[:, 0].max() > image.shape[1] - 1
                            or src_px[:, 1].max() > image.shape[0] - 1),
    })
    return dbg


def crop_gt_step(map_name: str, ann: Dict, step: int, shape: Tuple[int, int] = DEFAULT_SHAPE,
                 heading: str = "to_next") -> np.ndarray:
    """Convenience: crop the gt footprint of `step` (heading from the centre-to-centre motion)."""
    info = geom.map_info(str(map_name))
    centers = geom.gt_centers_world(ann, info)
    half = geom.footprint_half_side_m(geom.gt_path_world(ann, info))
    i = int(step)
    if heading == "to_next":
        j = min(i + 1, len(centers) - 1)
    else:
        j = max(i - 1, 0)
    if j == i:
        yaw = 0.0
    else:
        yaw = geom.yaw_from_delta(*(centers[j] - centers[i]))
    pose = (centers[i][0], centers[i][1], half[i], yaw)
    return crop_view(map_name, pose, shape)


# --------------------------------------------------------------------------------------
# orientation self-test (proves the crop is not mirrored)
# --------------------------------------------------------------------------------------
def self_test_orientation(shape: Tuple[int, int] = DEFAULT_SHAPE) -> Dict:
    """Synthetic-image test: heading east, marker ahead must be UP, ego-right marker RIGHT.

    The synthetic map is 400x400 px at 1 m/px with markers at
        ahead  = centre + 30 m * f      (should land in the TOP half of the crop)
        ego_r  = centre + 30 m * (+y)   (+y is SOUTH, ego-right when heading east -> RIGHT)
        behind = centre - 30 m * f      (should land in the BOTTOM half)
    """
    size_px = 400
    mpp = 1.0
    ratio = mpp / geom.METERS_PER_DEG
    info = geom.MapInfo(map_name="__synthetic__", botm_lat=0.0, botm_lng=0.0,
                        top_lat=size_px * ratio, top_lng=size_px * ratio,
                        lng_ratio=ratio, lat_ratio=ratio)

    image = np.zeros((size_px, size_px, 3), dtype=np.uint8)
    cx_w, cy_w = 200.0, 200.0  # world metres == pixel centre
    markers = {
        "ahead": ((cx_w + 30.0, cy_w), (255, 0, 0)),      # red
        "ego_right": ((cx_w, cy_w + 30.0), (0, 255, 0)),  # green
        "behind": ((cx_w - 30.0, cy_w), (0, 0, 255)),     # blue
    }
    for (mx, my), color in markers.values():
        c, r = geom.world_to_pixel(mx, my, info)
        c, r = int(round(c)), int(round(r))
        image[r - 2:r + 3, c - 2:c + 3] = color

    pose = (cx_w, cy_w, 40.0, 0.0)  # z=40 -> 80 m footprint; yaw=0 -> heading east (+col)
    out, dbg = _warp_from_image(image, info, pose, shape)
    rows, cols = out.shape[:2]

    found = {}
    for name, (_, color) in markers.items():
        mask = np.all(out.astype(np.int16) == np.array(color, dtype=np.int16), axis=-1)
        if not mask.any():
            found[name] = None
            continue
        rr, cc = np.nonzero(mask)
        found[name] = (float(cc.mean()), float(rr.mean()))  # (col, row)

    def _side(coord, ref, want):
        """want='up'/'down' for rows (row grows downwards), 'left'/'right' for cols."""
        if coord is None:
            return "missing"
        got = (("down" if coord > ref else "up") if want in ("up", "down")
               else ("right" if coord > ref else "left"))
        return got

    src_px = dbg["src_px"]
    res = {
        "crop_shape": (int(rows), int(cols)),
        "footprint_side_px": float(np.mean(
            [np.linalg.norm(src_px[i] - src_px[(i + 1) % 4]) for i in range(4)])),
        "centres_colrow": found,
        "ahead_is": _side(found["ahead"][1] if found["ahead"] else None, rows / 2, "up"),
        "ego_right_is": _side(found["ego_right"][0] if found["ego_right"] else None, cols / 2, "right"),
        "behind_is": _side(found["behind"][1] if found["behind"] else None, rows / 2, "down"),
    }
    res["forward_up"] = res["ahead_is"] == "up"
    res["ego_right_right"] = res["ego_right_is"] == "right"
    res["not_mirrored"] = bool(res["forward_up"] and res["ego_right_right"]
                               and res["behind_is"] == "down")
    return res


__all__ = [
    "load_tif", "clear_cache", "crop_view", "crop_patch_debug", "crop_gt_step",
    "footprint_corners_world", "dst_corners", "unpack_pose", "self_test_orientation",
    "HETT_LITERAL_DST", "MARGIN_PX", "MARGIN_FRAC", "DEFAULT_SHAPE",
]
