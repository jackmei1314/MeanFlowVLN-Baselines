"""Geospatial geometry for the RemoteUAV dataset (HETT adaptation).

Coordinate contract (mirrors MeanflowVLN, no cos-latitude correction):
    annotation gps arrays are [lat, lng]
    METERS_PER_DEG = 111300.0 for BOTH axes  (MeanflowVLN: 11.13e4)

    world metres  (x grows east / to the right, y grows SOUTH / towards larger rows):
        x = (lng - botm_left_lng) * METERS_PER_DEG
        y = (top_right_lat - lat) * METERS_PER_DEG
        width_m  = (top_right_lng - botm_left_lng) * METERS_PER_DEG
        height_m = (top_right_lat - botm_left_lat) * METERS_PER_DEG

    pixel (col, row) floats, origin at the tif's top-left corner:
        col = x / (lng_ratio * METERS_PER_DEG) = (lng - botm_left_lng) / lng_ratio
        row = y / (lat_ratio * METERS_PER_DEG) = (top_right_lat - lat) / lat_ratio

Verified on the real data: for every annotated map
    (top_right_lng - botm_left_lng) / lng_ratio == tif width   (exactly)
    (top_right_lat - botm_left_lat) / lat_ratio == tif height  (exactly)
so no transpose / no negative scale is needed: col <-> lng, row <-> (top_lat - lat).

NOTE the world y axis points *down* (towards increasing rows), i.e. this frame is
left-handed w.r.t. HETT's y-up map frame.  Yaw in this frame is therefore
    yaw = atan2(dy_world, dx_world)   with dy_world = -(lat2 - lat1) * METERS_PER_DEG
i.e. yaw = 0 points EAST (+col) and yaw grows towards SOUTH (+row / clockwise on screen).
See multiagent/remoteuav/crop.py for how this is reconciled with HETT's
front/left footprint convention.

Typical use:
    from multiagent.remoteuav import geom
    info = geom.map_info("2011")
    xy   = geom.gps_to_world(gps, info)            # metres
    col, row = geom.world_to_pixel(*xy, info=info) # tif pixels
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

# --------------------------------------------------------------------------------------
# paths / constants
# --------------------------------------------------------------------------------------
ANNO_DIR = "/home/my123/Documents/RemoteUAV/datasets/annotations/traj_new"
IMAGE_DIR = "/home/my123/Documents/RemoteUAV/datasets/train_images"

METERS_PER_DEG = 111300.0

CANVAS_SIZE = 240  # square egocentric canvas used by the trajectory / map modules

# annotation split name -> file in ANNO_DIR
SPLIT_FILES: Dict[str, str] = {
    "train": "train_data.json",
    "val_seen": "val_seen_data.json",
    "val_unseen": "val_unseen_data.json",
    "t_unseen": "t_unseen_data.json",
    # aliases
    "test_unseen": "t_unseen_data.json",
    "test": "t_unseen_data.json",
}
ALL_SPLITS = ("train", "val_seen", "val_unseen", "t_unseen")

# order used when lazily looking a map's map_info up (cheap files first)
_INDEX_SPLIT_ORDER = ("val_seen", "val_unseen", "t_unseen", "train")


# --------------------------------------------------------------------------------------
# map info
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class MapInfo:
    """Everything needed to convert between gps, metres and tif pixels for one map."""

    map_name: str
    botm_lat: float
    botm_lng: float
    top_lat: float
    top_lng: float
    lng_ratio: float  # degrees per pixel, x axis
    lat_ratio: float  # degrees per pixel, y axis

    # ---- metres ----
    @property
    def width_m(self) -> float:
        return (self.top_lng - self.botm_lng) * METERS_PER_DEG

    @property
    def height_m(self) -> float:
        return (self.top_lat - self.botm_lat) * METERS_PER_DEG

    @property
    def mpp_x(self) -> float:
        """metres per pixel along x (== lng_ratio * METERS_PER_DEG)."""
        return self.lng_ratio * METERS_PER_DEG

    @property
    def mpp_y(self) -> float:
        """metres per pixel along y (== lat_ratio * METERS_PER_DEG)."""
        return self.lat_ratio * METERS_PER_DEG

    # ---- pixels ----
    @property
    def width_px(self) -> float:
        return (self.top_lng - self.botm_lng) / self.lng_ratio

    @property
    def height_px(self) -> float:
        return (self.top_lat - self.botm_lat) / self.lat_ratio

    # ---- CANVAS_SIZE x CANVAS_SIZE canvas convention (see task spec) ----
    @property
    def max_dim_m(self) -> float:
        return max(self.width_m, self.height_m)

    @property
    def pixels_per_meter(self) -> float:
        return CANVAS_SIZE / self.max_dim_m

    def canvas_bounds(self) -> Tuple[float, float, float, float]:
        """(xmin, ymin, xmax, ymax) in metres of the square 240x240 canvas."""
        m = self.max_dim_m
        return (0.0, 0.0, m, m)


@lru_cache(maxsize=1024)
def _split_path(split: str) -> str:
    fn = SPLIT_FILES.get(split, split)
    if not fn.endswith(".json"):
        fn = fn + ".json"
    if not os.path.isabs(fn):
        fn = os.path.join(ANNO_DIR, fn)
    if not os.path.isfile(fn):
        raise FileNotFoundError(
            f"unknown split {split!r}: {fn} does not exist (known: {sorted(SPLIT_FILES)})"
        )
    return fn


@lru_cache(maxsize=8)
def load_split(split: str) -> List[dict]:
    """Load one annotation split as a list of dicts (train/val_seen/val_unseen/t_unseen)."""
    with open(_split_path(split), "r") as f:
        return json.load(f)


# lazily filled: map_name -> MapInfo
_MAP_INDEX: Dict[str, MapInfo] = {}


def _map_info_from_ann(ann: Mapping) -> MapInfo:
    botm = [float(v) for v in ann["gps_botm_left"]]     # [lat, lng]
    top = [float(v) for v in ann["gps_top_right"]]      # [lat, lng]
    lat_ratio = float(ann["lat_ratio"])
    lng_ratio = float(ann["lng_ratio"])
    if lat_ratio == lng_ratio:
        pass  # isotropic, the usual case (no cos correction anywhere)
    return MapInfo(
        map_name=str(ann["map_name"]),
        botm_lat=botm[0],
        botm_lng=botm[1],
        top_lat=top[0],
        top_lng=top[1],
        lng_ratio=lng_ratio,
        lat_ratio=lat_ratio,
    )


def build_map_index(splits: Sequence[str] = _INDEX_SPLIT_ORDER, force: bool = False) -> Dict[str, MapInfo]:
    """Scan annotation splits and cache map_name -> MapInfo."""
    if force:
        _MAP_INDEX.clear()
    for split in splits:
        for ann in load_split(split):
            name = str(ann["map_name"])
            if name not in _MAP_INDEX:
                _MAP_INDEX[name] = _map_info_from_ann(ann)
    return _MAP_INDEX


def map_info(map_name: str, split: Optional[str] = None, force: bool = False) -> MapInfo:
    """Return the MapInfo of one map (lazily indexed from the annotations)."""
    map_name = str(map_name)
    if force:
        _MAP_INDEX.clear()
    if map_name in _MAP_INDEX:
        return _MAP_INDEX[map_name]
    splits = (split,) if split is not None else _INDEX_SPLIT_ORDER
    for sp in splits:
        for ann in load_split(sp):
            name = str(ann["map_name"])
            _MAP_INDEX.setdefault(name, _map_info_from_ann(ann))
        if map_name in _MAP_INDEX:
            return _MAP_INDEX[map_name]
    raise KeyError(f"map {map_name!r} not found in splits {list(splits)}")


@lru_cache(maxsize=64)
def tif_size(map_name: str) -> Tuple[int, int]:
    """(height, width) of the orthophoto, read from the file header."""
    import cv2

    path = tif_path(map_name)
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"cannot read orthophoto {path}")
    return int(img.shape[0]), int(img.shape[1])


def tif_path(map_name: str) -> str:
    return os.path.join(IMAGE_DIR, f"{map_name}.tif")


# --------------------------------------------------------------------------------------
# gps <-> world <-> pixel
# --------------------------------------------------------------------------------------
def gps_to_world(gps: Sequence[float], info: MapInfo) -> Tuple[float, float]:
    """[lat, lng] -> (x, y) metres; x east from the left edge, y south from the top edge."""
    lat, lng = float(gps[0]), float(gps[1])
    x = (lng - info.botm_lng) * METERS_PER_DEG
    y = (info.top_lat - lat) * METERS_PER_DEG
    return x, y


def world_to_gps(x: float, y: float, info: MapInfo) -> Tuple[float, float]:
    """(x, y) metres -> [lat, lng]."""
    lng = info.botm_lng + x / METERS_PER_DEG
    lat = info.top_lat - y / METERS_PER_DEG
    return lat, lng


def world_to_pixel(x: float, y: float, info: MapInfo) -> Tuple[float, float]:
    """(x, y) metres -> (col, row) float pixels in the tif."""
    return x / (info.lng_ratio * METERS_PER_DEG), y / (info.lat_ratio * METERS_PER_DEG)


def pixel_to_world(col: float, row: float, info: MapInfo) -> Tuple[float, float]:
    """(col, row) float pixels -> (x, y) metres."""
    return col * info.lng_ratio * METERS_PER_DEG, row * info.lat_ratio * METERS_PER_DEG


def gps_to_pixel(gps: Sequence[float], info: MapInfo) -> Tuple[float, float]:
    """[lat, lng] -> (col, row) float pixels (single point)."""
    return world_to_pixel(*gps_to_world(gps, info), info=info)


def pixels_to_gps(col: float, row: float, info: MapInfo) -> Tuple[float, float]:
    """(col, row) float pixels -> [lat, lng]."""
    return world_to_gps(*pixel_to_world(col, row, info), info=info)


def gps_to_pixels(gps: np.ndarray, info: MapInfo) -> np.ndarray:
    """[..., 2] array of [lat, lng] -> [..., 2] array of (col, row) float pixels."""
    gps = np.asarray(gps, dtype=np.float64)
    col = (gps[..., 1] - info.botm_lng) / info.lng_ratio
    row = (info.top_lat - gps[..., 0]) / info.lat_ratio
    return np.stack([col, row], axis=-1)


def gps_to_worlds(gps: np.ndarray, info: MapInfo) -> np.ndarray:
    """[..., 2] array of [lat, lng] -> [..., 2] array of (x, y) metres."""
    gps = np.asarray(gps, dtype=np.float64)
    x = (gps[..., 1] - info.botm_lng) * METERS_PER_DEG
    y = (info.top_lat - gps[..., 0]) * METERS_PER_DEG
    return np.stack([x, y], axis=-1)


# --------------------------------------------------------------------------------------
# 240x240 canvas (square world window, top-left aligned, no letterboxing)
# --------------------------------------------------------------------------------------
def world_to_canvas(x: float, y: float, info: MapInfo) -> Tuple[float, float]:
    """(x, y) metres -> (cx, cy) pixels on the CANVAS_SIZE square canvas.

    canvas bounds are (0, 0, max_dim_m, max_dim_m) with pixels_per_meter = CANVAS_SIZE / max_dim_m,
    exactly as prescribed for the downstream trajectory modules.
    """
    ppm = info.pixels_per_meter
    return x * ppm, y * ppm


def canvas_to_world(cx: float, cy: float, info: MapInfo) -> Tuple[float, float]:
    """(cx, cy) canvas pixels -> (x, y) metres."""
    ppm = info.pixels_per_meter
    return cx / ppm, cy / ppm


def canvas_to_pixel(cx: float, cy: float, info: MapInfo) -> Tuple[float, float]:
    """(cx, cy) canvas pixels -> (col, row) tif pixels (same world point, different scale)."""
    return world_to_pixel(*canvas_to_world(cx, cy, info), info=info)


def world_to_canvas_array(xy: np.ndarray, info: MapInfo) -> np.ndarray:
    """[..., 2] metres -> [..., 2] canvas pixels."""
    return np.asarray(xy, dtype=np.float64) * info.pixels_per_meter


# --------------------------------------------------------------------------------------
# footprints / routes from an annotation entry
# --------------------------------------------------------------------------------------
def gt_path_pixels(ann: Mapping, info: Optional[MapInfo] = None) -> np.ndarray:
    """(T, 4, 2) [lat, lng] corners of every gt footprint -> (T, 4, 2) (col, row) pixels."""
    info = info if info is not None else _map_info_from_ann(ann)
    return gps_to_pixels(np.asarray(ann["gt_path_corners"], dtype=np.float64), info)


def gt_path_world(ann: Mapping, info: Optional[MapInfo] = None) -> np.ndarray:
    """(T, 4, 2) [lat, lng] corners -> (T, 4, 2) (x, y) metres."""
    info = info if info is not None else _map_info_from_ann(ann)
    return gps_to_worlds(np.asarray(ann["gt_path_corners"], dtype=np.float64), info)


def gt_centers_pixels(ann: Mapping, info: Optional[MapInfo] = None) -> np.ndarray:
    """(T, 2) footprint centres (col, row) pixels."""
    return gt_path_pixels(ann, info).mean(axis=1)


def gt_centers_world(ann: Mapping, info: Optional[MapInfo] = None) -> np.ndarray:
    """(T, 2) footprint centres (x, y) metres."""
    return gt_path_world(ann, info).mean(axis=1)


def footprint_half_side_m(corners_world: np.ndarray) -> np.ndarray:
    """Half the mean edge length (== HETT's pose.z) of each footprint, in metres."""
    c = np.asarray(corners_world, dtype=np.float64)
    edges = np.linalg.norm(c - np.roll(c, -1, axis=-2), axis=-1)  # (T, 4)
    return 0.25 * edges.sum(axis=-1)


def yaw_from_delta(dx: float, dy: float) -> float:
    """Yaw in this frame (y down): 0 = east (+col), grows towards south (+row)."""
    return math.atan2(dy, dx)


def yaw_between_centers(xy: np.ndarray) -> np.ndarray:
    """(T, 2) centres (metres or pixels) -> (T,) headings to the NEXT centre (last repeats)."""
    xy = np.asarray(xy, dtype=np.float64)
    if len(xy) < 2:
        return np.zeros(len(xy), dtype=np.float64)
    d = np.diff(xy, axis=0)
    return np.arctan2(d[:, 1], d[:, 0])


# --------------------------------------------------------------------------------------
# verification helpers
# --------------------------------------------------------------------------------------
def check_entry(ann: Mapping, info: Optional[MapInfo] = None) -> dict:
    """Bounds- and scale-consistency check for a single annotation entry."""
    info = info if info is not None else _map_info_from_ann(ann)
    pix = gt_path_pixels(ann, info)                      # (T, 4, 2)
    h, w = tif_size(info.map_name)
    col, row = pix[..., 0], pix[..., 1]
    over = float(max(0.0, -col.min(), -row.min(), col.max() - (w - 1), row.max() - (h - 1)))
    wid_px, hei_px = info.width_px, info.height_px
    return {
        "map_name": info.map_name,
        "n_frames": int(pix.shape[0]),
        "tif_hw": (h, w),
        "size_px_from_ratio": (wid_px, hei_px),
        "size_rel_err": (abs(wid_px - w) / w, abs(hei_px - h) / h),
        "col_min": float(col.min()),
        "col_max": float(col.max()),
        "row_min": float(row.min()),
        "row_max": float(row.max()),
        "overflow_px": over,
        "mpp": (info.mpp_x, info.mpp_y),
        "mpp_anisotropy": abs(info.mpp_x - info.mpp_y) / max(info.mpp_x, info.mpp_y),
    }


def _draw_report_png(ann: Mapping, info: MapInfo, out_path: str, max_side: int = 700) -> str:
    """Downscaled orthophoto + gt route polyline + 3 footprint squares (debug artifact)."""
    import cv2

    img = cv2.imread(tif_path(info.map_name), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(tif_path(info.map_name))
    h, w = img.shape[:2]
    s = min(1.0, max_side / float(max(h, w)))
    small = cv2.resize(img, (max(1, int(round(w * s))), max(1, int(round(h * s)))), interpolation=cv2.INTER_AREA)

    pix = gt_path_pixels(ann, info) * s
    centers = pix.mean(axis=1)
    pts = centers.astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(small, [pts], False, (0, 255, 255), 2, cv2.LINE_AA)
    for i, (c, quad) in enumerate(zip(centers, pix)):
        color = (0, 0, 255) if i == 0 else ((0, 200, 0) if i == len(pix) // 2 else (255, 0, 0))
        cv2.polylines(small, [quad.astype(np.int32).reshape(-1, 1, 2)], True, color, 2, cv2.LINE_AA)
        cv2.circle(small, (int(c[0]), int(c[1])), 3, color, -1)
        cv2.putText(small, f"{i}", (int(c[0]) + 4, int(c[1]) - 4), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, color, 1, cv2.LINE_AA)
    hdr = f"map {info.map_name} route {ann.get('route_index','?')}  T={len(pix)}"
    cv2.putText(small, hdr, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(small, hdr, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    cv2.imwrite(out_path, small)
    return out_path


def verify(splits: Sequence[str] = ("val_seen",), map_names: Optional[Sequence[str]] = None,
           n_maps: int = 3, out_dir: Optional[str] = None, verbose: bool = True) -> dict:
    """Check bounds + scale consistency over (several) maps and render debug PNGs.

    Returns a report dict with per-map numbers; prints a readable summary when verbose.
    """
    if out_dir is None:
        out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_debug")
    entries: List[dict] = []
    for split in splits:
        for ann in load_split(split):
            entries.append(dict(ann, _split=split))

    picked: Dict[str, dict] = {}
    if map_names is not None:
        want = list(map_names)
    else:
        want = []
        for e in entries:
            if e["map_name"] not in want:
                want.append(e["map_name"])
            if len(want) >= n_maps:
                break
    for name in want:
        for e in entries:
            if e["map_name"] == name:
                picked[name] = e
                break
        if name not in picked:
            raise KeyError(f"map {name} has no annotation in splits {list(splits)}")

    report = {"maps": {}, "pngs": [], "max_overflow_px": 0.0, "max_size_rel_err": 0.0}
    for name, e in picked.items():
        info = map_info(name)
        rep = check_entry(e, info)
        report["maps"][name] = rep
        report["max_overflow_px"] = max(report["max_overflow_px"], rep["overflow_px"])
        report["max_size_rel_err"] = max(report["max_size_rel_err"], *rep["size_rel_err"])
        if out_dir:
            report["pngs"].append(
                _draw_report_png(e, info, os.path.join(out_dir, f"traj_{name}.png"))
            )
        if verbose:
            print(
                f"[geom] map {name:>6} tif(h,w)={rep['tif_hw']} size_px_from_ratio="
                f"({rep['size_px_from_ratio'][0]:.2f},{rep['size_px_from_ratio'][1]:.2f}) "
                f"rel_err=({rep['size_rel_err'][0]:.2e},{rep['size_rel_err'][1]:.2e}) "
                f"col[{rep['col_min']:.1f},{rep['col_max']:.1f}] row[{rep['row_min']:.1f},"
                f"{rep['row_max']:.1f}] overflow={rep['overflow_px']:.2f}px "
                f"mpp=({rep['mpp'][0]:.4f},{rep['mpp'][1]:.4f}) T={rep['n_frames']}"
            )
    if verbose:
        print(f"[geom] max overflow {report['max_overflow_px']:.3f} px, "
              f"max scale rel err {report['max_size_rel_err']:.2e}")
    return report


def bounds_report(splits: Sequence[str] = ALL_SPLITS, out_dir: Optional[str] = None) -> dict:
    """Scan every annotation in the given splits; report worst pixel overflow per map."""
    worst: Dict[str, float] = {}
    rel: Dict[str, float] = {}
    n = 0
    cache: Dict[str, MapInfo] = {}
    for split in splits:
        for ann in load_split(split):
            name = str(ann["map_name"])
            info = cache.get(name) or map_info(name)
            cache[name] = info
            rep = check_entry(ann, info)
            worst[name] = max(worst.get(name, 0.0), rep["overflow_px"])
            rel[name] = max(rel.get(name, 0.0), *rep["size_rel_err"])
            n += 1
    bad = {k: v for k, v in worst.items() if v > 0}
    out = {
        "n_entries": n,
        "n_maps": len(worst),
        "max_overflow_px": max(worst.values()) if worst else 0.0,
        "n_maps_outside": len(bad),
        "worst_maps": dict(sorted(bad.items(), key=lambda kv: -kv[1])[:10]),
        "max_size_rel_err": max(rel.values()) if rel else 0.0,
    }
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "bounds_report.json"), "w") as f:
            json.dump(out, f, indent=1)
    return out


__all__ = [
    "ANNO_DIR", "IMAGE_DIR", "METERS_PER_DEG", "CANVAS_SIZE", "SPLIT_FILES", "ALL_SPLITS",
    "MapInfo", "load_split", "build_map_index", "map_info", "tif_path", "tif_size",
    "gps_to_world", "world_to_gps", "world_to_pixel", "pixel_to_world", "gps_to_pixel",
    "pixels_to_gps", "gps_to_pixels", "gps_to_worlds",
    "world_to_canvas", "canvas_to_world", "canvas_to_pixel", "world_to_canvas_array",
    "gt_path_pixels", "gt_path_world", "gt_centers_pixels", "gt_centers_world",
    "footprint_half_side_m", "yaw_from_delta", "yaw_between_centers",
    "check_entry", "verify", "bounds_report",
]
