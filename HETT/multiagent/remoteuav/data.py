"""RemoteUAV episode loading for HETT.

The layout follows MeanflowVLN's use of the RemoteUAV dataset:
  annotations/traj_new/{split}_data.json, train_images/{map_name}.tif, labels/{map_name}.txt

Coordinate contract (deliberately identical to MeanflowVLN):
  gps arrays are [lat, lng]; METERS_PER_DEG = 111300 for BOTH axes (no cos
  correction), so route lengths / des_distance match the annotations.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, List, Optional, Tuple

import numpy as np

from multiagent.mapdata import MAP_BOUNDS, GROUND_LEVEL, Bounds
from multiagent.remoteuav.geom import CANVAS_SIZE
from multiagent.space import Point2D, Pose4D

_DEFAULT_DATASET_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "datasets"))
DATASET_ROOT = os.environ.get("REMOTE_UAV_ROOT", _DEFAULT_DATASET_ROOT)
ANNO_DIR = os.path.join(DATASET_ROOT, "annotations", os.environ.get("REMOTE_UAV_DATASET_TYPE", "traj"))
IMAGE_DIR = os.path.join(DATASET_ROOT, "train_images")
LABEL_DIR = os.path.join(DATASET_ROOT, "labels")

METERS_PER_DEG = 111300.0
TRAJECTORY_STEP_METERS = 5.0  # matches HETT's mturk trajectory sampling (Action forward = 5m)
LANDMARK_RADIUS_METERS = 300.0
MAX_LANDMARKS_PER_CLASS = 5

# MeanflowVLN/env_mapdataset.py object_name_list (YOLO class id -> class name).
OBJECT_NAMES = [
    "Fixed-wing Aircraft", "Private Aircraft", "Cargo Plane", "Helicopter",
    "Passenger Vehicle", "Private Car", "Bus", "Pickup Truck", "Utility Truck",
    "Truck", "Cargo Truck", "Truck w/Box", "Truck Tractor", "Trailer", "Truck w/Flatbed",
    "Truck w/Liquid", "Crane Truck", "Railway Vehicle", "Passenger Car", "Cargo Car", "Flat Car",
    "Tank car", "Locomotive", "Maritime Vessel", "Motorboat", "Sailboat", "Tugboat", "Barge",
    "Fishing Vessel", "Ferry", "Yacht", "Container Ship", "Oil Tanker", "Engineering Vehicle",
    "Tower crane", "Container Crane", "Reach Stacker", "Straddle Carrier", "Mobile Crane", "Dump Truck",
    "Haul Truck", "Scraper/Tractor", "Front loader/Bulldozer", "Excavator", "Cement Mixer", "Ground Grader",
    "Hut/Tent", "Shed", "Building", "Aircraft Hangar", "Damaged Building", "Facility", "Construction Site", "Vehicle Lot",
    "Helipad", "Storage Tank", "Shipping container lot", "Shipping Container", "Pylon", "Tower", "Background",
]
OBJECT_NAME_TO_IDX = {name.lower(): i for i, name in enumerate(OBJECT_NAMES)}

SPLIT_FILES = {
    "train": "train_data.json",
    "train_seen": "train_data.json",
    "val_seen": "val_seen_data.json",
    "val_unseen": "val_unseen_data.json",
}


@dataclass
class MapInfo:
    map_name: str
    left_lat: float
    left_lng: float
    top_lat: float
    right_lng: float
    lng_ratio: float
    lat_ratio: float
    width_m: float
    height_m: float
    max_dim: float
    pixels_per_meter: float  # CANVAS_SIZE px canvas

    def gps_to_world(self, gps) -> Tuple[float, float]:
        """gps = [lat, lng] -> local metres (x east, y south of top edge)."""
        return (
            (gps[1] - self.left_lng) * METERS_PER_DEG,
            (self.top_lat - gps[0]) * METERS_PER_DEG,
        )

    def world_to_pixel(self, x: float, y: float) -> Tuple[float, float]:
        """world metres -> (col, row) in the full-resolution tif."""
        return (
            x / (self.lng_ratio * METERS_PER_DEG),
            y / (self.lat_ratio * METERS_PER_DEG),
        )

    def pixel_to_world(self, col: float, row: float) -> Tuple[float, float]:
        return (
            col * self.lng_ratio * METERS_PER_DEG,
            row * self.lat_ratio * METERS_PER_DEG,
        )


def _info_from_item(item) -> MapInfo:
    left = np.asarray(item["gps_botm_left"], dtype=np.float64)
    top_right = np.asarray(item["gps_top_right"], dtype=np.float64)
    width_m = (top_right[1] - left[1]) * METERS_PER_DEG
    height_m = (top_right[0] - left[0]) * METERS_PER_DEG
    max_dim = max(width_m, height_m)
    return MapInfo(
        map_name=str(item["map_name"]),
        left_lat=float(left[0]),
        left_lng=float(left[1]),
        top_lat=float(top_right[0]),
        right_lng=float(top_right[1]),
        lng_ratio=float(item["lng_ratio"]),
        lat_ratio=float(item["lat_ratio"]),
        width_m=float(width_m),
        height_m=float(height_m),
        max_dim=float(max_dim),
        pixels_per_meter=CANVAS_SIZE / float(max_dim),
    )


@lru_cache(maxsize=None)
def load_split_items(split: str) -> Tuple[dict, ...]:
    fname = SPLIT_FILES.get(split, f"{split}_data.json")
    path = os.path.join(ANNO_DIR, fname)
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    with open(path, "r") as f:
        items = json.load(f)
    return tuple(items)


@lru_cache(maxsize=None)
def _map_infos() -> Dict[str, MapInfo]:
    infos: Dict[str, MapInfo] = {}
    for split in ("train", "val_seen", "val_unseen", "t_unseen"):
        try:
            items = load_split_items(split)
        except FileNotFoundError:
            continue
        for item in items:
            name = str(item["map_name"])
            if name not in infos:
                infos[name] = _info_from_item(item)
    return infos


def get_map_info(map_name: str) -> MapInfo:
    info = _map_infos()[str(map_name)]
    _register_map(info)
    return info


def _register_map(info: MapInfo) -> None:
    MAP_BOUNDS[info.map_name] = Bounds(0.0, 0.0, info.width_m, info.height_m)
    GROUND_LEVEL[info.map_name] = 0.0


def register_all_maps() -> None:
    for info in _map_infos().values():
        _register_map(info)


@lru_cache(maxsize=64)
def _load_label_boxes(map_name: str) -> np.ndarray:
    """Returns (N, 6): class_idx, cx_m, cy_m, w_m, h_m, area_px. YOLO normalized -> world metres."""
    path = os.path.join(LABEL_DIR, f"{map_name}.txt")
    if not os.path.exists(path):
        return np.zeros((0, 6), dtype=np.float64)
    info = get_map_info(map_name)
    # tif size only needed to convert normalized w/h into metres; derive it from ratios.
    width_px = info.width_m / (info.lng_ratio * METERS_PER_DEG)
    height_px = info.height_m / (info.lat_ratio * METERS_PER_DEG)
    rows = []
    with open(path, "r") as f:
        for line in f:
            parts = line.split()
            if len(parts) < 5:
                continue
            cls = int(round(float(parts[0])))
            xc, yc, w, h = (float(v) for v in parts[1:5])
            w_px, h_px = w * width_px, h * height_px
            cx_m = xc * width_px * info.lng_ratio * METERS_PER_DEG
            cy_m = yc * height_px * info.lat_ratio * METERS_PER_DEG
            w_m = w_px * info.lng_ratio * METERS_PER_DEG
            h_m = h_px * info.lat_ratio * METERS_PER_DEG
            rows.append((cls, cx_m, cy_m, w_m, h_m, w_px * h_px))
    return np.asarray(rows, dtype=np.float64) if rows else np.zeros((0, 6), dtype=np.float64)


def _phrase_to_class_index(phrase: str) -> Optional[int]:
    p = phrase.lower().strip()
    # exact class name appears inside the phrase, prefer the longest match
    matches = [(name, idx) for name, idx in OBJECT_NAME_TO_IDX.items() if name in p]
    if matches:
        matches.sort(key=lambda kv: len(kv[0]), reverse=True)
        return matches[0][1]
    return None


def _landmark_classes(item) -> List[int]:
    target_cls = int(round(float(item.get("des_object_cls", -1))))
    classes = []
    surroundings = item.get("obj_surroundings") or {}
    for phrases in surroundings.values():
        for phrase in phrases:
            idx = _phrase_to_class_index(str(phrase))
            if idx is not None and idx != target_cls and idx not in classes:
                classes.append(idx)
    return classes


def _landmark_contours(item, target_xy: np.ndarray) -> Tuple[List[np.ndarray], List[str]]:
    info = get_map_info(str(item["map_name"]))
    boxes = _load_label_boxes(info.map_name)
    if boxes.shape[0] == 0:
        return [], []
    contours, names = [], []
    for cls_idx in _landmark_classes(item):
        sel = boxes[boxes[:, 0] == cls_idx]
        if sel.shape[0] == 0:
            continue
        centers = sel[:, 1:3]
        dist = np.linalg.norm(centers - target_xy[None, :], axis=1)
        sel = sel[dist <= LANDMARK_RADIUS_METERS]
        if sel.shape[0] == 0:
            continue
        order = np.argsort(sel[:, 5])[::-1][:MAX_LANDMARKS_PER_CLASS]
        for row in sel[order]:
            _, cx, cy, w, h, _ = row
            x1, x2 = max(0.0, cx - w / 2), min(info.width_m, cx + w / 2)
            y1, y2 = max(0.0, cy - h / 2), min(info.height_m, cy + h / 2)
            if x2 <= x1 or y2 <= y1:
                continue
            contours.append(np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float64))
            names.append(OBJECT_NAMES[cls_idx])
    return contours, names


def _resample_trajectory(key_centers: np.ndarray, key_edges: np.ndarray) -> List[Pose4D]:
    """Piecewise-linear resample at TRAJECTORY_STEP_METERS with a linear altitude schedule.

    MeanflowVLN's view side equals |corner1 - corner0| = 2 * altitude, so HETT's
    pose.z (half footprint side) is set to poly_edge / 2 at each keyframe and
    linearly interpolated in between.
    """
    if len(key_centers) == 1:
        z = key_edges[0] / 2.0
        return [Pose4D(float(key_centers[0, 0]), float(key_centers[0, 1]), float(z), 0.0)]
    seg_vecs = np.diff(key_centers, axis=0)
    seg_lens = np.linalg.norm(seg_vecs, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total = float(cum[-1])
    if total < 1e-3:
        return [Pose4D(float(key_centers[0, 0]), float(key_centers[0, 1]), float(key_edges[0] / 2), 0.0)]
    z0, z1 = float(key_edges[0] / 2.0), float(key_edges[-1] / 2.0)
    steps = list(np.arange(0.0, total, TRAJECTORY_STEP_METERS))
    if total - steps[-1] > 1.0:
        steps.append(total)
    poses = []
    for s in steps:
        alpha = float(np.clip(s / total, 0.0, 1.0))
        z = z0 + alpha * (z1 - z0)
        seg = int(np.searchsorted(cum, s, side="right") - 1)
        seg = min(max(seg, 0), len(seg_vecs) - 1)
        seg_len = max(seg_lens[seg], 1e-6)
        t = (s - cum[seg]) / seg_len
        xy = key_centers[seg] + t * seg_vecs[seg]
        yaw = float(np.arctan2(seg_vecs[seg][1], seg_vecs[seg][0]))
        poses.append(Pose4D(float(xy[0]), float(xy[1]), float(z), yaw))
    return poses


@dataclass
class RemoteUAVEpisode:
    map_name: str
    route_index: str
    split: str
    id: tuple
    target_description: str
    target_position: Point2D
    target_polygon: np.ndarray  # (4,2) final GT view polygon in metres
    gt_polygons: List[np.ndarray]
    trajectory: List[Pose4D]
    des_distance: float
    des_altitude: float
    landmark_contours: List[np.ndarray]
    landmark_names: List[str]

    @property
    def description_landmarks(self) -> List[str]:
        return self.landmark_names

    @property
    def start_pose(self) -> Pose4D:
        return self.trajectory[0]

    @property
    def route_length(self) -> float:
        return float(sum(a.xy.dist_to(b.xy) for a, b in zip(self.trajectory[:-1], self.trajectory[1:])))


def build_episode(item, split: str, landmark_mode: str = "none") -> RemoteUAVEpisode:
    info = get_map_info(str(item["map_name"]))
    corners = np.asarray(item["gt_path_corners"], dtype=np.float64)  # (T,4,2) [lat,lng]
    world_polys = []
    for poly in corners:
        world_polys.append(np.array([info.gps_to_world(g) for g in poly], dtype=np.float64))
    key_centers = np.stack([p.mean(axis=0) for p in world_polys])
    key_edges = np.array([np.linalg.norm(p[1] - p[0]) for p in world_polys])
    trajectory = _resample_trajectory(key_centers, key_edges)
    target_position = Point2D(float(key_centers[-1, 0]), float(key_centers[-1, 1]))
    if landmark_mode == "proxy":
        landmark_contours, landmark_names = _landmark_contours(item, key_centers[-1])
    else:  # no landmark supervision available on RemoteUAV -> keep channel empty
        landmark_contours, landmark_names = [], []
    parts = [int(float(x)) for x in str(item.get("route_index", "0_0")).split("_") if x.strip() != ""]
    while len(parts) < 2:
        parts.append(0)
    route_length = float(sum(a.xy.dist_to(b.xy) for a, b in zip(trajectory[:-1], trajectory[1:])))
    des_distance = float(item.get("des_distance", 0.0) or 0.0)
    if des_distance <= 1.0:
        des_distance = max(1.0, route_length)
    return RemoteUAVEpisode(
        map_name=info.map_name,
        route_index=str(item.get("route_index", "0_0")),
        split=split,
        id=(info.map_name, parts[0], parts[1]),
        target_description=str(item["instructions"]),
        target_position=target_position,
        target_polygon=world_polys[-1],
        gt_polygons=world_polys,
        trajectory=trajectory,
        des_distance=des_distance,
        des_altitude=float(item.get("des_altitude", key_edges[-1])),
        landmark_contours=landmark_contours,
        landmark_names=landmark_names,
    )


def build_episodes(split: str, limit: Optional[int] = None, landmark_mode: str = "none") -> List[RemoteUAVEpisode]:
    register_all_maps()
    items = list(load_split_items(split))
    if limit is not None and limit > 0:
        items = items[:limit]
    episodes = []
    for item in items:
        try:
            episodes.append(build_episode(item, split, landmark_mode=landmark_mode))
        except (KeyError, ValueError, IndexError):
            continue
    return episodes
