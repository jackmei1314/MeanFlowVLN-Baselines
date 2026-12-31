"""Navigation maps for RemoteUAV (same 3-channel layout as HETT's LandmarkNavMap)."""
from __future__ import annotations

from typing import List, Tuple

import cv2
import numpy as np

from multiagent.maps.map import Map
from multiagent.maps.tracking_map import TrackingMap
from multiagent.remoteuav.data import get_map_info
from multiagent.space import Point2D, Pose4D


class RemoteUAVLandmarkMap(Map):
    def __init__(self, map_name: str, shape: Tuple[int, int], landmark_contours, landmark_names):
        info = get_map_info(map_name)
        super().__init__(map_name, shape, info.pixels_per_meter)
        self.landmark_names = list(landmark_names or [])
        self.contours = [np.asarray(c, dtype=np.float64) for c in (landmark_contours or [])]
        self.landmark_map = np.zeros(shape, dtype=np.uint8)
        for contour in self.contours:
            rows, cols = self.to_rows_cols([Point2D(float(x), float(y)) for x, y in contour])
            pts = np.stack((cols, rows), axis=1).astype(np.int32)
            cv2.fillPoly(self.landmark_map, [pts], color=1)

    def get_contours(self) -> List[np.ndarray]:
        return self.contours

    def to_array(self, dtype=np.float32) -> np.ndarray:
        return self.landmark_map.astype(dtype)[None]


class RemoteUAVNavMap:
    def __init__(self, map_name: str, map_shape: Tuple[int, int], landmark_contours, landmark_names):
        info = get_map_info(map_name)
        self.tracking_map = TrackingMap(map_name, map_shape, info.pixels_per_meter)
        self.landmark_map = RemoteUAVLandmarkMap(map_name, map_shape, landmark_contours, landmark_names)

    def update_observations(self, camera_pose: Pose4D):
        self.tracking_map.mark_current_view_area(camera_pose)

    def to_array(self, dtype=np.float32) -> np.ndarray:
        return np.concatenate([
            self.tracking_map.to_array(dtype),
            self.landmark_map.to_array(dtype),
        ])
