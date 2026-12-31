#!/usr/bin/env python3
"""Dataset loader for the RemoteUAV ``traj_new`` satellite-navigation task.

The annotations are a JSON list -- one item per episode -- whose ``gt_path_corners``
field is the *authoritative* trajectory: a sequence of footprint quads, each with
four ``[lat, lon]`` corners in MeanflowVLN order (front-right, front-left,
back-left, back-right).  This loader converts every item into a SatNav
:class:`~satnav.core.episode.VLNEpisode` without touching the ``.tif`` maps, so
dataset construction is cheap and GPU-free.  Map files are resolved lazily from
``<SCENES_DIR>/<map_name>.tif`` by the simulator.

Configuration keys (``DATASET`` node, DictConfig or plain dict)
---------------------------------------------------------------
``TYPE``       optional label, defaults to ``"TrajNew"``.
``SPLIT``      one of ``train``, ``val_seen``, ``val_unseen``, ``t_unseen``.
``ANNO_DIR``   directory holding ``<split>_data.json``.
``SCENES_DIR`` directory holding ``<map_name>.tif``.
``LIMIT``      optional int, keep only the first N episodes (debug/tests).
``DATA_PATH``  optional explicit annotation file (may contain ``{split}``).

Public API: :class:`TrajNewDataset` with ``episodes``, ``scenes_dir``, ``split``,
``get_episode_iterator()``, ``num_episodes``, ``__len__``, ``__getitem__``,
``resolve_scene_path()`` and ``scene_from_scene_path()`` -- mirroring
``satnav.dataset.satnav_dataset.SatNavDataset`` so ``satnav.core.env.Env`` can use
it wherever the bundled loader is expected.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, Iterator, List, Mapping, Optional, Union

import numpy as np

from satnav.core.episode import (
    InstructionData,
    NavigationGoal,
    VLNEpisode,
)

from trajnew.geometry import edge_m, heading

#: Default annotation directory of the RemoteUAV ``traj_new`` release.
DEFAULT_ANNO_DIR = "/home/my123/Documents/RemoteUAV/datasets/annotations/traj_new"
#: Default directory holding ``<map_name>.tif`` satellite maps.
DEFAULT_SCENES_DIR = "/home/my123/Documents/RemoteUAV/datasets/train_images"
#: Splits shipped with the release (``<split>_data.json``).
KNOWN_SPLITS = ("train", "val_seen", "val_unseen", "t_unseen")

__all__ = [
    "TrajNewDataset",
    "DEFAULT_ANNO_DIR",
    "DEFAULT_SCENES_DIR",
    "KNOWN_SPLITS",
]


def _cfg_get(config: Any, key: str, default: Any = None) -> Any:
    """Read ``key`` from a DictConfig, a mapping, or an attribute container."""
    if config is None:
        return default
    if isinstance(config, Mapping):
        return config.get(key, default)
    return getattr(config, key, default)


class TrajNewDataset:
    """Load ``traj_new`` annotations as SatNav :class:`VLNEpisode` objects.

    No ``.tif`` file is opened here: ``episode.scene_path`` is only a constructed
    path string, and the simulator loads (and caches) maps on first observation.

    Args:
        config: ``DATASET`` config node (DictConfig or dict); ``None`` builds an
            empty dataset (``episodes == []``) so callers can configure later.

    Attributes:
        episodes: Loaded :class:`VLNEpisode` list, in JSON order.
        split: Split name.
        anno_dir: Annotation directory.
        scenes_dir: Map directory.
        metadata: Small dict describing the load (paths, counts, limit).
    """

    def __init__(self, config: Optional[Union[Any, Dict[str, Any]]] = None) -> None:
        self.episodes: List[VLNEpisode] = []
        self.split: Optional[str] = None
        self.anno_dir: str = DEFAULT_ANNO_DIR
        self.scenes_dir: str = DEFAULT_SCENES_DIR
        self.limit: Optional[int] = None
        self.dataset_type: str = "TrajNew"
        self.anno_path: Optional[str] = None
        self.metadata: Dict[str, Any] = {}

        if config is None:
            return

        self.dataset_type = str(_cfg_get(config, "TYPE", "TrajNew"))
        self.split = str(_cfg_get(config, "SPLIT", "val_unseen"))
        self.anno_dir = str(_cfg_get(config, "ANNO_DIR", DEFAULT_ANNO_DIR))
        self.scenes_dir = str(_cfg_get(config, "SCENES_DIR", DEFAULT_SCENES_DIR))
        raw_limit = _cfg_get(config, "LIMIT", None)
        # ``LIMIT <= 0`` (and ``None``/"") means "all episodes": SatNav configs
        # often carry ``-1`` as the conventional "no limit" sentinel.
        self.limit = None if raw_limit in (None, "") else int(raw_limit)
        if self.limit is not None and self.limit <= 0:
            self.limit = None

        self.anno_path = self._resolve_anno_path(config)
        raw_items = self._read_raw_items(self.anno_path)
        self._load(raw_items)

    # ------------------------------------------------------------------ #
    # loading
    # ------------------------------------------------------------------ #
    def _resolve_anno_path(self, config: Any) -> str:
        """Return the annotation file to read for the configured split."""
        data_path = _cfg_get(config, "DATA_PATH", None)
        if data_path:
            template = str(data_path)
            if "{split}" in template:
                return template.format(split=self.split)
            return template
        split = str(self.split)
        if split.endswith(".json"):
            return split if os.path.isabs(split) else os.path.join(self.anno_dir, split)
        return os.path.join(self.anno_dir, f"{split}_data.json")

    @staticmethod
    def _read_raw_items(path: str) -> List[Dict[str, Any]]:
        """Read the annotation JSON and return the list of raw items."""
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"traj_new annotation file not found: {path} "
                f"(expected '<ANNO_DIR>/<split>_data.json')"
            )
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if isinstance(payload, dict):
            payload = payload.get("episodes", payload.get("data"))
        if not isinstance(payload, list):
            raise ValueError(f"{path}: expected a JSON list of episodes")
        return payload

    def _load(self, raw_items: List[Dict[str, Any]]) -> None:
        """Convert raw annotation items into episodes (honouring ``LIMIT``)."""
        total = len(raw_items) if self.limit is None else min(len(raw_items), self.limit)
        for index in range(total):
            self.episodes.append(self._build_episode(raw_items[index], index))
        self.metadata = {
            "dataset_type": self.dataset_type,
            "split": self.split,
            "anno_path": self.anno_path,
            "anno_dir": self.anno_dir,
            "scenes_dir": self.scenes_dir,
            "num_raw_items": len(raw_items),
            "num_episodes": len(self.episodes),
            "limit": self.limit,
        }

    def _build_episode(self, item: Mapping[str, Any], index: int) -> VLNEpisode:
        """Convert one annotation item into a :class:`VLNEpisode`."""
        required = (
            "gt_path_corners",
            "gps_botm_left",
            "gps_top_right",
            "lat_ratio",
            "map_name",
        )
        missing = [key for key in required if key not in item]
        if missing:
            raise KeyError(f"annotation item {index} is missing required keys: {missing}")

        corners = np.asarray(item["gt_path_corners"], dtype=np.float64)
        if corners.ndim != 3 or corners.shape[1:] != (4, 2):
            raise ValueError(
                f"annotation item {index}: gt_path_corners must be (T, 4, 2), "
                f"got {corners.shape}"
            )
        if corners.shape[0] < 1:
            raise ValueError(f"annotation item {index}: empty gt_path_corners")
        if not np.isfinite(corners).all():
            raise ValueError(f"annotation item {index}: non-finite gt_path_corners")

        map_name = str(item["map_name"])
        route_index = str(item.get("route_index", ""))
        lat_ratio = float(item["lat_ratio"])
        lng_ratio = float(item.get("lng_ratio", lat_ratio))
        gps_botm_left = [float(value) for value in item["gps_botm_left"]]
        gps_top_right = [float(value) for value in item["gps_top_right"]]

        first = corners[0]
        last = corners[-1]
        first_centre = first.mean(axis=0)  # [lat, lon]
        last_centre = last.mean(axis=0)
        first_edge_m = float(edge_m(first))

        start_position = [float(first_centre[1]), float(first_centre[0]), first_edge_m]
        start_rotation = float(heading(first))
        goals = [
            NavigationGoal(
                position=[
                    float(last_centre[1]),
                    float(last_centre[0]),
                    float(edge_m(last)),
                ]
            )
        ]
        reference_path = [
            [
                float(quad.mean(axis=0)[1]),
                float(quad.mean(axis=0)[0]),
                float(edge_m(quad)),
            ]
            for quad in corners
        ]

        aux_info: Dict[str, Any] = {
            # --- exact state: the GT corner quads, never a reconstructed square ---
            "gt_path_corners": corners.tolist(),
            "gps_botm_left": gps_botm_left,
            "gps_top_right": gps_top_right,
            "lat_ratio": lat_ratio,
            "lng_ratio": lng_ratio,
            "map_name": map_name,
            "route_index": route_index,
            # --- task metadata ---
            "des_object_name": str(item.get("des_object_name") or ""),
            "des_object_cls": item.get("des_object_cls"),
            "obj_description": item.get("obj_description"),
            "obj_surroundings": item.get("obj_surroundings"),
            "des_altitude": float(item.get("des_altitude", float("nan"))),
            "des_distance": float(item.get("des_distance", float("nan"))),
            # ``heading`` is the integer annotation angle, which is
            # int(round(heading(gt_path_corners[0]))).
            "heading": float(item.get("angle", start_rotation)),
            "move_angle": float(item.get("move_angle", float("nan"))),
            "move_angle_text": str(item.get("move_angle_text") or ""),
            "split": self.split,
            "raw_index": int(index),
            "num_steps": int(corners.shape[0]),
        }

        episode_id = f"{map_name}:{route_index}:{index}"
        return VLNEpisode(
            episode_id=episode_id,
            scene_id=map_name,
            start_position=start_position,
            start_rotation=start_rotation,
            goals=goals,
            reference_path=reference_path,
            instruction=InstructionData(instruction_text=str(item.get("instructions") or "")),
            trajectory_id=f"{map_name}:{route_index}",
            trajectory_type="TrajNew",
            trajectory_subtype=str(item.get("move_angle_text") or "") or None,
            waypoints=[],
            aux_info=aux_info,
            split=self.split,
            scene_path=self.scene_path_for(map_name),
        )

    # ------------------------------------------------------------------ #
    # SatNav dataset API
    # ------------------------------------------------------------------ #
    def scene_path_for(self, scene_id: str) -> str:
        """Return the ``.tif`` path for a logical scene (map name)."""
        scene_id = str(scene_id)
        if scene_id.endswith(".tif") or os.sep in scene_id:
            return scene_id
        return os.path.join(self.scenes_dir, f"{scene_id}.tif")

    def resolve_scene_path(self, scene: Union[str, VLNEpisode]) -> str:
        """Resolve an episode or logical scene id to its local ``.tif`` path."""
        if isinstance(scene, VLNEpisode):
            if scene.scene_path:
                return scene.scene_path
            scene = scene.scene_id
        return self.scene_path_for(str(scene))

    @staticmethod
    def scene_from_scene_path(scene_path: str) -> str:
        """Return the logical scene id (map name) of a scene path or map name."""
        name = os.path.basename(str(scene_path))
        if name.lower().endswith(".tif"):
            name = name[:-4]
        return name

    @classmethod
    def check_config_paths_exist(cls, config: Any) -> bool:
        """Return True if the annotation file (and scene dir) exist."""
        probe = cls.__new__(cls)
        probe.anno_dir = str(_cfg_get(config, "ANNO_DIR", DEFAULT_ANNO_DIR))
        probe.scenes_dir = str(_cfg_get(config, "SCENES_DIR", DEFAULT_SCENES_DIR))
        probe.split = str(_cfg_get(config, "SPLIT", "val_unseen"))
        anno_path = probe._resolve_anno_path(config)
        if not os.path.exists(anno_path):
            return False
        scenes_dir = _cfg_get(config, "SCENES_DIR", None)
        if scenes_dir is not None and not os.path.exists(str(scenes_dir)):
            return False
        return True

    @classmethod
    def get_scenes_to_load(cls, config: Any) -> List[str]:
        """Return the sorted unique scene ids (map names) of a config."""
        return cls(config).scenes

    # ------------------------------------------------------------------ #
    # iteration helpers
    # ------------------------------------------------------------------ #
    def get_episode_iterator(self, **kwargs: Any) -> Iterator[VLNEpisode]:
        """Iterate over episodes in annotation order (kwargs accepted, unused)."""
        return iter(self.episodes)

    @property
    def num_episodes(self) -> int:
        """Number of loaded episodes."""
        return len(self.episodes)

    @property
    def scenes(self) -> List[str]:
        """Sorted unique scene ids (map names) across the loaded episodes."""
        return sorted({episode.scene_id for episode in self.episodes})

    def __len__(self) -> int:
        return len(self.episodes)

    def __getitem__(self, index: int) -> VLNEpisode:
        return self.episodes[index]

    def __iter__(self) -> Iterator[VLNEpisode]:
        return iter(self.episodes)

    def __repr__(self) -> str:
        return (
            f"TrajNewDataset(split={self.split!r}, episodes={len(self.episodes)}, "
            f"scenes_dir={self.scenes_dir!r})"
        )
