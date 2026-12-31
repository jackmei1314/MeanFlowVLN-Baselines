#!/usr/bin/env python3
"""Tests for :mod:`trajnew.dataset` (annotation -> VLNEpisode conversion)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

SATNAV_ROOT = Path(__file__).resolve().parents[2]
if str(SATNAV_ROOT) not in sys.path:
    sys.path.insert(0, str(SATNAV_ROOT))

from satnav.core.episode import InstructionData, NavigationGoal, VLNEpisode  # noqa: E402
from trajnew import geometry  # noqa: E402
from trajnew.dataset import (  # noqa: E402
    DEFAULT_ANNO_DIR,
    DEFAULT_SCENES_DIR,
    KNOWN_SPLITS,
    TrajNewDataset,
)

LIMIT = 6


@pytest.fixture(scope="module")
def dataset() -> TrajNewDataset:
    from omegaconf import OmegaConf

    config = OmegaConf.create(
        {"TYPE": "TrajNew", "SPLIT": "val_unseen", "ANNO_DIR": DEFAULT_ANNO_DIR, "LIMIT": LIMIT}
    )
    return TrajNewDataset(config)


@pytest.fixture(scope="module")
def fixture_cases():
    path = Path(__file__).resolve().parent / "fixtures" / "reference_cases.json"
    if not path.exists():
        pytest.skip(f"reference fixture not available: {path}")
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


# --------------------------------------------------------------------------- #
# construction
# --------------------------------------------------------------------------- #
def test_defaults_and_constants():
    assert Path(DEFAULT_ANNO_DIR).is_dir()
    assert Path(DEFAULT_SCENES_DIR).is_dir()
    assert KNOWN_SPLITS == ("train", "val_seen", "val_unseen", "t_unseen")


def test_none_config_is_empty():
    dataset = TrajNewDataset(None)
    assert dataset.episodes == []
    assert len(dataset) == 0
    assert dataset.num_episodes == 0
    assert dataset.scenes == []


def test_limit_and_split(dataset):
    assert len(dataset) == LIMIT
    assert dataset.num_episodes == LIMIT
    assert dataset.split == "val_unseen"
    assert dataset.scenes_dir == DEFAULT_SCENES_DIR
    assert dataset.metadata["num_episodes"] == LIMIT
    assert dataset.metadata["split"] == "val_unseen"
    assert [episode.aux_info["raw_index"] for episode in dataset] == list(range(LIMIT))


def test_non_positive_limit_means_all():
    # SatNav-style configs use -1 as the "no limit" sentinel; 0 also means all.
    for limit in (-1, 0):
        dataset = TrajNewDataset({"SPLIT": "val_unseen", "LIMIT": limit})
        assert dataset.limit is None
        assert len(dataset) == 937
    empty = TrajNewDataset({"SPLIT": "val_unseen", "LIMIT": 0, "ANNO_DIR": DEFAULT_ANNO_DIR})
    assert empty.limit is None


def test_plain_dict_config():
    dataset = TrajNewDataset({"SPLIT": "val_seen", "LIMIT": 2})
    assert len(dataset) == 2
    assert dataset.split == "val_seen"
    assert all(episode.split == "val_seen" for episode in dataset)


def test_construction_does_not_open_maps(monkeypatch):
    import cv2

    def explode(*args, **kwargs):  # pragma: no cover - must not be called
        raise AssertionError("dataset construction must not open a .tif")

    monkeypatch.setattr(cv2, "imread", explode)
    dataset = TrajNewDataset({"SPLIT": "val_unseen", "LIMIT": 2})
    assert len(dataset) == 2
    assert all(episode.scene_path.endswith(".tif") for episode in dataset)


def test_missing_annotation_file_raises():
    with pytest.raises(FileNotFoundError):
        TrajNewDataset({"SPLIT": "val_unseen", "ANNO_DIR": "/nonexistent/traj_new", "LIMIT": 1})


# --------------------------------------------------------------------------- #
# episode contract
# --------------------------------------------------------------------------- #
def test_episode_is_vln_episode_with_contract_fields(dataset):
    episode = dataset.episodes[0]
    aux = episode.aux_info
    assert isinstance(episode, VLNEpisode)
    assert isinstance(episode.goals[0], NavigationGoal)
    assert isinstance(episode.instruction, InstructionData)

    assert episode.episode_id == f"{aux['map_name']}:{aux['route_index']}:0"
    assert episode.scene_id == aux["map_name"]
    assert episode.split == "val_unseen"
    assert episode.trajectory_type == "TrajNew"
    assert episode.trajectory_subtype == "forward"

    required = {
        "gt_path_corners",
        "gps_botm_left",
        "gps_top_right",
        "lat_ratio",
        "lng_ratio",
        "map_name",
        "des_object_name",
        "des_altitude",
        "des_distance",
        "heading",
        "move_angle",
        "split",
        "raw_index",
    }
    assert required <= set(aux)
    assert aux["map_name"] == "2619"
    assert aux["route_index"] == "0_0"
    assert aux["des_object_name"] == "Truck"
    assert aux["heading"] == 337.0
    assert episode.instruction.instruction_text


def test_episode_ids_unique(dataset):
    ids = [episode.episode_id for episode in dataset]
    assert len(ids) == len(set(ids))
    assert all(episode_id.count(":") == 2 for episode_id in ids)


def test_start_state_matches_first_gt_quad(dataset, fixture_cases):
    for episode in dataset.episodes:
        gt = np.asarray(episode.aux_info["gt_path_corners"], dtype=np.float64)
        centre = gt[0].mean(axis=0)  # [lat, lon]
        edge = geometry.edge_m(gt[0])
        # SatNav position order is [lon, lat, altitude]
        assert episode.start_position[0] == pytest.approx(centre[1])
        assert episode.start_position[1] == pytest.approx(centre[0])
        assert episode.start_position[2] == pytest.approx(edge)
        assert episode.start_rotation == pytest.approx(geometry.heading(gt[0]))

        # The annotation's integer angle is round(heading(gt[0]))
        assert abs(geometry.heading(gt[0]) - episode.aux_info["heading"]) <= 0.5

    # episode 0 exactly matches the shipped fixture
    episode = dataset.episodes[0]
    np.testing.assert_allclose(
        episode.aux_info["gt_path_corners"], fixture_cases["gt_path_corners"], rtol=0.0, atol=0.0
    )
    assert episode.start_position[2] == pytest.approx(157.5176, abs=1e-3)
    assert episode.aux_info["des_altitude"] == 114.0
    assert episode.aux_info["des_distance"] == 206.0


def test_goals_and_reference_path(dataset):
    for episode in dataset.episodes:
        gt = np.asarray(episode.aux_info["gt_path_corners"], dtype=np.float64)
        assert len(episode.reference_path) == gt.shape[0]
        last_centre = gt[-1].mean(axis=0)
        assert episode.goals[0].position[0] == pytest.approx(last_centre[1])
        assert episode.goals[0].position[1] == pytest.approx(last_centre[0])
        assert episode.goals[0].position[2] == pytest.approx(geometry.edge_m(gt[-1]))
        for step, quad in enumerate(gt):
            lon, lat, altitude = episode.reference_path[step]
            assert lon == pytest.approx(quad.mean(axis=0)[1])
            assert lat == pytest.approx(quad.mean(axis=0)[0])
            assert altitude == pytest.approx(geometry.edge_m(quad))
        # last reference altitude is the integer ``des_altitude`` within rounding
        assert abs(episode.reference_path[-1][2] - episode.aux_info["des_altitude"]) <= 0.5


def test_scene_paths_and_resolution(dataset):
    for episode in dataset.episodes:
        assert episode.scene_path == str(Path(DEFAULT_SCENES_DIR) / f"{episode.scene_id}.tif")
        assert dataset.resolve_scene_path(episode) == episode.scene_path
        assert dataset.resolve_scene_path(episode.scene_id) == episode.scene_path
        assert dataset.scene_from_scene_path(episode.scene_path) == episode.scene_id
        assert dataset.scene_path_for(episode.scene_id) == episode.scene_path
    assert Path(dataset.episodes[0].scene_path).is_file()


def test_dataset_api_mirrors_satnav(dataset):
    episodes = list(dataset.get_episode_iterator())
    assert episodes == dataset.episodes
    assert dataset.num_episodes == len(dataset) == LIMIT
    assert dataset[0] is dataset.episodes[0]
    assert dataset.scenes == sorted({episode.scene_id for episode in dataset.episodes})
    assert TrajNewDataset.check_config_paths_exist(
        {"SPLIT": "val_unseen", "ANNO_DIR": DEFAULT_ANNO_DIR, "SCENES_DIR": DEFAULT_SCENES_DIR}
    )
    assert not TrajNewDataset.check_config_paths_exist(
        {"SPLIT": "nope", "ANNO_DIR": DEFAULT_ANNO_DIR}
    )
    assert TrajNewDataset.get_scenes_to_load({"SPLIT": "val_unseen", "LIMIT": 3}) == dataset.scenes


def test_build_episode_from_synthetic_item():
    quad = np.array(
        [
            [46.54670107341361, 30.751130140815853],
            [46.54726540229103, 30.75242801333735],
            [46.545964031460855, 30.75299386331687],
            [46.54539970258343, 30.751695990795373],
        ]
    )
    item = {
        "gt_path_corners": [quad.tolist(), (quad + 1e-4).tolist()],
        "gps_botm_left": [46.541732419507554, 30.748357163261232],
        "gps_top_right": [46.55098051966202, 30.761762389869492],
        "lat_ratio": 3.347122748629337e-06,
        "lng_ratio": 3.347122748629337e-06,
        "map_name": "2619",
        "route_index": "0_0",
        "angle": 337,
        "instructions": "Go to the truck.",
        "des_object_name": "Truck",
        "des_altitude": 114,
        "des_distance": 206,
        "move_angle": 14,
        "move_angle_text": "forward",
    }
    dataset = TrajNewDataset(None)
    dataset.split = "val_unseen"
    episode = dataset._build_episode(item, 3)
    assert episode.episode_id == "2619:0_0:3"
    assert episode.aux_info["raw_index"] == 3
    assert episode.aux_info["num_steps"] == 2
    assert episode.aux_info["heading"] == 337.0
    assert episode.instruction.instruction_text == "Go to the truck."

    item_bad = dict(item)
    item_bad["gt_path_corners"] = np.zeros((2, 3)).tolist()
    with pytest.raises(ValueError):
        dataset._build_episode(item_bad, 0)

    item_missing = dict(item)
    del item_missing["lat_ratio"]
    with pytest.raises(KeyError):
        dataset._build_episode(item_missing, 0)


def test_lng_ratio_falls_back_to_lat_ratio():
    quad = np.array([[0.0, 0.0], [0.0, 0.001], [-0.001, 0.001], [-0.001, 0.0]])
    item = {
        "gt_path_corners": [quad.tolist()],
        "gps_botm_left": [0.0, 0.0],
        "gps_top_right": [1.0, 1.0],
        "lat_ratio": 1e-5,
        "map_name": "x",
        "angle": 0,
    }
    dataset = TrajNewDataset(None)
    dataset.split = "val_seen"
    episode = dataset._build_episode(item, 0)
    assert episode.aux_info["lng_ratio"] == 1e-5
