#!/usr/bin/env python3
"""Tests for :mod:`trajnew.simulator` (SatNav simulator on traj_new)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

SATNAV_ROOT = Path(__file__).resolve().parents[2]
if str(SATNAV_ROOT) not in sys.path:
    sys.path.insert(0, str(SATNAV_ROOT))

from satnav.core.simulator import AgentState, Simulator  # noqa: E402
from satnav.sims import create_simulator  # noqa: E402
from trajnew import geometry  # noqa: E402
from trajnew.dataset import DEFAULT_ANNO_DIR, DEFAULT_SCENES_DIR, TrajNewDataset  # noqa: E402
from trajnew.simulator import ALL_ACTIONS, TrajNewSimulator  # noqa: E402

VIEW = (224, 224)
LIMIT = 60

def make_config(map_cache_size: int = 4):
    from omegaconf import OmegaConf

    return OmegaConf.create(
        {
            "SIMULATOR": {
                "TYPE": "trajnew",
                "CLASS": "trajnew.simulator.TrajNewSimulator",
                "VIEW_SIZE": VIEW[0],
                "FORWARD_STEP_SIZE": 10.0,
                "TURN_ANGLE": 15.0,
                "MIN_ALTITUDE": 10.0,
                "MAX_ALTITUDE": 650.0,
                "MAP_CACHE_SIZE": map_cache_size,
                "ALTITUDE_STEP": 50.0,
            },
            "DATASET": {
                "TYPE": "TrajNew",
                "SPLIT": "val_unseen",
                "ANNO_DIR": DEFAULT_ANNO_DIR,
                "SCENES_DIR": DEFAULT_SCENES_DIR,
                "LIMIT": LIMIT,
            },
        }
    )


@pytest.fixture(scope="module")
def dataset() -> TrajNewDataset:
    return TrajNewDataset(make_config().DATASET)


@pytest.fixture(scope="module")
def sim(dataset) -> TrajNewSimulator:
    simulator = create_simulator(make_config(), scenes_dir=DEFAULT_SCENES_DIR)
    simulator.set_episode(dataset.episodes[0])
    return simulator


@pytest.fixture(scope="module")
def scene_image(dataset) -> np.ndarray:
    path = dataset.episodes[0].scene_path
    if not Path(path).is_file():
        pytest.skip(f"map image not available: {path}")
    image = cv2.imread(path, 1)
    assert image is not None
    return image


def fresh_episode(sim: TrajNewSimulator, dataset: TrajNewDataset) -> None:
    """Restore episode 0 (exact GT quad) before a test."""
    sim.set_episode(dataset.episodes[0])


def n_steps(episode) -> int:
    return len(episode.aux_info["gt_path_corners"])


def degree_displacement(position_a, position_b) -> float:
    """Degree-space distance between two ``[lon, lat, ...]`` positions."""
    delta = np.asarray(position_b[:2], dtype=np.float64) - np.asarray(position_a[:2], dtype=np.float64)
    return float(np.linalg.norm(delta) * geometry.M_PER_DEG)


def synthetic_quad(centre, edge_m: float, heading: float = 0.0) -> np.ndarray:
    """Square footprint quad around ``(lat, lon)`` centre, MeanflowVLN order."""
    half = 0.5 * edge_m / geometry.M_PER_DEG
    radians = math.radians(heading)
    forward = np.array([math.cos(radians), math.sin(radians)]) * half
    side = np.array([-math.sin(radians), math.cos(radians)]) * half
    centre = np.asarray(centre, dtype=np.float64)
    return np.array(
        [centre + forward - side, centre + forward + side, centre - forward + side, centre - forward - side]
    )


@pytest.fixture
def synthetic_sim(tmp_path):
    """Simulator over a tiny synthetic map with a large ``[0, 1]`` degree bbox."""
    image = np.zeros((256, 256, 3), np.uint8)
    image[0::16, :] = 255
    image[:, 0::16] = 128
    path = tmp_path / "synthetic.png"
    assert cv2.imwrite(str(path), image)
    meta = {
        "gps_botm_left": [0.0, 0.0],
        "gps_top_right": [1.0, 1.0],
        "lat_ratio": 1.0 / 256.0,
        "lng_ratio": 1.0 / 256.0,
        "map_name": "synthetic",
    }
    simulator = TrajNewSimulator(make_config(map_cache_size=1).SIMULATOR, scenes_dir=str(tmp_path))
    simulator.register_scene_path("synthetic", str(path))
    simulator.register_scene_meta("synthetic", meta)
    simulator.reset("synthetic")
    return simulator, meta


# --------------------------------------------------------------------------- #
# construction through the SatNav factory
# --------------------------------------------------------------------------- #
def test_create_through_satnav_factory(sim, dataset):
    assert isinstance(sim, TrajNewSimulator)
    assert isinstance(sim, Simulator)
    assert sim.view_size == VIEW
    assert sim.forward_step_size == 10.0
    assert sim.turn_angle == 15.0
    assert sim.sensor_suite == {"rgb": {"width": VIEW[0], "height": VIEW[1]}}
    assert sim.action_space == list(ALL_ACTIONS)
    assert ALL_ACTIONS[:4] == ("STOP", "MOVE_FORWARD", "TURN_LEFT", "TURN_RIGHT")


def test_set_episode_installs_exact_gt_quad(sim, dataset):
    fresh_episode(sim, dataset)
    episode = dataset.episodes[0]
    gt = np.asarray(episode.aux_info["gt_path_corners"], dtype=np.float64)
    assert np.array_equal(sim.get_corners(), gt[0])
    assert sim.altitude == pytest.approx(geometry.edge_m(gt[0]))
    assert sim.heading == pytest.approx(geometry.heading(gt[0]), abs=1e-9)
    assert sim.scene_id == "2619"
    state = sim.get_agent_state()
    assert isinstance(state, AgentState)
    centre = gt[0].mean(axis=0)
    assert state.position[0] == pytest.approx(centre[1])
    assert state.position[1] == pytest.approx(centre[0])
    assert state.position[2] == pytest.approx(geometry.edge_m(gt[0]))
    assert state.rotation == pytest.approx(geometry.heading(gt[0]), abs=1e-9)


def test_reset_plus_set_agent_state_preserves_exact_quad(sim, dataset):
    """VLNTask.reset() calls reset() then set_agent_state(start, rotation)."""
    fresh_episode(sim, dataset)
    episode = dataset.episodes[0]
    gt = np.asarray(episode.aux_info["gt_path_corners"], dtype=np.float64)
    sim.reset(episode.scene_id)
    sim.set_agent_state(episode.start_position, episode.start_rotation)
    assert np.array_equal(sim.get_corners(), gt[0])
    assert sim.altitude == pytest.approx(episode.start_position[2])


def test_set_agent_state_changed_rotation_rebuilds_square(sim, dataset):
    fresh_episode(sim, dataset)
    episode = dataset.episodes[0]
    gt = np.asarray(episode.aux_info["gt_path_corners"], dtype=np.float64)
    sim.set_agent_state(episode.start_position, (episode.start_rotation + 10.0) % 360.0)
    corners = sim.get_corners()
    assert not np.array_equal(corners, gt[0])
    assert geometry.heading(corners) == pytest.approx(
        (episode.start_rotation + 10.0) % 360.0, abs=1e-6
    )
    assert geometry.edge_m(corners) == pytest.approx(episode.start_position[2], rel=1e-9)
    np.testing.assert_allclose(corners.mean(axis=0), gt[0].mean(axis=0), atol=1e-12)


def test_set_corners(sim, dataset):
    fresh_episode(sim, dataset)
    gt = np.asarray(dataset.episodes[0].aux_info["gt_path_corners"], dtype=np.float64)
    sim.set_corners(gt[-1])
    assert np.array_equal(sim.get_corners(), gt[-1])
    assert sim.altitude == pytest.approx(geometry.edge_m(gt[-1]))
    assert sim.heading == pytest.approx(geometry.heading(gt[-1]), abs=1e-9)

    sim.set_corners(gt[-1], heading=12.5)
    assert sim.get_agent_state().rotation == pytest.approx(12.5)

    with pytest.raises(ValueError):
        sim.set_corners(np.zeros((3, 2)))
    with pytest.raises(ValueError):
        broken = gt[0].copy()
        broken[0, 0] = np.nan
        sim.set_corners(broken)
    with pytest.raises(ValueError):
        sim.set_corners(np.zeros((4, 2)))


def test_step_before_episode_raises():
    simulator = TrajNewSimulator(make_config().SIMULATOR, scenes_dir=DEFAULT_SCENES_DIR)
    with pytest.raises(RuntimeError):
        simulator.step("MOVE_FORWARD")


# --------------------------------------------------------------------------- #
# observations
# --------------------------------------------------------------------------- #
def _meanflow_get_obs(scene_bgr, corners, meta, view_size=VIEW):
    """Inline port of MeanflowVLN env_mapdataset.SimulatorBatchMap._get_obs."""
    width, height = view_size
    dst = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype="float32")
    img_coord = np.array(corners)
    for index in range(4):
        lat, lon = corners[index]
        x = int(round((lon - meta["gps_botm_left"][1]) / meta["lat_ratio"]))
        y = int(round((meta["gps_top_right"][0] - lat) / meta["lat_ratio"]))
        img_coord[index] = (x, y)
    src = np.array(img_coord, dtype="float32")
    matrix = cv2.getPerspectiveTransform(src, dst)
    im_view = cv2.warpPerspective(scene_bgr, matrix, (width, height))
    return cv2.cvtColor(im_view, cv2.COLOR_BGR2RGB)


def test_observations_shape_dtype_deterministic(sim, dataset):
    fresh_episode(sim, dataset)
    first = sim.get_observations()
    second = sim.get_observations()
    assert set(first) == {"rgb"}
    rgb = first["rgb"]
    assert rgb.dtype == np.uint8
    assert rgb.shape == (VIEW[1], VIEW[0], 3)
    assert np.array_equal(rgb, second["rgb"])


def test_observation_matches_meanflow_reference_pixel_identical(sim, dataset, scene_image):
    fresh_episode(sim, dataset)
    episode = dataset.episodes[0]
    corners = episode.aux_info["gt_path_corners"][0]
    ours = sim.get_observations()["rgb"]
    reference = _meanflow_get_obs(scene_image, corners, episode.aux_info, VIEW)
    assert np.array_equal(ours, reference)

    # stepping preserves the same rendering contract
    sim.step("TURN_RIGHT")
    corners = sim.get_corners()
    reference = _meanflow_get_obs(scene_image, corners, episode.aux_info, VIEW)
    assert np.array_equal(sim.get_observations()["rgb"], reference)


def test_map_is_not_opened_before_first_observation(dataset, monkeypatch):
    simulator = TrajNewSimulator(make_config().SIMULATOR, scenes_dir=DEFAULT_SCENES_DIR)
    episode = dataset.episodes[0]
    simulator.set_episode(episode)
    simulator.reset(episode.scene_id)
    simulator.set_agent_state(episode.start_position, episode.start_rotation)
    simulator.get_agent_state()
    simulator.get_corners()

    def explode(*args, **kwargs):  # pragma: no cover - must not be called
        raise AssertionError("map must be opened lazily, on first observation")

    monkeypatch.setattr("trajnew.simulator.cv2.imread", explode)
    with pytest.raises(AssertionError):
        simulator.get_observations()


def test_lru_cache_and_close(dataset, scene_image):
    simulator = TrajNewSimulator(
        make_config(map_cache_size=2).SIMULATOR, scenes_dir=DEFAULT_SCENES_DIR
    )
    per_scene = {}
    for episode in dataset.episodes:
        per_scene.setdefault(episode.scene_id, episode)
        if len(per_scene) == 3:
            break
    if len(per_scene) < 3:
        pytest.skip("dataset slice does not contain three distinct maps")

    scene_ids = list(per_scene)
    for scene_id in scene_ids:
        simulator.set_episode(per_scene[scene_id])
        simulator.get_observations()
        assert len(simulator.cached_scene_ids) <= 2
    assert simulator.cached_scene_ids == scene_ids[1:]

    simulator.clear_cache()
    assert simulator.cached_scene_ids == []

    simulator.close()
    assert simulator.cached_scene_ids == []
    with pytest.raises(RuntimeError):
        simulator.get_observations()


# --------------------------------------------------------------------------- #
# motion (discrete)
# --------------------------------------------------------------------------- #
def test_five_move_forward_steps(sim, dataset):
    fresh_episode(sim, dataset)
    previous = sim.get_agent_state()
    heading = sim.heading
    altitude = sim.altitude
    for _ in range(5):
        obs = sim.step("MOVE_FORWARD")
        assert obs["rgb"].shape == (VIEW[1], VIEW[0], 3)
        state = sim.get_agent_state()
        # Motion happens in degree space: FORWARD_STEP_SIZE / M_PER_DEG.
        assert degree_displacement(previous.position, state.position) == pytest.approx(10.0, abs=1e-6)
        # Haversine metres differ from degree-metres away from the equator.
        step = sim.geodesic_distance(previous.position, state.position)
        assert 9.0 < step < 10.5, f"step moved {step} m"
        assert sim.heading == pytest.approx(heading, abs=1e-6)
        assert sim.altitude == pytest.approx(altitude, abs=1e-9)
        previous = state


def test_int_action_index_matches_action_list(sim, dataset):
    fresh_episode(sim, dataset)
    before = sim.get_agent_state()
    sim.step(0)  # STOP
    assert sim.get_agent_state().position == before.position

    sim.step(1)  # MOVE_FORWARD
    moved = sim.get_agent_state()
    assert degree_displacement(before.position, moved.position) == pytest.approx(10.0, abs=1e-6)

    heading = sim.heading
    sim.step(2)  # TURN_LEFT
    assert ((sim.heading - heading + 180.0) % 360.0) - 180.0 == pytest.approx(-15.0, abs=1e-6)
    sim.step(3)  # TURN_RIGHT
    assert ((sim.heading - heading + 180.0) % 360.0) - 180.0 == pytest.approx(0.0, abs=1e-6)


def test_turn_actions(sim, dataset):
    fresh_episode(sim, dataset)
    heading = sim.heading
    centre = sim.get_corners().mean(axis=0)
    sim.step("TURN_LEFT")
    assert ((sim.heading - heading + 180.0) % 360.0) - 180.0 == pytest.approx(-15.0, abs=1e-6)
    np.testing.assert_allclose(sim.get_corners().mean(axis=0), centre, atol=1e-12)

    sim.step("TURN_RIGHT")
    sim.step("TURN_RIGHT")
    assert ((sim.heading - heading + 180.0) % 360.0) - 180.0 == pytest.approx(15.0, abs=1e-6)


def test_altitude_actions(sim, dataset):
    fresh_episode(sim, dataset)
    altitude = sim.altitude
    sim.step("MOVE_ALTITUDE_UP")
    assert sim.altitude == pytest.approx(altitude + 50.0)
    assert geometry.edge_m(sim.get_corners()) == pytest.approx(altitude + 50.0, rel=1e-9)
    sim.step("MOVE_ALTITUDE_DOWN")
    assert sim.altitude == pytest.approx(altitude)
    assert geometry.edge_m(sim.get_corners()) == pytest.approx(altitude, rel=1e-9)


def test_altitude_clamping_on_synthetic_scene(synthetic_sim):
    simulator, _meta = synthetic_sim
    simulator.set_corners(synthetic_quad((0.5, 0.5), 100.0))
    for _ in range(20):
        simulator.step("MOVE_ALTITUDE_UP")
    assert simulator.altitude == 650.0
    assert geometry.edge_m(simulator.get_corners()) == pytest.approx(650.0, rel=1e-9)
    for _ in range(20):
        simulator.step("MOVE_ALTITUDE_DOWN")
    assert simulator.altitude == 10.0
    assert geometry.edge_m(simulator.get_corners()) == pytest.approx(10.0, rel=1e-9)


def test_unknown_discrete_action_raises(sim):
    with pytest.raises(ValueError):
        sim.step("FLY_AWAY")


# --------------------------------------------------------------------------- #
# motion (continuous)
# --------------------------------------------------------------------------- #
def test_continuous_dict_forward(sim, dataset):
    fresh_episode(sim, dataset)
    before = sim.get_agent_state()
    altitude = sim.altitude
    edge_deg_now = geometry.edge_deg(sim.get_corners())
    sim.step({"forward": 1.0})
    after = sim.get_agent_state()
    # distance = |v| * edge_deg / 2 in degree space, i.e. half a footprint edge
    assert degree_displacement(before.position, after.position) == pytest.approx(
        edge_deg_now / 2.0 * geometry.M_PER_DEG, rel=1e-9
    )
    assert degree_displacement(before.position, after.position) == pytest.approx(
        altitude / 2.0, rel=1e-6
    )
    assert sim.heading == pytest.approx(before.rotation, abs=1e-6)
    assert sim.altitude == pytest.approx(altitude)


def test_continuous_dict_right_turns_ninety(sim, dataset):
    fresh_episode(sim, dataset)
    heading = sim.heading
    sim.step({"forward": 0.0, "right": 1.0})
    assert ((sim.heading - heading + 180.0) % 360.0) - 180.0 == pytest.approx(90.0, abs=1e-6)


def test_continuous_raw_sequence(sim, dataset):
    fresh_episode(sim, dataset)
    before = sim.get_agent_state()
    edge_deg_now = geometry.edge_deg(sim.get_corners())
    sim.step([0.0, 1.0])
    assert degree_displacement(before.position, sim.get_agent_state().position) == pytest.approx(
        edge_deg_now / 2.0 * geometry.M_PER_DEG, rel=1e-9
    )


def test_continuous_altitude_component(sim, dataset):
    fresh_episode(sim, dataset)
    sim.step({"forward": 0.0, "altitude": 0.2344})
    assert sim.altitude == pytest.approx(round(0.2344 * 640) + 10)
    assert geometry.edge_m(sim.get_corners()) == pytest.approx(sim.altitude, rel=1e-9)


def test_stop_flag_does_not_move(sim, dataset):
    fresh_episode(sim, dataset)
    corners = sim.get_corners()
    sim.step({"stop": True})
    assert np.array_equal(sim.get_corners(), corners)


def test_bounds_rejection_freezes_footprint(synthetic_sim):
    simulator, meta = synthetic_sim
    quad = synthetic_quad((0.9985, 0.9975), 100.0)
    simulator.set_corners(quad)
    obs = simulator.step({"forward": 0.0, "right": 0.0, "altitude": 1.0})  # zoom out beyond map
    assert obs["rgb"].shape == (VIEW[1], VIEW[0], 3)
    assert np.array_equal(simulator.get_corners(), quad)
    centre = simulator.get_corners().mean(axis=0)
    assert meta["gps_botm_left"][0] < centre[0] < meta["gps_top_right"][0]
    assert meta["gps_botm_left"][1] < centre[1] < meta["gps_top_right"][1]


def test_forward_into_map_edge_is_rejected(synthetic_sim):
    simulator, meta = synthetic_sim
    quad = synthetic_quad((0.998, 0.5), 100.0)
    simulator.set_corners(quad)
    for _ in range(5):
        simulator.step("MOVE_FORWARD")
    centre = simulator.get_corners().mean(axis=0)
    assert meta["gps_botm_left"][0] < centre[0] < meta["gps_top_right"][0]
    assert meta["gps_botm_left"][1] < centre[1] < meta["gps_top_right"][1]


# --------------------------------------------------------------------------- #
# metric helpers
# --------------------------------------------------------------------------- #
def test_geodesic_distance(sim):
    one_degree_lat = sim.geodesic_distance([30.0, 46.0, 100.0], [30.0, 47.0, 100.0])
    assert one_degree_lat == pytest.approx(2 * math.pi * 6371000.0 / 360.0, rel=1e-9)
    assert sim.geodesic_distance([30.0, 46.0, 10.0], [30.0, 46.0, 650.0]) == 0.0


def test_is_navigable(sim, dataset):
    fresh_episode(sim, dataset)
    state = sim.get_agent_state()
    assert sim.is_navigable(state.position)
    assert not sim.is_navigable([0.0, 0.0, 100.0])


def test_repr_and_properties(sim, dataset):
    fresh_episode(sim, dataset)
    assert "TrajNewSimulator" in repr(sim)
    assert sim.episode is dataset.episodes[0]
    assert isinstance(sim.cached_scene_ids, list)
