#!/usr/bin/env python3
"""Offline tests for TrajNewTask, the fake-simulator contract, and the
official SatNav Evaluator end-to-end path (no .tif, no GPU)."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from omegaconf import OmegaConf

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from satnav.core.env import Env  # noqa: E402
from satnav.core.episode import (  # noqa: E402
    InstructionData,
    NavigationGoal,
    VLNEpisode,
)
from satnav.core.simulator import AgentState, Position3D, Simulator  # noqa: E402
from satnav.core.utils import geodesic_distance  # noqa: E402
from satnav.evaluation import EvaluationConfig, Evaluator, PolicyStep  # noqa: E402
from satnav.task.actions import Action  # noqa: E402

from trajnew.measures import (  # noqa: E402
    METRIC_KEYS,
    as_quad,
    build_square_quad,
    quad_centre,
    quad_edge_m,
    quad_heading,
)
from trajnew.policies.goal_follower import GoalFollowerPolicy  # noqa: E402
from trajnew.task import TrajNewTask  # noqa: E402

M_PER_DEG = 11.13e4
_ALT_ACTIONS = ("MOVE_ALTITUDE_UP", "MOVE_ALTITUDE_DOWN")


# ---------------------------------------------------------------------------
# Fake simulator implementing the CONTRACT section 4 API
# ---------------------------------------------------------------------------


class FakeSimulator(Simulator):
    """In-memory simulator: square footprint, centre-degree continuous actions.

    It implements just enough of the contract to exercise the task/metrics
    stack: ``set_episode`` adopts the GT start footprint, ``step`` decodes
    semantic continuous actions (``forward``/``right``/``altitude``) with the
    settled formula, and ``get_corners`` exposes the current quad.
    """

    def __init__(self, config=None, scenes_dir=None, view_size: int = 8) -> None:
        self._config = config
        self._view_size = int(view_size)
        self._corners: np.ndarray | None = None
        self._position = Position3D([0.0, 0.0, 10.0])
        self._rotation = 0.0
        self._episode = None
        self._scene_paths: dict[str, str] = {}

    # -- episode / scene plumbing -----------------------------------------
    def set_episode(self, episode: VLNEpisode) -> None:
        self._episode = episode
        self._corners = as_quad(episode.aux_info["gt_path_corners"][0])
        self._sync_pose_from_quad()

    def reset(self, scene_id: str):
        return {}

    def register_scene_path(self, scene_id: str, scene_path: str) -> None:
        self._scene_paths[scene_id] = scene_path

    def close(self) -> None:
        return None

    # -- pose --------------------------------------------------------------
    def _sync_pose_from_quad(self) -> None:
        centre = quad_centre(self._corners)
        self._position = Position3D(
            [float(centre[1]), float(centre[0]), float(quad_edge_m(self._corners))]
        )
        self._rotation = float(quad_heading(self._corners))

    def _rebuild(self, centre, edge_m: float, heading_deg: float) -> None:
        self._corners = build_square_quad(
            (float(centre[0]), float(centre[1])), float(edge_m), float(heading_deg)
        )
        self._sync_pose_from_quad()

    def get_agent_state(self) -> AgentState:
        return AgentState(self._position, self._rotation)

    def set_agent_state(self, position, rotation: float) -> None:
        self._position = Position3D([float(v) for v in position])
        self._rotation = float(rotation)
        self._corners = build_square_quad(
            (float(position[1]), float(position[0])),
            float(position[2]),
            float(rotation),
        )

    def get_corners(self) -> np.ndarray:
        if self._corners is None:
            raise RuntimeError("FakeSimulator has no footprint before set_episode")
        return self._corners.copy()

    # -- actions -----------------------------------------------------------
    def step(self, action):
        if self._corners is None:
            raise RuntimeError("FakeSimulator.step() before set_episode()")
        if isinstance(action, str):
            self._step_discrete(action)
        elif isinstance(action, dict):
            if action.get("stop"):
                return self.get_observations()
            self._step_continuous(
                float(action.get("forward", 0.0)),
                float(action.get("right", 0.0)),
                action.get("altitude"),
            )
        elif isinstance(action, (list, tuple)):
            # MeanflowVLN raw order: [lateral, forward, altitude?].
            values = list(action)
            forward = float(values[1]) if len(values) > 1 else 0.0
            right = float(values[0]) if values else 0.0
            altitude = values[2] if len(values) > 2 else None
            self._step_continuous(forward, right, altitude)
        else:  # pragma: no cover - task validates types first
            raise TypeError(action)
        return self.get_observations()

    def _step_discrete(self, action: str) -> None:
        if action == Action.STOP:
            return
        if action == Action.MOVE_FORWARD:
            self._translate(10.0, self._rotation)
        elif action == Action.TURN_LEFT:
            self._rebuild(
                quad_centre(self._corners),
                quad_edge_m(self._corners),
                self._rotation - 15.0,
            )
        elif action == Action.TURN_RIGHT:
            self._rebuild(
                quad_centre(self._corners),
                quad_edge_m(self._corners),
                self._rotation + 15.0,
            )
        elif action == "MOVE_ALTITUDE_UP":
            self._rebuild(
                quad_centre(self._corners), quad_edge_m(self._corners) + 50.0, self._rotation
            )
        elif action == "MOVE_ALTITUDE_DOWN":
            self._rebuild(
                quad_centre(self._corners), quad_edge_m(self._corners) - 50.0, self._rotation
            )
        else:
            raise ValueError(action)

    def _step_continuous(self, forward: float, right: float, altitude) -> None:
        centre = quad_centre(self._corners)
        half_edge_deg = 0.5 * float(np.linalg.norm(self._corners[0] - self._corners[1]))
        distance_deg = math.hypot(forward, right) * half_edge_deg
        theta_deg = math.degrees(math.atan2(right, forward)) % 360.0
        heading = (self._rotation + theta_deg) % 360.0

        edge_m = quad_edge_m(self._corners)
        if altitude is not None:
            edge_m = min(650.0, max(10.0, 10.0 + 640.0 * float(altitude)))

        centre = centre + np.array(
            [distance_deg * math.cos(math.radians(heading)),
             distance_deg * math.sin(math.radians(heading))]
        )
        self._rebuild(centre, edge_m, heading)

    def _translate(self, distance_m: float, heading_deg: float) -> None:
        centre = quad_centre(self._corners)
        distance_deg = distance_m / M_PER_DEG
        heading = math.radians(heading_deg)
        centre = centre + np.array(
            [distance_deg * math.cos(heading), distance_deg * math.sin(heading)]
        )
        self._rebuild(centre, quad_edge_m(self._corners), heading_deg)

    # -- observations ------------------------------------------------------
    def get_observations(self):
        return {"rgb": np.zeros((self._view_size, self._view_size, 3), dtype=np.uint8)}

    def geodesic_distance(self, position_a, position_b) -> float:
        return float(geodesic_distance(position_a, position_b))

    def is_navigable(self, position) -> bool:
        return True

    @property
    def sensor_suite(self):
        return {"rgb": {"width": self._view_size, "height": self._view_size}}

    @property
    def action_space(self):
        return list(Action.ALL_ACTIONS) + list(_ALT_ACTIONS)


class FakeDataset:
    """Minimal dataset object accepted by :class:`satnav.core.env.Env`."""

    def __init__(self, episodes, scenes_dir: Path) -> None:
        self.episodes = list(episodes)
        self.scenes_dir = str(scenes_dir)
        self.split = "val_unseen"

    def get_episode_iterator(self):
        return iter(self.episodes)


# ---------------------------------------------------------------------------
# Episodes / config helpers
# ---------------------------------------------------------------------------


def _straight_gt(steps: int = 2, step_m: float = 40.0, edge_m: float = 100.0):
    start = build_square_quad((46.5, 30.75), edge_m, heading_deg=0.0)
    return [start + np.array([index * step_m / M_PER_DEG, 0.0]) for index in range(steps + 1)]


def _turn_gt(steps_m: float = 40.0, edge_m: float = 100.0):
    start = build_square_quad((46.5, 30.75), edge_m, heading_deg=0.0)
    north = start + np.array([steps_m / M_PER_DEG, 0.0])
    east = north + np.array([0.0, steps_m / M_PER_DEG])
    return [start, north, east]


def _episode(gt, index: int) -> VLNEpisode:
    start_centre = quad_centre(gt[0])
    goal_centre = quad_centre(gt[-1])
    return VLNEpisode(
        episode_id=f"2619:0_0:{index}",
        scene_id="2619",
        start_position=[
            float(start_centre[1]),
            float(start_centre[0]),
            float(quad_edge_m(gt[0])),
        ],
        start_rotation=float(quad_heading(gt[0])),
        goals=[
            NavigationGoal(
                [
                    float(goal_centre[1]),
                    float(goal_centre[0]),
                    float(quad_edge_m(gt[-1])),
                ]
            )
        ],
        reference_path=[
            [
                float(quad_centre(quad)[1]),
                float(quad_centre(quad)[0]),
                float(quad_edge_m(quad)),
            ]
            for quad in gt
        ],
        instruction=InstructionData("fly to the target"),
        trajectory_id=f"0_{index}",
        trajectory_type="TrajNew",
        trajectory_subtype="0",
        aux_info={
            "gt_path_corners": [np.asarray(quad).tolist() for quad in gt],
            "map_name": "2619",
            "split": "val_unseen",
        },
        split="val_unseen",
        scene_path="/tmp/nonexistent/2619.tif",
    )


def _task_config(**overrides):
    data = {
        "SUCCESS_DISTANCE": 10.0,
        "POSSIBLE_ACTIONS": list(Action.ALL_ACTIONS),
        "MEASUREMENTS": [],
        "IOU_THRESHOLD": 0.6,
        "REQUIRE_STOP": False,
    }
    data.update(overrides)
    return OmegaConf.create(data)


def _task() -> tuple[TrajNewTask, FakeSimulator]:
    simulator = FakeSimulator()
    task = TrajNewTask(_task_config(), simulator)
    task.reset(_episode(_straight_gt(), 0))
    return task, simulator


# ---------------------------------------------------------------------------
# Task behaviour
# ---------------------------------------------------------------------------


def test_get_metrics_before_reset_returns_zeros() -> None:
    simulator = FakeSimulator()
    task = TrajNewTask(_task_config(), simulator)
    metrics = task.get_metrics()
    assert list(metrics) == list(METRIC_KEYS)
    assert all(value == 0.0 for value in metrics.values())


def test_reset_then_metrics_before_any_step() -> None:
    task, simulator = _task()
    metrics = task.get_metrics()

    assert list(metrics) == list(METRIC_KEYS)
    assert all(math.isfinite(value) for value in metrics.values())
    assert metrics["path_length"] == pytest.approx(0.0, abs=1e-9)
    assert metrics["distance_to_goal"] == pytest.approx(80.0, abs=1e-3)
    assert metrics["gt_net_length"] == pytest.approx(80.0, abs=1e-3)
    assert metrics["gt_length"] == pytest.approx(80.0, abs=1e-3)
    assert metrics["gp"] == pytest.approx(0.0, abs=1e-3)
    assert metrics["success"] == 0.0
    assert metrics["sr"] == 0.0
    assert metrics["spl_percent"] == 0.0

    observations = task.get_observations()
    assert set(observations) == {"rgb", "instruction", "agent_pose"}
    assert observations["instruction"]["text"] == "fly to the target"
    assert task.is_stop_called is False


def test_discrete_forward_action() -> None:
    task, _ = _task()
    task.step(Action.MOVE_FORWARD)
    metrics = task.get_metrics()
    assert metrics["path_length"] == pytest.approx(10.0, abs=1e-3)
    assert metrics["distance_to_goal"] == pytest.approx(70.0, abs=1e-3)
    assert metrics["gp"] == pytest.approx(10.0, abs=1e-3)
    assert len(task.metric_state.path_corners) == 2


def test_continuous_dict_action_is_accepted() -> None:
    task, simulator = _task()
    start = task.get_observations()  # noqa: F841 - sanity that obs exist
    task.step({"forward": 1.0, "right": 0.0, "altitude": (100.0 - 10.0) / 640.0})

    metrics = task.get_metrics()
    # hypot(1, 0) * half-edge (50 m) = 50 m north.
    assert metrics["path_length"] == pytest.approx(50.0, abs=1e-3)
    # AgentState.position is [lon, lat, altitude].
    position = simulator.get_agent_state().position.tolist()
    assert position[1] == pytest.approx(46.5 + 50.0 / M_PER_DEG, abs=1e-9)
    assert position[0] == pytest.approx(30.75, abs=1e-9)
    assert position[2] == pytest.approx(100.0, abs=1e-6)


def test_continuous_list_action_is_accepted() -> None:
    task, _ = _task()
    task.step([0.0, 1.0])  # raw MeanflowVLN order [lateral, forward]
    assert task.get_metrics()["path_length"] == pytest.approx(50.0, abs=1e-3)


def test_stop_action_sets_flag_for_string_and_dict() -> None:
    task, _ = _task()
    task.step(Action.STOP)
    assert task.is_stop_called is True

    task2, _ = _task()
    task2.step({"stop": True})
    assert task2.is_stop_called is True


def test_invalid_discrete_action_raises() -> None:
    task, _ = _task()
    with pytest.raises(ValueError):
        task.step("MOVE_SIDEWAYS")
    with pytest.raises(TypeError):
        task.step(object())


def test_require_stop_config_is_honoured() -> None:
    simulator = FakeSimulator()
    task = TrajNewTask(_task_config(REQUIRE_STOP=True), simulator)
    assert task.require_stop is True
    task.reset(_episode(_straight_gt(), 0))
    assert task.get_metrics()["success"] == 0.0


def test_metric_consistency_identities() -> None:
    task, _ = _task()
    task.step({"forward": 0.5, "right": 0.0, "altitude": None})
    metrics = task.get_metrics()

    assert metrics["sr"] == pytest.approx(100.0 * metrics["success"], abs=1e-9)
    assert metrics["oracle_sr"] == pytest.approx(100.0 * metrics["oracle_success"], abs=1e-9)
    assert metrics["spl_percent"] == pytest.approx(100.0 * metrics["spl"], abs=1e-9)
    assert metrics["gp"] == pytest.approx(
        metrics["gt_net_length"] - metrics["distance_to_goal"], abs=1e-6
    )


def test_task_metrics_match_evaluate_path() -> None:
    from trajnew.measures import evaluate_path

    task, _ = _task()
    task.step({"forward": 1.0, "right": 0.0, "altitude": None})
    state = task.metric_state
    result = evaluate_path(state.path_corners, state.gt_corners)
    metrics = task.get_metrics()
    # `evaluate_path` returns MeanflowVLN's 9 raw keys; the flat metric dict
    # also derives sr / spl_percent / oracle_sr / distance_to_goal from them.
    result["path_length"] = result.pop("trajectory_lengths")
    assert set(result) == {
        "path_length",
        "iou",
        "gp",
        "oracle_gp",
        "success",
        "oracle_success",
        "gt_length",
        "spl",
        "gt_net_length",
    }
    for key, value in result.items():
        assert metrics[key] == pytest.approx(value, abs=1e-9, rel=1e-9)


# ---------------------------------------------------------------------------
# Official Evaluator end-to-end (fake dataset + fake simulator + policy)
# ---------------------------------------------------------------------------


def _env_config() -> object:
    return OmegaConf.create(
        {
            "ENVIRONMENT": {"MAX_EPISODE_STEPS": 5},
            "SIMULATOR": {"TYPE": "fake", "VIEW_SIZE": 8},
            "TASK": {
                "CLASS": "trajnew.task.TrajNewTask",
                "SUCCESS_DISTANCE": 10.0,
                "POSSIBLE_ACTIONS": list(Action.ALL_ACTIONS),
                "MEASUREMENTS": [],
                "IOU_THRESHOLD": 0.6,
                "REQUIRE_STOP": False,
            },
            "DATASET": {"TYPE": "TrajNew", "SPLIT": "val_unseen"},
        }
    )


def test_official_evaluator_two_episodes(tmp_path, monkeypatch) -> None:
    import satnav.core.env as env_module

    config = _env_config()
    monkeypatch.setattr(
        env_module, "create_simulator", lambda cfg, scenes_dir=None: FakeSimulator(cfg)
    )

    episodes = [
        _episode(_straight_gt(steps=2, step_m=40.0), 0),
        _episode(_straight_gt(steps=1, step_m=50.0), 1),
    ]
    dataset = FakeDataset(episodes, scenes_dir=tmp_path)
    env = Env(config, dataset=dataset)

    output_dir = tmp_path / "eval"
    evaluation = Evaluator(
        environment=env,
        policy=GoalFollowerPolicy(iou_threshold=0.6, mode="continuous"),
        config=EvaluationConfig(
            output_dir=output_dir,
            split="val_unseen",
            policy_id="goal_follower",
            max_steps=5,
        ),
    )
    summary = evaluation.run()

    assert summary["record_count"] == 2
    assert summary["unique_record_count"] == 2
    assert summary["metrics"]["sr"] == pytest.approx(100.0, abs=1e-6)
    assert summary["metrics"]["spl_percent"] == pytest.approx(100.0, abs=1e-6)
    assert summary["metrics"]["iou"] == pytest.approx(1.0, abs=1e-6)
    assert summary["metrics"]["gp"] == pytest.approx(65.0, abs=1e-3)
    assert summary["metrics"]["oracle_gp"] == pytest.approx(65.0, abs=1e-3)
    assert summary["metrics"]["path_length"] == pytest.approx(65.0, abs=1e-3)

    episodes_path = output_dir / "rank_00000" / "episodes.jsonl"
    assert episodes_path.exists()
    records = [
        json.loads(line)
        for line in episodes_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(records) == 2
    assert all(record["status"] == "ok" for record in records)
    assert all(record["steps_taken"] > 0 for record in records)
    # MeanflowVLN-style final metrics must be present in every record.
    for record in records:
        assert set(record["metrics"]) >= set(METRIC_KEYS)

    # Report script renders the same run.
    from trajnew.scripts.report import build_report

    report = build_report(summary, output_dir, per_episode=True)
    assert "SR" in report and "SPL" in report
    assert "100" in report


def test_policy_stops_once_success_is_reached() -> None:
    config = _env_config()
    simulator = FakeSimulator()
    task = TrajNewTask(config.TASK, simulator)
    episode = _episode(_straight_gt(), 0)
    task.reset(episode)

    context = type(
        "Context",
        (),
        {
            "episode": episode,
            "simulator": simulator,
            "max_steps": 5,
            "agent_state": simulator.get_agent_state(),
        },
    )()
    policy = GoalFollowerPolicy(iou_threshold=0.6, mode="continuous")
    policy.reset(context)

    for _ in range(5):
        policy_step = policy.act(task.get_observations())
        assert isinstance(policy_step, PolicyStep)
        if policy_step.action == Action.STOP:
            break
        task.step(policy_step.action)
    assert policy_step.action == Action.STOP
    assert policy._finished is True
    assert task.get_metrics()["success"] == 1.0
    assert task.get_metrics()["spl_percent"] == pytest.approx(100.0, abs=1e-6)
