#!/usr/bin/env python3
"""Tests for :class:`trajnew.policies.teacher_follower.DiscreteTeacherFollowerPolicy`.

The discrete teacher replays the same greedy waypoint planner that renders the
SwiftVLN SFT trajectories, but every action really moves the simulator.  These
tests pin the two properties the evaluation relies on:

* it only emits the four discrete actions (never a continuous dict, never
  ``hold``), so its rollout is a lower bound that SwiftVLN itself can achieve;
* it converges onto the goal *centre* (the 10 m grid lands within a few metres)
  while being unable to change the footprint size - which is exactly why the
  discrete action space caps the IoU-based success at ~46 % on val_unseen.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

SATNAV_ROOT = Path(__file__).resolve().parents[2]
if str(SATNAV_ROOT) not in sys.path:
    sys.path.insert(0, str(SATNAV_ROOT))

from trajnew.dataset import DEFAULT_ANNO_DIR, DEFAULT_SCENES_DIR, TrajNewDataset  # noqa: E402
from trajnew.measures import (  # noqa: E402
    as_quad,
    inscribed_circle_iou,
    quad_centre,
    quad_edge_m,
)
from trajnew.policies.teacher_follower import DiscreteTeacherFollowerPolicy  # noqa: E402
from trajnew.simulator import TrajNewSimulator  # noqa: E402

LIMIT = 10
DISCRETE_ACTIONS = {"MOVE_FORWARD", "TURN_LEFT", "TURN_RIGHT", "STOP"}


def make_config():
    from omegaconf import OmegaConf

    return OmegaConf.create(
        {
            "SIMULATOR": {
                "TYPE": "trajnew",
                "CLASS": "trajnew.simulator.TrajNewSimulator",
                "VIEW_SIZE": 224,
                "FORWARD_STEP_SIZE": 10.0,
                "TURN_ANGLE": 15.0,
                "MIN_ALTITUDE": 10.0,
                "MAX_ALTITUDE": 650.0,
                "MAP_CACHE_SIZE": 2,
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


def _rollout(dataset, index: int, max_steps: int = 200):
    episode = dataset.episodes[index]
    simulator = TrajNewSimulator(make_config(), dataset.scenes_dir)
    simulator.reset(episode.scene_id)
    simulator.set_episode(episode)

    policy = DiscreteTeacherFollowerPolicy()
    context = SimpleNamespace(simulator=simulator, episode=episode, max_steps=max_steps)
    policy.reset(context)

    actions = []
    for _ in range(max_steps):
        step = policy.act({})
        actions.append(step.action)
        if step.action == "STOP":
            break
        simulator.step(step.action)
    return episode, simulator, actions


def test_teacher_emits_only_discrete_actions(dataset):
    _, _, actions = _rollout(dataset, 0)
    assert actions[-1] == "STOP"
    assert set(actions) <= DISCRETE_ACTIONS
    assert len(actions) > 5


def test_teacher_lands_on_the_goal_centre(dataset):
    episode, simulator, actions = _rollout(dataset, 0)
    goal = as_quad(episode.aux_info["gt_path_corners"][-1])
    distance_m = float(
        np.linalg.norm((quad_centre(simulator.get_corners()) - quad_centre(goal))) * 11.13e4
    )
    assert distance_m <= 6.0, (distance_m, len(actions))


def test_footprint_size_is_frozen_without_an_altitude_action(dataset):
    """No altitude channel => edge length stays at the start altitude.

    The greedy planner only ever emits the four discrete actions, so the edge
    length cannot change; the resulting IoU against a differently sized goal
    footprint is then bounded by the size ratio alone.
    """

    episode, simulator, _ = _rollout(dataset, 0)
    quads = [as_quad(q) for q in episode.aux_info["gt_path_corners"]]
    start_edge = quad_edge_m(quads[0])
    goal_edge = quad_edge_m(quads[-1])
    assert quad_edge_m(simulator.get_corners()) == pytest.approx(start_edge, rel=1e-6)

    size_only = (min(start_edge, goal_edge) / max(start_edge, goal_edge)) ** 2
    achieved = inscribed_circle_iou(simulator.get_corners(), quads[-1])
    assert achieved <= size_only + 1e-6


def test_seven_action_teacher_reaches_goal_with_matching_footprint(dataset):
    """The altitude pair is what lifts the ceiling: centre *and* size match."""

    from trajnew.policies.teacher_follower import SevenActionTeacherFollowerPolicy

    episode = dataset.episodes[0]
    simulator = TrajNewSimulator(make_config(), dataset.scenes_dir)
    simulator.reset(episode.scene_id)
    simulator.set_episode(episode)

    policy = SevenActionTeacherFollowerPolicy()
    context = SimpleNamespace(simulator=simulator, episode=episode, max_steps=300)
    policy.reset(context)

    actions = []
    for _ in range(300):
        step = policy.act({})
        actions.append(step.action)
        if step.action == "STOP":
            break
        simulator.step(step.action)

    goal = as_quad(episode.aux_info["gt_path_corners"][-1])
    assert actions[-1] == "STOP"
    assert len(actions) > 5
    assert inscribed_circle_iou(simulator.get_corners(), goal) >= 0.9
    assert set(actions) <= DISCRETE_ACTIONS | {
        "MOVE_FORWARD_LARGE",
        "MOVE_ALTITUDE_UP_SMALL",
        "MOVE_ALTITUDE_DOWN_SMALL",
    }
