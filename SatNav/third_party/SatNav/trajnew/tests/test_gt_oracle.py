#!/usr/bin/env python3
"""Tests for the teacher-forced (GT-state) metric oracle.

These cover the two pieces the oracle relies on:

* ``TrajNewSimulator.step({"hold": True})`` is a true no-op (bit-identical
  footprint, no ``STOP``), unlike a zero continuous action, whose altitude
  channel is quantised to whole metres by the reference encoding;
* :class:`trajnew.policies.gt_follower.GTPathFollowerPolicy` installs
  ``gt_path_corners[t]`` every step and stops on the final footprint, so the
  evaluator reports the analytic values of the metric stack.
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
from trajnew.measures import as_quad, inscribed_circle_iou  # noqa: E402
from trajnew.policies.gt_follower import GTPathFollowerPolicy  # noqa: E402
from trajnew.simulator import TrajNewSimulator  # noqa: E402

LIMIT = 20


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


@pytest.fixture(scope="module")
def sim(dataset) -> TrajNewSimulator:
    simulator = TrajNewSimulator(make_config(), dataset.scenes_dir)
    simulator.reset(dataset.episodes[0].scene_id)
    simulator.set_episode(dataset.episodes[0])
    return simulator


def test_hold_action_keeps_footprint_bit_identical(sim, dataset):
    quad = as_quad(dataset.episodes[0].aux_info["gt_path_corners"][1])
    sim.set_corners(quad)
    before = sim.get_corners().copy()

    sim.step({"hold": True})

    after = sim.get_corners()
    assert np.array_equal(after, before)
    assert inscribed_circle_iou(after, before) == pytest.approx(1.0)


def test_zero_continuous_action_is_not_bit_identical(sim, dataset):
    """Documents why ``hold`` exists: the altitude channel is quantised."""

    quad = as_quad(dataset.episodes[0].aux_info["gt_path_corners"][1])
    sim.set_corners(quad)
    before = sim.get_corners().copy()
    edge_m = float(np.linalg.norm(quad[1] - quad[0])) * 11.13e4
    ratio = min(max((edge_m - 10.0) / 640.0, 0.0), 1.0)

    sim.step({"forward": 0.0, "right": 0.0, "altitude": ratio})

    assert not np.array_equal(sim.get_corners(), before)


def test_gt_policy_walks_every_ground_truth_footprint(sim, dataset):
    episode = dataset.episodes[0]
    corners = [as_quad(q) for q in episode.aux_info["gt_path_corners"]]
    sim.set_corners(corners[0])

    policy = GTPathFollowerPolicy()
    context = SimpleNamespace(simulator=sim, episode=episode, max_steps=15)
    policy.reset(context)

    seen = [sim.get_corners().copy()]
    for _ in range(len(corners)):
        step = policy.act({})
        if step.action == "STOP":
            break
        sim.step(step.action)
        seen.append(sim.get_corners().copy())

    assert len(seen) == len(corners)
    for installed, expected in zip(seen, corners):
        assert np.array_equal(installed, expected)
    assert policy.act({}).action == "STOP"
