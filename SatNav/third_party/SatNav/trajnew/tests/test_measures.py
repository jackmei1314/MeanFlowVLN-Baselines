#!/usr/bin/env python3
"""Offline tests for trajnew.measures (MeanflowVLN parity + geometry)."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from trajnew.measures import (  # noqa: E402
    METRIC_KEYS,
    TrajNewMetricsState,
    as_quad,
    build_square_quad,
    contains_point,
    evaluate_path,
    inscribed_circle_iou,
    quad_edge_m,
)

_FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "reference_cases.json"
_M_PER_DEG = 11.13e4


def _load_fixture() -> dict:
    with _FIXTURE_PATH.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _gt_corners(fixture: dict) -> list:
    return [np.asarray(quad, dtype=np.float64) for quad in fixture["gt_path_corners"]]


def _assert_metric(name: str, actual: float, expected: float) -> None:
    if name == "iou":
        assert abs(actual - expected) <= 2e-4, f"iou {actual} != {expected}"
    elif expected == 0.0:
        assert abs(actual) <= 1e-6, f"{name} {actual} != 0"
    else:
        assert abs(actual - expected) <= max(1e-4 * abs(expected), 1e-6), (
            f"{name} {actual} != {expected}"
        )


# ---------------------------------------------------------------------------
# Golden numbers from MeanflowVLN's own `_eval_item`
# ---------------------------------------------------------------------------


def test_fixture_golden_cases() -> None:
    fixture = _load_fixture()
    gt = _gt_corners(fixture)

    edge_deg = float(np.linalg.norm(gt[-1][0] - gt[-1][1]))
    shifted_last = gt[-1].copy()
    shifted_last[:, 1] += 0.4 * edge_deg

    paths = {
        "A_path_equals_gt": list(gt),
        "B_last_corner_shifted_40pct_edge_east": gt[:-1] + [shifted_last],
        "C_stop_at_gt1": gt[:2],
        "D_stop_at_gt2": gt[:3],
    }

    for case in fixture["cases"]:
        result = evaluate_path(paths[case["name"]], gt, iou_threshold=0.6)
        for key, expected in case["expected"].items():
            _assert_metric(key, float(result[key]), float(expected))

    # gt_net_length is the straight start-centre -> goal-centre distance and
    # equals the annotation's `des_distance` (206 m).
    result_a = evaluate_path(gt, gt)
    assert result_a["gt_net_length"] == pytest.approx(fixture["gt_net_length"], abs=1e-3)
    assert result_a["gt_net_length"] == pytest.approx(
        fixture["episode"]["des_distance"], abs=1.0
    )


# ---------------------------------------------------------------------------
# Inscribed-circle geometry
# ---------------------------------------------------------------------------


def test_identical_quad_iou_is_one() -> None:
    quad = build_square_quad((46.5, 30.75), 100.0, heading_deg=0.0)
    assert inscribed_circle_iou(quad, quad) == pytest.approx(1.0, abs=1e-9)


def test_half_shifted_square_iou_matches_circle_formula() -> None:
    goal = build_square_quad((46.5, 30.75), 100.0, heading_deg=0.0)
    edge_deg = float(np.linalg.norm(goal[0] - goal[1]))
    predicted = goal + np.array([0.0, 0.5 * edge_deg])

    iou = inscribed_circle_iou(predicted, goal)
    assert iou > 0.0
    assert iou == pytest.approx(0.2430, abs=1e-3)

    # Hand formula for two equal circles (r = edge/2, d = edge/2).  Shapely's
    # default 8-segment buffer makes the inscribed "circles" 32-gons, so the
    # analytic lens value differs by ~1.4e-4.
    radius, offset = 50.0, 50.0
    intersection = 2.0 * radius**2 * math.acos(offset / (2.0 * radius)) - (
        offset / 2.0
    ) * math.sqrt(4.0 * radius**2 - offset**2)
    union = 2.0 * math.pi * radius**2 - intersection
    assert iou == pytest.approx(intersection / union, abs=1e-3)


def test_success_requires_bidirectional_containment() -> None:
    goal = build_square_quad((46.5, 30.75), 100.0, heading_deg=0.0)
    edge_deg = float(np.linalg.norm(goal[0] - goal[1]))

    # Shift the final quad by exactly half an edge east: its centre lands on
    # the goal polygon's boundary, which `Polygon.contains` rejects.
    predicted = goal + np.array([0.0, 0.5 * edge_deg])
    assert not contains_point(goal, predicted.mean(axis=0))

    # IoU (~0.243) is still above this (deliberately low) threshold, yet
    # success is 0.
    result = evaluate_path([goal, predicted], [goal, goal], iou_threshold=0.2)
    assert result["iou"] >= 0.2
    assert result["success"] == 0.0
    assert result["oracle_success"] == 1.0


def test_success_rejects_high_iou_without_containment(monkeypatch) -> None:
    import trajnew.measures as measures

    # Force a perfect IoU while the predicted centre is far outside the goal,
    # isolating the containment gate in the success rule.
    monkeypatch.setattr(measures, "inscribed_circle_iou", lambda a, b: 1.0)
    goal = build_square_quad((46.5, 30.75), 100.0, heading_deg=0.0)
    far = goal + np.array([0.0, 5.0 * float(np.linalg.norm(goal[0] - goal[1]))])

    result = measures.evaluate_path([goal, far], [goal, goal], iou_threshold=0.6)
    assert result["iou"] == 1.0
    assert result["success"] == 0.0
    assert result["oracle_success"] == 1.0


def test_require_stop_switches_success_only() -> None:
    gt = _gt_corners(_load_fixture())
    path = list(gt)

    free_stop = evaluate_path(path, gt, iou_threshold=0.6)
    stopped = evaluate_path(path, gt, iou_threshold=0.6, require_stop=True, stop_called=True)
    not_stopped = evaluate_path(
        path, gt, iou_threshold=0.6, require_stop=True, stop_called=False
    )

    assert free_stop["success"] == 1.0
    assert stopped["success"] == 1.0
    assert not_stopped["success"] == 0.0
    # IoU / oracle / SPL denominator bookkeeping must not depend on STOP.
    assert not_stopped["iou"] == stopped["iou"] == 1.0
    assert not_stopped["oracle_success"] == 1.0


# ---------------------------------------------------------------------------
# Path-length / GP formulas
# ---------------------------------------------------------------------------


def test_path_length_and_goal_progress_formulas() -> None:
    start = build_square_quad((46.5, 30.75), 100.0, heading_deg=0.0)
    goal = start + np.array([40.0 / _M_PER_DEG, 0.0])  # 40 m north

    at_start = evaluate_path([start], [start, goal])
    assert at_start["trajectory_lengths"] == pytest.approx(0.0, abs=1e-9)
    assert at_start["gt_length"] == pytest.approx(40.0, abs=1e-3)
    assert at_start["gt_net_length"] == pytest.approx(40.0, abs=1e-3)
    assert at_start["gp"] == pytest.approx(0.0, abs=1e-3)
    assert at_start["oracle_gp"] == pytest.approx(0.0, abs=1e-3)

    at_goal = evaluate_path([start, goal], [start, goal])
    assert at_goal["trajectory_lengths"] == pytest.approx(40.0, abs=1e-3)
    assert at_goal["gp"] == pytest.approx(40.0, abs=1e-3)
    assert at_goal["spl"] == pytest.approx(1.0, abs=1e-9)
    assert at_goal["success"] == 1.0


def test_evaluate_path_rejects_empty_inputs() -> None:
    quad = build_square_quad((46.5, 30.75), 100.0)
    with pytest.raises(ValueError):
        evaluate_path([], [quad])
    with pytest.raises(ValueError):
        evaluate_path([quad], [])


# ---------------------------------------------------------------------------
# Incremental state used by TrajNewTask
# ---------------------------------------------------------------------------


class _StubSimulator:
    def __init__(self, quad: np.ndarray) -> None:
        self.quad = as_quad(quad)

    def get_corners(self) -> np.ndarray:
        return self.quad.copy()

    def move_to(self, quad: np.ndarray) -> None:
        self.quad = as_quad(quad)


def _stub_episode(gt: list) -> SimpleNamespace:
    return SimpleNamespace(
        aux_info={"gt_path_corners": [quad.tolist() for quad in gt]},
        start_position=[0.0, 0.0, 100.0],
        start_rotation=0.0,
    )


def test_metrics_state_records_path_and_dedupes() -> None:
    start = build_square_quad((46.5, 30.75), 100.0, heading_deg=0.0)
    goal = start + np.array([40.0 / _M_PER_DEG, 0.0])
    gt = [start, goal]
    simulator = _StubSimulator(start)
    state = TrajNewMetricsState(iou_threshold=0.6)

    state.reset(_stub_episode(gt), simulator)
    initial = state.metrics()
    assert set(initial) == set(METRIC_KEYS)
    assert all(isinstance(initial[key], float) for key in METRIC_KEYS)
    assert initial["path_length"] == pytest.approx(0.0, abs=1e-9)
    assert initial["success"] == 0.0
    assert initial["sr"] == 0.0

    simulator.move_to(goal)
    state.update(simulator, "MOVE_FORWARD")
    after = state.metrics()
    assert after["path_length"] == pytest.approx(40.0, abs=1e-3)
    assert after["distance_to_goal"] == pytest.approx(0.0, abs=1e-3)
    assert after["gp"] == pytest.approx(40.0, abs=1e-3)
    assert after["success"] == 1.0
    assert after["spl_percent"] == pytest.approx(100.0, abs=1e-6)

    # The same footprint recorded twice must not add path length.
    state.update(simulator, "MOVE_FORWARD")
    assert len(state.path_corners) == 2
    assert state.metrics()["path_length"] == pytest.approx(40.0, abs=1e-3)

    # STOP is tracked for TASK.REQUIRE_STOP.
    state.update(simulator, {"stop": True})
    assert state.stop_called is True


def test_state_without_episode_returns_zero_metrics() -> None:
    state = TrajNewMetricsState()
    metrics = state.metrics()
    assert set(metrics) == set(METRIC_KEYS)
    assert all(value == 0.0 for value in metrics.values())


def test_quad_edge_and_centre_helpers() -> None:
    quad = build_square_quad((46.5, 30.75), 100.0, heading_deg=30.0)
    assert quad_edge_m(quad) == pytest.approx(100.0, rel=1e-9)
    centre = quad.mean(axis=0)
    assert centre[0] == pytest.approx(46.5, abs=1e-12)
    assert centre[1] == pytest.approx(30.75, abs=1e-12)
