#!/usr/bin/env python3
"""Tests for :mod:`trajnew.geometry` (MeanflowVLN-faithful geometry + rendering)."""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

SATNAV_ROOT = Path(__file__).resolve().parents[2]
if str(SATNAV_ROOT) not in sys.path:
    sys.path.insert(0, str(SATNAV_ROOT))

from trajnew import geometry  # noqa: E402
from trajnew.dataset import TrajNewDataset  # noqa: E402

VIEW = (224, 224)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def make_config(split: str = "val_unseen", limit: int = 4):
    from omegaconf import OmegaConf

    return OmegaConf.create(
        {
            "DATASET": {
                "TYPE": "TrajNew",
                "SPLIT": split,
                "LIMIT": limit,
            }
        }
    )


def square_quad(latitude: float, longitude: float, edge_m: float, heading: float) -> np.ndarray:
    """Annotation-style quad (front-right, front-left, back-left, back-right)."""
    half = 0.5 * edge_m / 111300.0
    radians = math.radians(heading)
    forward = np.array([math.cos(radians), math.sin(radians)]) * half
    side = np.array([-math.sin(radians), math.cos(radians)]) * half
    centre = np.array([latitude, longitude])
    return np.array(
        [centre + forward - side, centre + forward + side, centre - forward + side, centre - forward - side]
    )


META = {
    "gps_botm_left": [0.0, 0.0],
    "gps_top_right": [1.0, 1.0],
    "lat_ratio": 1e-5,
    "lng_ratio": 1e-5,
}


# --------------------------------------------------------------------------- #
# cardinal directions and derived views
# --------------------------------------------------------------------------- #
def test_m_per_deg():
    assert geometry.M_PER_DEG == pytest.approx(111300.0, rel=1e-15)


def test_get_direction_cardinals():
    assert geometry.get_direction([0.0, 0.0], [1.0, 0.0]) == pytest.approx(0.0, abs=1e-9)  # north
    assert geometry.get_direction([0.0, 0.0], [0.0, 1.0]) == pytest.approx(90.0, abs=1e-9)  # east
    assert geometry.get_direction([0.0, 0.0], [-1.0, 0.0]) == pytest.approx(180.0, abs=1e-9)  # south
    assert geometry.get_direction([0.0, 0.0], [0.0, -1.0]) == pytest.approx(270.0, abs=1e-9)  # west
    assert geometry.get_direction([0.0, 0.0], [1.0, 1.0]) == pytest.approx(45.0, abs=1e-9)


def test_heading_and_edge_m_of_square():
    quad = square_quad(46.545, 30.755, 114.0, 30.0)
    assert geometry.heading(quad) == pytest.approx(30.0, abs=1e-9)
    assert geometry.edge_m(quad) == pytest.approx(114.0, rel=1e-10)
    assert geometry.edge_deg(quad) == pytest.approx(114.0 / 111300.0, rel=1e-10)
    np.testing.assert_allclose(geometry.centre(quad), [46.545, 30.755])


def test_gps_to_img_coords_origin_and_rounding():
    meta = {"gps_botm_left": [46.5, 30.7], "gps_top_right": [46.6, 30.8], "lat_ratio": 1e-5}
    x, y = geometry.gps_to_img_coords([46.6, 30.7], meta)
    assert (x, y) == (0, 0)
    x, y = geometry.gps_to_img_coords([46.5, 30.8], meta)
    assert (x, y) == (10000, 10000)
    # rounding, not truncation
    x, y = geometry.gps_to_img_coords([46.5 + 1.4e-5, 30.7 + 1.6e-5], meta)
    assert (x, y) == (2, 9999)


# --------------------------------------------------------------------------- #
# rendering vs an inline copy of MeanflowVLN _get_obs
# --------------------------------------------------------------------------- #
def _meanflow_gps_to_img_coords(gps, gps_botm_left, gps_top_right, lat_ratio):
    x = int(round((gps[1] - gps_botm_left[1]) / lat_ratio))
    y = int(round((gps_top_right[0] - gps[0]) / lat_ratio))
    return x, y


def _meanflow_get_obs(scene_bgr, corners, meta, view_size=VIEW):
    """Inline port of MeanflowVLN env_mapdataset.SimulatorBatchMap._get_obs."""
    width, height = view_size
    gps_botm_left = meta["gps_botm_left"]
    gps_top_right = meta["gps_top_right"]
    lat_ratio = meta["lat_ratio"]
    dst = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype="float32")
    view_area_corners = np.array(corners)
    img_coord = view_area_corners
    for index in range(4):
        img_coord[index] = _meanflow_gps_to_img_coords(
            view_area_corners[index], gps_botm_left, gps_top_right, lat_ratio
        )
    src = np.array(img_coord, dtype="float32")
    matrix = cv2.getPerspectiveTransform(src, dst)
    im_view = cv2.warpPerspective(scene_bgr, matrix, (width, height))
    return cv2.cvtColor(im_view, cv2.COLOR_BGR2RGB)


def _meanflow_move_view_corners(
    corners, angle, distance, altitude, gps_botm_left, gps_top_right, input_current_direction=None
):
    """Verbatim copy of MeanflowVLN agent.py::move_view_corners (lines 224-317).

    Kept byte-for-byte faithful (including the raw ``abs()`` heading-guard
    comparison) so the differential test pins our port against the reference.
    """

    def move_view_corner_forward(cs, change):
        new_cs = np.zeros((4, 2))
        new_cs[0] = cs[0] + (cs[0] - cs[3]) / np.linalg.norm((cs[3] - cs[0])) * change
        new_cs[1] = cs[1] + (cs[1] - cs[2]) / np.linalg.norm((cs[2] - cs[1])) * change
        new_cs[2] = cs[2] + (cs[1] - cs[2]) / np.linalg.norm((cs[2] - cs[1])) * change
        new_cs[3] = cs[3] + (cs[0] - cs[3]) / np.linalg.norm((cs[3] - cs[0])) * change
        return new_cs

    def rotation_anticlock(theta, p):
        radians = np.radians(theta)
        matrix = np.array([[np.cos(radians), np.sin(radians)], [-np.sin(radians), np.cos(radians)]])
        return np.dot(matrix, p)

    def change_corner(cs, change):
        new_cs = np.zeros((4, 2))
        new_cs[0] = cs[0] + (cs[0] - cs[1]) / np.linalg.norm((cs[1] - cs[0])) * change
        new_cs[0] += (cs[0] - cs[3]) / np.linalg.norm((cs[3] - cs[0])) * change
        new_cs[1] = cs[1] + (cs[1] - cs[0]) / np.linalg.norm((cs[1] - cs[0])) * change
        new_cs[1] += (cs[1] - cs[2]) / np.linalg.norm((cs[2] - cs[1])) * change
        new_cs[2] = cs[2] + (cs[2] - cs[3]) / np.linalg.norm((cs[2] - cs[3])) * change
        new_cs[2] += (cs[2] - cs[1]) / np.linalg.norm((cs[2] - cs[1])) * change
        new_cs[3] = cs[3] + (cs[3] - cs[2]) / np.linalg.norm((cs[2] - cs[3])) * change
        new_cs[3] += (cs[3] - cs[0]) / np.linalg.norm((cs[3] - cs[0])) * change
        return new_cs

    corners = np.array(corners)
    current_direction = round(geometry.get_direction(np.mean(corners, axis=0), (corners[0] + corners[1]) / 2)) % 360
    if input_current_direction is not None and abs(input_current_direction - current_direction) > 2:
        print("Warning: correcting the view area by:", input_current_direction - current_direction)
        angle += input_current_direction

    edge = np.linalg.norm(corners[1] - corners[0]) * 11.13 * 1e4
    change = 0.5 * (altitude - edge) / 11.13 / 1e4
    zoom_corners = change_corner(corners, change)
    if not (
        all(gps_botm_left[0] < zoom_corners[:, 0])
        and all(zoom_corners[:, 0] < gps_top_right[0])
        and all(gps_botm_left[1] < zoom_corners[:, 1])
        and all(zoom_corners[:, 1] < gps_top_right[1])
    ):
        return np.array(corners), current_direction
    corners = zoom_corners

    mean_im_coords = np.mean(corners, axis=0)
    centered = corners - mean_im_coords
    rotated = mean_im_coords + np.array([rotation_anticlock(-angle, corner) for corner in centered])
    if not (
        all(gps_botm_left[0] < rotated[:, 0])
        and all(rotated[:, 0] < gps_top_right[0])
        and all(gps_botm_left[1] < rotated[:, 1])
        and all(rotated[:, 1] < gps_top_right[1])
    ):
        return np.array(corners), current_direction
    corners = rotated

    moved = move_view_corner_forward(corners, distance)
    if (
        all(gps_botm_left[0] < moved[:, 0])
        and all(moved[:, 0] < gps_top_right[0])
        and all(gps_botm_left[1] < moved[:, 1])
        and all(moved[:, 1] < gps_top_right[1])
    ):
        return moved, (current_direction + angle) % 360
    return corners, (current_direction + angle) % 360


@pytest.fixture(scope="module")
def real_episode():
    dataset = TrajNewDataset(make_config("val_unseen", limit=4).DATASET)
    episode = dataset.episodes[0]
    meta = episode.aux_info
    map_path = Path(episode.scene_path)
    if not map_path.exists():
        pytest.skip(f"map image not available: {map_path}")
    scene = cv2.imread(str(map_path), 1)
    assert scene is not None
    return episode, scene


def test_render_matches_meanflow_reference_pixel_identical(real_episode):
    episode, scene = real_episode
    corners = episode.aux_info["gt_path_corners"][0]
    ours = geometry.render_corners(scene, corners, episode.aux_info, VIEW)
    reference = _meanflow_get_obs(scene, corners, episode.aux_info, VIEW)
    assert ours.dtype == np.uint8
    assert ours.shape == (VIEW[1], VIEW[0], 3)
    assert np.array_equal(ours, reference), "render_corners differs from MeanflowVLN _get_obs"


def test_render_is_deterministic_and_rgb(real_episode):
    episode, scene = real_episode
    corners = episode.aux_info["gt_path_corners"][0]
    first = geometry.render_corners(scene, corners, episode.aux_info, VIEW)
    second = geometry.render_corners(scene, corners, episode.aux_info, VIEW)
    assert np.array_equal(first, second)
    # BGR view must be the same warp with channels swapped
    bgr = geometry.render_corners_bgr(scene, corners, episode.aux_info, VIEW)
    assert np.array_equal(bgr, cv2.cvtColor(first, cv2.COLOR_RGB2BGR))


def test_render_accepts_view_size_override(real_episode):
    episode, scene = real_episode
    corners = episode.aux_info["gt_path_corners"][0]
    obs = geometry.render_corners(scene, corners, episode.aux_info, (128, 96))
    assert obs.shape == (96, 128, 3)


# --------------------------------------------------------------------------- #
# motion: zoom -> rotate -> move
# --------------------------------------------------------------------------- #
def test_zoom_noop_is_bit_identical():
    quad = square_quad(0.5, 0.5, 100.0, 17.0)
    moved, new_heading = geometry.move_view_corners(
        quad, 0.0, 0.0, geometry.edge_m(quad), META["gps_botm_left"], META["gps_top_right"]
    )
    assert np.array_equal(moved, quad)
    assert new_heading == 17


def test_zoom_scales_edge_to_altitude():
    quad = square_quad(0.5, 0.5, 100.0, 0.0)
    for target in (200.0, 50.0, 400.0):
        moved, _ = geometry.move_view_corners(
            quad, 0.0, 0.0, target, META["gps_botm_left"], META["gps_top_right"]
        )
        assert geometry.edge_m(moved) == pytest.approx(target, rel=1e-9)
        np.testing.assert_allclose(geometry.centre(moved), geometry.centre(quad), atol=1e-12)


def test_rotate_changes_heading_not_centre():
    quad = square_quad(0.5, 0.5, 100.0, 0.0)
    altitude = geometry.edge_m(quad)
    moved, new_heading = geometry.move_view_corners(
        quad, 90.0, 0.0, altitude, META["gps_botm_left"], META["gps_top_right"]
    )
    assert geometry.heading(moved) == pytest.approx(90.0, abs=1e-9)
    assert new_heading == 90
    assert geometry.edge_m(moved) == pytest.approx(altitude, rel=1e-9)
    np.testing.assert_allclose(geometry.centre(moved), geometry.centre(quad), atol=1e-12)

    left, _ = geometry.move_view_corners(
        quad, -15.0, 0.0, altitude, META["gps_botm_left"], META["gps_top_right"]
    )
    assert geometry.heading(left) == pytest.approx(345.0, abs=1e-9)


def test_move_translates_along_heading():
    quad = square_quad(0.5, 0.5, 100.0, 30.0)
    altitude = geometry.edge_m(quad)
    distance_deg = 0.001
    moved, new_heading = geometry.move_view_corners(
        quad, 0.0, distance_deg, altitude, META["gps_botm_left"], META["gps_top_right"]
    )
    delta = geometry.centre(moved) - geometry.centre(quad)
    radians = math.radians(30.0)
    np.testing.assert_allclose(
        delta, np.array([math.cos(radians), math.sin(radians)]) * distance_deg, atol=1e-12
    )
    assert geometry.edge_m(moved) == pytest.approx(altitude, rel=1e-9)
    assert new_heading == 30


def test_move_backwards_is_opposite():
    quad = square_quad(0.5, 0.5, 100.0, 30.0)
    altitude = geometry.edge_m(quad)
    moved, _ = geometry.move_view_corners(
        quad, 0.0, -0.001, altitude, META["gps_botm_left"], META["gps_top_right"]
    )
    delta = geometry.centre(moved) - geometry.centre(quad)
    assert delta[0] < 0.0 and delta[1] < 0.0


def test_bounds_rejection_keeps_corners_and_centre_inside():
    bl, tr = META["gps_botm_left"], META["gps_top_right"]
    quad = square_quad(0.999, 0.999, 100.0, 0.0)
    altitude = geometry.edge_m(quad)
    moved, new_heading = geometry.move_view_corners(quad, 0.0, 0.01, altitude, bl, tr)
    assert np.array_equal(moved, quad)
    centre = geometry.centre(moved)
    assert bl[0] < centre[0] < tr[0] and bl[1] < centre[1] < tr[1]
    assert new_heading == 0


def test_rotate_rejection_keeps_zoomed_corners_and_old_heading():
    # Map bbox [0, 1]^2.  The zoomed square fits, but rotating it by 45 deg grows
    # its axis-aligned extent from ``half`` to ``sqrt(2) * half`` and pokes the
    # east corner outside (a 90 deg rotation would map the square onto itself).
    bl, tr = META["gps_botm_left"], META["gps_top_right"]
    quad = square_quad(0.5, 0.9992, 100.0, 0.0)
    altitude = geometry.edge_m(quad)
    zoomed, _ = geometry.move_view_corners(quad, 0.0, 0.0, altitude + 50.0, bl, tr)
    moved, new_heading = geometry.move_view_corners(quad, 45.0, 0.01, altitude + 50.0, bl, tr)
    assert not np.array_equal(zoomed, quad)  # the zoom stage itself was accepted
    # Reference asymmetry: rotation rejected -> zoomed corners, unchanged heading.
    np.testing.assert_array_equal(moved, zoomed)
    assert new_heading == 0.0
    assert new_heading != pytest.approx(45.0)


def test_move_rejection_keeps_rotated_corners_and_advanced_heading():
    # Heading 0 -> rotate +90 (front becomes east) -> forward 0.5 edge is rejected
    # because the centre sits within one edge of the east map border.
    bl, tr = META["gps_botm_left"], META["gps_top_right"]
    quad = square_quad(0.5, 0.99925, 100.0, 0.0)
    distance_deg = 0.5 * geometry.edge_deg(quad)
    rotated, rotated_heading = geometry.move_view_corners(quad, 90.0, 0.0, geometry.edge_m(quad), bl, tr)
    moved, new_heading = geometry.move_view_corners(quad, 90.0, distance_deg, geometry.edge_m(quad), bl, tr)
    assert rotated_heading == 90.0
    np.testing.assert_array_equal(moved, rotated)
    assert new_heading == 90.0


def test_strict_boundary_counts_as_outside():
    bl, tr = META["gps_botm_left"], META["gps_top_right"]
    on_edge = square_quad(0.5, 0.5, 100.0, 0.0)
    on_edge[:, 1] = tr[1]  # corners exactly on the east map edge
    assert not geometry.corners_inside_bounds(on_edge, bl, tr, strict=True)
    assert geometry.corners_inside_bounds(on_edge, bl, tr, strict=False)


def test_heading_guard_uses_circular_difference():
    # Heading ~359.4 deg rounded to 359; current_heading 0.2 is only ~0.8 deg away
    # in circular terms, so no correction may be applied (the reference's raw
    # abs() comparison would wrongly add 0.2 to the angle).
    quad = square_quad(0.5, 0.5, 100.0, 359.4)
    altitude = geometry.edge_m(quad)
    moved, _ = geometry.move_view_corners(
        quad, 0.0, 0.0, altitude, META["gps_botm_left"], META["gps_top_right"], current_heading=0.2
    )
    assert np.array_equal(moved, quad)


# --------------------------------------------------------------------------- #
# continuous action decode
# --------------------------------------------------------------------------- #
def test_decode_continuous_action_direction_table():
    edge_deg = 100.0 / 111300.0
    cases = {
        (0.0, 1.0): 0.0,
        (1.0, 0.0): 90.0,
        (0.0, -1.0): 180.0,
        (-1.0, 0.0): 270.0,
    }
    for (lateral, forward), expected in cases.items():
        angle, distance_deg, altitude = geometry.decode_continuous_action([lateral, forward], edge_deg)
        assert angle == pytest.approx(expected, abs=1e-9)
        assert distance_deg == pytest.approx(1.0 * edge_deg / 2.0, rel=1e-12)
        assert altitude is None


def test_decode_continuous_action_scales_altitude():
    angle, _, altitude = geometry.decode_continuous_action([0.0, 1.0, 1.0], 0.001)
    assert angle == 0.0
    assert altitude == 650.0
    _, _, altitude = geometry.decode_continuous_action([0.0, 1.0, 0.0], 0.001)
    assert altitude == 10.0
    _, _, altitude = geometry.decode_continuous_action([0.0, 1.0, 0.4], 0.001)
    assert altitude == pytest.approx(round(0.4 * 640) + 10)


# --------------------------------------------------------------------------- #
# inscribed-circle IoU
# --------------------------------------------------------------------------- #
def test_iou_identical_quads_is_one():
    quad = square_quad(46.545, 30.755, 114.0, 337.0)
    assert geometry.compute_inscribed_circle_iou(quad, quad) == pytest.approx(1.0, abs=1e-9)


def test_iou_disjoint_quads_is_zero():
    a = square_quad(0.5, 0.5, 100.0, 0.0)
    b = square_quad(0.6, 0.6, 100.0, 0.0)
    assert geometry.compute_inscribed_circle_iou(a, b) == 0.0


@pytest.fixture(scope="module")
def fixture_cases():
    path = Path(__file__).resolve().parent / "fixtures" / "reference_cases.json"
    if not path.exists():
        pytest.skip(f"reference fixture not available: {path}")
    import json

    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def test_iou_matches_reference_fixture(fixture_cases):
    """Reproduce MeanflowVLN's IoU for fixture cases A, B, C, D."""
    gt = np.asarray(fixture_cases["gt_path_corners"], dtype=np.float64)
    expected = {case["name"]: case["expected"]["iou"] for case in fixture_cases["cases"]}

    assert geometry.compute_inscribed_circle_iou(gt[-1], gt[-1]) == pytest.approx(
        expected["A_path_equals_gt"], abs=1e-9
    )

    shifted = gt[-1].copy()
    shifted[:, 1] += 0.4 * geometry.edge_deg(gt[-1])
    assert geometry.compute_inscribed_circle_iou(shifted, gt[-1]) == pytest.approx(
        expected["B_last_corner_shifted_40pct_edge_east"], abs=1e-4
    )

    assert geometry.compute_inscribed_circle_iou(gt[1], gt[-1]) == pytest.approx(
        expected["C_stop_at_gt1"], abs=1e-4
    )
    assert geometry.compute_inscribed_circle_iou(gt[2], gt[-1]) == pytest.approx(
        expected["D_stop_at_gt2"], abs=1e-4
    )
    assert geometry.compute_inscribed_circle_iou(gt[0], gt[-1]) < 0.6


def test_iou_start_vs_goal_below_success_threshold():
    dataset = TrajNewDataset(make_config("val_unseen", limit=20).DATASET)
    checked = 0
    for episode in dataset.episodes:
        quads = episode.aux_info["gt_path_corners"]
        if len(quads) < 2:
            continue
        assert geometry.compute_inscribed_circle_iou(quads[0], quads[-1]) < 0.6
        checked += 1
    assert checked >= 15


# --------------------------------------------------------------------------- #
# import hygiene
# --------------------------------------------------------------------------- #
def test_randomised_differential_against_meanflow_move_view_corners():
    """20-50 random cases must match the verbatim reference bit-for-bit."""
    rng = np.random.default_rng(20211121)
    bl = np.array([46.40, 30.60])
    tr = np.array([46.70, 31.00])
    cases = 0
    for index in range(48):
        centre = np.array([rng.uniform(46.42, 46.68), rng.uniform(30.62, 30.98)])
        edge_m = rng.uniform(80.0, 300.0)
        heading = rng.uniform(0.0, 360.0)
        quad = square_quad(float(centre[0]), float(centre[1]), float(edge_m), float(heading))
        angle = float(rng.uniform(-180.0, 180.0))
        distance_deg = float(rng.uniform(0.0, 0.5 * edge_m)) / 111300.0
        altitude = float(rng.uniform(10.0, 650.0))

        # The reference's >2deg guard uses a raw abs() difference; passing a
        # heading (a) equal to the derived one and (b) a few degrees away from it
        # (both sides agree then) exercises the guard without its 0/360 quirk.
        derived = round(geometry.get_direction(quad.mean(axis=0), (quad[0] + quad[1]) / 2.0)) % 360
        if index % 3 == 0:
            current_heading = None
        elif index % 3 == 1:
            current_heading = float(derived)
        else:
            offset = rng.uniform(2.5, 8.0) * rng.choice([-1.0, 1.0])
            current_heading = float(derived) + float(offset)
            if not (10.0 <= derived <= 350.0):
                current_heading = float(derived)

        ours, our_heading = geometry.move_view_corners(
            quad, angle, distance_deg, altitude, bl, tr, current_heading=current_heading
        )
        reference, reference_heading = _meanflow_move_view_corners(
            quad, angle, distance_deg, altitude, bl, tr, input_current_direction=current_heading
        )
        np.testing.assert_array_equal(ours, reference, err_msg=f"case {index}")
        assert our_heading == reference_heading, f"case {index}: {our_heading} != {reference_heading}"
        cases += 1
    assert cases == 48


def test_import_trajnew_does_not_import_cv2_or_touch_maps():
    code = (
        "import sys, trajnew; "
        "print('cv2' in sys.modules, 'shapely' in sys.modules, 'torch' in sys.modules)"
    )
    import os

    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(SATNAV_ROOT),
        capture_output=True,
        text=True,
        env=dict(os.environ),
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "False False False"
