"""The final's region and the course outside it (`traffic_scene.final`); "established", their composition with the
angle, is tested where it is composed (`vocabulary.established`, through `traffic_windows.established`:
`learning/ts_transformer/tests/test_post_separation.py`)."""

from __future__ import annotations

import numpy as np
import pytest

from final_approach.fas_geometry import course_halfwidth_m, fas_course_geometry
from traffic_scene.final import (
    ESTABLISHED_OUTER_M, OUTSIDE_SCALE, inside_final, on_course_outside,
    relative_to_threshold,
)

CONE = fas_course_geometry(3000.0)
FAF_M = 9000.0


def test_the_final_runs_from_the_threshold_to_the_faf_inside_the_cone():
    half = float(course_halfwidth_m(5000.0, CONE))
    before = np.array([-1.0, 0.0, 5000.0, 5000.0, 5000.0, FAF_M, FAF_M + 1.0])
    right = np.array([0.0, 0.0, half, -half, half + 1.0, 0.0, 0.0])
    assert inside_final(before, right, FAF_M, CONE).tolist() == [False, True, True, True, False, True, False]


def test_outside_the_faf_on_the_course_to_10_nm_within_half_scale():
    # D279: beyond the FAF, at most 10 NM before the threshold, within half the cone's full-scale half-width there
    at = 15000.0
    half = OUTSIDE_SCALE * float(course_halfwidth_m(at, CONE))
    before = np.array([at, at, at, ESTABLISHED_OUTER_M, ESTABLISHED_OUTER_M + 1.0, FAF_M])
    right = np.array([half, -half, half + 1.0, 0.0, 0.0, 0.0])
    assert on_course_outside(before, right, FAF_M, CONE).tolist() == [True, True, False, True, False, False]


def test_relative_to_a_threshold_is_before_right_and_the_track_off_the_course():
    # threshold at (100, 200) e/n, course 090: an aircraft 1 km west of it and 50 m north is 1 km before, 50 m left
    before, right, off = relative_to_threshold(np.array([-900.0]), np.array([250.0]), np.array([350.0]), 100.0, 200.0,
                                               90.0)
    assert (before[0], right[0], off[0]) == pytest.approx((1000.0, -50.0, -100.0))
    before, _right, off = relative_to_threshold(np.array([150.0]), np.array([200.0]), np.array([270.0]), 100.0, 200.0,
                                                90.0)
    assert (before[0], off[0]) == pytest.approx((-50.0, -180.0))     # past it; a reverse track reads −180, in [−180, 180)
