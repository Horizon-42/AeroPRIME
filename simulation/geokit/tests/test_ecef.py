"""The numpy forms in `geokit.ecef`: the curvature radii are the scalar closed forms on arrays, and the ENU rotation
reads an earth-centred offset as east, north and up."""

from __future__ import annotations

import math

import numpy as np
import pytest

from geokit import WGS84_A, WGS84_B, wgs84_curvature_radii
from geokit.ecef import curvature_radii, ecef_m, local_enu_rotation


@pytest.mark.parametrize("lat_deg", [0.0, 25.3, 35.9, 47.4, 89.0])
def test_the_curvature_radii_are_the_scalar_closed_forms(lat_deg):
    radius_m, radius_n = curvature_radii(np.radians(np.array([lat_deg])))
    assert (radius_m[0], radius_n[0]) == pytest.approx(wgs84_curvature_radii(lat_deg), rel=1e-15)


def test_the_poles_and_the_equator_lie_on_the_ellipsoid_axes():
    assert ecef_m(0.0, 0.0, 0.0) == pytest.approx([WGS84_A, 0.0, 0.0])
    assert ecef_m(90.0, 0.0, 0.0) == pytest.approx([0.0, 0.0, WGS84_B], abs=1e-6)


def test_a_small_step_east_north_and_up_reads_as_east_north_and_up():
    lat, lon = 35.9, -78.8
    meridian, normal = wgs84_curvature_radii(lat)
    origin = ecef_m(lat, lon, 100.0)
    rotation = local_enu_rotation(lat, lon)
    step = 1e-5
    for moved, expected in (((lat, lon + step, 100.0), [normal * math.cos(math.radians(lat)) * math.radians(step), 0, 0]),
                            ((lat + step, lon, 100.0), [0, meridian * math.radians(step), 0]),
                            ((lat, lon, 101.0), [0, 0, 1.0])):
        assert rotation @ (ecef_m(*moved) - origin) == pytest.approx(expected, abs=2e-3)
