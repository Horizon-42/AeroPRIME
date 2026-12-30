"""Tests for the geokit unit conversions live code calls (knots and nautical miles). The constants themselves are
checked in `test_geodesy.py::test_unit_constants`."""

import pytest

from geokit import units as U


def test_kt_to_ms_exact():
    # 1 knot = 1 nm/h = 1852 m / 3600 s
    assert U.kt_to_ms(1.0) == pytest.approx(1852.0 / 3600.0)
    assert U.kt_to_ms(100.0) == pytest.approx(51.44444444)


def test_nm_to_m_exact():
    assert U.nm_to_m(1.0) == pytest.approx(1852.0)


def test_kt_round_trip():
    for value in (0.0, 1.0, 137.5, 9000.0):
        assert U.ms_to_kt(U.kt_to_ms(value)) == pytest.approx(value)
