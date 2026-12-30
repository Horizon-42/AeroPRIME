"""Distances on the ground (`geometry.ground`): the earth-centred position, the 3D and horizontal distances, the local
frame, the tangent plane, and the chart's error that they remove."""

import numpy as np
import pytest
from pyproj import Geod

from aerodynamic_model.coordinates_convertor import CoordinateConverter, GeodeticCoordinate
from geokit import METRES_PER_DEG_LAT, NM_M, metres_per_deg_lon
import flight_series.channels as ch
from aerodynamic_model.coordinate_frames import AirportENUFrame, AirportReference, ENUFrame
from geokit.ecef import ecef_m
from ts_transformer.geometry.ground import (
    chart_geodetic, chart_on_ground, distance_3d_m, east_north_m, ground_offsets_m, horizontal_distance_m,
)
from ts_transformer.geometry.metrics import common_physical_time_flight_metrics

GEOD = Geod(ellps="WGS84")
LAT0, LON0 = 35.9, -78.8          # about KRDU


def _ground_distance_m(lat1, lon1, lat2, lon2) -> float:
    return GEOD.inv(lon1, lat1, lon2, lat2)[2]


def test_the_earth_centred_position_is_the_repositorys_other_one():
    for lat, lon, height in ((35.9, -78.8, 0.0), (29.99, -90.26, 3000.0), (-10.0, 120.0, 12000.0)):
        other = CoordinateConverter.geodetic_to_ecef(GeodeticCoordinate(lat, lon, height))
        assert ecef_m(lat, lon, height) == pytest.approx([other.x, other.y, other.z], abs=1e-6)


def test_a_horizontal_distance_on_the_tangent_plane_is_the_ground_distance():
    """Pairs 3 NM apart at sea level, against the WGS84 geodesic: (r / R)² / 2 short at r from the reference point,
    0.04 m at 20 km and 0.19 m at 50 km (the chart: 6–23 m)."""
    for bearing_from_origin in (0.0, 45.0, 90.0, 200.0):
        for distance_from_origin, tolerance in ((0.0, 0.001), (20_000.0, 0.04), (50_000.0, 0.2)):
            lon1, lat1, _ = GEOD.fwd(LON0, LAT0, bearing_from_origin, distance_from_origin)
            for course in (0.0, 30.0, 90.0, 135.0):
                lon2, lat2, _ = GEOD.fwd(lon1, lat1, course, 3 * NM_M)
                points = ground_offsets_m([lat1, lat2], [lon1, lon2], [0.0, 0.0], LAT0, LON0)
                assert np.hypot(*(points[1, :2] - points[0, :2])) == pytest.approx(3 * NM_M, abs=tolerance)


def test_the_chart_reads_3_nm_north_south_long_and_east_west_short():
    """The error the tangent plane removes, at 35.9°: a north–south chart distance 0.33 % longer, an east–west one
    0.11 % shorter."""
    lon_n, lat_n, _ = GEOD.fwd(LON0, LAT0, 0.0, 3 * NM_M)
    lon_e, lat_e, _ = GEOD.fwd(LON0, LAT0, 90.0, 3 * NM_M)
    north_chart = (lat_n - LAT0) * METRES_PER_DEG_LAT
    east_chart = np.hypot((lon_e - LON0) * metres_per_deg_lon(LAT0), (lat_e - LAT0) * METRES_PER_DEG_LAT)
    assert north_chart / (3 * NM_M) - 1.0 == pytest.approx(0.0033, abs=0.0001)
    assert east_chart / (3 * NM_M) - 1.0 == pytest.approx(-0.0011, abs=0.0001)
    on_ground = ground_offsets_m([lat_n, lat_e], [lon_n, lon_e], [0.0, 0.0], LAT0, LON0)
    assert np.hypot(*on_ground[:, :2].T) == pytest.approx([3 * NM_M, 3 * NM_M], abs=0.01)


def test_the_height_is_kept_and_a_distance_at_altitude_is_measured_at_that_altitude():
    """The third component is the height given, not the plane's up axis (which falls d² / 2R, 7.8 m, below it at
    10 km); two points 10 km apart at 3,000 m are (R + h) / R farther apart than on the surface."""
    lon1, lat1, _ = GEOD.fwd(LON0, LAT0, 90.0, 10_000.0)
    points = ground_offsets_m([LAT0, lat1], [LON0, lon1], [3000.0, 3000.0], LAT0, LON0)
    assert points[:, 2] == pytest.approx([3000.0, 3000.0])
    up = (ecef_m(lat1, lon1, 3000.0) - ecef_m(LAT0, LON0, 3000.0)) @ (ecef_m(LAT0, LON0, 1.0) - ecef_m(LAT0, LON0, 0.0))
    assert up == pytest.approx(-7.8, abs=0.1)
    assert np.hypot(*(points[1, :2] - points[0, :2])) == pytest.approx(10_000.0 * (1 + 3000.0 / 6.37e6), abs=0.05)


def test_a_track_of_the_airport_frame_is_read_through_its_geodetic_position():
    frame = AirportENUFrame.for_airport(AirportReference("KRDU", LAT0, LON0, 132.0))
    lon1, lat1, _ = GEOD.fwd(LON0, LAT0, 0.0, 10_000.0)
    chart = np.array([[0.0, 0.0, 0.0], [*frame.horizontal_from_latlon(lat1, lon1), 0.0]])
    assert chart[1, 1] == pytest.approx(10_000.0 * 1.00326, abs=1.0)        # the chart's long north–south metre
    on_ground = chart_on_ground(frame, chart, LAT0, LON0)
    assert on_ground[:, :2] == pytest.approx(np.array([[0.0, 0.0], [0.0, 10_000.0]]), abs=0.01)
    assert on_ground[:, 2] == pytest.approx([0.0, 0.0])
    assert _ground_distance_m(LAT0, LON0, lat1, lon1) == pytest.approx(10_000.0)


def test_a_3d_distance_is_the_distance_between_the_earth_centred_positions():
    a, b = np.array([35.9, -78.8, 120.0]), np.array([36.05, -78.6, 3100.0])
    assert distance_3d_m(a, b) == np.linalg.norm(ecef_m(*a) - ecef_m(*b))
    assert distance_3d_m(np.stack([a, b]), np.stack([b, b])) == pytest.approx([distance_3d_m(a, b), 0.0])


def test_a_horizontal_distance_is_the_geodesic_on_the_ellipsoid():
    """Against the WGS84 geodesic: within 1 cm up to 20 km at any latitude, bearing and height (a horizontal distance is
    on the ellipsoid); the chord falls short of the geodesic by d³ / (24 R²), 0.13 m at 50 km."""
    for lat, lon in ((0.0, 0.0), (LAT0, LON0), (60.0, 10.0)):
        for bearing in (0.0, 45.0, 90.0, 200.0):
            for distance in (100.0, 5_000.0, 20_000.0):
                lon2, lat2, _ = GEOD.fwd(lon, lat, bearing, distance)
                measured = horizontal_distance_m(np.array([lat, lon, 3000.0]), np.array([lat2, lon2, 0.0]))
                assert measured == pytest.approx(distance, abs=0.01)
    lon2, lat2, _ = GEOD.fwd(LON0, LAT0, 45.0, 50_000.0)
    short = 50_000.0 - horizontal_distance_m(np.array([LAT0, LON0]), np.array([lat2, lon2]))
    assert short == pytest.approx(50_000.0 ** 3 / (24.0 * 6.37e6 ** 2), rel=0.03)


def test_the_tangent_plane_100_km_away_reads_5_km_about_0_6_m_short():
    """The error the measurements no longer carry: two points 5 km apart, 100–105 km from the plane's point of
    tangency along the same line, read (r / R)² / 2 of their distance short on the plane (0.65 m)."""
    frame = AirportENUFrame.for_airport(AirportReference("KRDU", LAT0, LON0, 0.0))
    ends = [GEOD.fwd(LON0, LAT0, 30.0, r)[:2] for r in (100_000.0, 105_000.0)]
    lat, lon = np.array([e[1] for e in ends]), np.array([e[0] for e in ends])
    chart = np.column_stack([*frame.horizontal_from_latlon(lat, lon), np.zeros(2)])
    on_plane = chart_on_ground(frame, chart, LAT0, LON0)
    geodetic = chart_geodetic(frame, chart)
    exact = horizontal_distance_m(geodetic[0], geodetic[1])
    assert exact == pytest.approx(5_000.0, abs=0.01)
    plane_short = exact - np.linalg.norm(on_plane[1, :2] - on_plane[0, :2])
    assert plane_short == pytest.approx(5_000.0 * (102_500.0 / 6.37e6) ** 2 / 2.0, rel=0.05)


def test_the_horizontal_offset_is_read_east_and_north_at_its_point():
    """At 60° north, 300 m north-east of a point reads (212, 212) there; the chart's metres would read it about 0.3 %
    off in each axis."""
    lon2, lat2, _ = GEOD.fwd(10.0, 60.0, 45.0, 300.0)
    offset = east_north_m(np.array([lat2, lon2]), np.array([60.0, 10.0]))
    assert offset == pytest.approx([300.0 / np.sqrt(2.0)] * 2, abs=1e-3)


@pytest.mark.parametrize("lat0", [0.0, LAT0, 60.0])
def test_a_purely_along_track_offset_has_no_cross_track_error(lat0):
    """A truth flying a geodesic on 045° true at 1,000 m from 30 km north-east of the frame's origin, and a prediction
    300 m ahead on it at every time: the along-track error is 300 m and the cross-track error 0 (the direction and the
    offset read in the local frame at each truth point), and the horizontal error is on the ellipsoid (the plane at the
    frame's origin read it at the aircraft's height: 300.043 m)."""
    frame = ENUFrame(lat0=lat0, lon0=10.0, alt0=0.0)
    lon_s, lat_s, _ = GEOD.fwd(10.0, lat0, 45.0, 30_000.0)
    times = np.arange(0.0, 61.0)

    def channels(ahead_m: float) -> np.ndarray:
        lon, lat, _ = GEOD.fwd(np.full_like(times, lon_s), np.full_like(times, lat_s), np.full_like(times, 45.0),
                               100.0 * times + ahead_m)
        values = np.zeros((len(times), len(ch.CHANNELS)))
        values[:, ch.IDX["e"]], values[:, ch.IDX["n"]] = frame.horizontal_from_latlon(np.asarray(lat), np.asarray(lon))
        values[:, ch.IDX["u"]] = 1000.0
        return values

    truth, predicted = channels(0.0), channels(300.0)
    block = common_physical_time_flight_metrics(
        anchor_values=truth[0], predicted_values=predicted[1:], predicted_offsets_s=times[1:],
        predicted_final_time_s=60.0, truth_values=truth[1:], truth_offsets_s=times[1:], true_final_time_s=60.0,
        frame=frame, points=60)
    assert block["cross_track_m"]["p95_abs"] < 0.01
    assert block["along_track_m"]["mean_signed"] == pytest.approx(300.0, abs=0.01)
    assert block["horizontal_ade_m"] == pytest.approx(300.0, abs=0.01)
    assert block["vertical_m"]["mean_abs"] == 0.0
