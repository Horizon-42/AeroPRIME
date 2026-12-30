"""Every flight is kept by its aircraft (C31): a flight without aircraft dynamics kept without them.

Kept from `test_evaluation_protocol.py` when the one-tier pipeline was archived (2026-11-06).
"""

import math

import pytest



from flight_scenarios import NoAircraftDynamics  # noqa: E402
from flight_scenarios.runway_target import find_threshold  # noqa: E402
from ts_transformer.data.series import build_series
from ts_transformer.data.series_settings import SeriesSettings
from ts_transformer.data.synthetic import synthetic_arrivals  # noqa: E402

AIRPORT, RUNWAY = "KRDU", "05L"


def test_every_flight_is_kept_and_a_type_without_dynamics_is_never_flown_as_another_type():
    flights = synthetic_arrivals(AIRPORT, RUNWAY, n_flights=3, seed=3)
    threshold = find_threshold(AIRPORT, RUNWAY)
    flights[1] = {**flights[1], "type": "PC12", "runway_target": {
        "lat": threshold.lat, "lon": threshold.lon, "elevation_msl_m": threshold.elevation_msl_m,
        "course_deg": threshold.course_deg, "threshold_crossing_height_m": 15.24,
        "published_glidepath_deg": 3.0,
    }}
    series, report = build_series(flights, SeriesSettings(), airport=AIRPORT)

    reason = "aircraft 'PC12' is excluded by the performance index: propeller aircraft (user decision 2026-09-23)"
    assert len(series) == 3
    assert report.without_dynamics == {reason: 1}
    for item in series:
        if item.scenario.has_dynamics:
            assert item.scenario.aircraft.code == "A320"
        else:
            # no aircraft, no mass -- and anything needing dynamics is refused by name
            assert item.scenario.source["resolved_typecode"] == "PC12"
            assert math.isnan(item.scenario.initial.m)
            with pytest.raises(NoAircraftDynamics, match="the flyability report needs aircraft dynamics"):
                item.scenario.dynamics("the flyability report")
