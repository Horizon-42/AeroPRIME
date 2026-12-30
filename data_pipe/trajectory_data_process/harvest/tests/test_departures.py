"""A stored track's departure runway: assigned in the runway's HAE frame, from the altitude filter's view."""

from __future__ import annotations

import pytest

from final_approach import Projected

from trajectory_data_process.harvest.airports import PATH_POINT_TCH_SOURCE, Airport, Runway
from trajectory_data_process.harvest.approach_minima import no_vertical_minima
from trajectory_data_process.harvest.altitude_filter import filtered_track
from trajectory_data_process.harvest.departures import classify_departure


def runway(ident: str, course_deg: float, lat: float) -> Runway:
    return Runway(
        airport="KAAA", ident=ident, lat=lat, lon=-78.0, elevation_hae_m=130.0, elevation_msl_m=100.0,
        course_deg=course_deg, hae_minus_msl_m=30.0, threshold_crossing_height_m=15.0, published_glidepath_deg=3.0,
        tch_source=PATH_POINT_TCH_SOURCE, width_m=45.72, lpv_course_width_m=106.75, runway_source_cycle="2026-08-06",
        procedure_source_cycle="2026-08-06",
        published_minima=no_vertical_minima("synthetic runway: this test does not exercise published minima"))


#: One runway, two ends: 18 lands toward the north (course 0 deg compass, as `test_reclassify`), 36 the other way.
AIRPORT = Airport("KAAA", 35.0, -78.0, 100.0, (runway("18", 0.0, 35.0), runway("36", 180.0, 35.03)))


def departure_track(end: str, *, start_height_m: float = 20.0) -> dict:
    """A climb along runway ``end``'s course from 1.5 km past its threshold, HAE, 1 s samples."""
    frame = AIRPORT.runway(end).frame("hae")
    samples = []
    for index in range(80):
        along = 1500.0 + 80.0 * index
        point = frame.unproject(Projected(along, 0.0, start_height_m + 0.08 * 80.0 * index))
        samples.append([float(index), point.lon, point.lat, point.alt_m])
    return {"flight_key": f"X_not_landing_abc123_{end}", "samples": samples}


@pytest.mark.parametrize("end", ["18", "36"])
def test_the_departure_runway_is_the_end_flown_along(end):
    result = classify_departure(filtered_track(departure_track(end)), AIRPORT)
    assert result.outcome == "departed" and result.runway == end


def test_a_departure_starting_high_above_the_field_is_not_one():
    result = classify_departure(filtered_track(departure_track("18", start_height_m=1800.0)), AIRPORT)
    assert result.outcome == "not_departure"

