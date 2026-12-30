"""Departure runway assignment: the mirror of the arrival's (one runway out, direction picks the end, facts only)."""

from __future__ import annotations

import math

from geokit import METRES_PER_DEG_LAT, metres_per_deg_lon

from final_approach import RunwayFrame, TrackPoint, assign_departure_runway
from final_approach.tests.test_assign import KSJC_12R, KSJC_30L, KSJC_30R, PARALLELS


def departure(frame: RunwayFrame, *, liftoff_along_m: float = 1500.0, gradient: float = 0.08,
              straight_m: float = 6000.0, turn_deg: float = 0.0, cross_m: float = 0.0, start_height_m: float = 0.0,
              step_m: float = 120.0) -> list[TrackPoint]:
    """A climb along ``frame``'s course from ``liftoff_along_m``, straight for ``straight_m``, then a turn of
    ``turn_deg`` for 4 km, in time order."""
    east_hat, north_hat = math.sin(math.radians(frame.course_deg)), math.cos(math.radians(frame.course_deg))
    points, along, cross, distance = [], liftoff_along_m, cross_m, 0.0
    heading = 0.0
    while distance <= straight_m + 4000.0:
        height = start_height_m + gradient * distance
        east, north = along * east_hat + cross * north_hat, along * north_hat - cross * east_hat
        points.append(TrackPoint(frame.lat + north / METRES_PER_DEG_LAT, frame.lon + east / metres_per_deg_lon(frame.lat),
                                 frame.elevation_m + height))
        if distance >= straight_m:
            heading = turn_deg
        along += step_m * math.cos(math.radians(heading))
        cross += step_m * math.sin(math.radians(heading))
        distance += step_m
    return points


def test_a_departure_is_assigned_to_the_runway_it_took_off_from():
    result = assign_departure_runway(departure(KSJC_30L), PARALLELS)
    assert result.outcome == "departed" and result.runway == "30L"
    assert result.scores["30R"] - result.scores["30L"] > 200.0       # the parallel scores about its separation


def test_the_parallel_neighbour_wins_only_its_own_departure():
    assert assign_departure_runway(departure(KSJC_30R), PARALLELS).runway == "30R"


def test_the_direction_of_travel_picks_the_end():
    """30L and 12R share one centreline: a departure toward 302 deg is 30L's, one toward 122 deg 12R's."""
    assert "12R" not in assign_departure_runway(departure(KSJC_30L), PARALLELS).scores
    result = assign_departure_runway(departure(KSJC_12R), PARALLELS)
    assert result.runway == "12R" and "30L" not in result.scores


def test_the_straight_run_stops_at_the_turn_and_its_length_is_recorded():
    track = departure(KSJC_30L, straight_m=3000.0, turn_deg=60.0)
    result = assign_departure_runway(track, PARALLELS)
    assert result.outcome == "departed"
    assert 2500.0 < result.fit.span_m < 3600.0
    first, last = result.run_indices(len(track))
    assert first == 0 and last < len(track) - 5


def test_an_early_turn_is_unassignable_not_dropped():
    result = assign_departure_runway(departure(KSJC_30L, liftoff_along_m=3000.0, straight_m=200.0, turn_deg=90.0),
                                     PARALLELS)
    assert result.outcome == "unassignable"


def test_a_level_track_is_not_a_departure():
    result = assign_departure_runway(departure(KSJC_30L, gradient=0.0), PARALLELS)
    assert result.outcome == "not_departure" and "climbed" in result.reason


def test_a_climb_across_the_field_high_above_it_took_off_elsewhere():
    result = assign_departure_runway(departure(KSJC_30L, liftoff_along_m=-2000.0, start_height_m=900.0), PARALLELS)
    assert result.outcome == "not_departure" and "took off elsewhere" in result.reason


def test_a_track_starting_far_from_every_threshold_is_not_a_departure():
    result = assign_departure_runway(departure(KSJC_30L, liftoff_along_m=9000.0), PARALLELS)
    assert result.outcome == "not_departure" and "first sample" in result.reason


def test_a_tie_between_parallels_is_reported_not_guessed():
    halfway = departure(KSJC_30L, cross_m=114.2)
    result = assign_departure_runway(halfway, [KSJC_30L, KSJC_30R])
    assert result.outcome == "ambiguous" and result.runway is None and set(result.scores) == {"30L", "30R"}
