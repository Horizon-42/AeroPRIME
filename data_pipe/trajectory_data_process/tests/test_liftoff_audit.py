"""The lift-off audit's measurements of one departure: the climb line's check and a complete roll's time."""

from __future__ import annotations

import pytest

from trajectory_data_process.harvest.liftoff import GROUND_RUN, estimate_liftoff
from trajectory_data_process.liftoff_audit import departure_facts

ELEVATION_M = 100.0


def _rolling_departure() -> tuple[dict, dict]:
    """A roll from 10 m/s at 2.5 m/s² for 28 s (from rest 4 s before the track starts), lift-off at 80 m/s, then a
    climb of 15 m/s (its first sample in the air above the ground run's tolerance); 1 s samples, heights HAE."""
    times, heights, speeds = [], [], []
    for k in range(60):
        t = float(k)
        on_ground = t <= 28.0
        times.append(t)
        heights.append(ELEVATION_M + (0.0 if on_ground else 15.0 * (t - 28.0)))
        speeds.append(10.0 + 2.5 * min(t, 28.0))
    liftoff = estimate_liftoff(times, [h - ELEVATION_M for h in heights])
    track = {"samples": [[t, 0.0, 0.0, h] for t, h in zip(times, heights)], "reported_ground_speeds_m_s": speeds}
    row = {"first_sample_index": liftoff.first_index, "liftoff_offset_s": liftoff.offset_s,
           "liftoff_method": liftoff.method}
    return row, track


def test_a_complete_roll_is_timed_from_rest_to_lift_off():
    row, track = _rolling_departure()
    facts = departure_facts(row, track, ELEVATION_M)
    assert facts["method"] == GROUND_RUN and facts["after_first_s"] == 28.0
    assert facts["roll_s"] == pytest.approx(32.0)                   # 28 s in the samples, 4 s from rest before them
    assert facts["second_half_roll_s"] == pytest.approx(32.0)       # constant acceleration: the second half agrees
    # the climb cut at its first sample above 60 m (33 s, 75 m up) and traced back lands at the lift-off
    assert facts["climb_line_minus_ground_run_s"] == pytest.approx(0.0, abs=1e-9)


def test_a_track_starting_fast_has_no_complete_roll():
    row, track = _rolling_departure()
    track["reported_ground_speeds_m_s"] = [s + 30.0 for s in track["reported_ground_speeds_m_s"]]
    assert "roll_s" not in departure_facts(row, track, ELEVATION_M)
