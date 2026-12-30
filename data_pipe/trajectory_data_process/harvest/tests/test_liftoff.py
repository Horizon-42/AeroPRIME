"""A departure's lift-off, estimated from its stored samples: a ground run's last sample, or a climb line traced back."""

from __future__ import annotations

import pytest

from trajectory_data_process.harvest.liftoff import (
    CLIMB_BACK, GROUND_RUN, Liftoff, NoLiftoff, estimate_liftoff,
)

STEP_FT = 7.62      # the stored heights come in 25 ft steps


def test_a_ground_run_ends_at_its_last_level_sample():
    # on the runway for 6 s, the heights jumping between two 25 ft steps, then a climb of 8 m/s
    heights = [1.0, 1.0 + STEP_FT, 1.0, 1.0, 1.0 + STEP_FT, 1.0, 1.0] + [1.0 + 8.0 * k for k in range(2, 12)]
    times = [float(k) for k in range(len(heights))]
    assert estimate_liftoff(times, heights) == Liftoff(first_index=6, offset_s=0.0, method=GROUND_RUN)


def test_a_track_starting_in_the_air_is_traced_back_along_its_climb_line():
    times = [0.0, 1.0, 2.5, 3.0, 4.0, 5.5, 7.0, 9.0, 12.0]
    heights = [60.0 + 10.0 * t for t in times]          # 60 m up at its first sample, climbing 10 m/s
    liftoff = estimate_liftoff(times, heights)
    assert liftoff.method == CLIMB_BACK and liftoff.first_index == 0 and liftoff.offset_s == pytest.approx(-6.0)


def test_a_climb_line_meeting_the_runway_after_the_first_sample_starts_the_slice_there():
    # two samples on the runway (too short for a ground run), then a climb: the line meets the runway at 1.5 s
    times = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    heights = [-5.0, -5.0, 5.0, 15.0, 25.0, 35.0, 45.0]
    liftoff = estimate_liftoff(times, heights)
    assert liftoff.method == CLIMB_BACK and liftoff.first_index == 2 and -1.0 < liftoff.offset_s < 0.0


def test_a_level_run_far_above_the_runway_is_no_ground_run():
    # level 200 m above the runway, then a climb: flown level, not rolling, so the climb line traces it back
    heights = [200.0, 200.0, 200.0, 200.0, 200.0, 210.0, 220.0, 230.0, 240.0, 250.0, 260.0]
    times = [float(k) for k in range(len(heights))]
    assert estimate_liftoff(times, heights).method == CLIMB_BACK


def test_a_track_that_does_not_climb_has_no_estimate():
    with pytest.raises(NoLiftoff):
        estimate_liftoff([float(k) for k in range(12)], [300.0 - k for k in range(12)])


def test_a_line_climbing_slower_than_a_take_off_climb_has_no_estimate():
    # 300 m up, climbing 0.5 m/s: traced back it would meet the runway 10 minutes before the track
    times = [float(k) for k in range(12)]
    with pytest.raises(NoLiftoff):
        estimate_liftoff(times, [300.0 + 0.5 * t for t in times])
    assert estimate_liftoff(times, [300.0 + 1.5 * t for t in times]).offset_s == pytest.approx(-200.0)


def test_too_few_samples_in_the_first_seconds_give_no_estimate():
    with pytest.raises(NoLiftoff):
        estimate_liftoff([0.0, 1.0, 30.0, 31.0], [60.0, 70.0, 360.0, 370.0])


def test_a_lift_off_after_its_slice_start_is_refused():
    with pytest.raises(ValueError, match="at or before"):
        Liftoff(first_index=0, offset_s=0.5, method=GROUND_RUN)
