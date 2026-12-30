"""The instruction labeller on synthetic flights whose sentence is known (design docs/learning/ts_transformer/two_tier/design/vocabulary.md §4)."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from traffic_scene.grid import first_interval_row, interval_rows
from vocabulary import grammar
from vocabulary.airport import RunwayRelative, relative_to_runway
from labeller.go_around import go_arounds, held_level, low_passes
from vocabulary.interval import in_force, on_interval, step_angle_deg, step_target_m
from labeller.lateral import Approach, per_step_words, read_lateral
from labeller.read import final_line, read_flight
from vocabulary.records import POSITION, Instruction, Refused
from vocabulary.sentence import assemble
from labeller.speed import read_speed
from labeller.readout import go_around_in_force
from labeller.vertical import LEVEL, MOVE, FinalLine, capture_start, read_vertical, vertical_pieces
from vocabulary.checks import tube_checks
from vocabulary.words import (
    ALTITUDE, ANGLE_CLASSES, DESCENT, DUE_ERROR_MAX_M, HEADING, RUNWAY, RUNWAY_GO_AROUND, SPEED, UNCHANGED, Words,
)
from ts_transformer.tests.support import (
    INSTRUCTION_STEP_S, PARALLEL_SPACING_M, fly_legs, instruction_airport, instruction_flight,
    instruction_spec as spec, middle_positions, parallel_airport, raised_airport,
)


def on_interval_classes(grid, first_row, interval_s, words, courses):
    """`on_interval`'s classes of a hand-built sentence on 2 s rows, each class said at the middle of its band, with no
    final straight-in line."""
    rows = len(grid)
    return on_interval(grid, middle_positions(grid, words), first_row, interval_s, INSTRUCTION_STEP_S,
                       np.full(rows, 900.0), np.arange(rows) * 150.0, None, words, courses)[0]


def step_targets(*args, **kwargs):
    """`per_step_words`' rows and targets."""
    return [(row, target) for row, target, *_ in per_step_words(*args, **kwargs)]


def columns(reading, column):
    grid = reading.words
    return [(int(row), int(grid[row, column])) for row in np.nonzero(grid[:, column] != UNCHANGED)[0]]


def read_own(distance, altitude, one, words, go_around_points):
    """`read_vertical` with the final straight-in line at the last piece's own angle and the runway at E: the reading
    before instruction-v8, for the tracks below that have no runway frame."""
    return read_vertical(distance, altitude, one, words, go_around_points,
                         FinalLine(vertical_pieces(distance, altitude, one, words)[-1].angle_deg, 0.0))


#: A downwind west of runway 09 (course 090), a left turn onto a base south, a left turn onto the final east, a 3° descent.
DOWNWIND_BASE_FINAL = [(60, 0.0, 100.0, 0.0), (15, -6.0, 100.0, 0.0), (20, 0.0, 90.0, 0.0), (15, -6.0, 85.0, 0.0),
                       (120, 0.0, 75.0, -75.0 * np.tan(np.radians(3.0)))]
GLIDE = 70.0 * np.tan(np.radians(3.0))
#: Level eastbound on the final of 09 at 900 m, a 3° descent to 247 m (147 m above the threshold, 960 m before it), a
#: climb straight ahead to 887 m, a level-off, a left 180° turn, a westbound downwind, a left 180° turn back onto the
#: final, a level stretch and a 3° descent to 400 m before the threshold: one go-around and a second approach.
GO_AROUND_LEGS = [(30, 0, 70, 0), (89, 0, 70, -GLIDE), (40, 0, 70, 8.0), (10, 0, 70, 0), (30, -6, 70, 0),
                  (170, 0, 70, 0), (30, -6, 70, 0), (20, 0, 70, 0), (104, 0, 70, -GLIDE)]


def test_downwind_base_final_reads_heading_words_relative_to_the_course_to_the_end():
    """§4.3 (D2, D8) with step targets: the downwind is the course's opposite, the turns onto the base and onto the
    final are said row by row, each row the track one step on, down to the course — to the last row; no clearance, the
    runway at row 0 only; the altitude targets read the joined line; the speed words run to the last row."""
    one, words = spec(), Words(spec())
    reading = read_flight(instruction_flight(*fly_legs(DOWNWIND_BASE_FINAL, 270.0, 1110.0, -400.0, 0.0)),
                          instruction_airport(), one, words)
    headings = [(i.row, i.measured) for i in reading.instructions if i.column == HEADING]
    values = [abs(value) if row == 0 else value for row, value in headings]
    assert headings[0][0] == 0 and values[0] == pytest.approx(180.0, abs=0.5) and abs(values[-1]) < 1.0
    assert values == sorted(values, reverse=True)                     # two left turns: 180 → 90 → 0
    assert 56 <= headings[1][0] <= 59                                 # the base turn begins at row 60
    assert headings[-1][0] > reading.capture_row - 5                  # the turn onto the final is the model's words
    assert columns(reading, RUNWAY) == [(0, 0)] and reading.go_around_rows == []
    first = words.band_value(ALTITUDE, int(reading.words[0, ALTITUDE]), float(reading.positions[0, ALTITUDE]))
    assert words.is_level_class(int(reading.words[0, ALTITUDE]))      # the downwind is level: a level class holds
    assert first == pytest.approx(reading.height_m[0])                # 1,010 m above E: the run's first row
    assert all(h["inside"] == h["rows"] for h in reading.checks["heading"])     # the observed track, by construction
    assert all(check["contained"] for check in reading.checks["vertical"])
    assert reading.checks["turning_deg"] == pytest.approx(180.0, abs=5.0)
    speed = columns(reading, SPEED)
    assert speed and all(0 <= value < words.n_speed_levels for _, value in speed)


def test_a_flight_is_cut_at_its_landing():
    legs = [(100, 0.0, 70.0, -3.0), (20, 0.0, 60.0, 0.0)]
    e, n, altitude, track, speed = fly_legs(legs, 90.0, 700.0, 1000.0, 0.0)     # the last 1 km is over the runway
    reading = read_flight(instruction_flight(e, n, altitude, track, speed), instruction_airport(), spec())
    assert reading.cut_at_crossing
    assert len(reading.words) == int(np.nonzero(e >= 0.0)[0][0])


def _relative(n_rows: int, capture: int, course: float, track: np.ndarray, offset_before: float) -> RunwayRelative:
    right = np.where(np.arange(n_rows) >= capture, 0.0, offset_before)
    return RunwayRelative(before_threshold_m=np.linspace(30000.0, 500.0, n_rows), right_of_course_m=right,
                          track_minus_course_deg=((track - course + 180.0) % 360.0) - 180.0,
                          height_above_threshold_m=np.full(n_rows, 500.0))


def _lateral(track, relative, course, one, words):
    """`read_lateral` on one approach to one runway of course ``course``."""
    return read_lateral(track, [relative], [course], [Approach(0, len(track), 0)], np.zeros(len(track), dtype=np.int64),
                        one, words)


def _per_step(track, capture, course, offset, **changes):
    one = spec(**changes)
    words = Words(one)
    return _lateral(track, _relative(len(track), capture, course, track, offset), course, one, words), words


# a slow continuous turn from north onto an eastbound final (course 090), 500 m left of it: 3° a row for 30 rows
CONTINUOUS = np.concatenate((np.full(30, 0.0), np.arange(1, 31) * 3.0, np.full(30, 90.0)))


def test_each_row_says_the_track_one_step_on_relative_to_the_course():
    """§3.3 with step targets: each row says the track one step on relative to the course, as a class and a position,
    a word at every row where it changes — none on a steady track — on to the last row."""
    reading, words = _per_step(CONTINUOUS, 70, 90.0, -500.0)
    heading = [i for i in reading.instructions if i.column == HEADING]
    assert [i.row for i in heading] == [0, *range(29, 59)]
    said = np.full(len(CONTINUOUS), np.nan)
    for item in heading:
        said[item.row:] = item.measured
    led = CONTINUOUS[np.minimum(np.arange(len(CONTINUOUS)) + 1, len(CONTINUOUS) - 1)]
    assert said == pytest.approx(led - 90.0)
    assert all(i.info["target_deg"] == pytest.approx((90.0 + i.measured) % 360.0) for i in heading)
    assert {i.kind for i in heading[1:]} <= {"per-step", "position"}


def test_an_off_grid_course_is_held_by_class_0():
    """§3.3 reason 1 (KSTL's 122.3°): a final flown on the course reads as class 0 — no absolute 5° word would hold it."""
    track = np.full(60, 122.3)
    reading, words = _per_step(track, 0, 122.3, 0.0)
    assert [(i.row, i.value) for i in reading.instructions] == [(0, 0)]


def test_a_flight_on_the_final_from_row_0_is_captured_at_row_0():
    one, words = spec(), Words(spec())
    track = np.full(40, 91.0)
    reading = _lateral(track, _relative(40, 0, 90.0, track, 0.0), 90.0, one, words)
    assert reading.capture_rows == [0] and reading.turning_deg == 0.0
    assert [(i.column, i.row, i.value) for i in reading.instructions] == [(HEADING, 0, 0)]


def test_a_word_in_force_keeps_its_track_when_the_runway_changes_course():
    """§3.3, §5.4: the executor keeps a word's track when R changes; a new word is said only where the track leaves it,
    relative to the new course."""
    track = np.concatenate((np.full(20, 90.0), np.full(20, 100.0)))
    course = np.concatenate((np.full(10, 90.0), np.full(30, 80.0)))     # R changes course at row 10
    assert step_targets(track, course, 5.0, 0) == [(0, 0.0), (20, 20.0)]


def test_an_approach_that_ends_at_a_go_around_off_the_corridor_has_no_capture_row():
    """D26: each approach its own capture row, to its own end; the landing approach must end on the final."""
    one, words = spec(), Words(spec())
    track = np.full(60, 90.0)
    relative = _relative(60, 40, 90.0, track, -500.0)                  # off the final before row 40
    approaches = [Approach(0, 20, 0), Approach(30, 60, 0)]
    reading = read_lateral(track, [relative], [90.0], approaches, np.zeros(60, dtype=np.int64), one, words)
    assert reading.capture_rows == [None, 40]
    with pytest.raises(Refused, match="not on the final at the end"):
        read_lateral(track, [relative], [90.0], [Approach(0, 30, 0)], np.zeros(60, dtype=np.int64), one, words)


def _in_force(instructions, n_rows, words):
    """``([n_rows] the altitude value in force at each row, [n_rows] whether it is a level)``: the value each word was
    read from — a level class's target (m above E), an angle class's path angle (degrees, descending positive)."""
    value, level = np.full(n_rows, np.nan), np.zeros(n_rows, dtype=bool)
    for item in sorted((i for i in instructions if i.column == ALTITUDE), key=lambda i: i.row):
        value[item.row:], level[item.row:] = item.measured, words.is_level_class(item.value)
    return value, level


def _level_descend_level_descend():
    distance = np.arange(400) * 150.0
    altitude = np.concatenate((np.full(100, 1500.0), 1500.0 - np.arange(1, 81) * 150.0 * np.tan(np.radians(2.1)),
                               np.full(120, 1500.0 - 80 * 150.0 * np.tan(np.radians(2.1)))))
    return distance, np.concatenate((altitude, altitude[-1] - np.arange(1, 101) * 150.0 * np.tan(np.radians(3.0))))


def test_each_row_says_the_angle_of_the_joined_line_over_the_next_step():
    """Stage B handover §2.1, §2.3 (THE ANGLES): the fitted pieces joined into one line give each row's height; outside
    the level runs each row's angle in force is the joined line's path angle over the next step, within
    `angle_hold_deg` (a word only where the class changes or the angle moves by the hold or more: a straight descent
    says one); a level run (THE LEVEL RUNS, §2.4) says a level class with the height of its first row once and holds
    it, within `DUE_ERROR_MAX_M` of the line, from the row its capture starts (`capture_start`: the 2.1° descent at
    75 m/s, 2.75 m/s, comes within v² / a = 15.4 m of the second level some rows before its run); the last row's
    angle is toward the final straight-in line one step past the end. Every word's tube holds the track."""
    one, words = spec(), Words(spec())
    distance, altitude = _level_descend_level_descend()
    reading = read_own(distance, altitude, one, words, [])
    assert np.abs(reading.height_m - altitude).max() < one.altitude_fit_tolerance_m
    value, level = _in_force(reading.instructions, len(altitude), words)
    (one_first, one_last), (two_first, two_last) = reading.level_runs   # the two levels, ± a window's edge rows
    assert one_first == 0 and abs(one_last - 99) <= 2 and abs(two_first - 180) <= 2 and abs(two_last - 299) <= 2
    levelling, running = np.zeros(len(altitude), bool), np.zeros(len(altitude), bool)
    earliest = 0
    for first, last in reading.level_runs:
        start = capture_start(reading.height_m, first, earliest, one)
        levelling[max(start - 1, 0): last] = True                      # said one step earlier
        running[max(first - 1, 0): last] = True
        earliest = last + 1
    assert (level == levelling).all()
    second = capture_start(reading.height_m, two_first, one_last + 1, one)
    v = 150.0 * np.tan(np.radians(2.1)) / one.step_s
    reach = v * v / one.level_capture_accel_mps2                       # 15.4 m
    left = reading.height_m[second - 1: two_first] - reading.height_m[two_first]
    assert second < two_first and left[0] > reach and (left[1:] <= reach).all()     # said where the capture starts
    height, final = reading.height_m, reading.final_line
    angles = np.array([step_angle_deg(height, distance, final, r, 1) for r in range(len(altitude))])
    assert np.abs(value - angles)[~level].max() < one.angle_hold_deg
    assert np.abs(value[:-1] - height[1:])[running[:-1]].max() <= DUE_ERROR_MAX_M     # over the run itself
    assert step_target_m(height, distance, final, len(altitude) - 1, 1) < height[-1]      # the last: down the line
    classes = [i.row for i in reading.instructions if i.kind != POSITION]
    held = [row for i in reading.instructions for row in [i.row] if 0 < row < one_last - 1 or two_first < row < two_last - 1]
    assert classes[0] == 0 and held == []             # a level says no new class and no position: it holds
    descent = [i.row for i in reading.instructions if one_last + 1 < i.row < two_first - 2]
    assert len(descent) <= 1                          # a straight 2.1° descent: its angle said once, then held
    first = [Instruction(RUNWAY, 0, 0, "i"), Instruction(HEADING, 0, 0, "i", measured=0.0),
             Instruction(SPEED, 16, 0, "i", measured=100.0)]
    _, _, kept = assemble(len(altitude), [*first, *reading.instructions], words, [90.0])
    checks = tube_checks([i for i in kept if i.column == ALTITUDE], distance, reading.height_m, one, words, every=1, ramp=None)
    assert checks and all(check["contained"] for check in checks), [c for c in checks if not c["contained"]]


def test_an_angle_words_tube_below_the_grid_takes_the_lowest_levels_tolerance():
    """`tube_bounds` (the 2026-12-07 review): an angle word said 100 m below the airport elevation (a flown track may
    leave the grid) has the tube of the grid's lowest level's tolerance, not an error."""
    one, words = spec(), Words(spec())
    distance = np.arange(10) * 140.0
    altitude = -100.0 - distance * math.tan(math.radians(3.0))
    index, position = words.angle_word(3.0)
    word = dataclasses.replace(Instruction(ALTITUDE, index, 0, "initial", {"angle_deg": 3.0}, measured=3.0),
                               position=position)
    (check,) = tube_checks([word], distance, altitude, one, words, every=1, ramp=None)
    assert check["contained"]


def test_a_flown_angle_words_tube_reads_the_angle_laws_ramp():
    """`tube_bounds` on a flown track (`checks.Ramp`, the user 2026-12-07): an angle word's T is the height the angle law
    reaches — the path angle taken linearly from the track's own to the angle said over the step
    (`reach.ramp_height_m`) — so a track that flies that ramp from a 3° descent to a 7° climb (a go-around's) over a
    step of four 2 s rows lies in its tube; read as a straight line from the word's row (no ramp, the observed track's
    reading) the same track leaves it (T moves by more than the 40 m tolerance)."""
    from vocabulary.checks import Ramp
    from vocabulary.reach import ramp_height_m

    one, words = spec(), Words(spec())
    speed, row_s, every = 70.0, one.step_s, 4
    index, position = words.angle_word(-7.0)
    word = dataclasses.replace(Instruction(ALTITUDE, index, 1, "initial", {"angle_deg": -7.0}, measured=-7.0),
                               position=position)
    seconds = np.arange(8) * row_s
    distance = speed * seconds
    start = 800.0 - speed * row_s * math.tan(math.radians(3.0))        # row 1, after a row at 3° (tolerance 40 m)
    step = every * row_s
    def flown(t):                                                      # the ramp over the step, then the angle held
        if t <= step:
            return float(ramp_height_m(start, speed, 3.0, -7.0, t))
        return float(ramp_height_m(start, speed, 3.0, -7.0, step)) + speed * (t - step) * math.tan(math.radians(7.0))
    altitude = np.array([800.0, start] + [flown(t) for t in seconds[2:] - seconds[1]])
    straight = start - step * speed * math.tan(math.radians(-7.0))
    assert abs(float(ramp_height_m(start, speed, 3.0, -7.0, step)) - straight) > 40.0
    (on_ramp,) = tube_checks([word], distance, altitude, one, words, every=every, ramp=Ramp(np.full(8, speed), row_s))
    (observed,) = tube_checks([word], distance, altitude, one, words, every=every, ramp=None)
    assert on_ramp["contained"] and not observed["contained"]


@pytest.mark.parametrize("jitter_m, levelling", [(5.0, False), (0.0, True)])
def test_a_track_that_ends_level_says_a_target_at_its_last_row(jitter_m, levelling):
    """THE LAST WORD, a level end (no final line): a level run to the end holds its level class to the last row (a flat
    end); otherwise (an end of ±5 m every 16 s: a LEVEL piece, no level run) the last word is an angle class, the
    joined line's angle (the line extended at its last step's slope)."""
    one, words = spec(), Words(spec())
    t = np.arange(200) * one.step_s
    distance = 70.0 * t
    altitude = np.where(t < 340, 1500.0 - 4.0 * t, 1500.0 - 4.0 * 340 + jitter_m * np.sin(2 * np.pi * t / 16.0))
    reading = read_vertical(distance, altitude, one, words, [], None)
    assert bool(reading.level_runs) is levelling
    last = max((i for i in reading.instructions if i.column == ALTITUDE), key=lambda i: i.row)
    assert words.is_level_class(last.value) is levelling
    # a final line fitted for the flight is not read: the track ends level (the 2026-12-07 review)
    assert read_vertical(distance, altitude, one, words, [], FinalLine(3.0, 0.0)).instructions == reading.instructions
    first = [Instruction(RUNWAY, 0, 0, "i"), Instruction(HEADING, 0, 0, "i", measured=0.0),
             Instruction(SPEED, 16, 0, "i", measured=100.0)]
    assemble(len(altitude), [*first, *reading.instructions], words, [90.0])


def test_the_last_target_reads_the_final_straight_in_line_and_a_track_without_one_is_refused():
    """THE LAST WORD (`labeller.vertical`): the last row's angle is toward the height on the final straight-in line one
    step past the end of the track — the line's own angle, not the track's last piece (a 3° descent whose last 20 rows
    flatten to 1.2°, given a line at 2.5°); a track whose last descent has no line is refused by name."""
    one, words = spec(), Words(spec())
    distance = np.arange(140) * 150.0
    altitude = np.concatenate((np.full(20, 1200.0), 1200.0 - np.arange(1, 101) * 150.0 * np.tan(np.radians(3.0))))
    altitude = np.concatenate((altitude, altitude[-1] - np.arange(1, 21) * 150.0 * np.tan(np.radians(1.2))))
    reading = read_vertical(distance, altitude, one, words, [], FinalLine(2.5, 0.0))
    value, level = _in_force(reading.instructions, len(altitude), words)
    assert not level[-1] and value[-1] == pytest.approx(2.5, abs=1e-6)
    assert reading.final_line.angle_deg == 2.5 and reading.final_angle_row == 121      # the last piece, said a step early
    with pytest.raises(Refused, match="no final straight-in line"):
        read_vertical(distance, altitude, one, words, [], None)


def test_the_go_around_row_is_the_first_row_whose_target_climbs():
    """THE GO-AROUND (`labeller.vertical`): a 3° descent to a go-around, a 6° climb, a level and a 3° descent to the end:
    "go-around" is said at the first row whose target (the joined line one step on) climbs steeper than the level
    angle — one step before the climb is read; its angle word climbs, the row before it does not."""
    one, words = spec(), Words(spec())
    tan3 = 150.0 * np.tan(np.radians(3.0))
    down = 900.0 - np.arange(1, 61) * tan3
    up = down[-1] + np.arange(1, 31) * 150.0 * np.tan(np.radians(6.0))
    altitude = np.concatenate((np.full(30, 900.0), down, up, np.full(30, up[-1]), up[-1] - np.arange(1, 61) * tan3))
    distance = np.arange(len(altitude)) * 150.0
    reading = read_vertical(distance, altitude, one, words, [89], FinalLine(3.0, 0.0))
    (go,), (read_row,) = reading.go_around_rows, reading.go_around_read_rows
    assert abs(read_row - 90) <= 1 and go == read_row - 1
    value, level = _in_force(reading.instructions, len(altitude), words)
    assert not level[go - 1: go + 1].any()
    assert value[go] < -one.level_angle_deg and value[go - 1] >= -one.level_angle_deg      # descending positive
    assert [abs(row - said) <= 1 for row, said in zip(reading.final_descent_rows, (29, 149))] == [True, True]


def test_the_final_rows_run_from_where_each_final_descent_is_said_to_its_go_around():
    """`read.final_rows`: on a flight with a go-around, each final descent's rows run from the row it is said at (one
    step before it is read) to its approach's go-around row, and the last one to the end."""
    e, n, altitude, track, speed = fly_legs(GO_AROUND_LEGS, 90.0, 900.0, -400.0, 0.0)
    one = spec()
    reading = read_flight(instruction_flight(e, n, altitude, track, speed), instruction_airport(), one, Words(one))
    (go,) = reading.go_around_rows
    starts = np.flatnonzero(np.diff(reading.final_rows.astype(int), prepend=0) == 1)
    assert len(starts) == 2 and starts[0] < go and not reading.final_rows[go: starts[1]].any()
    assert reading.final_rows[starts[0]: go].all() and reading.final_rows[starts[1]:].all()


def test_the_runway_word_that_ends_a_go_around_comes_at_the_latest_where_the_final_descent_is_said():
    """D19: with no level-off after the climb, the runway word comes where the final descent is SAID
    (`final_descent_rows`, one step before the descent is read); a level-off before it still comes first."""
    from types import SimpleNamespace

    from labeller.read import runway_again_rows
    from labeller.vertical import VerticalPiece, VerticalReading

    one = spec()
    words = Words(one)
    height = np.concatenate((np.full(30, 300.0), np.full(70, 600.0)))
    final = Instruction(ALTITUDE, words.altitude_index(600.0), 59, "target", measured=590.0)  # descent read at row 60
    found = [SimpleNamespace(point=10)]
    climbing = [VerticalPiece(0, 20, MOVE, angle_deg=3.0), VerticalPiece(20, 60, MOVE, angle_deg=-3.0)]
    reading = VerticalReading([final], climbing, go_around_rows=[19], go_around_read_rows=[20], height_m=height,
                              final_descent_rows=[59], distance_m=np.arange(100) * 150.0)
    assert runway_again_rows(found, reading, height, 100, one, words) == [59]
    level = VerticalPiece(40, 60, LEVEL, target_index=words.altitude_index(600.0), median_m=600.0)
    reading = VerticalReading([final], [*climbing[:1], VerticalPiece(20, 40, MOVE, angle_deg=-3.0), level],
                              go_around_rows=[19], go_around_read_rows=[20], height_m=height,
                              final_descent_rows=[59], distance_m=np.arange(100) * 150.0)
    assert runway_again_rows(found, reading, height, 100, one, words) == [40]


def test_a_level_between_two_grid_levels_is_found_and_named_by_the_nearest():
    """§4.4: the level test is the piece's own median ± 25 m, not the grid's band — a level at 630 m, 30 m from both
    neighbours, is a level (named by the lower, at a tie); its target is said with its own height: the class whose band
    holds it, at a position."""
    one, words = spec(), Words(spec())
    distance = np.arange(80) * 150.0
    altitude = np.concatenate((np.full(40, 630.0), 630.0 - np.arange(1, 41) * 150.0 * np.tan(np.radians(3.0))))
    pieces = vertical_pieces(distance, altitude, one, words)
    assert pieces[0].kind == LEVEL and words.altitude_level_m(words.level_class(pieces[0].target_index)) == 600.0 and pieces[0].stop >= 39
    reading = read_own(distance, altitude, one, words, [])
    first = reading.instructions[0]
    assert (first.row, first.value) == (0, words.level_word(first.measured)[0])
    assert first.measured == pytest.approx(630.0, abs=1.0)


def test_a_slow_descent_inside_one_450_m_step_is_not_a_level():
    """A 0.6° descent from 3,350 m to 3,120 m stays inside the band of the 3,150 m level (ε 235 m) all the way: it is
    still a move — the level test reads the piece, not the grid."""
    one, words = spec(), Words(spec())
    distance = np.arange(150) * 150.0
    altitude = 3350.0 - distance * np.tan(np.radians(0.6))
    pieces = vertical_pieces(distance, altitude, one, words)
    assert {piece.kind for piece in pieces} == {MOVE}


def test_a_piece_flatter_than_the_level_angle_is_a_level_beyond_the_band():
    """§4.4 (the user, 2026-10-13): a 0.4° piece of 60 s drops 63 m, beyond the band about its median, and is a level all
    the same, named by the grid level nearest its median; at 0.6° it is a move."""
    one, words = spec(), Words(spec())
    assert one.level_angle_deg == 0.5
    distance = np.arange(30) * 300.0
    for angle_deg, kind in ((0.4, LEVEL), (0.6, MOVE)):
        altitude = 900.0 - distance * np.tan(np.radians(angle_deg))
        assert altitude[0] - altitude[-1] > 2 * one.level_band_m
        (piece,) = vertical_pieces(distance, altitude, one, words)
        assert piece.kind == kind
    (piece,) = vertical_pieces(distance, 900.0 - distance * np.tan(np.radians(0.4)), one, words)
    assert piece.target_index == words.altitude_index(float(np.median(900.0 - distance * np.tan(np.radians(0.4)))))


def test_a_flight_climbing_at_the_end_is_refused():
    one, words = spec(), Words(spec())
    altitude = np.concatenate((np.full(30, 900.0), 900.0 + np.arange(1, 31) * 3.0))
    with pytest.raises(Refused, match="climbing at the end"):
        read_own(np.arange(60) * 200.0, altitude, one, words, [])


def test_the_final_path_angle_is_read_on_the_last_straight_in_run_between_5000_and_300_m():
    """`read.final_line`: a downwind leg 3 km off the centreline (moving away from the threshold, so as near
    as 1 km before it), then a final from 9 km on a 3° line that flattens to 1° inside the last 300 m: the line reads
    3°, neither the downwind nor the flattened tail in it, and the runway's threshold height above E; a track that ends
    6 km out has no line."""
    downwind = np.linspace(1000.0, 7000.0, 60)
    final = np.linspace(9000.0, 50.0, 130)
    on_line = 15.0 + final * np.tan(np.radians(3.0))
    flat = 15.0 + 300.0 * np.tan(np.radians(3.0)) - (300.0 - final) * np.tan(np.radians(1.0))
    before = np.concatenate((downwind, final))
    right = np.concatenate((np.full(60, -3000.0), np.zeros(130)))
    height = np.concatenate((np.full(60, 600.0), np.where(final > 300.0, on_line, flat)))

    def relative(rows):
        return RunwayRelative(before_threshold_m=before[rows], right_of_course_m=right[rows],
                              track_minus_course_deg=np.zeros(len(before[rows])),
                              height_above_threshold_m=height[rows])

    airport = instruction_airport()
    runway = next(c for c in airport.candidates if c.ident == "09")
    every = slice(None)
    line = final_line(relative(every), height, runway, airport.elevation_m)
    assert line.angle_deg == pytest.approx(3.0, abs=1e-6)
    assert line.runway_m == pytest.approx(runway.elevation_m - airport.elevation_m)
    far = before > 6000.0
    assert final_line(relative(far), height[far], runway, airport.elevation_m) is None


def test_the_speed_words_say_the_fitted_speed_at_every_row_it_changes_to_the_approach_s_end():
    """§4.5 (v29, the user 2026-12-01: no "unspecified"; step targets): the speed fitted by straight pieces against time
    is said at every row where its class or position changes — no new class in a hold, a word at every row of a change
    of speed — to the approach's last row, the slowing on the final included."""
    one, words = spec(), Words(spec())
    time = np.arange(200) * INSTRUCTION_STEP_S
    speed = np.concatenate((np.full(50, 120.0), 120.0 - np.arange(1, 31) * 1.0, np.full(60, 90.0),
                            90.0 - np.arange(1, 31) * 0.5, np.full(30, 75.0)))
    said = read_speed(time, speed, one, words)
    classes = [i.row for i in said if i.kind != POSITION]
    assert classes[0] == 0 and not any(0 < row < 49 or 82 < row < 139 or row > 172 for row in classes)
    rows = {i.row for i in said}
    assert all(row in rows for row in (*range(51, 80), *range(141, 170)))
    in_force = np.full(len(speed), np.nan)
    for item in said:
        in_force[item.row:] = item.measured
    assert in_force == pytest.approx(speed, abs=one.speed_fit_tolerance_mps)
    assert [words.speed_mps(i.value) for i in (said[0], said[-1])] == [120.0, 75.0]


def test_an_instruction_outside_the_sentence_is_refused_by_name():
    """A32: an instruction outside the sentence's rows is refused by name by the assembly — never an `IndexError`."""
    words = Words(spec())
    with pytest.raises(Refused, match="instruction outside the sentence: speed at row 3 of 3"):
        assemble(3, [*_first_step(words), Instruction(SPEED, 1, 3, "step", measured=words.speed_mps(1))], words, [90.0])


def _first_step(words):
    """Row 0's words: runway 0, heading 90° right of the course, level at 900 m, 100 m/s — each at its class's value."""
    return [Instruction(RUNWAY, 0, 0, "i"), Instruction(HEADING, 18, 0, "i", measured=90.0),
            Instruction(ALTITUDE, LEVEL_15, 0, "i", measured=900.0), Instruction(SPEED, 16, 0, "i", measured=100.0)]


def test_the_assembly_drops_repeats_and_refuses_conflicts_and_an_empty_first_step():
    """The assembly (`vocabulary.sentence.assemble`): a word equal to the one in force, at the same position, is dropped;
    two words of one column in one step and an incomplete first step are refused by name; a word of the class in force
    at another position says the position alone."""
    words = Words(spec())
    base = _first_step(words)
    grid, positions, kept = assemble(10, [*base, Instruction(HEADING, 18, 4, "repeat", measured=90.0)], words, [90.0])
    assert grid[4, HEADING] == UNCHANGED and np.isnan(positions[4, HEADING]) and len(kept) == 4 and grid.shape == (10, 4)
    grid, positions, kept = assemble(10, [*base, Instruction(ALTITUDE, LEVEL_15, 4, "position", measured=880.0)], words,
                                     [90.0])
    assert grid[4, ALTITUDE] == UNCHANGED and words.band_value(ALTITUDE, LEVEL_15, positions[4, ALTITUDE]) == \
        pytest.approx(880.0)
    with pytest.raises(Refused, match="two instructions in one step"):
        assemble(10, [*base, Instruction(HEADING, 20, 0, "clash", measured=100.0)], words, [90.0])
    with pytest.raises(Refused, match="two instructions in one step"):
        assemble(10, [*base, Instruction(HEADING, 18, 4, "repeat", measured=90.0),
                      Instruction(HEADING, 30, 4, "other", measured=150.0)], words, [90.0])
    with pytest.raises(Refused, match="first step incomplete"):
        assemble(10, base[:-1], words, [90.0])
    with pytest.raises(Refused, match=r"first step incomplete: no word for \['runway'\]"):
        assemble(10, base[1:], words, [90.0])
    with pytest.raises(Refused, match=r"first step incomplete: no word for \['heading'\]"):
        assemble(10, [base[0], *base[2:], Instruction(HEADING, 18, 4, "later", measured=90.0)], words, [90.0])


def test_an_angle_class_holds_its_angle_like_a_level_class():
    """The assembly under an angle class (rule 8 deleted with the angle classes, the user 2026-12-07): a row may say
    nothing and hold the angle; a repeat of the angle in force is dropped; another angle of the class says its
    position alone."""
    words = Words(spec())
    first = [*_first_step(words)[:2], Instruction(ALTITUDE, DESCENT, 0, "i", measured=3.0), _first_step(words)[3]]
    later = [Instruction(ALTITUDE, DESCENT, 1, "repeat", measured=3.0),
             Instruction(ALTITUDE, DESCENT, 3, "position", measured=2.5)]
    grid, positions, kept = assemble(4, [*first, *later], words, [90.0])
    assert (grid[1:, ALTITUDE] == UNCHANGED).all() and np.isnan(positions[1:3, ALTITUDE]).all()
    assert words.band_value(ALTITUDE, DESCENT, positions[3, ALTITUDE]) == pytest.approx(2.5) and len(kept) == 5


def test_the_runway_said_again_after_a_go_around_is_kept():
    words = Words(spec())
    instructions = [*_first_step(words), Instruction(RUNWAY, RUNWAY_GO_AROUND, 3, "go-around"),
                    Instruction(RUNWAY, 0, 6, "runway again")]
    grid, _, kept = assemble(10, instructions, words, [90.0])
    assert [(int(r), int(grid[r, RUNWAY])) for r in np.nonzero(grid[:, RUNWAY] != UNCHANGED)[0]] == [
        (0, 0), (3, RUNWAY_GO_AROUND), (6, 0)]


# ---- the grammar (§3.2, §3.7)
#: an angle interval that bounds nothing: every angle of the classes (descending positive, degrees)
EVERY_ANGLE = (-15.0, 10.0)


def _both(lower, upper, angles=EVERY_ANGLE) -> grammar.Reach:
    """The level classes' heights [lower, upper] and the angle classes' interval ``angles`` (each of the heights'
    shape)."""
    return grammar.Reach(lower, upper, *(np.full(np.shape(lower), a) if np.ndim(lower) else a for a in angles))


def _allowed(in_force, step, words, n_candidates, position=None, reach=grammar.NO_REACH) -> bool:
    """May ``step`` be said after ``in_force`` (`grammar.apply` raises no `Ungrammatical`)? An altitude word said
    without ``position`` is said at the point of its band nearest ``reach`` (`_nearest_position`)."""
    if position is None:
        position = math.nan if step[ALTITUDE] == UNCHANGED else _nearest_position(words, step[ALTITUDE], reach)
    try:
        grammar.apply(in_force, step, words, n_candidates, position, reach)
    except grammar.Ungrammatical:
        return False
    return True


#: the level class of level 15 (900 m)
LEVEL_15 = Words(spec()).level_class(15)


def _state(**changes):
    return grammar.InForce(**{"runway": 0, "go_around": False, "heading": 0, "altitude": LEVEL_15, "speed": 16,
                              "heading_runway": 0, **changes})


def _step(**said):
    row = [UNCHANGED] * 4
    for name, value in said.items():
        row[{"runway": RUNWAY, "heading": HEADING, "altitude": ALTITUDE, "speed": SPEED}[name]] = value
    return row


def _nearest_position(words, index, reach):
    """The position of altitude class ``index`` whose value lies in its kind's interval of ``reach`` where its band
    meets it (the lowest such point; the band's lower edge with no lower end): the classes alone decide whether a
    class can be said (the mask's reading, `grammar` THE MASK)."""
    lower, upper = _band(words, index)
    low = reach.lower if words.is_level_class(index) else reach.angle_lowest
    at = lower if math.isnan(low) else min(max(lower, low), upper)
    return words.band_position(ALTITUDE, index, at)


def _band(words, index):
    """The band of altitude class ``index``: (lower, upper), m above E (a level class) or degrees (an angle class)."""
    lower = float(words.lower[ALTITUDE][index])
    return lower, lower + float(words.width[ALTITUDE][index])


@pytest.mark.parametrize("in_force, step, allowed", [
    # the first predicted step: a candidate and every column (rule 1)
    (None, [0, 0, 15, 16], True),
    (None, [RUNWAY_GO_AROUND, 0, 15, 16], False),
    (None, [UNCHANGED, 0, 15, 16], False),
    (None, [5, 0, 15, 16], False),                    # not a candidate of 2
    # G false: another candidate (no runway lock, D12), never the one in force, a go-around
    ({}, {"runway": 1}, True),
    ({}, {"runway": 0}, False),
    ({}, {"runway": RUNWAY_GO_AROUND}, True),
    # G true: any candidate ends it, R included; no second go-around
    ({"go_around": True}, {"runway": 0}, True),
    ({"go_around": True}, {"runway": 1}, True),
    ({"go_around": True}, {"runway": RUNWAY_GO_AROUND}, False),
])
def test_every_row_of_the_runway_table(in_force, step, allowed):
    words = Words(spec())
    state = None if in_force is None else _state(**in_force)
    row = step if isinstance(step, list) else _step(**step)
    assert _allowed(state, row, words, 2) is allowed


def test_the_runway_word_ends_the_go_around_and_keeps_r_through_it():
    words = Words(spec())
    after = grammar.apply(_state(runway=1), _step(runway=RUNWAY_GO_AROUND), words, 2)
    assert (after.runway, after.go_around) == (1, True)
    assert grammar.apply(after, _step(runway=0), words, 2) == _state(runway=0)


def test_rule_7_a_word_in_force_is_not_said_again():
    """Rule 7: a heading, altitude or speed word already in force is refused; a heading word only under the runway it
    was said under (a heading is a track relative to its runway's course)."""
    words = Words(spec())
    state = _state(runway=0, heading=3, speed=16, heading_runway=0)
    for step, found in ((_step(speed=16), "speed class 16"), (_step(heading=3), "heading class 3"),
                        (_step(altitude=LEVEL_15), f"altitude class {LEVEL_15}")):
        with pytest.raises(grammar.Ungrammatical, match="word in force said again") as refused:
            grammar.apply(state, step, words, 2, 0.5 if step[ALTITUDE] != UNCHANGED else math.nan)
        assert str(refused.value) == f"word in force said again: {found} already in force (rule 7)"
    # another runway: the same heading class is another track, so it is said again, and kept under the new runway
    after = grammar.apply(state, _step(runway=1, heading=3), words, 2)
    assert (after.runway, after.heading, after.heading_runway) == (1, 3, 1)
    # "go-around" keeps the runway in force, so the heading in force stays refused under it
    with pytest.raises(grammar.Ungrammatical, match="word in force said again"):
        grammar.apply(state, _step(runway=RUNWAY_GO_AROUND, heading=3), words, 2)
    # another word of each column passes; a position alone in the class in force too
    assert grammar.apply(state, _step(speed=15), words, 2).speed == 15
    assert grammar.apply(state, _step(), words, 2, 0.2) == state


def test_rule_3_the_altitude_class_in_force_meets_the_reach_and_the_target_lies_in_it():
    """Rule 3 (stage B handover §2.4): the altitude class in force after the step — said, or kept by "unchanged" — has
    its band meet its kind's interval ([L, U] for a level class, the angle interval for an angle class); a value said
    lies in it (within the round-off); an end not given bounds nothing; L > U is refused by name. A class said without
    its position, or a position alone with no class in force, is refused by name."""
    words = Words(spec())
    index = words.level_class(words.altitude_index(900.0))
    lower, upper = _band(words, index)
    state = _state(altitude=index)
    other = words.level_class(words.altitude_index(600.0))
    assert _allowed(state, _step(altitude=other), words, 1, 0.5, _both(lower - 400.0, lower - 100.0))
    with pytest.raises(grammar.Ungrammatical, match="altitude out of reach") as refused:
        grammar.apply(state, _step(), words, 1, math.nan, _both(upper + 10.0, upper + 200.0))   # the class kept misses it
    assert "(rule 3)" in str(refused.value)
    # the class meets [L, U], but the target said lies outside it; just inside it passes
    middle = words.band_value(ALTITUDE, index, 0.5)
    assert not _allowed(state, _step(), words, 1, 0.2, _both(middle, upper + 100.0))
    assert _allowed(state, _step(), words, 1, words.band_position(ALTITUDE, index, middle), _both(middle, upper + 100.0))
    assert _allowed(state, _step(), words, 1, words.band_position(ALTITUDE, index, middle - 0.5 * grammar.cpp.REACH_ROUNDOFF_M),
                    _both(middle, upper + 100.0))
    assert _allowed(state, _step(), words, 1, 0.0, _both(math.nan, upper))                      # no lower end
    with pytest.raises(ValueError, match="an empty reach"):
        grammar.apply(state, _step(), words, 1, math.nan, _both(upper, lower))
    with pytest.raises(ValueError, match="says its position"):
        grammar.apply(state, _step(altitude=other), words, 1)
    with pytest.raises(ValueError, match="no altitude class in force"):
        grammar.apply(None, [0, 0, UNCHANGED, 16], words, 1, 0.5)
    # an angle class reads the angle interval, not the heights: kept, said and at a value outside it
    descending = _state(altitude=DESCENT)
    heights = (lower - 400.0, lower - 100.0)
    assert _allowed(descending, _step(), words, 1, math.nan, _both(*heights, (2.0, 4.0)))
    with pytest.raises(grammar.Ungrammatical, match="altitude out of reach"):
        grammar.apply(descending, _step(), words, 1, math.nan, _both(*heights, (-3.0, -1.0)))     # climbs only
    assert _allowed(state, _step(altitude=DESCENT), words, 1, words.band_position(ALTITUDE, DESCENT, 3.0),
                    _both(*heights, (2.0, 4.0)))
    assert not _allowed(state, _step(altitude=DESCENT), words, 1, words.band_position(ALTITUDE, DESCENT, 5.0),
                        _both(*heights, (2.0, 4.0)))
    assert _allowed(descending, _step(), words, 1, words.band_position(ALTITUDE, DESCENT, 4.0 + 0.5e-9),
                    _both(*heights, (2.0, 4.0)))                                  # within the angle round-off


def test_each_broken_rule_says_what_it_found():
    """The labeller counts refusals by reason; the detail says which of the rules that share a reason broke."""
    words = Words(spec())
    for in_force, step, found in (
            (None, _step(runway=0), "first step incomplete: no word for ['heading', 'altitude', 'speed']"),
            (None, [5, 0, 15, 16], "runway word not permitted: the first step says 5, not a candidate"),
            (_state(), _step(runway=5), "runway word not permitted: 5 is not a candidate of 2"),
            (_state(), _step(runway=0), "runway word not permitted: runway 0 is already in force"),
            (_state(go_around=True), _step(runway=RUNWAY_GO_AROUND),
             "runway word not permitted: go-around while a go-around is in force")):
        position = 0.5 if step[ALTITUDE] != UNCHANGED else math.nan
        with pytest.raises(grammar.Ungrammatical) as refused:
            grammar.apply(in_force, step, words, 2, position)
        assert str(refused.value) == found
    top = words.n_altitude_classes - 1
    for outside in (-2, top + 1):
        with pytest.raises(ValueError, match=f"altitude class {outside} outside 0..{top}"):
            grammar.apply(_state(), _step(altitude=outside), words, 2, 0.5)
        with pytest.raises(ValueError, match=f"altitude class {outside} outside 0..{top}"):
            grammar.column_mask([_state()], np.array([[UNCHANGED, UNCHANGED, outside]]), SPEED,
                                (np.array([np.nan]),) * 4, [2], words)
    with pytest.raises(ValueError, match="a step has 4 words, got 5"):
        grammar.apply(_state(), [UNCHANGED] * 5, words, 2)


def _small_spec():
    """A vocabulary small enough to say every row: 3 heading classes, 3 levels (0, 600, 1,200 m), 3 speeds."""
    return spec(heading_step_deg=120.0, heading_tolerance_deg=62.0, altitude_segment_steps_m=(600.0,),
                altitude_segment_tops_m=(1200.0,), speed_min_mps=20.0, speed_max_mps=30.0)


def _completions_pass(in_force, prefix, column, reach, words, candidates, permitted):
    """D62's definition: for each word of ``column``, whether some words of the later columns, each among ``permitted``
    (`column_words` order), make the row pass `apply`, an altitude word said at its point nearest the reach — every
    completion tried."""
    import itertools

    later = range(column + 1, 4)
    choices = [[v for v, ok in zip(grammar.column_words(c, words, candidates), permitted[c]) if ok] for c in later]
    out = []
    for word in grammar.column_words(column, words, candidates):
        out.append(any(_allowed(in_force, [*prefix, word, *rest], words, candidates, reach=reach)
                       for rest in itertools.product(*choices)))
    return out


def _all_permitted(words, candidates, column, rng=None):
    sizes = {c: len(grammar.column_words(c, words, candidates)) for c in range(column + 1, 4)}
    if rng is None:
        return {c: np.ones(n, bool) for c, n in sizes.items()}
    return {c: rng.random(n) < 0.5 for c, n in sizes.items()}


#: heights of the small vocabulary's tests (m above E): none, one band, between two levels, above every band, one end;
#: each with the angle interval unbounded, inside the descent class, across level flight, or empty (only a level
#: class reaches)
SMALL_REACHES = tuple(
    grammar.Reach(lower, upper, *angles)
    for lower, upper in ((math.nan, math.nan), (550.0, 650.0), (700.0, 1100.0), (2000.0, 2500.0), (math.nan, 100.0))
    for angles in ((math.nan, math.nan), (2.0, 4.0), (-1.0, 0.2), (math.inf, -math.inf)))


def test_the_column_mask_is_every_completion_through_apply_on_every_row_of_a_small_vocabulary():
    """D62: on a small vocabulary, every state in force (and none: the first step), every word of the earlier columns,
    several reaches, every column: the mask is the definition — some completion of the later columns passes `apply`,
    each completion checked by `apply` itself — with every later word permitted and with random permitted words. This
    guards the property the mask rests on (the grammar's module docstring: a heading or speed word enters the rules only
    through rules 1 and 7): a change of the rules that breaks it fails here, and `column_mask` must change with the
    rules. The heading and speed in force are class 0 under their own runway, or another class (the last speed) under
    the other runway (rule 7's two cases)."""
    import itertools

    words, candidates = Words(_small_spec()), 2
    rng = np.random.default_rng(7)
    states = [None] + [grammar.InForce(r, g, heading, a, speed, (r + moved) % candidates)
                       for r in range(candidates) for g in (False, True) for a in range(words.n_altitude_classes)
                       for heading, speed, moved in ((0, 0, 0), (1, words.n_speed_levels - 1, 1))]
    checked = 0
    for column in range(4):
        prefixes = list(itertools.product(*(grammar.column_words(c, words, candidates) for c in range(column))))
        for state in states:
            for reach in SMALL_REACHES:
                for draw in (None, rng):
                    permitted = _all_permitted(words, candidates, column, draw)
                    n = len(prefixes)
                    mask = grammar.column_mask([state] * n, np.array(prefixes).reshape(n, column), column,
                                               tuple(np.full(n, h) for h in reach), [candidates] * n,
                                               words, {c: np.tile(p, (n, 1)) for c, p in permitted.items()})
                    for k, prefix in enumerate(prefixes):
                        expected = _completions_pass(state, list(prefix), column, reach, words, candidates, permitted)
                        assert mask[k].tolist() == expected, (column, state, reach, prefix)
                        checked += 1
    assert checked > 5_000
    with pytest.raises(ValueError, match="later columns"):        # permitted words of an earlier column: refused
        grammar.column_mask([None], np.zeros((1, 2), dtype=np.int64), 2, (np.zeros(1), np.zeros(1)), [1], words,
                            {1: np.ones((1, 3), bool)})


def test_the_column_mask_is_every_completion_through_apply_on_random_rows_of_the_chosen_vocabulary():
    """D62 on the spec's grid and classes: random states, earlier words and reaches, a batch of aircraft with different
    numbers of candidates; with every later word permitted where the completions are few enough to try them all, and
    with a few random permitted words in every column."""
    words = Words(spec())
    rng = np.random.default_rng(11)
    for column in range(4):
        for few in (False, True):
            if column < 2 and not few:
                continue                                       # 72 × 40 × 47 completions: too many to try
            batch = 6
            candidates = [int(rng.integers(1, 4)) for _ in range(batch)]
            in_force = [None if rng.random() < 0.2 else grammar.InForce(
                int(rng.integers(0, n)), bool(rng.random() < 0.3), int(rng.integers(0, words.n_heading)),
                int(rng.integers(0, words.n_altitude_classes)), int(rng.integers(0, words.n_speed_levels)),
                int(rng.integers(0, n))) for n in candidates]
            prefix = np.array([[int(rng.choice(grammar.column_words(c, words, n))) for c in range(column)]
                               for n in candidates]).reshape(batch, column)
            low = rng.uniform(0.0, 3000.0, batch)
            high = low + rng.uniform(0.0, 600.0, batch)
            lowest = rng.uniform(-15.0, 10.0, batch)                       # the angle interval
            reach = grammar.Reach(low, high, lowest, lowest + rng.uniform(0.0, 5.0, batch))
            most = max(candidates)
            permitted = {c: (rng.random((batch, len(grammar.column_words(c, words, most)))) < 4.0 / len(
                grammar.column_words(c, words, most))) if few else np.ones((batch, len(grammar.column_words(c, words, most))),
                                                                          bool) for c in range(column + 1, 4)}
            mask = grammar.column_mask(in_force, prefix, column, reach, candidates, words, permitted)
            assert mask.shape == (batch, len(grammar.column_words(column, words, most)))
            for j in range(batch):
                mine = {c: p[j][: len(grammar.column_words(c, words, candidates[j]))] for c, p in permitted.items()}
                expected = _completions_pass(in_force[j], prefix[j].tolist(), column,
                                             grammar.Reach(*(float(h[j]) for h in reach)), words, candidates[j], mine)
                own = len(grammar.column_words(column, words, candidates[j]))
                assert mask[j, :own].tolist() == expected, (column, few, j)
                assert not mask[j, own:].any()                 # a candidate the airport does not have


def test_the_altitude_mask_permits_the_classes_whose_band_meets_the_reach():
    """Rule 3 in the mask: the altitude column permits exactly the level classes whose band meets [L, U] and the angle
    classes whose band meets the angle interval (not the class in force: rule 7), and "unchanged" only when the class
    in force meets its kind's interval."""
    words = Words(spec())
    index = words.level_class(words.altitude_index(900.0))
    reach = _both(np.array([700.0]), np.array([1000.0]), (np.array([2.0]), np.array([4.0])))
    mask = grammar.column_mask([_state(altitude=index)], np.array([[UNCHANGED, UNCHANGED]]), ALTITUDE, reach, [1],
                               words)[0]
    meets = [k for k in range(ANGLE_CLASSES, words.n_altitude_classes)
             if _band(words, k)[1] >= 700.0 and _band(words, k)[0] <= 1000.0]
    assert mask[0] and {k - 1 for k, ok in enumerate(mask) if ok and k > 0} == {DESCENT, *meets} - {index}
    away = grammar.column_mask([_state(altitude=index)], np.array([[UNCHANGED, UNCHANGED]]), ALTITUDE,
                               _both(np.array([2000.0]), np.array([2400.0])), [1], words)[0]
    assert not away[0] and away[words.level_class(words.altitude_index(2200.0)) + 1]
    descending = grammar.column_mask([_state(altitude=DESCENT)], np.array([[UNCHANGED, UNCHANGED]]), ALTITUDE,
                                     reach, [1], words)[0]
    assert descending[0] and not descending[1 + DESCENT]               # kept: its band meets 2–4°; rule 7


# ---- the altitude words above the airport elevation (D58)
def test_two_airports_of_different_elevation_say_one_word_for_one_height_above_it():
    """D58: the same flight 128 m higher at an airport 128 m higher (E = 188 m, the highest threshold of the training
    airports) reads the same sentence, a go-around included: the targets are heights above E."""
    one, words = spec(), Words(spec())
    low = instruction_airport()
    high = raised_airport(low, 188.0)
    rise = high.elevation_m - low.elevation_m
    e, n, altitude, track, speed = fly_legs(GO_AROUND_LEGS, 90.0, 900.0, -400.0, 0.0)
    first = read_flight(instruction_flight(e, n, altitude, track, speed), low, one, words)
    second = read_flight(instruction_flight(e, n, altitude + rise, track, speed), high, one, words)
    assert second.go_around_rows == first.go_around_rows and len(first.go_around_rows) == 1
    assert np.array_equal(second.words, first.words)
    assert np.allclose(second.positions, first.positions, atol=1e-9, equal_nan=True)
    assert second.height_m == pytest.approx(first.height_m, abs=1e-6)
    first_target = words.band_value(ALTITUDE, int(second.words[0, ALTITUDE]), float(second.positions[0, ALTITUDE]))
    assert first_target == pytest.approx(840.0, abs=1.0)                            # 1,028 m MSL at E = 188 m


#: `GO_AROUND_LEGS` with the climb in two steps: 240 m, a level of 24 s, then 400 m — the first level after the
#: go-around is 240 m above its lowest point, between 150 m and 150 m + E at an airport of E = 188 m.
GO_AROUND_STEP_LEGS = [*GO_AROUND_LEGS[:2], (20, 0, 70, 6.0), (12, 0, 70, 0), (18, 0, 70, 400.0 / 36.0),
                       *GO_AROUND_LEGS[4:]]


def test_the_runway_word_after_a_go_around_reads_the_climb_above_the_airport_elevation():
    """D19, D58: the runway word that ends a go-around is said at the first level at least 150 m above the go-around's
    lowest point, both heights above E — at E = 188 m the level 240 m up is it (read on MSL against heights above E,
    it would not be: 240 < 150 + 188)."""
    one, words = spec(), Words(spec())
    high = raised_airport(instruction_airport(), 188.0)
    e, n, altitude, track, speed = fly_legs(GO_AROUND_STEP_LEGS, 90.0, 1028.0, -400.0, 0.0)
    reading = read_flight(instruction_flight(e, n, altitude, track, speed), high, one, words)
    (go,), (again,) = reading.go_around_rows, reading.runway_again_rows
    assert go < again <= go + 25                                     # the 24 s level after the first 240 m


# ---- go-arounds (§4.6, D18, D19)
def test_a_go_around_and_a_second_approach():
    """D18, D26 with step targets: "go-around" at the first row whose target climbs — one step before the climb after
    the low pass is read — with the speed word said at row 0 (70 m/s, held throughout); D19: the landed runway said
    again at the first level-off after the climb, before the second final descent is said."""
    one, words = spec(), Words(spec())
    e, n, altitude, track, speed = fly_legs(GO_AROUND_LEGS, 90.0, 900.0, -400.0, 0.0)
    reading = read_flight(instruction_flight(e, n, altitude, track, speed), instruction_airport(), one, words)
    (go,), (again,) = reading.go_around_rows, reading.runway_again_rows
    assert abs(go - 118) <= 2                                        # the climb starts at row 119, 960 m out
    assert columns(reading, RUNWAY) == [(0, 0), (go, RUNWAY_GO_AROUND), (again, 0)]
    index = int(in_force(reading.words)[go, ALTITUDE])
    angle = words.band_value(ALTITUDE, index, float(_altitude_positions(reading)[go]))
    assert not words.is_level_class(index) and angle < -one.level_angle_deg      # a climb angle at the go-around row
    held = in_force(reading.words)
    assert held[go - 1, SPEED] == words.speed_index(70.0)
    assert 157 <= again <= 164                                       # the level-off after the climb (row 159)
    assert reading.checks["go_arounds"][0]["drop_m"] >= 150.0 and reading.checks["go_arounds"][0]["climb_m"] >= 150.0
    first, second = reading.approaches
    assert (first.first, first.end, first.capture_row) == (0, go, 0)
    assert second.first == again and second.end == len(reading.words) and second.capture_row > again
    assert reading.capture_row == second.capture_row                 # the landing approach's
    # the second approach's speed reading starts at the go-around row: its 70 m/s is in force already, so not said
    assert reading.words[go, SPEED] == UNCHANGED and held[go, SPEED] == words.speed_index(70.0)
    assert go_around_in_force(reading) == [{"captured": True, "other_runway": False, "past_threshold": False}]


def _altitude_positions(reading):
    """``[N]`` the altitude position in force at each row (a position said alone moves it)."""
    out = np.full(len(reading.words), np.nan)
    for row in range(len(reading.words)):
        said = reading.positions[row, ALTITUDE]
        out[row] = said if not np.isnan(said) else out[row - 1]
    return out


def test_a_go_around_on_one_runway_and_a_landing_on_another():
    """D26, §4.2: the first row says the runway of the first low pass (09L, the parallel), the runway word that ends the
    go-around the runway the flight landed on (09); the heading words read each one's course."""
    one, words = spec(), Words(spec())
    legs = [*GO_AROUND_LEGS[:6], (40, -4.5, 70, 0), *GO_AROUND_LEGS[7:]]   # a wider second turn: 891 m further south
    e, n, altitude, track, speed = fly_legs(legs, 90.0, 900.0, -400.0, 0.0)
    assert n[100] == pytest.approx(PARALLEL_SPACING_M, abs=1.0)       # the first final: 09L's centreline
    airport = parallel_airport()
    reading = read_flight(instruction_flight(e, n, altitude, track, speed), airport, one, words)
    (go,), (again,) = reading.go_around_rows, reading.runway_again_rows
    left, landed = [candidate.ident for candidate in airport.candidates].index("09L"), 0
    assert columns(reading, RUNWAY) == [(0, left), (go, RUNWAY_GO_AROUND), (again, landed)]
    assert [(a.runway_index, a.capture_row is not None) for a in reading.approaches] == [(left, True), (landed, True)]
    assert reading.runway_index == landed and reading.checks["go_arounds"][0]["candidate"] == left
    assert go_around_in_force(reading)[0]["other_runway"]


def test_a_go_around_without_a_climb_word_is_refused():
    """D26: the go-around row is the row of the climb word; a low point with no climb after it is refused."""
    one, words = spec(), Words(spec())
    distance = np.arange(80) * 150.0
    altitude = np.concatenate((np.full(40, 900.0), 900.0 - np.arange(1, 41) * 150.0 * np.tan(np.radians(3.0))))
    with pytest.raises(Refused, match="go-around without a climb word"):
        read_own(distance, altitude, one, words, [79])


LOW_OVER_THE_RUNWAY = [(30, 0, 70, 0), (102, 0, 70, -GLIDE), (40, 0, 70, 8.0), (10, 0, 70, 0), (30, -6, 70, 0),
                      (162, 0, 70, 0), (30, -6, 70, 0), (20, 0, 70, 0), (99, 0, 70, -GLIDE)]


@pytest.mark.parametrize("short", [True, False])
def test_a_low_pass_over_the_runway_followed_by_a_second_approach_is_read_not_refused(short):
    """§4.6 item 5: a go-around that crosses the threshold low (a landing as the harvest judges one) and comes back is
    read with the go-around rule. A real series ends short of its landing (the data plane's cut): then it holds the low
    crossing only; a series that crosses again is cut at that second crossing, the one it never comes back from."""
    e, n, altitude, track, speed = fly_legs(LOW_OVER_THE_RUNWAY, 90.0, 900.0, 1000.0, 0.0)
    crossings = np.nonzero((e[:-1] < 0.0) & (e[1:] >= 0.0))[0] + 1
    assert len(crossings) == 2 and altitude[crossings[0]] - 100.0 < 100.0   # the go-around crosses under 100 m
    if short:                                                                 # ended 10 rows before the landing
        e, n, altitude, track, speed = (a[: crossings[1] - 10] for a in (e, n, altitude, track, speed))
    reading = read_flight(instruction_flight(e, n, altitude, track, speed), instruction_airport(), spec())
    if short:
        assert not reading.cut_at_crossing and len(reading.words) == len(e)
    else:
        assert reading.cut_at_crossing and len(reading.words) == crossings[1]
    assert len(reading.go_around_rows) == 1 and abs(reading.go_around_rows[0] - crossings[0]) <= 2


def test_the_runway_word_after_a_go_around_waits_for_the_level_off_after_the_climb():
    """D19, D26: a missed approach that first flies level at its low point (early, to the missed approach point): the
    go-around row is where the climb is said, after that level, and the runway is said again at the level held after
    the climb, not at the low one."""
    # down 15 m under the low level and back within 4 s, so the lowest row comes before the level piece begins
    legs = [(30, 0, 70, 0), (78, 0, 70, -GLIDE), (2, 0, 70, 4.0), (15, 0, 70, 0), (40, 0, 70, 8.0), (10, 0, 70, 0),
            (30, -6, 70, 0), (170, 0, 70, 0), (30, -6, 70, 0), (20, 0, 70, 0), (104, 0, 70, -GLIDE)]
    words = Words(spec())
    reading = read_flight(instruction_flight(*fly_legs(legs, 90.0, 900.0, -400.0, 0.0)), instruction_airport(), spec(),
                          words)
    (go,), (again,) = reading.go_around_rows, reading.runway_again_rows
    assert 123 <= go <= 126 and again >= go + 38                     # the climb starts at row 125, lasts 40 rows


def test_a_go_around_needs_a_held_level_before_and_after():
    """A dip on the final and a shallow level-off are not a go-around: no level held 150 m above the low point after it."""
    legs = [(30, 0, 70, 0), (89, 0, 70, -GLIDE), (10, 0, 70, 4.0), (30, -6, 70, 0), (170, 0, 70, 0), (30, -6, 70, 0),
            (200, 0, 70, -GLIDE * 0.15)]
    e, n, altitude, track, speed = fly_legs(legs, 90.0, 900.0, -400.0, 0.0)
    relatives = [relative_to_runway(e, n, track, altitude, candidate) for candidate in instruction_airport().candidates]
    time = np.arange(len(e)) * INSTRUCTION_STEP_S
    assert low_passes(relatives, spec())                              # there is a low pass ...
    assert go_arounds(time, altitude, relatives, spec()) == []        # ... but no go-around


def test_held_level_is_the_highest_height_held_for_the_hold():
    time = np.arange(30) * 2.0
    altitude = np.concatenate((np.full(10, 500.0), np.full(10, 700.0), np.full(10, 300.0)))
    # 700 m is held 18 s, under the 20 s hold; 500 m is held 20 s (its 10 rows and the next)
    assert held_level(time, altitude, 0, 30, 20.0) == 500.0
    assert held_level(time, altitude, 0, 30, 18.0) == 700.0
    assert held_level(time, altitude, 0, 5, 20.0) == -np.inf


def test_a_touch_and_go_is_refused():
    """A low pass past the threshold under 15 m is on the runway: a landing the vocabulary cannot say."""
    legs = [(30, 0, 70, 0), (110, 0, 70, -GLIDE), (12, 0, 70, -1.0), (40, 0, 70, 8.0), (10, 0, 70, 0),
            (30, -6, 70, 0), (200, 0, 70, 0), (30, -6, 70, 0), (20, 0, 70, 0), (104, 0, 70, -GLIDE)]
    e, n, altitude, track, speed = fly_legs(legs, 90.0, 900.0, -400.0, 0.0)
    low = int(np.argmin(altitude[:200]))
    assert e[low] > 0.0 and altitude[low] - 100.0 < 15.0
    with pytest.raises(Refused, match="touch-and-go"):
        read_flight(instruction_flight(e, n, altitude, track, speed), instruction_airport(), spec())


@pytest.mark.parametrize("altitude, refused", [(150.0, True), (600.0, False)])
def test_a_low_pass_the_flight_never_comes_back_from_is_refused_and_an_overflight_is_no_landing(altitude, refused):
    # eastbound over the threshold of 09 (elevation 100 m), a right turn back through the south,
    # westbound to end 3 km short: at 50 m above the threshold that is a landing as the harvest
    # judges one, and the flight coming back from it is refused; at 500 m it is an overflight
    legs = [(40, 0.0, 70.0, 0.0), (30, 6.0, 70.0, 0.0), (60, 0.0, 70.0, 0.0)]
    radius = 70.0 * INSTRUCTION_STEP_S / np.radians(6.0)
    flight = instruction_flight(*fly_legs(legs, 90.0, altitude, -3000.0, -2.0 * radius))
    if refused:
        with pytest.raises(Refused, match="threshold passed before the landing"):
            read_flight(flight, instruction_airport(), spec())
    else:
        with pytest.raises(Refused) as caught:
            read_flight(flight, instruction_airport(), spec())
        assert "threshold passed before the landing" not in str(caught.value)


# ---- the row interval (§4.8, D11, D25)
def test_the_row_interval_divides_the_observation():
    assert [interval_rows(seconds, 2.0) for seconds in (2.0, 4.0, 8.0)] == [1, 2, 4]
    for seconds in (6.0, 3.0, 0.0, 16.0 + 2.0):
        with pytest.raises(ValueError):
            interval_rows(seconds, 2.0)
    assert interval_rows(16.0, 2.0) == 8


def test_the_first_interval_row_is_on_a_utc_multiple():
    assert first_interval_row("2026-06-01T11:00:00Z", 4.0, 2.0) == 0
    assert first_interval_row("2026-06-01T11:00:02Z", 4.0, 2.0) == 1
    assert first_interval_row("2026-06-01T11:00:02Z", 8.0, 2.0) == 3
    with pytest.raises(ValueError):
        first_interval_row("2026-06-01T11:00:01Z", 4.0, 2.0)


def test_at_the_data_step_the_sentence_comes_back():
    words = Words(spec())
    flight = instruction_flight(*fly_legs(GO_AROUND_LEGS, 90.0, 900.0, -400.0, 0.0))
    reading = read_flight(flight, instruction_airport(), spec(), words)
    out, out_at = on_interval(reading.words, reading.positions, 0, 2.0, INSTRUCTION_STEP_S, reading.height_m,
                              reading.distance_m, reading.final_line, words, [90.0])
    assert np.array_equal(out, reading.words) and np.allclose(out_at, reading.positions, equal_nan=True)


def test_the_last_interval_row_says_the_angle_to_the_final_line_one_interval_on():
    """Item 6 (`vocabulary.interval`): on a coarser grid each Δ row under an angle class reads the angle again over Δ;
    the last Δ row's angle is toward the final straight-in line one Δ past that row (`step_target_m`), not the step
    rows' last angle; where the line has reached the runway, the target is the runway's height (never below it; the
    user, 2026-12-06); an angle outside the angle classes is refused by name."""
    from vocabulary.positions import positions_in_force

    words = Words(spec())
    reading = read_flight(instruction_flight(*fly_legs(GO_AROUND_LEGS, 90.0, 900.0, -400.0, 0.0)),
                          instruction_airport(), spec(), words)
    height, distance, final = reading.height_m, reading.distance_m, reading.final_line
    for interval in (4.0, 8.0):
        every = int(interval / INSTRUCTION_STEP_S)
        out, out_at = on_interval(reading.words, reading.positions, 0, interval, INSTRUCTION_STEP_S, height, distance,
                                  final, words, [90.0])
        last = (len(reading.words) - 1) // every * every
        index = int(in_force(out)[-1, ALTITUDE])
        said = words.band_value(ALTITUDE, index, float(positions_in_force(out, out_at)[-1, ALTITUDE]))
        assert not words.is_level_class(index)
        assert abs(said - step_angle_deg(height, distance, final, last, every)) < words.spec.angle_hold_deg
        assert step_target_m(height, distance, final, last, every) < height[last]
    low = height - height[-1] + 5.0                                  # the line passes the runway within the last Δ
    steep = final._replace(angle_deg=9.0)
    assert step_target_m(low, distance, steep, last, 4) == steep.runway_m
    with pytest.raises(Refused, match="altitude angle out of range"):
        on_interval(reading.words, reading.positions, 0, 8.0, INSTRUCTION_STEP_S, height, distance,
                    final._replace(angle_deg=40.0, runway_m=-10_000.0), words, [90.0])


def _grid(rows):
    grid = np.full((len(rows), 4), UNCHANGED, dtype=np.int16)
    for row, said in enumerate(rows):
        for column, value in said.items():
            grid[row, column] = value
    return grid


#: a hand-built sentence on 2 s rows, level at 900 m: two heading words inside one 4 s interval, a speed change, a
#: descent, a go-around and the runway again inside one 8 s interval
HAND = _grid([
    {RUNWAY: 0, HEADING: 0, ALTITUDE: 15, SPEED: 16},
    {HEADING: 1}, {HEADING: 2}, {}, {SPEED: 14}, {}, {ALTITUDE: 10}, {},
    {RUNWAY: RUNWAY_GO_AROUND}, {}, {RUNWAY: 0}, {}, {HEADING: 0}, {}, {}, {},
])


def test_four_seconds_says_the_words_in_force_one_step_before_the_next_interval_row():
    """Item 6: a Δ row says the words in force at the last step row before the next Δ row — the values at the next Δ
    row; the words in force at the end are the step rows'."""
    words = Words(spec())
    out = on_interval_classes(HAND, 0, 4.0, words, [90.0])
    assert out.shape == (8, 4)
    expected = _grid([
        {RUNWAY: 0, HEADING: 1, ALTITUDE: 15, SPEED: 16},     # row 1's words
        {HEADING: 2},                  # row 3: row 2's word in force
        {SPEED: 14},                   # row 5
        {ALTITUDE: 10},                # row 7
        {RUNWAY: RUNWAY_GO_AROUND},    # row 9
        {RUNWAY: 0},                   # row 11
        {HEADING: 0},                  # row 13
        {},
    ])
    assert np.array_equal(out, expected)
    assert np.array_equal(in_force(out)[-1], in_force(HAND)[-1])


def test_eight_seconds_cancels_a_go_around_inside_one_interval():
    """Item 2 at 8 s: a go-around and the runway said again before one Δ row's step target row cancel; from a later
    first row (a later UTC multiple) they fall to two Δ rows and are both said; the first row says every word in force."""
    words = Words(spec())
    out = on_interval_classes(HAND, 0, 8.0, words, [90.0])
    assert np.array_equal(out, _grid([
        {RUNWAY: 0, HEADING: 2, ALTITUDE: 15, SPEED: 16},   # row 3
        {SPEED: 14, ALTITUDE: 10},                           # row 7
        {},                                                  # row 11: the go-around and the runway again cancel
        {HEADING: 0},                                        # row 15
    ]))
    shifted = on_interval_classes(HAND, 1, 8.0, words, [90.0])
    assert np.array_equal(shifted, _grid([
        {RUNWAY: 0, HEADING: 2, ALTITUDE: 15, SPEED: 14},   # row 4
        {RUNWAY: RUNWAY_GO_AROUND, ALTITUDE: 10},            # row 8
        {RUNWAY: 0, HEADING: 0},                             # row 12
        {},                                                  # row 15, the last
    ]))


def test_a_word_said_at_the_last_step_row_before_an_interval_row_goes_to_the_one_before():
    """Item 6 at 4 and 8 s: a word said one step before a Δ row is the value at that Δ row, so the Δ row before it
    says it; a later word of the same column in the same interval replaces it."""
    words = Words(spec())
    first = {RUNWAY: 0, HEADING: 0, ALTITUDE: 15, SPEED: 16}
    sentence = _grid([first, {SPEED: 15}, {}, {HEADING: 1}, {}, {SPEED: 14}, {HEADING: 2, SPEED: 13}, {}, {},
                      {ALTITUDE: 10}, {}, {}, {}])
    out = on_interval_classes(sentence, 0, 8.0, words, [90.0])
    assert np.array_equal(out, _grid([
        {**first, HEADING: 1, SPEED: 15},           # rows 1, 3: up to row 3
        {HEADING: 2, SPEED: 13},                    # rows 5, 6: up to row 7
        {ALTITUDE: 10},                             # row 9: up to row 11
        {},
    ]))
    out = on_interval_classes(sentence, 0, 4.0, words, [90.0])
    assert [int(v) for v in out[:, SPEED]] == [15, UNCHANGED, 14, 13, UNCHANGED, UNCHANGED, UNCHANGED]
    assert int(out[1, HEADING]) == 1 and int(out[3, HEADING]) == 2 and int(out[4, ALTITUDE]) == 10


def test_six_seconds_is_refused_and_a_go_around_at_the_first_row_too():
    words = Words(spec())
    with pytest.raises(ValueError, match="16 s observation"):
        on_interval_classes(HAND, 0, 6.0, words, [90.0])
    with pytest.raises(Refused, match="go-around at the first row"):
        on_interval_classes(HAND, 8, 4.0, words, [90.0])


def test_a_heading_word_moved_across_a_runway_word_is_said_in_the_frame_where_it_is_heard():
    """D46: a heading word said under one course before a runway word and heard with it at one Δ row is the class nearest
    its absolute track under the new course: the same class after a parallel runway, the class of its track after a
    runway 6° off. No sentence is refused; at the step, it is the same word."""
    words = Words(spec())
    sentence = _grid([
        {RUNWAY: 0, HEADING: 0, ALTITUDE: 15, SPEED: 16},
        {}, {}, {}, {RUNWAY: RUNWAY_GO_AROUND}, {}, {HEADING: 2}, {RUNWAY: 1}, {}, {}, {}, {}])
    assert np.array_equal(on_interval_classes(sentence, 0, 2.0, words, [90.0, 96.0]), sentence)
    for courses, heard in (([90.0, 90.005], 2), ([90.0, 96.0], 1)):          # 100° under 96°: +4°, class 1
        out = on_interval_classes(sentence, 0, 8.0, words, courses)
        assert int(out[1, RUNWAY]) == 1 and int(out[1, HEADING]) == heard     # rows 4–7 → Δ row 4


def test_a_heading_word_of_the_class_in_force_under_another_course_is_said_on_the_interval():
    """D46, Claude's reading: a class says a track only with its course. A Δ row whose new heading word, in the frame where
    it is heard, is the class in force under another course says it (its track differs); a change of runway alone says
    no heading word."""
    words = Words(spec())
    sentence = _grid([
        {RUNWAY: 0, HEADING: 1, ALTITUDE: 15, SPEED: 16},
        {}, {}, {}, {RUNWAY: RUNWAY_GO_AROUND}, {}, {HEADING: 3}, {RUNWAY: 1}, {}, {}, {}, {}, {},
        {RUNWAY: RUNWAY_GO_AROUND}, {}, {}, {RUNWAY: 0}])
    out = on_interval_classes(sentence, 0, 8.0, words, [90.0, 100.0])
    assert int(out[1, HEADING]) == 1 and int(out[1, RUNWAY]) == 1       # 105° under 100°: class 1, as in force
    assert int(out[3, RUNWAY]) == RUNWAY_GO_AROUND and int(out[4, RUNWAY]) == 0 and (out[2:, HEADING] == UNCHANGED).all()


TWO_GO_AROUNDS = [*GO_AROUND_LEGS[:8], (89, 0, 70, -GLIDE), (40, 0, 70, 8.0), (10, 0, 70, 0), (30, -6, 70, 0),
                  (170, 0, 70, 0), (30, -6, 70, 0), (20, 0, 70, 0), (104, 0, 70, -GLIDE)]


def test_two_go_arounds_are_three_approaches_each_with_its_own_words():
    """D26 with two go-arounds: each climb is its own go-around row, each approach ends there, and the speed reading of each later approach starts at the go-around row before it. The first low pass is
    440 m past the threshold: the capture corridor ends at the threshold, so that approach has no capture row (whether a
    pass past the threshold should keep its capture is the user's to say, the readout counts them)."""
    one, words = spec(), Words(spec())
    reading = read_flight(instruction_flight(*fly_legs(TWO_GO_AROUNDS, 90.0, 900.0, -400.0, 0.0)),
                          instruction_airport(), one, words)
    first, second = reading.go_around_rows
    assert abs(first - 118) <= 2 and second > reading.runway_again_rows[0] > first
    assert [(a.first, a.end) for a in reading.approaches] == [
        (0, first), (reading.runway_again_rows[0], second), (reading.runway_again_rows[1], len(reading.words))]
    assert go_around_in_force(reading) == [
        {"captured": False, "other_runway": False, "past_threshold": True},
        {"captured": True, "other_runway": False, "past_threshold": False}]
    held = in_force(reading.words)
    for row in reading.go_around_rows:                               # 70 m/s: said, or still in force from row 0
        assert held[row, SPEED] == words.speed_index(70.0)
    assert reading.approaches[0].capture_row is None
    assert all(a.first <= a.capture_row < a.end for a in reading.approaches[1:])


def test_a_heading_word_is_said_where_the_runway_changes_course():
    """D48 (§4.3): a heading word is relative to the course of the runway in force; where R changes course the words
    say the track again under the new course (here the class in force at another position), and later the track one
    step on."""
    one, words = spec(), Words(spec())
    track = np.concatenate((np.full(20, 90.0), np.full(20, 93.0)))
    relatives = [_relative(40, 0, course, track, 0.0) for course in (90.0, 92.0)]
    runway_rows = np.where(np.arange(40) < 10, 0, 1)
    lateral = read_lateral(track, relatives, [90.0, 92.0], [Approach(0, 40, 1)], runway_rows, one, words)
    said = [(i.row, i.value, i.measured, i.info["target_deg"]) for i in lateral.instructions]
    assert said == [(0, 0, 0.0, 90.0), (10, 0, -2.0, 90.0), (19, 0, 1.0, 93.0)]


def test_the_assembly_says_the_class_in_force_again_under_another_course_and_drops_it_under_the_same():
    """D48: a heading word is its absolute track. After a runway word to a course 6° off the class in force is said
    again; to a parallel runway (the same course) it says nothing new and is dropped."""
    words = Words(spec())
    base = _first_step(words)
    again = [Instruction(RUNWAY, RUNWAY_GO_AROUND, 3, "go-around"), Instruction(RUNWAY, 1, 6, "runway again"),
             Instruction(HEADING, 18, 7, "per-step", measured=90.0)]
    grid, _, kept = assemble(10, [*base, *again], words, [90.0, 96.0])
    assert grid[7, HEADING] == 18 and len(kept) == 7
    grid, _, kept = assemble(10, [*base, *again], words, [90.0, 90.0])
    assert grid[7, HEADING] == UNCHANGED and len(kept) == 6


def test_a_step_up_from_a_level_is_a_go_around_climb():
    """`vertical.climb_after`: a level followed straight by a higher level (a step) is a climb said at the first
    level's last row."""
    from labeller.vertical import VerticalPiece, climb_after

    one = spec()
    groups = [[VerticalPiece(0, 20, MOVE, angle_deg=3.0)], [VerticalPiece(20, 40, LEVEL, target_index=5, median_m=300.0)],
              [VerticalPiece(40, 60, LEVEL, target_index=8, median_m=600.0)]]
    assert climb_after(groups, 30, 60, one) == 2
    with pytest.raises(Refused, match="go-around without a climb word"):
        climb_after(groups[:2], 30, 40, one)


def test_the_figures_runner_draws_a_labelled_select_flight_and_never_reads_val(tmp_path, monkeypatch, capsys):
    """A41, D85: the pages come from the select days; the runner takes no split, so val is never read."""
    from ts_transformer.experiments import instruction_figures
    from labeller.artefact import load_signals
    from ts_transformer.tests.support import labelled_instruction_artefact

    labelled_instruction_artefact(tmp_path / "artefact", split="select")
    read = []
    monkeypatch.setattr(instruction_figures, "load_signals",
                        lambda directory, split: read.append(split) or load_signals(directory, split))
    assert instruction_figures.main(["--dir", str(tmp_path / "artefact"), "--count", "2"]) == 0
    assert read == ["select"] and len(list((tmp_path / "artefact" / "figures").glob("*.png"))) == 1
    with pytest.raises(SystemExit):
        instruction_figures.main(["--dir", str(tmp_path / "other"), "--split", "val"])
    assert "unrecognized arguments: --split val" in capsys.readouterr().err


# ---- the readout of the labeller's runner (outline D85)
def test_the_labellers_readout_gives_only_counts_for_the_val_days():
    """A37, D85: `readout.json`, `readout.md` and the printed text (the same text) show every number of train and select
    and, of val, only the flights labelled and refused — no refusal reason, no stratum, airport or word count."""
    import json

    from ts_transformer.experiments.instruction_labels import render, shown
    from labeller.readout import class_usage, flight_record, summarise

    one, words = spec(), Words(spec())
    legs = [(60, 0.0, 100.0, 0.0), (15, -6.0, 100.0, 0.0), (20, 0.0, 90.0, 0.0), (15, -6.0, 85.0, 0.0),
            (120, 0.0, 75.0, -75.0 * np.tan(np.radians(3.0)))]
    reading = read_flight(instruction_flight(*fly_legs(legs, 270.0, 1110.0, -400.0, 0.0)), instruction_airport(), one,
                          words)
    refused = {"dataset_id": "KXXX:r", "airport": "KXXX", "status": "refused", "reason": "a val-only reason",
               "detail": ""}
    numbers = {**summarise([flight_record(reading, words)], [refused]), "class_usage": class_usage(reading.words, words)}
    summary = {split: numbers for split in ("train", "select", "val")}
    out = shown(summary)
    assert out["train"] == numbers and out["select"] == numbers
    assert set(out["val"]) == {"labelled", "refused", "readings"} and (out["val"]["labelled"], out["val"]["refused"]) \
        == (1, 1)
    text = render(out, one)
    assert "| val | 1 | 1 |" in text and "## train" in text and "## select" in text and "## val" not in text
    assert text.count("a val-only reason") == 1                            # train + select's reasons, not val's
    assert "D85" in text and json.loads(json.dumps(out))["val"]["readings"].startswith("not shown")
    # a test artefact (C32): the test split alone, sealed as val is — its counts, nothing else
    test = shown({"test": numbers})
    assert set(test["test"]) == {"labelled", "refused", "readings"}
    text = render(test, one)
    assert "| test | 1 | 1 |" in text and "test：只列数目" in text and "val" not in text
    assert "a val-only reason" not in text and "## " not in text.split("## 1 完整性")[1]


def test_a_hysteresis_says_a_new_heading_word_only_past_its_share_of_a_step():
    """A measurement's setting (`per_step_words` ``threshold_steps``): half a step by default; a larger share holds the
    word in force until the track leaves it by that share."""
    track = np.concatenate((np.full(10, 90.0), np.full(10, 93.0), np.full(10, 94.5)))
    course = np.full(30, 90.0)
    assert step_targets(track, course, 5.0, 0) == [(0, 0.0), (10, 5.0)]                     # 3° > 2.5°
    assert step_targets(track, course, 5.0, 0, threshold_steps=0.75) == [(0, 0.0), (20, 5.0)]   # 4.5° > 3.75°
    assert step_targets(track, course, 5.0, 0, threshold_steps=1.0) == [(0, 0.0)]                # never past 5°
    with pytest.raises(ValueError, match="below half a step"):
        step_targets(track, course, 5.0, 0, threshold_steps=0.3)
