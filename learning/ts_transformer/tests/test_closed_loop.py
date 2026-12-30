"""The closed-loop reading (vocabulary §4.9, D32): the comparison, the corrections, and a flight read and flown again."""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import asdict, fields, replace

import numpy as np
import pytest
import torch

from ts_transformer.autopilot import closed_loop
from ts_transformer.autopilot import replay
from executor.corrector import (
    LATERAL_LOOKAHEAD_M,
    NO_AIM,
    PAST_THRESHOLD,
    REVERSAL_TURN_DEG,
    Aim,
    Corrector,
    ObservedPath,
    final_errors,
    lateral_tolerance_m,
    observed_tracks,
    uncorrected_m,
    vertical_tolerance_m,
)
from ts_transformer.autopilot.closed_loop import heading_lateness_rows, outside_rows
from landing_judge import flown_track
from executor.params import ExecutorParams
from vocabulary.positions import positions_in_force
from vocabulary.airport import published_glidepath_height_m
from labeller.artefact import ClosedLoopSentence, SentenceRows, Withheld, closed_loop_sentences
from labeller.air import AirportWinds
from vocabulary.interval import in_force, on_interval, step_target_row
from labeller.read import read_flight, truncated
from vocabulary.checks import smooth
from vocabulary.records import Refused
from vocabulary.masks.speed import SPEED_FLOOR_MARGIN_MPS
from vocabulary.words import ALTITUDE, ANGLE_CLASSES, COLUMNS, HEADING, RUNWAY, RUNWAY_GO_AROUND, SPEED, UNCHANGED, Words
from ts_transformer.tests.support import (
    MIDDLE, uniform_wind, middle_positions,
    closed_loop_artefact, executor_inputs, fly_legs, instruction_airport, instruction_flight, instruction_spec as spec,
)

CPU = torch.device("cpu")
#: a row's flight with no speed bound, level at 70 m/s, off the final (`Corrector.row`)
#: no altitude bounds (a corrector read without masks)
NO_BOUNDS = lambda runway, go_around, altitude, heading: (math.nan, math.nan)  # noqa: E731
STILL = {"speed_bounds_mps": (math.nan, math.nan), "ground_speed_mps": 70.0, "path_angle_deg": 0.0, "aim": NO_AIM,
         "altitude_bounds": NO_BOUNDS}


#: A ground-referenced artefact's wind fields (none), for hand-built draws.
GROUND_WINDS = AirportWinds(spec(), None)

def observed_level(observed, height_m=900.0, speed_mps=70.0):
    """A hand-built reading's height above E, distance flown and final line on its 2 s rows: level at ``height_m``
    at ``speed_mps``, no final line."""
    rows = len(observed)
    return np.full(rows, height_m), speed_mps * 2.0 * np.arange(rows, dtype=np.float64), None


def plain_corrector(observed, first_row, start, every, words, courses_deg, ground_track_deg=None, final_angle_row=None,
                    *, final=None, observed_heights=None, **changes):
    """A `Corrector` of a hand-built open-loop reading, every class at `MIDDLE`; ``final``: its final rows (none by
    default); ``observed_heights``: its (height, distance, final line), `observed_level` by default; no
    normal-acceleration limit and the labels' share 1 unless changed."""
    final = np.zeros(len(observed), dtype=bool) if final is None else np.asarray(final, dtype=bool)
    heights = observed_level(observed) if observed_heights is None else observed_heights
    return Corrector(observed, middle_positions(observed, words), final, first_row, start, every, words, courses_deg,
                     ground_track_deg, final_angle_row, *heights,
                     **{"normal_accel_max_mps2": 0.0, "ability_share": 1.0, **changes})


def _sentence(*, grid, correction, states, on_interval, lateral_m, vertical_m, uncorrectable, observed_row, matched_row,
              first_row=0, start=0, timed_out=False, outcome="landed", positions=None):
    """A closed-loop sentence built by hand: its rows apart from what is withheld (D82), the withheld fields of the
    labelled flight a synthetic one's; ``positions`` the words' (None: every class at `MIDDLE`)."""
    positions = middle_positions(grid, Words(spec())) if positions is None else positions
    return ClosedLoopSentence(
        rows=SentenceRows(first_row=first_row, start=start, grid=grid, positions=positions,
                          correction=correction, states=states, on_interval=on_interval),
        withheld=Withheld(runway="09", runway_index=0, landing_time_utc="2026-07-01T12:00:00+00:00", capture_row=0,
                          go_around_rows=np.zeros(0, dtype=np.int64), stratum="straight-in", outcome=outcome,
                          timed_out=timed_out, lateral_m=lateral_m, vertical_m=vertical_m, uncorrectable=uncorrectable,
                          levelled_off=np.zeros(len(uncorrectable), dtype=bool),
                          observed_row=observed_row, matched_row=matched_row, crossing_lateral_m=math.nan,
                          crossing_vertical_m=math.nan, ability_share=1.0))


def _changed(sentence, **changes):
    """``sentence`` with ``changes``, each to its rows or to what is withheld (D82), by its name."""
    if "grid" in changes and "positions" not in changes:      # a hand-changed grid: its classes at their nominal positions
        changes["positions"] = middle_positions(changes["grid"], Words(spec()))
    rows = {name: value for name, value in changes.items() if name in {f.name for f in fields(SentenceRows)}}
    held = {name: value for name, value in changes.items() if name not in rows}
    return ClosedLoopSentence(rows=replace(sentence.rows, **rows), withheld=replace(sentence.withheld, **held))


def _params():
    from labeller.measure import CAPTURE_ACCEL_MPS2
    from ts_transformer.experiments.executor_spec import ROLL_RATE_DEG_S

    return ExecutorParams(cycle_s=1.0, bank_rate_deg_s=ROLL_RATE_DEG_S, thrust_time_constant_s=1.5, bank_time_constant_s=2.0, load_time_constant_s=0.8,
                          timeout_factor=1.5, start_rule="trailing-fit-8s", variation_floor=spec().ability_share,
                          capture_accel_mps2=CAPTURE_ACCEL_MPS2)


def _in_service_params():
    """`_params` with the flying limits of an airliner in service (`executor_spec.IN_SERVICE`, as the formal spec): the
    corrector's reach model reads the normal acceleration's bound. Without it (`_params`) every target reads as reached
    in one step, the corrector says the target in force again (which says nothing), and the executor holds its angle
    through it: past the end of the observed path or into a go-around that misses the target by 20–38 m, beyond
    `DUE_ERROR_MAX_M` (2026-12-06)."""
    from ts_transformer.experiments.executor_spec import IN_SERVICE

    return replace(_params(), **{name: value for name, (value, _source) in IN_SERVICE.items()})


# ---- the comparison
def _loop_path():
    """East along n = 0 from e = 0 to 1,000 m, north 500 m, west to e = 500, south across the first leg to n = −500:
    points 50 m apart, height falling 1 m a point."""
    legs = [((0.0, 0.0), (1000.0, 0.0)), ((1000.0, 0.0), (1000.0, 500.0)), ((1000.0, 500.0), (500.0, 500.0)),
            ((500.0, 500.0), (500.0, -500.0))]
    points = [np.array(a) + (np.array(b) - np.array(a)) * t
              for a, b in legs for t in np.linspace(0.0, 1.0, int(math.dist(a, b) / 50.0), endpoint=False)]
    points.append(np.array([500.0, -500.0]))
    e, n = np.array(points).T
    return e, n, 1000.0 - np.arange(len(e))


def test_the_matched_point_moves_forward_and_a_path_that_crosses_itself_does_not_jump():
    """§4.9: the matched point is searched forward from the row before's; e_y right of the observed track positive,
    e_h the flown height above the observed one."""
    e, n, height = _loop_path()
    path = ObservedPath(e, n, height, 0)
    lateral, vertical, *_ = path.match(500.0, 10.0, 990.0)        # over the crossing, on the first leg: 10 m left of east
    assert lateral == pytest.approx(-10.0) and vertical == pytest.approx(990.0 - (1000.0 - 10.0))
    path.match(1010.0, 250.0, 0.0)                              # the north leg, 10 m right of it
    path.match(750.0, 490.0, 0.0)                               # the west leg
    lateral, *_ = path.match(505.0, 5.0, 0.0)                 # over the crossing again: now on the south leg
    assert lateral == pytest.approx(-5.0)                       # 5 m east of southbound is left of it
    assert path.segment > len(e) - 25


def test_a_flown_position_behind_the_matched_point_keeps_it():
    """The matched point never moves back; behind it, e_y is the distance from the path's segments (D83), not from the
    segment's line extended back: at the vertex the matched point stays at, the smaller of the two segments around it
    (A37) — here the one before, from e = 450 to 500."""
    e, n, height = _loop_path()
    path = ObservedPath(e, n, height, 10)
    lateral, *_ = path.match(100.0, -30.0, 0.0)               # behind segment 10 (e = 500 to 550), 30 m right of east
    assert lateral == pytest.approx(math.hypot(350.0, 30.0)) and path.segment == 10    # segment 9 starts at e = 450


def test_e_y_at_the_outside_of_a_turn_is_the_distance_from_the_path():
    """D83: at a vertex of the observed path, a flown position on the outside of the turn is as far from the path as it
    is from the vertex — not from the line of the segment it is matched on — and on its side: right of a left turn."""
    e = np.array([0.0, 100.0, 200.0, 200.0, 200.0])            # east 200 m, then north: a left turn at (200, 0)
    n = np.array([0.0, 0.0, 0.0, 100.0, 200.0])
    path = ObservedPath(e, n, np.zeros(5), 1)
    lateral, *_ = path.match(230.0, -40.0, 0.0)                # beyond the vertex, south-east of it: outside the turn
    assert lateral == pytest.approx(math.hypot(30.0, 40.0)) and lateral > 0.0
    inside = ObservedPath(e, n, np.zeros(5), 1).match(150.0, 20.0, 0.0)     # left of the first leg, along it: as before
    assert inside.lateral_m == pytest.approx(-20.0)


def test_e_y_at_a_vertex_behind_the_matched_segment_is_the_smaller_distance_on_its_side():
    """A37, D83: matched on the segment after a vertex (it never moves back), a position the vertex is the nearest point
    of segment i is measured against segment i − 1 too: the smaller distance, on the nearer segment's side; where the
    vertex is the nearest point of both (the outside of the turn), on the side of the sum of their normals."""
    e = np.array([0.0, 100.0, 200.0, 200.0, 200.0])            # east 200 m, then north: a left turn at (200, 0)
    n = np.array([0.0, 0.0, 0.0, 100.0, 200.0])
    # matched on the northbound segment (row 2 on): a position 5 m south of the eastbound leg, 10 m before the vertex
    south = ObservedPath(e, n, np.zeros(5), 2).match(190.0, -5.0, 0.0)
    assert south.lateral_m == pytest.approx(5.0)                # right of the eastbound leg, 5 m (not 11.2 m left)
    back = ObservedPath(e, n, np.zeros(5), 2).match(150.0, -3.0, 0.0)          # 50 m before the vertex, 3 m south
    assert back.lateral_m == pytest.approx(3.0)
    outside = ObservedPath(e, n, np.zeros(5), 2).match(205.0, -5.0, 0.0)       # south-east of the vertex
    assert outside.lateral_m == pytest.approx(math.hypot(5.0, 5.0))           # as far as the vertex, right of the turn
    for path in (ObservedPath(e, n, np.zeros(5), 2),):
        path.match(190.0, -5.0, 0.0)
        assert path.segment == 2                                 # the matched point stays (it never moves back)
    # a left turn of 135° (more than 90°: there segment 2's own side is the wrong one on the outside of the turn)
    c, k = math.cos(math.radians(135.0)), math.sin(math.radians(135.0))
    sharp_e, sharp_n = np.array([0.0, 100.0, 200.0, 200.0 + 100.0 * c, 200.0 + 200.0 * c]), np.array([0, 0, 0, 100 * k, 200 * k])
    sharp = ObservedPath(sharp_e, sharp_n, np.zeros(5), 2).match(201.0, -3.0, 0.0)
    assert sharp.lateral_m == pytest.approx(math.hypot(1.0, 3.0))          # right of the path, as far as the vertex
    # the matched point at the far end of its segment (the next segment rounded farther from the shared vertex, so the
    # search stopped there; `match`'s branch for t = 1): the same vertex rule, with the segment ahead
    ahead = ObservedPath(sharp_e, sharp_n, np.zeros(5), 1)
    assert ahead._at_vertex(2, 1, 2, 201.0, -3.0, math.hypot(1.0, 3.0)) == pytest.approx(math.hypot(1.0, 3.0))
    # past segment 1's end but beside segment 2: segment 2's distance and side (its own nearest point is inside it)
    beside = (5.0 * 100.0 * k - 20.0 * 100.0 * c) / 100.0                 # right of segment 2, 17.7 m
    assert ahead._at_vertex(2, 1, 2, 205.0, 20.0, math.hypot(5.0, 20.0)) == pytest.approx(beside) and beside > 0.0
    # through `match`: a sharp turn where the search stops at segment 1's end (segment 2 rounds farther from the shared
    # vertex): the vertex rule gives the outside's side (segment 1's alone would give the other)
    found_e = np.array([-49.9353376713203, 64.6364306847856, 179.2081990408915, 75.26840705546014, -28.671384929971197])
    found_n = np.array([97658.23678408828] * 3 + [97706.4364702519, 97754.6361564155])
    stops = ObservedPath(found_e, found_n, np.zeros(5), 1)
    found = stops.match(202.25326014026516, 97696.83302642421, 0.0)
    assert stops.segment == 1 and found.lateral_m == pytest.approx(44.9527, abs=1e-4)
    # a reversal (the normals cancel): the matched segment's side
    back_e, back_n = np.array([0.0, 100.0, 200.0, 100.0, 0.0]), np.zeros(5)
    for north, side in ((5.0, 1.0), (-5.0, -1.0)):           # north is right of the westbound segment 2
        assert ObservedPath(back_e, back_n, np.zeros(5), 2).match(205.0, north, 0.0).lateral_m == pytest.approx(
            side * math.hypot(5.0, 5.0))
    # a near-reversal (over REVERSAL_TURN_DEG: the normals nearly cancel): the matched segment's side too. 2 m south and
    # 5 m past the tip of a left turn (mirrored: a right turn) — the vertex the nearest point of both segments — is left
    # of the turned segment 2 where the sum of the normals says right: 1° below REVERSAL_TURN_DEG the sum's side, 1°
    # above it and at 175° the matched segment's
    for turn, side in ((REVERSAL_TURN_DEG - 1.0, 1.0), (REVERSAL_TURN_DEG + 1.0, -1.0), (175.0, -1.0)):
        for mirror in (1.0, -1.0):
            c, k = math.cos(math.radians(turn)), mirror * math.sin(math.radians(turn))
            near_e = np.array([0.0, 100.0, 200.0, 200.0 + 100.0 * c, 200.0 + 200.0 * c])
            near = ObservedPath(near_e, np.array([0.0, 0.0, 0.0, 100.0 * k, 200.0 * k]), np.zeros(5), 2)
            assert near.match(205.0, -2.0 * mirror, 0.0).lateral_m == pytest.approx(
                side * mirror * math.hypot(5.0, 2.0))


# ---- the corrections
def _grid(rows):
    grid = np.full((len(rows), len(COLUMNS)), UNCHANGED, dtype=np.int16)
    for row, said in enumerate(rows):
        for column, value in said.items():
            grid[row, column] = value
    return grid


def _first(words, altitude_m=900.0):
    return {RUNWAY: 0, HEADING: 0, ALTITUDE: words.level_class(words.altitude_index(altitude_m)),
            SPEED: words.speed_index(70.0)}


def test_the_speed_word_in_force_keeps_within_the_speed_bounds_and_the_nearest_word_is_a_correction():
    """THE SPEED BOUNDS (the user 2026-12-01, 12-04): an observed 70 m/s under a window edge of 72 m/s is said in the
    nearest class above the floor's margin at the first step, at the floor's margin (rule 107's part, the user
    2026-12-07); with a ceiling of 82.5 m/s (on the final) the middle of
    the window is said, a correction; with no bound (NaN) the observed word in force is said again, a correction as the
    end of a heading correction is; a word in force within the bounds says nothing again."""
    words = Words(spec())
    fast = words.speed_index(90.0)
    corrector = plain_corrector(_grid([_first(words), {}, {SPEED: fast}, {}, {}]), 0, 0, 1, words, [90.0])
    bounded = {**STILL, "speed_bounds_mps": (72.0, math.nan)}

    def speed():
        return words.band_value(SPEED, int(corrector.said[SPEED]), float(corrector.said_at[SPEED]))

    said, _, _ = corrector.row(0, 0.0, 900.0, unmeasured=False, **bounded)     # the class above, at the floor's margin
    assert int(said[SPEED]) == words.speed_index(75.0)
    assert speed() == pytest.approx(72.0 + SPEED_FLOOR_MARGIN_MPS)
    assert speed() > float(words.lower[SPEED][int(said[SPEED])])
    said, positions, added = corrector.row(1, 0.0, 900.0, unmeasured=False, **bounded)
    assert int(said[SPEED]) == UNCHANGED and np.isnan(positions[SPEED]) and not added[SPEED]   # nothing said again
    said, _, added = corrector.row(2, 0.0, 900.0, unmeasured=False, **{**STILL, "speed_bounds_mps": (72.0, 82.5)})
    assert speed() == pytest.approx((72.0 + 82.5) / 2) and added[SPEED]
    said, _, added = corrector.row(3, 0.0, 900.0, unmeasured=False, **STILL)
    assert int(said[SPEED]) == fast and added[SPEED]     # no bound: back to the observed word, unheard at its row
    assert speed() == pytest.approx(words.band_value(SPEED, fast, MIDDLE))


def test_the_bounded_speed_word_keeps_the_floor_margin_and_the_ceiling_as_the_masks_do():
    """`masks.speed.bounded_speed_word`, the labels' bound, permits exactly the words the speed masks permit: a word
    less than `SPEED_FLOOR_MARGIN_MPS` above the window's lower edge is under the floor (the next word up is said); a
    word at the ceiling stays; with no word permitted it refuses."""
    from vocabulary.masks.speed import bounded_speed_word

    words = Words(spec())
    seventy = words.speed_index(70.0)
    assert bounded_speed_word(seventy, 69.5, math.nan, words) == words.speed_index(75.0)    # 70 < 69.5 + 1
    assert bounded_speed_word(seventy, 69.0, math.nan, words) == seventy                   # 70 = 69 + 1
    assert bounded_speed_word(words.speed_index(90.0), math.nan, 80.0, words) == words.speed_index(80.0)
    assert bounded_speed_word(seventy, math.nan, math.nan, words) == seventy
    with pytest.raises(ValueError, match="no speed word between"):
        bounded_speed_word(seventy, 80.0, 75.0, words)


# ---- a flight
def _turn(degrees: float, speed_mps: float, per_row_deg: float = 4.5):
    side = math.copysign(1.0, degrees)
    steady = int(round((abs(degrees) - 4.0 * per_row_deg) / per_row_deg))
    return [(2, side * per_row_deg / 3.0, speed_mps, 0.0), (2, side * per_row_deg * 2.0 / 3.0, speed_mps, 0.0),
            (steady, side * per_row_deg, speed_mps, 0.0),
            (2, side * per_row_deg * 2.0 / 3.0, speed_mps, 0.0), (2, side * per_row_deg / 3.0, speed_mps, 0.0)]


#: A downwind, a base and a final with a 3° descent (`test_autopilot`'s): flown on its words alone on the sentence's own
#: clock, the turn onto the final ends 300-odd metres right of the line and class 0 keeps it there.
DOWNWIND_BASE_FINAL = [(60, 0.0, 100.0, 0.0), *_turn(-90.0, 100.0), (20, 0.0, 90.0, 0.0), *_turn(-90.0, 85.0),
                       (120, 0.0, 75.0, -75.0 * np.tan(np.radians(3.0)))]


def _batch(interval_s=2.0, legs=DOWNWIND_BASE_FINAL, track_deg=270.0, altitude_m=1110.0, speeds=None, cut=0,
           final_vertical_m=15.0, end_n=0.0, **changes):
    """A synthetic flight's batch, its executor inputs at the first predicted step and the words; ``speeds``: the speed
    words its open-loop reading says instead of the observed ones, ``{2 s row: m/s}`` (none: the observed words);
    ``cut``: the observed flight and its reading end that many 2 s rows early (the slice stops short of the threshold);
    ``final_vertical_m``: H_final (D66; H = 15 m, the reading before D66); ``end_n``: the observed flight's north offset,
    m (0: its final on the centreline; a positive offset puts it left of the course 090°); ``changes``: other values
    of the spec."""
    one, geometry = spec(closed_loop_final_vertical_m=final_vertical_m, **changes), instruction_airport()
    words = Words(one)
    signals = instruction_flight(*fly_legs(legs, track_deg, altitude_m, -400.0, end_n))
    reading = read_flight(signals, geometry, one, words)
    if speeds is not None or cut:
        grid = reading.words.copy()
        if speeds is not None:
            grid[:, SPEED] = UNCHANGED
            for row, speed_mps in speeds.items():
                grid[row, SPEED] = words.speed_index(speed_mps)
        rows = len(grid) - cut
        positions = reading.positions.copy()
        if speeds is not None:
            positions[:, SPEED] = np.where(grid[:, SPEED] != UNCHANGED, MIDDLE, np.nan)
        reading = replace(reading, words=grid[:rows], positions=positions[:rows],
                          height_m=reading.height_m[:rows], final_rows=reading.final_rows[:rows],
                          distance_m=reading.distance_m[:rows])
    sentence = replay.sentence_on_interval(reading, signals, interval_s, geometry, words)
    observed = replay.from_row(signals, sentence.first_row)
    batch = replay.Batch(indices=[0], signals=[observed], observed=[signals], series=[None], wind_fields=[None], readings=[reading],
                         sentences=[sentence], row_interval_s=interval_s, geometries=[geometry],
                         typecodes=["A320"],
                         groups=[replay.OWN], drawn={})
    start = closed_loop.start_row(interval_s) * int(round(interval_s / one.step_s))
    return batch, executor_inputs(signals, geometry, sentence.first_row + start), words


def test_the_closed_loop_reads_each_rows_altitude_bounds_from_the_flights_masks(monkeypatch):
    """THE ALTITUDE BOUNDS through `closed_loop.read`: each said row's word is clamped into the bounds the flight's
    masks give at that row (`row_bounds`, the masks of `LABEL_CONTRACT`); with a floor at the flown height (no descent)
    the descending synthetic flight says no descent angle and no level under its height, though the observed words
    descend."""
    from vocabulary.masks.procedure import ProcedureMasks

    from executor.sentence import filled

    batch, inputs, words = _batch(2.0)
    rows_of = closed_loop.row_bounds

    def read(no_descent):
        """The sentence's targets and the flown heights above E its rows' bounds were read at."""
        heights = []

        def row_bounds(masks, state, elevation_m, air):
            assert masks.rules == closed_loop.ProcedureRules.of(closed_loop.LABEL_CONTRACT, 2.0)
            mask_bounds, height = rows_of(masks, state, elevation_m, air), float(state[2]) - elevation_m

            def bounds(runway, go_around, altitude, heading):
                floor, ceiling = mask_bounds(runway, go_around, altitude, heading)
                heights.append(height)
                return (max(floor, height) if no_descent else floor), ceiling
            return bounds
        monkeypatch.setattr(closed_loop, "row_bounds", row_bounds)
        (sentence,) = closed_loop.read(batch, inputs, _params(), words, device=CPU)
        values, positions, _, _ = filled(sentence.rows.grid, sentence.rows.positions, words)
        said = np.array([words.band_value(ALTITUDE, int(c), float(p))
                         for c, p in zip(values[:, ALTITUDE], positions[:, ALTITUDE])])
        level = values[:, ALTITUDE] >= ANGLE_CLASSES
        assert len(heights) == len(said)
        return said, level, np.array(heights)

    said, level, heights = read(False)
    assert (~level[1:] & (said[1:] > 1.0)).any()                      # the observed words descend: descent angles
    said, level, heights = read(True)
    # clamped: no level under its row's height, no angle whose ramp or stop point goes under it — the flight never
    # sinks (0.44 m between rows measured 2026-12-07: the load factor's lag, which the reach model leaves out; a shallow
    # descent is said only from a climb whose stop point stays above the floor, at most 0.033°)
    assert (said[level] >= heights[level] - 1e-6).all()
    assert np.diff(heights).min() > -1.0 and (said[1:][~level[1:]] < 0.05).all()


@pytest.mark.parametrize("go_around", [False, True])
def test_the_closed_loop_takes_the_masks_state_on_as_the_speaking_loop_does(monkeypatch, go_around):
    """THE ALTITUDE BOUNDS: the flight's masks take on the observed Δ rows before the first predicted step (`track`, out
    of G), then at each said row `track` with G before it, the row's bounds, and `after_row` with G after its runway
    word — each at the row's flown height above E; on a straight-in flight and on the D42 go-around flight."""
    from vocabulary.masks.procedure import ProcedureMasks

    params = _params()
    if go_around:
        from ts_transformer.tests.test_instruction_labeller import GO_AROUND_LEGS

        probe, _, _ = _batch(legs=GO_AROUND_LEGS, track_deg=90.0, altitude_m=900.0)
        (go,) = np.flatnonzero(probe.sentences[0].grid[:, RUNWAY] == RUNWAY_GO_AROUND)
        batch, inputs, words = _batch(legs=GO_AROUND_LEGS, track_deg=90.0, altitude_m=900.0,
                                      speeds={0: 95.0, int(go): 70.0})
        params = _in_service_params()
    else:
        batch, inputs, words = _batch(2.0)
    events = []
    track, after_row, rows_of = ProcedureMasks.track, ProcedureMasks.after_row, closed_loop.row_bounds

    def recorded(kind, method):
        def call(self, e, n, height_m, go_around):
            events.append((kind, bool(go_around[0]), float(height_m[0])))
            return method(self, e, n, height_m, go_around)
        return call

    def row_bounds(masks, state, elevation_m, air):
        bounds = rows_of(masks, state, elevation_m, air)

        def marked(runway, go_around, altitude, heading):
            events.append(("bounds",))
            return bounds(runway, go_around, altitude, heading)
        return marked
    monkeypatch.setattr(ProcedureMasks, "track", recorded("track", track))
    monkeypatch.setattr(ProcedureMasks, "after_row", recorded("after", after_row))
    monkeypatch.setattr(closed_loop, "row_bounds", row_bounds)
    (sentence,) = closed_loop.read(batch, inputs, params, words, device=CPU)
    rows = sentence.rows
    heights = rows.states[rows.on_interval][:, 2] - batch.geometries[0].elevation_m
    runway_words = [w for w in rows.grid[:, RUNWAY]]
    g_after, g = [], False
    for word in runway_words:
        g = (word == RUNWAY_GO_AROUND) or (g and word == UNCHANGED)
        g_after.append(g)
    assert any(g_after) == go_around
    expected = [("track", False, pytest.approx(h)) for h in heights[:rows.start]]
    for k, h in enumerate(heights[rows.start:]):
        expected += [("track", k > 0 and g_after[k - 1], pytest.approx(h)), ("bounds",),
                     ("after", g_after[k], pytest.approx(h))]
    assert events == expected


def test_the_closed_loop_keeps_every_speed_word_in_force_within_the_floor_and_on_the_final_the_ceiling():
    """THE SPEED BOUNDS through `closed_loop.read`: an observed 60 m/s from the start and 95 m/s in the last 40 s are
    below the A320's floor and above its ceiling; every flown Δ row's speed word in force is at or above the floor (the
    true airspeed at the row's height), at or below the ceiling inside the synthetic final's region of the runway in
    force before it, and the bounded words are corrections."""
    from executor.frame import MASS
    from executor.speed import ApproachWindow
    from ts_transformer.tests.post_support import finals

    probe, _, _ = _batch(2.0)
    rows = len(probe.readings[0].words)
    batch, inputs, words = _batch(2.0, speeds={0: 60.0, rows - 20: 95.0})
    (sentence,) = closed_loop.read(batch, inputs, _params(), words, device=CPU)
    window = ApproachWindow.of("A320", float(inputs.initial_state[0, MASS]))
    grid, start = sentence.rows.grid, sentence.rows.start
    said = sentence.rows.states[sentence.rows.on_interval][start:]
    assert len(said) == len(grid)
    held = in_force(grid)
    final = finals(batch.geometries[0])
    on_final, capped = 0, False
    for k, (state, row) in enumerate(zip(said, held)):
        speed = words.speed_mps(int(row[SPEED]))
        assert speed >= window.floor_tas_mps(float(state[2])) + SPEED_FLOOR_MARGIN_MPS
        if k > 0 and bool(final[int(held[k - 1, RUNWAY])].inside(np.array(state[0]), np.array(state[1]))):
            on_final += 1
            assert speed <= window.ceiling_tas_mps(float(state[2]))
            capped |= bool(sentence.rows.correction[k, SPEED])
    assert on_final > 0 and capped                      # the ceiling binds: a speed correction on the final


@pytest.mark.parametrize("interval_s", [2.0, 4.0])
def test_a_flight_whose_words_leave_an_offset_is_brought_back_by_heading_corrections(interval_s):
    """D32: the turn onto the final leaves the flown path right of the observed one; heading words one class toward the
    path bring it back, and it ends within the tolerance. The rows before the first predicted step stay observed."""
    batch, inputs, words = _batch(interval_s)
    (sentence,) = closed_loop.read(batch, inputs, _params(), words, device=CPU)
    assert isinstance(sentence, ClosedLoopSentence)
    start, every = sentence.rows.start, int(round(interval_s / 2.0))
    assert start == 16 / interval_s and (sentence.rows.grid[0] != UNCHANGED).all() and not sentence.rows.correction[0].any()
    observed = batch.signals[0]
    rows = np.arange(start * every)                                    # the observed 2 s rows (D51)
    assert np.array_equal(sentence.rows.states[:start * every, :3], np.column_stack([observed.e_m[rows], observed.n_m[rows],
                                                                               observed.altitude_m[rows]]))
    corrected = sentence.rows.correction[:, HEADING]
    assert corrected.any()
    in_force = closed_loop.in_force(sentence.rows.grid)[:, HEADING]
    reading = batch.readings[0].words[batch.sentences[0].first_row:]
    observed_held = closed_loop.in_force(reading)[sentence.withheld.observed_row, HEADING]
    steps = (in_force.astype(int) - observed_held.astype(int)) % words.n_heading
    assert set(steps.tolist()) <= {0, 1, words.n_heading - 1}  # at most one class from the observed word
    # a correction goes on through a turn's new observed words (§4.9, the user, 2026-10-13), and the final is flown
    # within the tolerance
    assert np.abs(sentence.withheld.lateral_m[-len(sentence.withheld.lateral_m) // 4:]).max() < words.spec.closed_loop_lateral_m


def test_the_final_runway_is_the_runway_in_force_on_the_final_once_the_observed_word_says_its_course():
    """D201, D203 (the user, 2026-10-13 and 2026-10-14): the errors are read from the centreline and the glidepath of
    the runway in force on the final descent (the labeller's `Reading.final_rows`) while the observed heading word in
    force says that runway's course; from the observed path at the first predicted step, before the final descent and
    while the observed word says another track."""
    words = Words(spec())
    corrector = plain_corrector(_grid([_first(words, 600.0), {}, {}, {HEADING: 2}, {HEADING: 0}, {}]), 0, 0, 1, words,
                                [90.0], final=[False, False, True, True, True, True])

    def reference(k):
        found = corrector.final_runway(k)
        corrector.row(k, 0.0, 600.0, unmeasured=False, **STILL)
        return found

    assert [reference(k) for k in range(6)] == [None, None, 0, None, 0, 0]


def test_w8_under_air_the_final_is_lined_up_by_the_observed_ground_track_not_the_heading_word():
    """W8 (design `docs/wind_air_referenced_words.md`, W3's rule: the lined-up check reads the ground track): under an
    air-referenced vocabulary a lined-up aircraft in a crosswind heads a class off the course while its ground track
    is the course; the errors are read from the final by the ground track's class. Under ground the same words are not
    lined up. Each frame refuses the other's input by name."""
    ground, air = Words(spec()), Words(replace(spec(), words_frame="air"))
    grid = _grid([_first(ground, 600.0), {}, {}, {HEADING: 1}, {}, {}])      # class 1: a class right of the course
    final = [False, False, True, True, True, True]
    on_course = np.full(6, 90.0)

    def finals(corrector):
        found = []
        for k in range(6):
            found.append(corrector.final_runway(k))
            corrector.row(k, 0.0, 600.0, unmeasured=False, **STILL)
        return found

    assert finals(plain_corrector(grid, 0, 0, 1, ground, [90.0], final=final)) == [None, None, 0, None, None, None]
    assert finals(plain_corrector(grid, 0, 0, 1, air, [90.0], on_course, final=final)) == [None, None, 0, 0, 0, 0]
    with pytest.raises(ValueError, match="an air-referenced corrector reads the observed ground track"):
        plain_corrector(grid, 0, 0, 1, air, [90.0])
    with pytest.raises(ValueError, match="a ground-referenced corrector reads no ground track"):
        plain_corrector(grid, 0, 0, 1, ground, [90.0], on_course)


def test_the_final_errors_are_the_offsets_from_the_centreline_and_the_glidepath():
    """D201, D203: 1,000 m before the threshold of 09, 18 m left of the course and 10 m above the glidepath."""
    geometry = instruction_airport()
    glidepath = float(published_glidepath_height_m(geometry, 0, 1000.0))
    state = np.array([-1000.0, 18.0, geometry.candidates[0].elevation_m + glidepath + 10.0, 92.0, 70.0, -4.0])
    assert final_errors(state, geometry, 0) == pytest.approx((-18.0, 10.0))   # left of the course 090°, above it


def test_under_step_targets_the_heading_on_the_final_turns_toward_the_centreline_point_ahead():
    """STEP TARGETS on the final (the user 2026-12-04): where the aim is read, the heading said is the course turned
    toward the centreline point `LATERAL_LOOKAHEAD_M` ahead — the threshold when nearer — at every row, without
    a tolerance, and it is a correction; where none is read, toward the observed path's point ahead from the observed
    word; past the end of the observed path, the observed word."""
    words = Words(spec())
    first = _first(words, 900.0)

    def target(lateral_m, aim, words=words, drift_deg=None, unmeasured=False):
        observed = _grid([first, {}, {}])
        tracks = None if drift_deg is None else observed_tracks(observed, middle_positions(observed, words), words,
                                                                 [90.0])[2] - drift_deg
        corrector = Corrector(observed, middle_positions(observed, words), np.ones(3, dtype=bool), 0, 0, 1, words,
                              [90.0], tracks, 0, *observed_level(observed), normal_accel_max_mps2=0.0,
                              ability_share=1.0)
        corrector.row(0, 0.0, 1100.0, unmeasured=False, **STILL)
        _, _, added = corrector.row(1, lateral_m, 905.0, unmeasured=unmeasured,
                                    **{**STILL, "aim": aim})
        return corrector.target_deg, bool(added[HEADING])

    far, near = Aim(3.0, 9000.0), Aim(3.0, 500.0)
    assert target(100.0, far) == (pytest.approx(90.0 - math.degrees(math.atan2(100.0, LATERAL_LOOKAHEAD_M))), True)
    assert target(100.0, PAST_THRESHOLD)[0] == pytest.approx(target(100.0, far)[0])   # past it: the centreline ahead
    assert target(100.0, near)[0] == pytest.approx(90.0 - math.degrees(math.atan2(100.0, 500.0)))
    assert target(-5.0, far)[0] == pytest.approx(90.0 + math.degrees(math.atan2(5.0, LATERAL_LOOKAHEAD_M)))
    observed = 90.0 + words.band_value(HEADING, first[HEADING], MIDDLE)
    assert target(100.0, NO_AIM)[0] == pytest.approx(observed - math.degrees(math.atan2(100.0, LATERAL_LOOKAHEAD_M)))
    assert target(5.0, far)[1] and target(5.0, NO_AIM)[1]                # no tolerance: aimed at every row
    assert target(100.0, NO_AIM, unmeasured=True) == (pytest.approx(observed), False)
    air = Words(replace(words.spec, words_frame="air"))                # the heading word 3° right of the ground track
    assert target(100.0, far, air, 3.0)[0] == pytest.approx(
        90.0 - math.degrees(math.atan2(100.0, LATERAL_LOOKAHEAD_M)) + 3.0, abs=1e-6)


def test_the_aim_angle_is_the_path_angle_to_the_glidepath_s_point_at_the_threshold():
    """STEP TARGETS on the final (the user 2026-12-04): from 1,000 m before the threshold of 09, 10 m above the
    glidepath, the angle to the glidepath's point at the threshold — closed over the distance left, not one step; on
    the glidepath it is the glidepath's mean slope there; past the threshold no angle, and the lateral aim a whole
    lookahead ahead."""
    from executor.corrector import aim_point

    geometry = instruction_airport()
    glidepath = float(published_glidepath_height_m(geometry, 0, 1000.0))
    aim = float(published_glidepath_height_m(geometry, 0, 0.0))
    elevation = geometry.candidates[0].elevation_m
    above = np.array([-1000.0, 0.0, elevation + glidepath + 10.0, 90.0, 70.0, 0.0])
    assert tuple(aim_point(above, geometry, 0)) == pytest.approx(
        (math.degrees(math.atan2(glidepath + 10.0 - aim, 1000.0)), 1000.0))
    on = above.copy()
    on[2] -= 10.0
    assert aim_point(on, geometry, 0)[0] == pytest.approx(3.0, abs=0.05)
    assert aim_point(np.array([10.0, 0.0, elevation + 15.0, 90.0, 70.0, 0.0]), geometry, 0) is PAST_THRESHOLD


def test_on_the_final_the_corrections_bring_the_flight_to_the_centreline_and_not_to_an_offset_observed_path():
    """D201: the observed final runs 18 m left of the centreline, beyond Y_final (15 m). On the lined-up final the
    heading aims at the centreline, which brings the flown path within Y_final of it, not to the observed path; the
    stored e_y there is the distance from the centreline, before the final the distance from the observed path."""
    batch, inputs, words = _batch(4.0, end_n=18.0, closed_loop_final_lateral_m=15.0)
    (sentence,) = closed_loop.read(batch, inputs, _params(), words, device=CPU)
    every, start = 2, sentence.rows.start
    signals = batch.signals[0]
    span = len(batch.readings[0].words) - batch.sentences[0].first_row
    path = ObservedPath(signals.e_m[:span], signals.n_m[:span], smooth(truncated(signals, span), words.spec).altitude_m,
                        start * every)
    marked = sentence.rows.states[sentence.rows.on_interval][start:]
    from_path = np.array([path.match(*row[:3]).lateral_m for row in marked])
    from_centre = np.array([final_errors(row, batch.geometries[0], 0)[0] for row in marked])
    stored = sentence.withheld.lateral_m
    centre_rows = np.isclose(stored, from_centre, atol=1e-9) & ~np.isclose(stored, from_path, atol=1e-9)
    assert centre_rows.sum() > 10 and centre_rows[-1]
    assert (centre_rows | np.isclose(stored, from_path, atol=1e-9)).all()
    assert (np.abs(from_centre[centre_rows][-5:]) < words.spec.closed_loop_final_lateral_m).all()  # brought to it
    assert abs(from_path[-1]) > words.spec.closed_loop_final_lateral_m


def _replayed(batch, inputs, sentence, params, words, monkeypatch):
    """``sentence`` flown again as the replay flies it (`replay_batch`, `replay.fly_sentences`), by the weakest draw
    the closed loop flew it with (`variation.at_floor`; the replay's callers fly the spec's values — an open item of
    notes/two_tier4_offset_stage_b_handover.zh.md, "按每句的 ability_share 重飞")."""
    from executor.variation import at_floor

    stored = {7: sentence}
    batch.indices[0] = 7
    moved, missing = closed_loop.replay_batch(batch, stored, words)
    monkeypatch.setattr(replay.Batch, "inputs", lambda self, rule, device, airframe="fleet": inputs)
    return stored, moved, missing, replay.fly_sentences(moved, at_floor(params), words, device=CPU)


@pytest.mark.parametrize("interval_s", [2.0, 4.0, 8.0])
def test_a_closed_loop_sentence_flown_again_gives_its_states_on_every_2_s_row(monkeypatch, interval_s):
    """D51: the states are on the data's 2 s rows from the sentence's first row to its last said row, its Δ rows marked;
    the replay flies a closed-loop sentence on its own rows through every 2 s row of it, between the Δ rows too."""
    batch, inputs, words = _batch(interval_s)
    params = _params()
    (sentence,) = closed_loop.read(batch, inputs, params, words, device=CPU)
    every = int(round(interval_s / 2.0))
    assert len(sentence.rows.states) == (sentence.rows.start + len(sentence.rows.grid) - 1) * every + 1
    assert np.array_equal(np.flatnonzero(sentence.rows.on_interval), np.arange(sentence.rows.start + len(sentence.rows.grid)) * every)
    _, _, _, flown = _replayed(batch, inputs, sentence, params, words, monkeypatch)
    track = flown_track(flown.states[0].numpy(), batch.geometries[0])
    at = np.arange(len(sentence.rows.flown_states)) * 2                    # the cycle starting each 2 s row
    again = np.column_stack([track["e"][at], track["n"][at], track["height"][at]])
    assert np.abs(again - sentence.rows.flown_states[:, :3]).max() < 1e-9


@pytest.mark.parametrize("interval_s", [4.0, 8.0])
def test_the_marked_rows_are_the_said_rows_and_the_rows_between_are_flown(interval_s):
    """D51: at Δ = 4 and 8 s the marked 2 s rows hold the states the reading compared (the said rows' e_y is read from
    them), and the rows between hold the executor's states there: in the turns, off the chord of their two Δ rows."""
    batch, inputs, words = _batch(interval_s)
    (sentence,) = closed_loop.read(batch, inputs, _params(), words, device=CPU)
    every, start = int(round(interval_s / 2.0)), sentence.rows.start
    signals = batch.signals[0]
    span = len(batch.readings[0].words) - batch.sentences[0].first_row
    smoothed = smooth(truncated(signals, span), words.spec)
    path = ObservedPath(signals.e_m[:span], signals.n_m[:span], smoothed.altitude_m, start * every)
    marked = sentence.rows.states[sentence.rows.on_interval][start:]
    from_path = np.array([path.match(*row[:3]).lateral_m for row in marked])
    from_centre = np.array([final_errors(row, batch.geometries[0], 0)[0] for row in marked])
    stored = sentence.withheld.lateral_m                       # from the path, on the lined-up final the centreline
    on_path = np.isclose(stored, from_path, atol=1e-9)
    assert (on_path | np.isclose(stored, from_centre, atol=1e-9)).all() and on_path.sum() > len(stored) // 2
    flown = sentence.rows.flown_states
    assert len(flown) == (len(sentence.rows.grid) - 1) * every + 1
    middle = flown[every // 2::every][: len(sentence.rows.grid) - 1, :2]          # the 2 s row halfway between two Δ rows
    chord = 0.5 * (flown[:-every:every, :2] + flown[every::every, :2])
    assert np.abs(middle - chord).max() > 1.0


def test_a_go_around_at_the_first_predicted_step_and_a_short_sentence_are_refused():
    """The go-around in force in the 2 s words the first predicted step says (those up to its step target row, one 2 s
    row before the next Δ row: `interval.step_target_row`) refuses the flight; one heard at the next Δ row does not."""
    batch, inputs, words = _batch(4.0)
    reading, sentence = batch.readings[0], batch.sentences[0]
    first = sentence.first_row + closed_loop.start_row(4.0) * 2

    def gone(row):
        grid = reading.words.copy()
        grid[row, RUNWAY] = RUNWAY_GO_AROUND
        return replace(reading, words=grid)

    short = replay.Sentence(grid=sentence.grid[:5], positions=sentence.positions[:5], instructions=[],
                            first_row=sentence.first_row)
    assert closed_loop.refusal(sentence, gone(first + 2), 4.0, words) is None        # heard at the second Δ row
    assert closed_loop.refusal(sentence, gone(first + 1), 4.0, words).reason.startswith("go-around")
    for case, reason in (((gone(first), sentence), "go-around at the first predicted step"),
                         ((reading, short), "too short")):
        batch.readings[0], batch.sentences[0] = case
        (result,) = closed_loop.read(batch, inputs, _params(), words, device=CPU)
        assert isinstance(result, Refused) and result.reason.startswith(reason)


def test_each_outcome_is_stored_by_name_and_a_file_of_the_former_format_is_refused(tmp_path):
    """D74: the reading's outcome of each sentence — a landing and every kind of failure of the judge (§5.8) — is written
    by its name and read back with its sentence; a closed-loop file of the former format (no outcome) is refused by name."""
    from landing_judge import OUTCOMES
    from labeller.artefact import CLOSED_LOOP_SCHEMA, closed_loop_path, load_closed_loop, write_closed_loop

    batch, inputs, words = _batch(4.0)
    (sentence,) = closed_loop.read(batch, inputs, _params(), words, device=CPU)
    assert sentence.withheld.outcome in OUTCOMES
    directory = closed_loop_artefact(tmp_path / "artefact", batch, words.spec, copies=len(OUTCOMES))
    path = closed_loop_path(directory, "train", 4.0)
    write_closed_loop(path, words.spec, executor_params_sha256="x", row_interval_s=4.0, start_row=sentence.rows.start,
                      sentences={k: _changed(sentence, outcome=name) for k, name in enumerate(OUTCOMES)})
    stored = closed_loop_sentences(directory, "train", 4.0, words.spec)
    assert [stored[k].withheld.outcome for k in range(len(OUTCOMES))] == list(OUTCOMES)
    assert set(OUTCOMES) >= {"landed", "landing_failed", "crossed_other_runway", "ground_contact", "timeout",
                             "dynamics_failure"}
    with np.load(path) as data:
        former = {name: data[name] for name in data.files}
    former["schema"] = np.array("ts-instruction-closed-loop-v7")             # the same fields, the former format
    np.savez_compressed(tmp_path / "former.npz", **former)
    with pytest.raises(ValueError, match=f"is not a {CLOSED_LOOP_SCHEMA} file"):
        load_closed_loop(tmp_path / "former.npz", words.spec)


def test_the_closed_loop_file_round_trips_and_a_replay_flies_its_stored_states(tmp_path, monkeypatch):
    """§4.9 "Artefact": the words, corrections, states and errors written and read back by signal index; the replay's
    batch flies each from its first predicted step (its sentence and observed flight moved there) and the replay's check
    finds the stored states again."""
    from ts_transformer.experiments.executor_replay import closed_loop_columns
    from labeller.artefact import CLOSED_LOOP_SCHEMA, closed_loop_path, write_closed_loop

    batch, inputs, words = _batch(4.0)
    params = _params()
    (sentence,) = closed_loop.read(batch, inputs, params, words, device=CPU)
    directory = closed_loop_artefact(tmp_path / "artefact", batch, words.spec, copies=8)
    path = closed_loop_path(directory, "train", 4.0)
    assert sentence.rows.first_row == batch.sentences[0].first_row
    write = dict(executor_params_sha256="x", row_interval_s=4.0, start_row=sentence.rows.start)
    write_closed_loop(path, words.spec, **write, sentences={7: sentence})
    with pytest.raises(ValueError, match="nothing to write"):
        write_closed_loop(tmp_path / "empty.npz", words.spec, **write, sentences={})
    with pytest.raises(FileExistsError):
        write_closed_loop(path, words.spec, **write, sentences={7: sentence})
    with pytest.raises(ValueError, match="Δ rows marked"):
        write_closed_loop(tmp_path / "unmarked.npz", words.spec, **write,
                          sentences={7: _changed(sentence, on_interval=np.roll(sentence.rows.on_interval, 1))})
    # D61, D82, vocabulary §6 item 3: the reader gives back every field written — the words, the marks, all the states —
    # and apart from them what is withheld: the reading's own, the labelled ones joined from the sentence file
    stored = closed_loop_sentences(directory, "train", 4.0, words.spec)
    assert list(stored) == [7] and [f.name for f in fields(stored[7])] == ["rows", "withheld"]
    for part in ("rows", "withheld"):
        for name in (f.name for f in fields(getattr(sentence, part))):
            assert np.array_equal(getattr(getattr(stored[7], part), name), getattr(getattr(sentence, part), name),
                                  equal_nan=name in ("vertical_m", "positions", "crossing_lateral_m",
                                                     "crossing_vertical_m")), (part, name)
    assert (stored[7].withheld.runway, stored[7].withheld.stratum) == ("09", "vectored")
    from labeller.artefact import closed_loop_indices

    assert closed_loop_indices(directory, "train", 4.0, words.spec) == {7}
    misnamed = closed_loop_path(directory, "train", 8.0)                    # a 4 s file under the 8 s name
    misnamed.write_bytes(path.read_bytes())
    with pytest.raises(ValueError, match="holds sentences at 4 s, not 8 s"):
        closed_loop_indices(directory, "train", 8.0, words.spec)
    with pytest.raises(ValueError, match="holds sentences at 4 s, not 8 s"):
        closed_loop_sentences(directory, "train", 8.0, words.spec)
    with pytest.raises(ValueError, match="holds sentences at 4 s, not 2 s"):
        closed_loop_sentences(directory, "train", 2.0, words.spec, path=path)        # a part file of another Δ
    with pytest.raises(ValueError, match=f"is not a {CLOSED_LOOP_SCHEMA} file read with spec"):
        closed_loop_indices(directory, "train", 4.0, spec(closed_loop_final_vertical_m=5.0))  # another vocabulary
    assert np.array_equal(stored[7].rows.flown_states,
                          sentence.rows.states[int(np.flatnonzero(sentence.rows.on_interval)[sentence.rows.start]):])
    _, moved, missing, flown = _replayed(batch, inputs, sentence, params, words, monkeypatch)
    assert missing == 0 and moved.sentences[0].first_row == batch.sentences[0].first_row + sentence.rows.start * 2
    assert moved.signals[0].e_m[0] == batch.signals[0].e_m[sentence.rows.start * 2]
    verdicts = replay.judge_batch(moved, flown, words)
    assert verdicts[0].outcome == sentence.withheld.outcome                                  # D74: the replay's is the stored
    (row,) = closed_loop_columns(stored, 2.0)(moved, flown, verdicts)
    assert row["largest_lateral_m"] == pytest.approx(float(np.abs(sentence.withheld.lateral_m).max()))
    assert row["uncorrected_lateral_m"] == uncorrected_m(sentence.withheld.lateral_m, sentence.withheld.uncorrectable[:, 0])
    assert row["uncorrected_vertical_m"] == uncorrected_m(sentence.withheld.vertical_m, sentence.withheld.uncorrectable[:, 1])
    assert row["uncorrected_lateral_m"] != row["uncorrected_vertical_m"]
    assert sum(row["correction_words"].values()) == int(sentence.rows.correction.sum())
    stored[7] = _changed(sentence, outcome="ground_contact" if sentence.withheld.outcome != "ground_contact" else "landed")
    with pytest.raises(ValueError, match=f"flown again to {sentence.withheld.outcome}, stored {stored[7].withheld.outcome}"):
        closed_loop_columns(stored, 2.0)(moved, flown, verdicts)
    stored[7] = _changed(sentence, states=sentence.rows.states + [1.0, 0, 0, 0, 0, 0])
    with pytest.raises(ValueError, match="from its closed-loop states"):
        closed_loop_columns(stored, 2.0)(moved, flown, verdicts)
    # the portability read (--another-executor, the user 2026-11-19) flies on where the stored states are not flown
    # again: it reads how far apart they are and the stored outcome; the path's errors are the flight's own
    from ts_transformer.experiments.executor_replay import portability_columns

    (shifted,) = portability_columns(stored, 2.0)(moved, flown, verdicts)
    stored[7] = sentence
    (same,) = portability_columns(stored, 2.0)(moved, flown, verdicts)
    assert same["apart_from_stored_m"] < 1e-6 and shifted["apart_from_stored_m"] == pytest.approx(1.0, abs=1e-6)
    assert same["stored_outcome"] == sentence.withheld.outcome
    assert (same["largest_lateral_m"], same["largest_vertical_m"]) == (shifted["largest_lateral_m"],
                                                                       shifted["largest_vertical_m"])
    assert same["largest_lateral_m"] > 0.0


@pytest.mark.parametrize("interval_s", [2.0, 8.0])
def test_a_sentence_that_reaches_its_time_limit_stores_the_timeout_the_replay_gives(monkeypatch, interval_s):
    """D74 at the time limit: a flight cut short of the runway is done in the cycle that reaches its time limit, stored
    as `timeout`, and flown again it is judged the same."""
    batch, inputs, words = _batch(interval_s, cut=120)
    params = _in_service_params()
    (sentence,) = closed_loop.read(batch, inputs, params, words, device=CPU)
    assert sentence.withheld.timed_out and sentence.withheld.outcome == "timeout"
    _, moved, _, flown = _replayed(batch, inputs, sentence, params, words, monkeypatch)
    assert replay.judge_batch(moved, flown, words)[0].outcome == sentence.withheld.outcome


def test_the_runner_counts_the_flights_without_a_sentence_by_reason():
    """§4.9: a flight the replay does not fly (no dynamics, …), one the row interval refuses and one the closed loop
    refuses give no training sentence, each counted by its reason."""
    from ts_transformer.experiments.instruction_closed_loop import merge_tallies, summarise, tally

    batch, inputs, words = _batch(4.0)          # at Δ = 4 s the flown path leaves the tolerance on correctable rows
    batch = replace(batch, refused_seen=Counter({"too short": 1}))
    (sentence,) = closed_loop.read(batch, inputs, _params(), words, device=CPU)
    first = batch.sentences[0].first_row
    lateness = heading_lateness_rows(sentence, batch.readings[0].words[first:], batch.readings[0].positions[first:]) * 2.0
    counted = tally(batch, [sentence, Refused("go-around at the first predicted step")], words)
    numbers = summarise(counted, {"no aircraft dynamics": 3})
    # a split read in parts: each part's tally in order gives the numbers of the whole
    whole = replay.subset(batch, [0, 0, 0])
    first, second = replay.subset(batch, [0, 0]), replace(replay.subset(batch, [0]), refused_seen=Counter())
    gone = Refused("go-around at the first predicted step")
    assert summarise(merge_tallies([tally(first, [sentence, gone], words), tally(second, [sentence], words)]), {}) \
        == summarise(tally(whole, [sentence, gone, sentence], words), {})
    assert numbers["sentences"] == 1
    assert numbers["outcomes"] == {sentence.withheld.outcome: 1}                                             # D74
    assert numbers["without_a_sentence"] == {
        "not flown": {"no aircraft dynamics": 3}, "refused on the row interval": {"too short": 1},
        "refused by the closed loop": {"go-around at the first predicted step": 1}}
    assert numbers["correction_words"]["heading"] == int(sentence.rows.correction[:, HEADING].sum()) > 0
    assert numbers["heading_word_lateness_s"]["n"] == len(lateness) > 0
    assert numbers["heading_word_lateness_s"]["mean"] == pytest.approx(float(lateness.mean()))
    lateral = numbers["outside_the_tolerance"]["lateral"]
    # D50, a record since the corrections read the errors ahead: the count of `outside_rows`
    assert lateral["outside"] > 0
    assert lateral["without_a_correction_toward_the_path"] == int(_outside(batch, sentence, words)["lateral"][2].sum())
    assert lateral["correctable_rows"] == int((~sentence.withheld.uncorrectable[:, 0]).sum())


def _outside(batch, sentence, words):
    return outside_rows(sentence, batch.readings[0].words, batch.readings[0].positions, batch.readings[0].final_rows,
                        batch.sentences[0].first_row, words,
                        [c.course_deg for c in batch.geometries[0].candidates])


def test_the_readings_of_d34_read_the_vertical_tolerance_in_force_at_each_row():
    """D66: a row is outside vertically when |e_h| exceeds the tolerance in force there — H_final in the final
    descent, H before it; under step targets every row after the first predicted step permits a correction."""
    words = Words(spec(closed_loop_final_vertical_m=5.0))
    observed, final = _grid([_first(words, 600.0), {}, {}, {}, {}]), np.array([False, False, True, True, True])
    corrector = plain_corrector(observed, 0, 0, 1, words, [90.0], final=final)
    errors = [0.0, 10.0, 10.0, 10.0, 10.0]
    rows, uncorrectable = [], []
    for k, (e_h, height) in enumerate(zip(errors, (900.0, 850.0, 800.0, 750.0, 700.0))):
        rows.append(corrector.row(k, 0.0, height, unmeasured=False, **STILL))
        uncorrectable.append(corrector.uncorrectable.copy())
    n = len(rows)
    sentence = _sentence(
        first_row=0, grid=np.array([r[0] for r in rows]), positions=np.array([r[1] for r in rows]),
        correction=np.array([r[2] for r in rows]),
        states=np.zeros((n, 6)), on_interval=np.ones(n, bool), lateral_m=np.zeros(n), vertical_m=np.array(errors),
        uncorrectable=np.array(uncorrectable), observed_row=np.arange(n), matched_row=np.arange(n, dtype=float),
        start=0, timed_out=False, outcome="landed")
    correctable, outside, _ = outside_rows(sentence, observed, middle_positions(observed, words), final, 0, words,
                                           [90.0])["vertical"]
    assert correctable.tolist() == [False, True, True, True, True]      # the first row: none
    assert outside.tolist() == [False, False, True, True, True]


def test_the_readings_of_d34_read_the_lateral_tolerance_in_force_at_each_row():
    """Y_final: a row is outside laterally when |e_y| exceeds the tolerance in force there — Y_final in the final
    descent, Y before it."""
    words = Words(spec(closed_loop_final_lateral_m=15.0))
    observed, final = _grid([_first(words, 600.0), {}, {}, {}, {}]), np.array([False, False, True, True, True])
    corrector = plain_corrector(observed, 0, 0, 1, words, [90.0], final=final)
    errors = [0.0, 20.0, 20.0, 20.0, 20.0]
    rows, uncorrectable = [], []
    for k, e_y in enumerate(errors):
        rows.append(corrector.row(k, e_y, 900.0, unmeasured=False, **STILL))
        uncorrectable.append(corrector.uncorrectable.copy())
    n = len(rows)
    sentence = _sentence(
        first_row=0, grid=np.array([r[0] for r in rows]), positions=np.array([r[1] for r in rows]),
        correction=np.array([r[2] for r in rows]),
        states=np.zeros((n, 6)), on_interval=np.ones(n, bool), lateral_m=np.array(errors), vertical_m=np.zeros(n),
        uncorrectable=np.array(uncorrectable), observed_row=np.arange(n), matched_row=np.arange(n, dtype=float),
        start=0, timed_out=False, outcome="landed")
    correctable, outside, breaks = outside_rows(sentence, observed, middle_positions(observed, words), final, 0, words,
                                                [90.0])["lateral"]
    assert correctable.tolist() == [False, True, True, True, True]          # the first row: none
    assert outside.tolist() == [False, False, True, True, True] and not breaks.any()


def test_the_tolerances_change_no_closed_loop_sentence_only_its_readouts():
    """STEP TARGETS: the corrections read no tolerance (every row after the first predicted step aims at the observed
    path or the final), so a flight read at H_final = 2 m and at H_final = H says and flies the same sentence; the
    tolerances count only the rows outside (`outside_rows`)."""
    readings = {}
    for final_vertical_m in (15.0, 2.0):
        batch, inputs, words = _batch(final_vertical_m=final_vertical_m)
        (readings[final_vertical_m],) = closed_loop.read(batch, inputs, _params(), words, device=CPU)
    before, after = readings[15.0], readings[2.0]
    assert np.array_equal(before.rows.grid, after.rows.grid)
    assert np.array_equal(before.rows.positions, after.rows.positions, equal_nan=True)
    assert np.array_equal(before.rows.states, after.rows.states)


def test_a_repeated_observed_position_is_no_segment():
    """A row at the position of the one before (here the last) gives no segment of zero length to measure against."""
    path = ObservedPath(np.array([0.0, 100.0, 200.0, 200.0]), np.zeros(4), np.full(4, 500.0), 0)
    lateral, vertical, *_ = path.match(150.0, -10.0, 510.0)
    assert lateral == pytest.approx(10.0) and vertical == pytest.approx(10.0)
    match = path.match(250.0, -10.0, 510.0)                          # past the end: the last segment, not a point
    assert match.lateral_m == pytest.approx(10.0) and match.past_end


def _reference(tmp_path, monkeypatch, results):
    """A closed-loop reference written from ``results`` (`_reference_results` stubbed: no harvest to draw from)."""
    batch, inputs, words = _batch()
    params = _params()
    (sentence,) = closed_loop.read(batch, inputs, params, words, device=CPU)
    target = tmp_path / closed_loop.CLOSED_LOOP_DIRECTORY / closed_loop.CONFORMANCE
    target.parent.mkdir(parents=True)
    monkeypatch.setattr(closed_loop, "_reference_results",
                        lambda instructions, p, w, intervals, device: {2.0: (["KXXX:test"], [sentence])})
    closed_loop.write_reference(tmp_path, params, words, [2.0], git={"dirty": True}, target=target)
    monkeypatch.setattr(closed_loop, "_reference_results",
                        lambda instructions, p, w, intervals, device: {2.0: results(sentence)})
    return closed_loop.check(tmp_path, params, words)


def test_the_conformance_check_passes_the_same_reading_and_finds_every_change(tmp_path, monkeypatch):
    assert _reference(tmp_path / "same", monkeypatch, lambda s: (["KXXX:test"], [s])).passed
    moved = _reference(tmp_path / "moved", monkeypatch, lambda s: (["KXXX:test"], [
        _changed(s, states=s.rows.states + [0.0, 0.0, 1e-3, 0.0, 0.0, 0.0])]))
    assert not moved.passed and moved.largest_state_difference_m == pytest.approx(1e-3)
    lost = _reference(tmp_path / "nan", monkeypatch, lambda s: (["KXXX:test"], [
        _changed(s, vertical_m=np.where(np.arange(len(s.withheld.vertical_m)) == 3, np.nan, s.withheld.vertical_m))]))
    assert not lost.passed
    shorter = _reference(tmp_path / "shape", monkeypatch, lambda s: (["KXXX:test"], [
        _changed(s, grid=s.rows.grid[:-1], correction=s.rows.correction[:-1], states=s.rows.states[:-1], lateral_m=s.withheld.lateral_m[:-1],
                vertical_m=s.withheld.vertical_m[:-1])]))
    assert not shorter.passed
    other = _reference(tmp_path / "other", monkeypatch, lambda s: (["KXXX:other"], [s]))
    assert not other.passed and "other flights" in str(other.mismatches)
    flags = _reference(tmp_path / "flags", monkeypatch, lambda s: (["KXXX:test"], [
        _changed(s, uncorrectable=~s.withheld.uncorrectable)]))
    assert not flags.passed and "the uncorrectable differ" in str(flags.mismatches)
    judged = _reference(tmp_path / "outcome", monkeypatch, lambda s: (["KXXX:test"], [
        _changed(s, outcome="timeout" if s.withheld.outcome != "timeout" else "landed")]))
    assert not judged.passed and "outcome" in str(judged.mismatches)                              # D74
    refused = _reference(tmp_path / "refused", monkeypatch, lambda s: (["KXXX:test"], [Refused("too short")]))
    assert not refused.passed


def test_reading_closed_loop_sentences_runs_the_checks_and_refuses_a_difference_by_name(tmp_path, monkeypatch):
    """D69, D73: `require_conforming_closed_loop` opens the executor spec (the labeller's and the executor's checks) and
    reads the closed-loop reference again, every time: alike, it returns what `open_executor` returns and writes nothing;
    a reading off the reference is refused by name."""
    _reference(tmp_path, monkeypatch, lambda s: (["KXXX:test"], [s]))
    batch, inputs, words = _batch()
    monkeypatch.setattr(replay, "CHECKED", {})
    monkeypatch.setattr(replay, "open_executor",
                        lambda executor, instructions: (_params(), {"sha256": "e", "checks": {"executor": "x"}}, words))
    # the reference read is the artefact's reference artefact: a test artefact (no reference of its own) reads its
    # source's (C32)
    test = tmp_path / "test_artefact"
    monkeypatch.setattr(closed_loop, "reference_artefact", lambda instructions: tmp_path if instructions == test else None)
    before = sorted(p.name for p in (tmp_path / closed_loop.CLOSED_LOOP_DIRECTORY / closed_loop.CONFORMANCE).iterdir())
    params, record, opened_words = closed_loop.require_conforming_closed_loop(test, tmp_path / "executor")
    assert params == _params() and opened_words is words and record["sha256"] == "e"
    assert record["checks"]["executor"] == "x" and record["checks"]["closed_loop"]["flights"] == 1
    assert sorted(p.name for p in (tmp_path / closed_loop.CLOSED_LOOP_DIRECTORY / closed_loop.CONFORMANCE).iterdir()) \
        == before
    monkeypatch.setattr(closed_loop, "_reference_results", lambda instructions, p, w, intervals, device: {
        2.0: (["KXXX:test"], [_changed(s, states=s.rows.states + 1e-3) for s in [closed_loop.read(batch, inputs, _params(),
                                                                                             words, device=CPU)[0]]])})
    closed_loop.require_conforming_closed_loop(test, tmp_path / "executor")     # checked once in this process
    replay.CHECKED.clear()                                                          # a new process checks again
    with pytest.raises(ValueError, match=f"reads {test.name}'s closed-loop reference otherwise: 2 s"):
        closed_loop.require_conforming_closed_loop(test, tmp_path / "executor")


def test_the_replay_refuses_a_sentence_of_another_first_row(monkeypatch):
    batch, inputs, words = _batch()
    (sentence,) = closed_loop.read(batch, inputs, _params(), words, device=CPU)
    stored = {0: _changed(sentence, first_row=3)}
    with pytest.raises(ValueError, match="starts at 2 s row 3"):
        closed_loop.replay_batch(batch, stored, words)


def test_read_chunked_puts_each_result_in_its_place(monkeypatch):
    """Refusals stay in place, and a sentence read in a chunk is the one read alone."""
    batch, inputs, words = _batch()
    params = _params()
    (alone,) = closed_loop.read(batch, inputs, params, words, device=CPU)
    short = replay.Sentence(grid=batch.sentences[0].grid[:9], positions=batch.sentences[0].positions[:9],
                            instructions=[], first_row=0)
    batch = replay.Batch(indices=[0, 1, 2], signals=batch.signals * 3, observed=batch.observed * 3, series=[None] * 3, wind_fields=[None] * 3,
                         readings=batch.readings * 3,
                         sentences=[short, batch.sentences[0], batch.sentences[0]], row_interval_s=2.0,
                         geometries=batch.geometries * 3,
                         typecodes=batch.typecodes * 3,
                         groups=batch.groups * 3, drawn={})
    monkeypatch.setattr(closed_loop, "start_inputs", lambda part, params, step_s, device: closed_loop._rows(
        closed_loop.FlightInputs(*(torch.cat([getattr(inputs, n)] * len(part.sentences)) for n in (
            "initial_state", "aero_params", "frame_params", "max_thrust_n", "bypass_ratio"))),
            list(range(len(part.sentences)))))
    for chunk in (1, 3):                    # 3: the refused flight ahead of the flown ones in one reading (D74's index)
        results = closed_loop.read_chunked(batch, params, words, chunk=chunk, device=CPU)
        assert isinstance(results[0], Refused)
        for result in results[1:]:
            assert np.array_equal(result.rows.grid, alone.rows.grid) and np.array_equal(result.rows.states, alone.rows.states)
            assert result.withheld.outcome == alone.withheld.outcome


def test_the_lateness_reads_the_new_observed_heading_words_said_under_a_correction():
    """A12, D199: a new observed heading word said aimed toward the path (a correction: under step targets every heading
    word said after the first predicted step is aimed) is still an observed word heard at its row: the lateness reads
    it."""
    batch, inputs, words = _batch()
    (sentence,) = closed_loop.read(batch, inputs, _params(), words, device=CPU)
    first = batch.sentences[0].first_row
    observed, observed_at = batch.readings[0].words[first:], batch.readings[0].positions[first:]
    rows = np.arange(len(observed))
    heard = np.maximum.accumulate(np.where((observed[:, HEADING] != UNCHANGED) | ~np.isnan(observed_at[:, HEADING]),
                                           rows, 0))[sentence.withheld.observed_row]   # a class, or a position alone
    told = (sentence.rows.grid[:, HEADING] != UNCHANGED) | ~np.isnan(sentence.rows.positions[:, HEADING])
    passes = np.r_[False, np.diff(heard) != 0] & told
    corrected = passes & sentence.rows.correction[:, HEADING]
    assert corrected.any() and not (passes[1:] & ~corrected[1:]).any()
    lateness = heading_lateness_rows(sentence, observed, observed_at)
    assert len(lateness) == int(passes.sum())
    assert np.array_equal(lateness, sentence.withheld.matched_row[passes] - heard[passes])


def test_the_rows_without_a_correction_are_marked_for_the_ablation():
    """D34 under step targets: the rows where the reading makes no correction are marked per column — both at the first
    predicted step, the lateral one past the end of the observed path off the final; every other row's altitude is a
    step target — and each flight's largest error on them is read."""
    words = Words(spec())
    corrector = plain_corrector(_grid([_first(words, 600.0), {HEADING: 2}, {}, {}]), 0, 0, 1, words, [90.0])
    corrector.row(0, 0.0, 900.0, unmeasured=False, **STILL)
    assert corrector.uncorrectable.tolist() == [True, True]                  # the first predicted step
    corrector.row(1, 40.0, 900.0, unmeasured=False, **STILL)
    assert corrector.uncorrectable.tolist() == [False, False]                # a new heading word: corrected too
    corrector.row(2, 40.0, 900.0, unmeasured=True, **STILL)
    assert corrector.uncorrectable.tolist() == [True, False]                 # no lateral reference
    assert uncorrected_m(np.array([5.0, -40.0, 9.0]), np.array([True, False, True])) == 9.0
    batch, inputs, words = _batch()
    (sentence,) = closed_loop.read(batch, inputs, _params(), words, device=CPU)
    assert sentence.withheld.uncorrectable.shape == (len(sentence.rows.grid), 2) and sentence.withheld.uncorrectable[0].all()


# ---- the observed words at the place (D42)
def test_the_matched_point_has_the_observed_time_of_its_place():
    """D42: the observed time of the matched point is when the observed aircraft was there — between two rows, in
    proportion; a position the observed aircraft held for a row is reached at the earlier row and left at the later;
    at or past the end, the last row (a position held there too)."""
    path = ObservedPath(np.array([0.0, 100.0, 100.0, 200.0, 200.0]), np.zeros(5), np.full(5, 500.0), 0)
    assert path.match(50.0, 0.0, 500.0).row == pytest.approx(0.5)
    assert path.match(150.0, 3.0, 500.0).row == pytest.approx(2.5)
    assert path.match(260.0, 0.0, 500.0).row == pytest.approx(4.0)
    # step targets: a Δ row at the matched point says the words in force one step before the next Δ row (handover §2.3)
    assert [step_target_row(row, every) for row, every in ((2.6, 1), (2.0, 1), (7.1, 4), (7.0, 4))] == [3, 2, 11, 10]


def test_a_flight_on_schedule_hears_in_closed_loop_the_words_the_interval_grid_says():
    """A14: a flown aircraft exactly where the observed one was at each Δ row hears the words in force that the Δ grid
    says at that row — every word, a tie on the later row in both — at Δ = 2, 4 and 8 s."""
    words = Words(spec())
    rows = [_first(words), *[{HEADING: k % words.n_heading} if k % 3 else {} for k in range(1, 48)]]
    grid = _grid(rows)
    for every in (1, 2, 4):
        expected = in_force(on_interval(grid, middle_positions(grid, words), 0, 2.0 * every, 2.0, np.full(len(rows), 900.0),
                                        np.arange(len(rows)) * 140.0, None, words, [90.0])[0])
        corrector = plain_corrector(grid, 0, 0, every, words, [90.0])
        said = [corrector.row(float(k * every), 0.0, 900.0, unmeasured=False, **STILL)[0]
                for k in range(len(expected))]
        assert np.array_equal(in_force(np.array(said)), expected)


def test_past_the_end_of_the_observed_path_its_last_segment_goes_on_without_a_height():
    """D44: an observed slice stops short of the threshold. Past its end the path goes on along its last segment's line,
    e_y measured against it; there is no observed height (e_h NaN)."""
    e = np.arange(5) * 100.0
    path = ObservedPath(e, np.zeros(5), 500.0 - e * 0.05, 0)
    inside = path.match(350.0, 4.0, 480.0)
    assert not inside.past_end and inside.vertical_m == pytest.approx(480.0 - (500.0 - 350.0 * 0.05))
    match = path.match(700.0, 4.0, 500.0 - 700.0 * 0.05)
    assert match.past_end and math.isnan(match.vertical_m) and match.lateral_m == pytest.approx(-4.0)
    assert match.row == 4.0 and match.along_m == pytest.approx(700.0)


def test_past_the_end_of_the_observed_path_no_lateral_correction_starts_and_one_in_force_ends():
    """D44 under step targets: where the lateral error has no reference (past the end of the observed path, off the
    final) the heading aims at nothing — the observed word's track again, and then no word — and the rows count as rows
    without a lateral correction (D34); the altitude is still the step target, a correction permitted."""
    words = Words(spec())
    corrector = plain_corrector(_grid([_first(words), *[{}] * 7]), 0, 0, 1, words, [90.0])
    corrector.row(0, 0.0, 900.0, unmeasured=False, **STILL)
    corrector.row(1, 0.0, 900.0, unmeasured=False, **STILL)
    said, _, added = corrector.row(2, 500.0, 900.0, unmeasured=False, **STILL)        # 500 m right: aimed left
    assert added[HEADING] and corrector.target_deg == pytest.approx(90.0 - math.degrees(math.atan2(500.0, LATERAL_LOOKAHEAD_M)))
    said, _, added = corrector.row(3, 500.0, 900.0, unmeasured=True, **STILL)          # ended: the observed track
    assert corrector.target_deg == pytest.approx(90.0) and corrector.uncorrectable.tolist() == [True, False]
    said, positions, _ = corrector.row(4, 800.0, 900.0, unmeasured=True, **STILL)      # and none starts
    assert said[HEADING] == UNCHANGED and np.isnan(positions[HEADING]) and corrector.target_deg == pytest.approx(90.0)


def _observed_path(batch, sentence, words):
    """The observed path the closed-loop reading of ``batch``'s flight compares with (`closed_loop.read`)."""
    signals = batch.signals[0]
    span = len(batch.readings[0].words) - batch.sentences[0].first_row
    return ObservedPath(signals.e_m[:span], signals.n_m[:span], smooth(truncated(signals, span), words.spec).altitude_m,
                        sentence.rows.start * int(round(batch.row_interval_s / words.spec.step_s)))


def test_past_the_end_of_the_observed_path_off_the_final_a_flight_gets_no_lateral_correction():
    """D44 on a flight: the observed slice ends 240 s before the threshold, before the final descent (off the final). Past
    its end the rows have no e_h, permit no lateral correction and say the observed heading words (at most a correction
    in force ends); e_y is measured there, and the altitude is still the step target."""
    batch, inputs, words = _batch(2.0, cut=120)
    (sentence,) = closed_loop.read(batch, inputs, _in_service_params(), words, device=CPU)
    past = np.isnan(sentence.withheld.vertical_m)
    assert past.sum() > 20 and past[int(np.argmax(past)):].all()          # from the end of the path on
    observed = closed_loop.in_force(batch.readings[0].words[batch.sentences[0].first_row:])[sentence.withheld.observed_row]
    held = closed_loop.in_force(sentence.rows.grid)
    assert np.array_equal(held[past][:, HEADING], observed[past][:, HEADING])  # the observed heading words
    assert sentence.rows.correction[past, HEADING].sum() <= 1 and sentence.withheld.uncorrectable[past, 0].all()
    assert not sentence.withheld.uncorrectable[1:, 1].any()               # the altitude: a step target at every row
    assert not sentence.withheld.uncorrectable[~past, 0].all()           # before the end: lateral corrections permitted
    assert np.isfinite(sentence.withheld.lateral_m).all()


def test_on_the_final_the_angle_corrections_bring_the_flight_to_the_glidepath_and_not_to_an_observed_path_above_it():
    """D203 (the user, 2026-10-14): the observed final runs up to 31 m above the published glidepath, beyond H_final.
    On the lined-up final the stored e_h is the flown height above the glidepath, angle corrections answer it, and the
    flight crosses the threshold within H_final of the glidepath — not with the observed path, which the flown aircraft
    has left by more than H_final at the path's end."""
    batch, inputs, words = _batch(4.0)
    (sentence,) = closed_loop.read(batch, inputs, _params(), words, device=CPU)
    path = _observed_path(batch, sentence, words)
    marked = sentence.rows.states[sentence.rows.on_interval][sentence.rows.start:]
    from_path = np.array([path.match(*row[:3]).vertical_m for row in marked])
    from_glidepath = np.array([final_errors(row, batch.geometries[0], 0)[1] for row in marked])
    stored = sentence.withheld.vertical_m
    final = np.isclose(stored, from_glidepath, atol=1e-9) & ~np.isclose(stored, from_path, atol=1e-9)
    assert final.sum() > 10 and final[int(np.argmax(final)):].all()     # from the lined-up final to the threshold
    assert (final | np.isclose(stored, from_path, atol=1e-9)).all()
    assert sentence.rows.correction[final, ALTITUDE].any()
    # the last row with an observed height (the slice ends 400 m before the threshold)
    assert abs(stored[-1]) < words.spec.closed_loop_final_vertical_m < abs(from_path[np.isfinite(from_path)][-1])


def test_on_the_final_the_corrections_go_on_past_the_end_of_the_observed_path_to_the_threshold():
    """D203 (the user, 2026-10-14), D44: the observed slice ends 60 s (4.5 km) before the threshold, on the lined-up
    final. The centreline and the glidepath go on past the end, so the rows there have errors from them and permit
    corrections, and the end of the slice changes nothing: no observed word comes after it, and the sentence is the one
    read on the whole slice."""
    batch, inputs, words = _batch(4.0, cut=30)
    (sentence,) = closed_loop.read(batch, inputs, _params(), words, device=CPU)
    path = _observed_path(batch, sentence, words)
    marked = sentence.rows.states[sentence.rows.on_interval][sentence.rows.start:]
    past = np.array([path.match(*row[:3]).past_end for row in marked])
    assert past.sum() > 10 and past[int(np.argmax(past)):].all()          # from the end of the path to the threshold
    at_final = np.array([final_errors(row, batch.geometries[0], 0)[:2] for row in marked[past]])
    assert np.array_equal(np.column_stack([sentence.withheld.lateral_m, sentence.withheld.vertical_m])[past], at_final)
    assert not sentence.withheld.uncorrectable[past].any()
    whole, inputs, _ = _batch(4.0)
    (on_whole,) = closed_loop.read(whole, inputs, _params(), words, device=CPU)
    assert np.array_equal(sentence.rows.grid, on_whole.rows.grid)
    assert np.array_equal(sentence.rows.states, on_whole.rows.states)


def test_the_observed_words_wait_while_the_flown_aircraft_is_behind():
    """D42: a row whose matched point has not reached the next observed row says no observed word — a correction goes
    on — and the word comes at the row whose matched point reaches it."""
    words = Words(spec())
    corrector = plain_corrector(_grid([_first(words), {HEADING: 2}, {}, {}]), 0, 0, 1, words, [90.0])
    corrector.row(0, 0.0, 900.0, unmeasured=False, **STILL)
    said, _, _ = corrector.row(0, 0.0, 900.0, unmeasured=False, **STILL)                 # behind: still at row 0
    assert (said == UNCHANGED).all() and corrector.observed_row == 0
    aside = math.degrees(math.atan2(50.0, LATERAL_LOOKAHEAD_M))
    said, positions, added = corrector.row(0, 50.0, 900.0, unmeasured=False, **STILL)    # behind, and 50 m right: aimed
    assert said[HEADING] == UNCHANGED and added[HEADING] and corrector.target_deg == pytest.approx(90.0 - aside)
    said, _, added = corrector.row(1, 50.0, 900.0, unmeasured=False, **STILL)            # the word, where it was heard
    assert int(said[HEADING]) == 2 and added[HEADING] and corrector.observed_row == 1     # aimed from its track
    assert corrector.target_deg == pytest.approx(100.0 - aside)
    corrector.row(3, 0.0, 900.0, unmeasured=False, **STILL)
    said, _, _ = corrector.row(2, 0.0, 900.0, unmeasured=False, **STILL)                 # a matched point back: no row twice
    assert (said == UNCHANGED).all() and corrector.observed_row == 3


def test_a_flown_aircraft_ahead_passes_two_observed_rows_in_one_and_hears_the_last_word_of_each_column():
    words = Words(spec())
    corrector = plain_corrector(_grid([_first(words), {HEADING: 2, SPEED: words.speed_index(80.0)}, {HEADING: 4}, {}]), 0, 0,
                          1, words, [90.0])
    corrector.row(0, 0.0, 900.0, unmeasured=False, **STILL)
    said, positions, added = corrector.row(2, 0.0, 900.0, unmeasured=False, **STILL)
    assert int(said[HEADING]) == 4 and int(said[SPEED]) == words.speed_index(80.0)
    assert positions[HEADING] == pytest.approx(MIDDLE) and not added[[RUNWAY, SPEED]].any()   # on the path
    assert corrector.observed_row == 2
    said, positions, _ = corrector.row(2, 0.0, 900.0, unmeasured=False, **STILL)         # nothing new
    assert (said == UNCHANGED).all() and np.isnan(positions).all()      # the level in force too: held


def test_the_first_predicted_step_says_every_column_in_force_where_the_matched_point_is():
    words = Words(spec())
    corrector = plain_corrector(_grid([_first(words), {HEADING: 2}, {}, {HEADING: 4}]), 0, 1, 1, words, [90.0])
    said, _, added = corrector.row(0, 0.0, 900.0, unmeasured=False, **STILL)             # never before the first predicted step
    assert int(said[HEADING]) == 2 and (said != UNCHANGED).all() and not added.any() and corrector.observed_row == 1


def test_a_heading_word_passed_with_a_runway_word_is_said_in_the_frame_where_it_is_heard():
    """D46: a heading word is relative to the course of the runway in force when it is heard. Passed with a later runway
    word, it is the class nearest its absolute track under the new course: the same class after a parallel runway, the
    class of its track after a runway 6° off; no sentence is refused. Said after the runway word, it is heard as said."""
    words = Words(spec())
    final = {RUNWAY: 0, HEADING: 0, ALTITUDE: words.level_class(words.altitude_index(300.0)), SPEED: words.speed_index(70.0)}
    go = {RUNWAY: RUNWAY_GO_AROUND, ALTITUDE: words.level_class(words.altitude_index(900.0))}

    def heard(rows, courses):
        corrector = plain_corrector(_grid([final, go, *rows]), 0, 0, 1, words, courses)
        corrector.row(0, 0.0, 300.0, unmeasured=False, **STILL)
        corrector.row(1, 0.0, 300.0, unmeasured=False, **STILL)
        said, _, added = corrector.row(3, 0.0, 900.0, unmeasured=False, **STILL)
        assert int(said[RUNWAY]) == 1 and not added[RUNWAY]
        return int(said[HEADING]), corrector.target_deg

    before = [{HEADING: 2}, {RUNWAY: 1}]                         # said under runway 0 (90°), heard under runway 1
    assert heard(before, [90.0, 90.005]) == (2, pytest.approx(100.0))   # its exact track, its class's position moved
    assert heard(before, [90.0, 96.0]) == (1, pytest.approx(100.0))     # 100° under 96°: +4°, class 1
    assert heard([{RUNWAY: 1}, {HEADING: 2}], [90.0, 96.0]) == (2, pytest.approx(106.0))


def test_a_change_of_runway_alone_says_no_heading_word_and_a_correction_is_in_the_frame_where_it_is_heard():
    """§3.3: the executor keeps its absolute track across a change of runway, so the reading says no heading word for it;
    a correction that starts afterwards aims from the observed word's track and is said under the new course (D46)."""
    words = Words(spec())
    final = {RUNWAY: 0, HEADING: 2, ALTITUDE: words.level_class(words.altitude_index(300.0)), SPEED: words.speed_index(70.0)}
    go = {RUNWAY: RUNWAY_GO_AROUND, ALTITUDE: words.level_class(words.altitude_index(900.0))}
    corrector = plain_corrector(_grid([final, go, {RUNWAY: 1}, {}, {}]), 0, 0, 1, words, [90.0, 96.0])
    corrector.row(0, 0.0, 300.0, unmeasured=False, **STILL)
    corrector.row(1, 0.0, 300.0, unmeasured=False, **STILL)
    said, _, _ = corrector.row(2, 0.0, 900.0, unmeasured=False, **STILL)
    assert int(said[RUNWAY]) == 1 and int(said[HEADING]) == UNCHANGED and corrector.target_deg == pytest.approx(100.0)
    said, positions, added = corrector.row(3, 40.0, 900.0, unmeasured=False, **STILL)     # right of the path
    aimed = 100.0 - math.degrees(math.atan2(40.0, LATERAL_LOOKAHEAD_M))
    assert added[HEADING] and corrector.target_deg == pytest.approx(aimed)
    assert 96.0 + words.band_value(HEADING, int(said[HEADING]), float(positions[HEADING])) == pytest.approx(aimed)


def test_the_observed_heading_words_of_a_turn_are_heard_within_one_step_before_their_row():
    """STEP TARGETS (`interval.step_target_row`): the lateness of each observed heading word said (the matched point's
    observed time at the row that says it minus the word's 2 s time) lies in (-Δ, 0] and is -Δ/2 on average at Δ = 2,
    4 and 8 s — each word is heard within one step before its row, so its value is due within one step after it. A slow
    turn: a word every 10 s, the flown aircraft 3 % slower."""
    words = Words(spec())
    first_row = 3                                     # the sentence's first Δ row: 2 s row 3 of the reading
    rows = [_first(words), {}, {}, {},
            *[{HEADING: (k // 5) % words.n_heading} if k % 5 == 0 else {} for k in range(1, 200)]]
    grid = _grid(rows)
    for every in (1, 2, 4):
        corrector = plain_corrector(grid, first_row, 0, every, words, [90.0])
        lateness, said_rows, s = [], [], 0
        while corrector.next < len(rows) - first_row - 1:
            said, _, added = corrector.row(s * every * 0.97, 0.0, 900.0, unmeasured=False, **STILL)
            said_rows.append((said, added, corrector.observed_row, corrector.matched_row))
            if s and said[HEADING] != UNCHANGED:      # the word's 2 s row, counted from the sentence's first row
                lateness.append(corrector.matched_row - (corrector.heading_row[corrector.observed_row] - first_row))
            s += 1
        lateness = np.array(lateness) * 2.0
        assert len(lateness) >= 35 and (lateness > -2.0 * every).all() and (lateness <= 1e-9).all()
        assert abs(lateness.mean() + every) < 0.5
        # the runner's readout reads the same from the sentence and the reading from its first row
        n = len(said_rows)
        sentence = _sentence(
            first_row=0, grid=np.array([r[0] for r in said_rows]), correction=np.array([r[2] for r in said_rows]),
            states=np.zeros((n, 6)), on_interval=np.ones(n, bool), lateral_m=np.zeros(n), vertical_m=np.zeros(n), uncorrectable=np.ones((n, 2), bool),
            observed_row=np.array([r[2] for r in said_rows]), matched_row=np.array([r[3] for r in said_rows]), start=0,
            timed_out=False, outcome="landed")
        assert np.allclose(heading_lateness_rows(sentence, grid[first_row:], middle_positions(grid[first_row:], words))
                           * 2.0, lateness)


def test_a_flown_aircraft_behind_hears_the_turn_where_the_observed_one_did_and_flies_past_the_observed_time():
    """D42: told 70 m/s from the downwind (the observed aircraft flies 100 m/s there), the flown aircraft falls behind.
    It hears the turn onto the base where the observed aircraft heard it, later than the observed time, flies the final
    within Y of the path, and is not cut at the end of the open-loop sentence (§4.9 item 6): it lands later."""
    batch, inputs, words = _batch(speeds={0: 70.0})
    (sentence,) = closed_loop.read(batch, inputs, _params(), words, device=CPU)
    assert isinstance(sentence, ClosedLoopSentence)
    open_grid, start = batch.sentences[0].grid, sentence.rows.start
    turn = start + int(np.argmax(open_grid[start + 1:, HEADING] != UNCHANGED)) + 1      # the first turn word
    heard = int(np.argmax(sentence.withheld.observed_row >= turn))
    assert sentence.withheld.observed_row[heard] == turn and int(sentence.rows.grid[heard, HEADING]) == int(open_grid[turn, HEADING])
    assert start + heard > turn + 5                                     # behind: more than 10 s after the observed time
    observed = batch.signals[0]
    flown = sentence.rows.states[start + heard, :2]
    assert math.dist(flown, (observed.e_m[turn], observed.n_m[turn])) < 250.0         # within one row's flight
    assert len(sentence.rows.grid) > len(open_grid) - start and not sentence.withheld.timed_out
    (short,) = closed_loop.read(batch, inputs, replace(_params(), timeout_factor=1.0), words, device=CPU)
    assert short.withheld.timed_out and len(short.rows.grid) == len(open_grid) - start         # the limit: the observed time
    assert np.abs(sentence.withheld.lateral_m[-len(sentence.withheld.lateral_m) // 4:]).max() < words.spec.closed_loop_lateral_m
    assert -2.0 * 75.0 < sentence.rows.states[-1, 0] <= 0.0               # its last row starts one row before the threshold


def test_a_flown_aircraft_ahead_hears_the_go_around_before_the_threshold_where_the_observed_one_went_around(
        monkeypatch):
    """D42: told 95 m/s on the final (the observed aircraft flies 70 m/s), the flown aircraft is ahead of the observed
    one; said at the observed time, the go-around would come after it crossed the threshold (vocabulary §9.7, KSTL). Said at the
    place, it comes where the observed aircraft went around, before the threshold, and the sentence flies it again as a
    go-around. (At 90 m/s and at 80 m/s the corrected sentence says a level word 3 m above the aircraft climbing at
    6.5 m/s: the capture passes it by 18 m and the closed loop refuses the sentence, as it refused 1 train flight of
    2298 at 8 s, 2026-12-06.)"""
    from ts_transformer.tests.test_instruction_labeller import GO_AROUND_LEGS

    probe, _, _ = _batch(legs=GO_AROUND_LEGS, track_deg=90.0, altitude_m=900.0)
    (go,) = np.flatnonzero(probe.sentences[0].grid[:, RUNWAY] == RUNWAY_GO_AROUND)
    batch, inputs, words = _batch(legs=GO_AROUND_LEGS, track_deg=90.0, altitude_m=900.0,
                                  speeds={0: 95.0, int(go): 70.0})
    params = _in_service_params()
    (sentence,) = closed_loop.read(batch, inputs, params, words, device=CPU)
    assert isinstance(sentence, ClosedLoopSentence)
    start = sentence.rows.start
    (heard,) = np.flatnonzero(sentence.rows.grid[:, RUNWAY] == RUNWAY_GO_AROUND)
    assert sentence.withheld.observed_row[heard] >= go > sentence.withheld.observed_row[heard - 1]     # the first row that reaches it
    assert start + heard < go - 5                                     # ahead: more than 10 s before the observed time
    observed = batch.signals[0]
    flown = sentence.rows.states[start + heard, :2]
    assert flown[0] < 0.0 and math.dist(flown, (observed.e_m[go], observed.n_m[go])) < 250.0   # before the threshold
    assert sentence.rows.states[go, 0] > 0.0          # at the observed time it is past the threshold (e = 0) already
    _, moved, _, replayed = _replayed(batch, inputs, sentence, params, words, monkeypatch)
    assert moved.sentences[0].go_arounds == 1 and replayed.modes["go_around"][0].any()


def test_the_replay_reads_the_speed_words_and_how_far_along_the_path_the_flown_aircraft_is(monkeypatch):
    """Vocabulary §9.8, A11: each flown sentence's speed words, and the largest distance along the observed path from the
    observed aircraft of the same time — told 70 m/s on the 100 m/s downwind (the
    open loop, the time clock), the flown aircraft falls far behind."""
    from ts_transformer.experiments.executor_replay import along_columns

    params = _params()
    read = {}
    for name, speeds, interval_s in (("observed", None, 2.0), ("slow", {0: 70.0}, 2.0), ("slow_4", {0: 70.0}, 4.0)):
        batch, inputs, words = _batch(interval_s, speeds=speeds)
        monkeypatch.setattr(replay.Batch, "inputs", lambda self, rule, device, airframe="fleet", inputs=executor_inputs(
            batch.observed[0], batch.geometries[0], batch.sentences[0].first_row): inputs)
        flown = replay.fly_sentences(batch, params, words, device=CPU)
        (read[name],) = along_columns(words)(batch, flown, replay.judge_batch(batch, flown, words))
        grid = batch.sentences[0].grid
        assert read[name]["speed_words"] == int((grid[:, SPEED] != UNCHANGED).sum())
    assert read["slow"]["speed_words"] == read["slow_4"]["speed_words"] == 1
    assert read["slow"]["largest_along_m"] > 1000.0 > read["observed"]["largest_along_m"]
    assert read["slow_4"]["largest_along_m"] == pytest.approx(read["slow"]["largest_along_m"], rel=0.1)


def test_the_runner_reads_the_same_files_and_summary_with_any_number_of_workers(tmp_path, monkeypatch, capsys):
    """`instruction_closed_loop --workers N` reads each split (drawn once, every row interval in turn) in its own process,
    and ``--parts P`` every split in P parts of its draw: the files and the summary are those of one process
    reading each split whole. Synthetic flights have no harvest: their draw (in parts, as `replay.part_of` cuts it) and
    executor inputs stand in."""
    import json as json_module

    from executor.inputs import FlightInputs
    from ts_transformer.experiments import instruction_closed_loop as runner
    from labeller.artefact import load_candidates, load_sentences, load_signals
    from ts_transformer.tests.test_instruction_conformance import _artefact as labelled_artefact

    clean = {"head": "h", "dirty": False}

    def draw(directory, split, one, words, *, per_airport, seed, groups, part=(0, 1), go_around_per_airport=0):
        stored, signals, geometries = load_sentences(directory, split, one), load_signals(directory, split), \
            load_candidates(directory)
        indices = replay.part_of([int(i) for i in stored["signal_index"]], part)
        readings = [read_flight(signals[i], geometries[signals[i].airport], one, words) for i in indices]
        n = len(indices)
        return replay.Drawn(indices=indices, signals=[signals[i] for i in indices], series=[None] * n, winds=GROUND_WINDS,
                            groups=[replay.OWN] * n, geometries=geometries,
                            excluded_seen=Counter({"no aircraft dynamics": n}), description={"split": split, "seed": seed, "per_airport": per_airport, "groups": list(groups),
                                         "threshold_crossing_heights_m": {}, "pool": 2 * n, "read": 2 * n, "flights": n,
                                         "excluded": {"no aircraft dynamics": n}, "by_group": {"own": n}}), readings

    def inputs(batch, params, step_s, *, device):
        start = closed_loop.start_row(batch.row_interval_s) * int(round(batch.row_interval_s / step_s))
        parts = [executor_inputs(o, g, sentence.first_row + start)
                 for o, g, sentence in zip(batch.observed, batch.geometries, batch.sentences)]
        return FlightInputs(*(torch.cat([getattr(p, name) for p in parts])
                              for name in ("initial_state", "aero_params", "frame_params", "max_thrust_n",
                                           "bypass_ratio")))

    words = Words(spec())
    monkeypatch.setattr(replay, "open_executor",
                        lambda executor, instructions: (_params(), {"sha256": "e", "checks": {}}, words))
    monkeypatch.setattr(replay, "open_spec", lambda executor, instructions: (_params(), {"sha256": "e"}, words))
    monkeypatch.setattr(replay, "draw_readings", draw)
    monkeypatch.setattr(replay, "flown_typecode", lambda series: "A320")
    monkeypatch.setattr(closed_loop, "start_inputs", inputs)
    monkeypatch.setattr(runner, "git_state", lambda: clean)
    monkeypatch.setattr(runner, "POOL_OPTIONS", {"start_method": "fork"})
    read = {}
    runs = ((1, 1), (2, 1), (1, 2), (2, 3))                                   # (workers, parts)
    for workers, parts in runs:
        directory = labelled_artefact(tmp_path / f"w{workers}p{parts}", monkeypatch, straight_in=True)
        assert runner.main(["--instructions", str(directory), "--executor", str(tmp_path), "--row-interval-s", "2", "8",
                            "--workers", str(workers), "--parts", str(parts)]) == 0
        assert not (directory / "closed_loop" / runner.PARTS).exists()
        files = sorted(p.name for p in (directory / "closed_loop").glob("*.npz"))
        summary = json_module.loads((directory / "closed_loop" / "summary.json").read_text(encoding="utf-8"))
        summary.pop("written_utc")
        arrays = {}
        for name in files:
            with np.load(directory / "closed_loop" / name) as data:
                arrays[name] = {key: data[key] for key in data.files}
        read[workers, parts] = (files, summary, arrays)
    whole = read[1, 1]
    assert whole[0] == ["select_2s.npz", "select_8s.npz", "train_2s.npz", "train_8s.npz", "val_2s.npz", "val_8s.npz"]
    assert list(whole[1]["splits"]) == ["train", "select", "val"]
    assert "correction_rule" not in whole[1]                              # one rule, the corrector's (no setting)
    train = whole[1]["splits"]["train"]
    assert train["drawn"]["flights"] == 3 and train["intervals"]["2"]["sentences"] == 3
    assert train["drawn"]["excluded"] == {"no aircraft dynamics": 3} and train["drawn"]["pool"] == 6
    # D85: of val, the flights drawn and the sentences written, no reading
    val = whole[1]["splits"]["val"]
    assert set(val["drawn"]) == {"flights", "readings"} and val["drawn"]["flights"] >= 1
    assert all(set(one) == {"sentences", "readings"} and one["sentences"] == val["drawn"]["flights"]
               for one in val["intervals"].values())
    for run in runs[1:]:
        files, summary, arrays = read[run]
        assert files == whole[0] and json_module.dumps(summary) == json_module.dumps(whole[1]), run   # text too
        for name in files:
            assert list(arrays[name]) == list(whole[2][name]), (run, name)
            for key, value in whole[2][name].items():
                assert np.array_equal(value, arrays[name][key], equal_nan=value.dtype.kind == "f"), (run, name, key)
    for bad in (["--workers", "0"], ["--parts", "0"], ["--end-within", "1"]):
        with pytest.raises(SystemExit):
            runner.main(["--instructions", str(tmp_path / "w1p1"), "--executor", str(tmp_path), "--row-interval-s", "2",
                         *bad])
    # row intervals added later (the user 2026-12-06): 8 s read, then 2 s added — the files, their reference and the
    # summary's numbers are those of 2 and 8 s read at once; the addition is recorded; an interval held is refused
    added = labelled_artefact(tmp_path / "added", monkeypatch, straight_in=True)
    reading = added / "closed_loop"
    monkeypatch.setattr(runner, "changed_types", lambda head: frozenset())     # "h", "later": no real commits
    assert runner.main(["--instructions", str(added), "--executor", str(tmp_path), "--row-interval-s", "8",
                        "--parts", "2", "--workers", "2"]) == 0
    assert not (reading / runner.ADDITIONS).exists()
    monkeypatch.setattr(runner, "git_state", lambda: {"head": "later", "dirty": False})
    assert runner.main(["--instructions", str(added), "--executor", str(tmp_path), "--row-interval-s", "2"]) == 0
    assert sorted(p.name for p in reading.glob("*.npz")) == whole[0]
    for name in whole[0]:
        with np.load(reading / name) as data:
            assert list(data.files) == list(whole[2][name]), name
            for key, value in whole[2][name].items():
                assert np.array_equal(value, data[key], equal_nan=value.dtype.kind == "f"), (name, key)
    summary = json_module.loads((reading / "summary.json").read_text(encoding="utf-8"))
    assert summary["row_intervals_s"] == [8.0, 2.0] and summary["git"] == clean
    for split, one in whole[1]["splits"].items():
        assert summary["splits"][split]["drawn"] == one["drawn"]
        assert summary["splits"][split]["intervals"] == one["intervals"], split
    additions = json_module.loads((reading / runner.ADDITIONS).read_text(encoding="utf-8"))
    assert [(a["row_intervals_s"], a["git"]["head"]) for a in additions] == [([2.0], "later")]
    assert runner.reading_commits(added) == ["h", "later"]
    reference = json_module.loads((reading / "conformance" / "reference.json").read_text(encoding="utf-8"))
    assert list(reference["intervals"]) == ["8", "2"]
    assert sorted(p.name for p in (reading / "conformance").glob("*.npz")) == ["reference_2s.npz", "reference_8s.npz"]
    assert closed_loop.check(added, _params(), words).passed
    assert not list(added.glob(".closed_loop.writing-*"))
    for refused in (["--row-interval-s", "8"], ["--row-interval-s", "4", "2"],
                    ["--row-interval-s", "4", "--reuse", str(tmp_path / "w1p1")]):
        with pytest.raises(SystemExit):
            runner.main(["--instructions", str(added), "--executor", str(tmp_path), *refused])
    monkeypatch.setattr(runner, "changed_types", lambda head: frozenset({"A320"}) if head == "h" else frozenset())
    capsys.readouterr()
    with pytest.raises(SystemExit):                                       # an airframe changed since the stored commit
        runner.main(["--instructions", str(added), "--executor", str(tmp_path), "--row-interval-s", "4"])
    assert "changed since the stored reading was read" in capsys.readouterr().err
    monkeypatch.setattr(runner, "changed_types", lambda head: frozenset())

    def moved(*args, **kwargs):                                           # one more flight in the pool: the data moved
        drawn, readings = draw(*args, **kwargs)
        return replace(drawn, description={**drawn.description, "pool": drawn.description["pool"] + 1}), readings

    monkeypatch.setattr(replay, "draw_readings", moved)
    with pytest.raises(SystemExit, match="flights drawn are not those of the stored reading"):
        runner.main(["--instructions", str(added), "--executor", str(tmp_path), "--row-interval-s", "4"])
    assert not (reading / "train_4s.npz").exists() and summary == json_module.loads(
        (reading / "summary.json").read_text(encoding="utf-8"))
    monkeypatch.setattr(replay, "draw_readings", draw)
    monkeypatch.setattr(replay, "open_executor",
                        lambda executor, instructions: (_params(), {"sha256": "other", "checks": {}}, words))
    with pytest.raises(SystemExit):                                       # another executor spec
        runner.main(["--instructions", str(added), "--executor", str(tmp_path), "--row-interval-s", "4"])
    monkeypatch.setattr(replay, "open_executor",
                        lambda executor, instructions: (_params(), {"sha256": "e", "checks": {}}, words))
    monkeypatch.setattr(runner, "git_state", lambda: clean)
    # --reuse: a flight copied where no airframe changed; flown again where its identified or its flown type changed,
    # or where the reused reading kept no sentence; the files are those read whole either way
    original = runner.closed_loop_sentences

    def one_missing(directory, split, interval_s, spec, **kwargs):      # the reused reading refused its first flight
        sentences = original(directory, split, interval_s, spec, **kwargs)
        if "path" in kwargs:                                             # a part's file being put together
            return sentences
        return {i: one for i, one in sentences.items() if i != min(sentences)}

    cases = (("A320", frozenset(), False, {"copied": 3, "flown_again": 0, "checked": 3}),   # 2 a part, 2 parts
             ("XXXX", frozenset({"A320"}), False, {"copied": 0, "flown_again": 3, "checked": 0}),   # the flown type
             ("XXXX", frozenset({"XXXX"}), False, {"copied": 0, "flown_again": 3, "checked": 0}),   # the identified one
             ("A320", frozenset(), True, {"copied": 2, "flown_again": 1, "checked": 2}))
    for case, (identified, changed, missing, expected) in enumerate(cases):
        monkeypatch.setattr(runner, "identified_type", lambda series, identified=identified: identified)
        monkeypatch.setattr(runner, "changed_types", lambda head, changed=changed: changed if head == "h" else frozenset())
        monkeypatch.setattr(runner, "closed_loop_sentences", one_missing if missing else original)
        directory = labelled_artefact(tmp_path / f"reuse{case}", monkeypatch, straight_in=True)
        assert runner.main(["--instructions", str(directory), "--executor", str(tmp_path), "--row-interval-s", "2", "8",
                            "--reuse", str(tmp_path / "w1p1"), "--check-per", "2", "--parts", "2",
                            "--workers", "2"]) == 0
        summary = json_module.loads((directory / "closed_loop" / "summary.json").read_text(encoding="utf-8"))
        assert summary["reused"] == {"artefact": str(tmp_path / "w1p1"), "changed_types": sorted(changed), "check_per": 2}
        assert summary["splits"]["train"]["intervals"]["8"]["reused"] == expected, case
        assert sum(summary["splits"]["val"]["intervals"]["2"]["reused"].values()) >= 1          # counts only
        for name in whole[0]:
            with np.load(directory / "closed_loop" / name) as data:
                for key, value in whole[2][name].items():
                    assert np.array_equal(value, data[key], equal_nan=value.dtype.kind == "f"), (case, name, key)
    monkeypatch.setattr(runner, "closed_loop_sentences", original)
    monkeypatch.setattr(runner, "identified_type", lambda series: "A320")
    # a reading with an added interval: the airframes changed since any of its commits are flown again (here since the
    # commit that added 2 s only)
    monkeypatch.setattr(runner, "changed_types", lambda head: frozenset({"A320"}) if head == "later" else frozenset())
    again = labelled_artefact(tmp_path / "reuse_added", monkeypatch, straight_in=True)
    assert runner.main(["--instructions", str(again), "--executor", str(tmp_path), "--row-interval-s", "2", "8",
                        "--reuse", str(added)]) == 0
    summary = json_module.loads((again / "closed_loop" / "summary.json").read_text(encoding="utf-8"))
    assert summary["reused"]["changed_types"] == ["A320"]
    assert summary["splits"]["train"]["intervals"]["8"]["reused"] == {"copied": 0, "flown_again": 3, "checked": 0}
    monkeypatch.setattr(runner, "changed_types", lambda head: frozenset())
    # refused: a reused reading at another row interval; another artefact's labelled sentences; a copied flight flown
    # again otherwise stops the reading
    with pytest.raises(SystemExit):
        runner.main(["--instructions", str(labelled_artefact(tmp_path / "other", monkeypatch, straight_in=True)),
                     "--executor", str(tmp_path), "--row-interval-s", "4", "--reuse", str(tmp_path / "w1p1")])
    relabelled = labelled_artefact(tmp_path / "relabelled", monkeypatch, straight_in=True)
    (relabelled / "sentences_select.npz").write_bytes((relabelled / "sentences_select.npz").read_bytes() + b"\0")
    with pytest.raises(SystemExit):
        runner.main(["--instructions", str(relabelled), "--executor", str(tmp_path), "--row-interval-s", "2",
                     "--reuse", str(tmp_path / "w1p1")])
    monkeypatch.setattr(runner, "same_sentence", lambda a, b: False)
    with pytest.raises(ValueError, match="flown again differs"):
        runner.main(["--instructions", str(labelled_artefact(tmp_path / "differs", monkeypatch, straight_in=True)),
                     "--executor", str(tmp_path), "--row-interval-s", "2", "--reuse", str(tmp_path / "w1p1")])


def test_two_closed_loop_sentences_are_the_same_only_when_every_field_is():
    """`instruction_closed_loop.same_sentence`: a sentence equals itself, NaN equal to NaN; a change of one array
    element or of one other field makes it differ."""
    from ts_transformer.experiments.instruction_closed_loop import same_sentence

    rows = SentenceRows(first_row=0, start=4, grid=np.zeros((2, 5), dtype=np.int16), positions=np.full((2, 5), np.nan),
                        correction=np.zeros((2, 5), dtype=bool), states=np.ones((9, 6)),
                        on_interval=np.ones(9, dtype=bool))
    withheld = Withheld(**{**{f.name: None for f in fields(Withheld)}, "runway": "05L", "runway_index": 0,
                           "landing_time_utc": "t", "capture_row": 3, "go_around_rows": np.zeros(0, dtype=np.int64),
                           "stratum": "s", "outcome": "landed", "timed_out": False,
                           "lateral_m": np.array([1.0, 2.0]), "vertical_m": np.array([0.5, np.nan])})
    one = ClosedLoopSentence(rows, withheld)
    assert same_sentence(one, ClosedLoopSentence(replace(rows), replace(withheld)))
    states = rows.states.copy()
    states[8, 5] = 1.0 + 1e-9                                       # round-off: within the executor's bound
    assert same_sentence(one, ClosedLoopSentence(replace(rows, states=states), withheld))
    states[8, 5] = 1.0 + 1e-5
    assert not same_sentence(one, ClosedLoopSentence(replace(rows, states=states), withheld))
    grid = rows.grid.copy()
    grid[1, 2] = 1
    assert not same_sentence(one, ClosedLoopSentence(replace(rows, grid=grid), withheld))
    assert not same_sentence(one, ClosedLoopSentence(rows, replace(withheld, outcome="landing_failed")))
    assert not same_sentence(one, ClosedLoopSentence(rows, replace(withheld, vertical_m=np.array([0.5, 0.0]))))


def test_a_split_is_drawn_in_parts_of_its_one_permutation_and_their_descriptions_add_up(tmp_path, monkeypatch):
    """`replay.part_of`: the parts in turn are the whole order, sizes differing by at most one; a part that does not
    exist and a part with a cap per airport are refused. `draw_flights` in parts: their flights in turn are the whole
    draw's, and `merge_descriptions` gives the whole draw's description as its text — a stand-in drawn first, exclusions
    tied — and refuses parts of different draws, a field it does not know and exclusions not the description's."""
    import json as json_module
    from types import SimpleNamespace

    order = list(range(10, 27))
    for n in (1, 2, 3, 5, 17):
        parts = [replay.part_of(order, (k, n)) for k in range(n)]
        assert [i for p in parts for i in p] == order and max(map(len, parts)) - min(map(len, parts)) <= 1
    for bad in ((3, 3), (-1, 2)):
        with pytest.raises(ValueError, match="does not exist"):
            replay.part_of(order, bad)
    with pytest.raises(ValueError, match="only with every flight"):
        replay.draw_flights(tmp_path, "train", order, per_airport=5, seed=1, part=(0, 2))
    flights = 40
    # each flight's group by its place in the drawing order: a stand-in first though own flights are the most, and two
    # reasons not drawn that end tied (3 each) — "no aircraft dynamics" met first, yet fewer of it in the first half
    drawing = [int(i) for i in np.random.default_rng(7).permutation(list(range(flights)))]
    by_place = {0: replay.STAND_IN, 1: "no aircraft dynamics", 2: "no identified type", 3: "no identified type",
                20: "no aircraft dynamics", 21: "no aircraft dynamics", 22: "no identified type"}
    group = {i: by_place.get(place, replay.OWN) for place, i in enumerate(drawing)}
    monkeypatch.setattr(replay, "load_candidates", lambda directory: {"KXXX": SimpleNamespace(candidates=[])})
    monkeypatch.setattr(replay, "artefact_winds", lambda directory: GROUND_WINDS)
    monkeypatch.setattr(replay, "load_signals", lambda directory, split: [SimpleNamespace(airport="KXXX", i=i)
                                                                        for i in range(flights)])
    monkeypatch.setattr(replay, "rebuild_series", lambda directory, signals: list(signals))
    monkeypatch.setattr(replay, "group_of", lambda series: group[series.i])
    groups = (replay.OWN, replay.STAND_IN)
    whole = replay.draw_flights(tmp_path, "train", list(range(flights)), per_airport=0, seed=7, groups=groups)
    assert list(whole.description["excluded"]) == ["no aircraft dynamics", "no identified type"]       # a tie
    assert list(whole.description["by_group"]) == [replay.STAND_IN, replay.OWN]
    for n in (2, 3, 7):
        parts = [replay.draw_flights(tmp_path, "train", list(range(flights)), per_airport=0, seed=7, groups=groups,
                                     part=(k, n)) for k in range(n)]
        assert [i for p in parts for i in p.indices] == whole.indices
        assert [g for p in parts for g in p.groups] == whole.groups
        merged = replay.merge_descriptions([(p.description, p.excluded_seen) for p in parts])
        assert json_module.dumps(merged) == json_module.dumps(whole.description), n
    first = whole.description, whole.excluded_seen
    with pytest.raises(ValueError, match="not of one draw"):
        replay.merge_descriptions([first, ({**first[0], "seed": 2}, first[1])])
    with pytest.raises(ValueError, match="not of one draw"):
        replay.merge_descriptions([first, ({**first[0], "new": 1}, first[1])])
    with pytest.raises(ValueError, match="not its description's"):
        replay.merge_descriptions([first, (first[0], Counter({"no identified type": 1}))])


def test_a_stored_track_is_in_0_to_360_degrees_and_a_remainder_of_360_is_0():
    """D82, A37: a track a hair below 0° has a remainder of exactly 360° in floats; every stored row writes it as 0°
    (`flights.compass_track`: the observed rows, and the flown rows of `start.state_rows`)."""
    from labeller.flights import compass_track
    from executor.frame import Kinematics
    from ts_transformer.autopilot.start import state_rows

    assert np.remainder(-1e-14, 360.0) == 360.0                                  # the case itself
    assert compass_track(np.array([-1e-14, 0.0, 359.5, 360.0, 720.5])).tolist() == [0.0, 0.0, 359.5, 0.0, 0.5]
    one = torch.tensor([1.0], dtype=torch.float64)
    state = Kinematics(*(one if f.name != "track_deg" else torch.tensor([360.0], dtype=torch.float64)
                         for f in fields(Kinematics)))
    assert state_rows(state)[0, 3] == 0.0


@pytest.mark.parametrize("interval_s", [2.0, 4.0, 8.0])
def test_no_start_state_and_no_stored_observed_row_reads_a_sample_after_the_first_predicted_step(interval_s):
    """D77: the start state and the observed rows a closed-loop sentence stores take their velocity from the rows at or
    before the first predicted step, by each formal start rule — moving every sample after it changes neither; the
    rows before are what moves them (the window, cut at the flight's row 0: row 0 takes the line through rows 0 and 1)."""
    from labeller.flights import observed_rows, start_state
    from executor.params import FORMAL_START_RULES

    batch, _, words = _batch(interval_s)
    signals, geometry = batch.observed[0], batch.geometries[0]
    every = int(round(interval_s / 2.0))
    first = batch.sentences[0].first_row + closed_loop.start_row(interval_s) * every
    later = replace(signals, **{name: np.where(np.arange(signals.n_rows) > first, getattr(signals, name) + shift,
                                               getattr(signals, name))
                                for name, shift in (("e_m", 300.0), ("n_m", -200.0), ("altitude_m", 50.0),
                                                    ("track_deg", 20.0), ("ground_speed_mps", 9.0),
                                                    ("vertical_rate_mps", 3.0))})
    rows = batch.sentences[0].first_row + np.arange(closed_loop.start_row(interval_s) * every)
    for rule in FORMAL_START_RULES:
        params = replace(_params(), start_rule=rule)
        assert np.array_equal(start_state(signals, first, rule, geometry, 62000.0),
                              start_state(later, first, rule, geometry, 62000.0)), rule
        assert np.array_equal(observed_rows(signals, rows, rule, geometry), observed_rows(later, rows, rule, geometry))
        read = {}
        for name, flight in (("observed", signals), ("later", later)):
            moved = replace(batch, observed=[flight])
            (read[name],) = closed_loop.read(moved, executor_inputs(flight, geometry, first, rule=rule), params, words,
                                             device=CPU)
        start = closed_loop.start_row(interval_s) * every
        assert np.array_equal(read["observed"].rows.states[:start], read["later"].rows.states[:start]), rule
        assert np.array_equal(read["observed"].rows.states[:start], observed_rows(signals, rows, rule, geometry))
        tracks = read["observed"].rows.states[:, 3]
        assert ((0.0 <= tracks) & (tracks < 360.0)).all()                                       # D82
    # A37: the formal rules read the positions and heights only — the data plane's track, ground speed and vertical rate
    # changed on every row (before the first predicted step too) change no start state and no stored observed row
    channels = replace(signals, track_deg=signals.track_deg + 37.0, ground_speed_mps=signals.ground_speed_mps * 1.3,
                       vertical_rate_mps=signals.vertical_rate_mps - 4.0)
    for rule in FORMAL_START_RULES:
        assert np.array_equal(start_state(signals, first, rule, geometry, 62000.0),
                              start_state(channels, first, rule, geometry, 62000.0)), rule
        assert np.array_equal(observed_rows(signals, rows, rule, geometry), observed_rows(channels, rows, rule, geometry))
    assert not np.array_equal(start_state(signals, first, "centred-fit-15s", geometry, 62000.0),
                              start_state(channels, first, "centred-fit-15s", geometry, 62000.0))   # the data plane's own
    earlier = replace(signals, e_m=np.where(np.arange(signals.n_rows) == first - 1, signals.e_m + 300.0, signals.e_m))
    assert not np.array_equal(start_state(signals, first, "displacement-2s", geometry, 62000.0),
                              start_state(earlier, first, "displacement-2s", geometry, 62000.0))
    zero, one = (start_state(signals, row, "trailing-fit-15s", geometry, 62000.0) for row in (0, 1))
    assert np.array_equal(zero[3:6], one[3:6])                    # row 0 alone in its window: rows 0 and 1, as row 1


def test_a_draw_and_an_opening_use_the_signals_they_are_given(monkeypatch):
    """A43: `replay.draw_flights` and `training_flights.open_flights` read the split's signals only when they are not
    given (a warm-up opens several sets of one artefact on one read), and `open_flights` hands them on; not given,
    `open_flights` reads the flights asked for alone (`load_signals_at`)."""
    from pathlib import Path
    from types import SimpleNamespace

    from ts_transformer.campaign import training_flights

    given = [SimpleNamespace(dataset_id="KXXX:a", airport="KXXX")]

    def read_again(*args):
        raise AssertionError("the split's signals were read again")

    monkeypatch.setattr(replay, "load_signals", read_again)
    monkeypatch.setattr(training_flights, "load_signals_at", read_again)
    monkeypatch.setattr(replay, "load_candidates", lambda directory: {"KXXX": SimpleNamespace(candidates=[])})
    monkeypatch.setattr(replay, "artefact_winds", lambda directory: GROUND_WINDS)
    monkeypatch.setattr(replay, "rebuild_series", lambda directory, flights: [object() for _ in flights])
    monkeypatch.setattr(replay, "group_of", lambda series: replay.OWN)
    drawn = replay.draw_flights(Path("i"), "train", [0], per_airport=0, seed=1, signals=given)
    assert drawn.signals == given

    seen = {}

    class Stop(Exception):
        pass

    def spy(directory, split, candidates, **kwargs):
        seen.update(kwargs)
        raise Stop

    monkeypatch.setattr(replay, "draw_flights", spy)
    monkeypatch.setattr(training_flights, "load_sentences", lambda directory, split, spec: {"signal_index": np.array([0])})
    with pytest.raises(Stop):
        training_flights.open_flights(Path("i"), "train", ["KXXX:a"], SimpleNamespace(spec=None), signals=given)
    assert seen["signals"] is given

    asked = []
    monkeypatch.setattr(training_flights, "signals_flights", lambda directory, split: [
        {"dataset_id": "KXXX:z"}, {"dataset_id": "KXXX:a"}])
    monkeypatch.setattr(training_flights, "load_signals_at", lambda directory, split, places: asked.append(places) or {
        1: given[0]})
    with pytest.raises(Stop):
        training_flights.open_flights(Path("i"), "train", ["KXXX:a"], SimpleNamespace(spec=None))
    assert asked == [[1]] and seen["signals"] == {1: given[0]}


def test_a_references_go_around_flights_are_drawn_after_the_others_among_those_not_drawn(monkeypatch):
    """A37 (§7.2 #2, #3): the references' draw takes up to ``go_around_per_airport`` more flights whose sentence has a
    go-around, among those the first draw did not take, after them, at most that many (`draw_flights` ``at_most``);
    refused in parts (each part would draw them)."""
    from types import SimpleNamespace

    #: six labelled flights (signal indices 0–5), with a go-around in the sentences of 1, 2 and 4
    sentences = {"signal_index": np.arange(6), "go_around_offsets": np.array([0, 0, 1, 2, 2, 3, 3]),
                 "words": np.zeros((6, 5), dtype=np.int16), "positions": np.full((6, 5), np.nan), "offsets": np.arange(7),
                 "runway_index": np.zeros(6)}
    calls = []

    def draw_flights(directory, split, keys, *, per_airport, seed, groups, part=(0, 1), at_most=False):
        calls.append((list(keys), per_airport, at_most))
        taken = list(keys)[:per_airport]
        return replay.Drawn(indices=taken, signals=[SimpleNamespace(airport="KXXX", dataset_id=f"KXXX:{i}") for i in taken],
                            series=[None] * len(taken), winds=GROUND_WINDS, groups=[replay.OWN] * len(taken), geometries={"KXXX": None},
                            description={"flights": len(taken)}, excluded_seen=Counter())

    monkeypatch.setattr(replay, "load_sentences", lambda directory, split, spec_: sentences)
    monkeypatch.setattr(replay, "draw_flights", draw_flights)
    monkeypatch.setattr(replay, "load_winds", lambda directory, spec_: SimpleNamespace(of=lambda airport: None))
    monkeypatch.setattr(replay, "load_decoys", lambda directory, spec_: SimpleNamespace(of=lambda dataset_id: None))
    monkeypatch.setattr(replay, "read_flight", lambda flight, geometry, spec_, words, wind, decoys: SimpleNamespace(
        words=np.zeros((1, 5), dtype=np.int16), positions=np.full((1, 5), np.nan), runway_index=0))
    drawn, readings = replay.draw_readings(None, "train", None, None, per_airport=2, seed=1, go_around_per_airport=2)
    assert calls == [([0, 1, 2, 3, 4, 5], 2, False), ([2, 4], 2, True)]      # 1 was drawn already
    assert drawn.indices == [0, 1, 2, 4] and len(readings) == 4
    assert drawn.description["go_around_flights"] == {"flights": 2}
    with pytest.raises(ValueError, match="not drawn in parts"):
        replay.draw_readings(None, "train", None, None, per_airport=2, seed=1, go_around_per_airport=2, part=(0, 2))


def test_the_readers_two_parts_have_their_names():
    """D82, A37: what a model may read (the rows) and what it must not (the withheld fields), by name."""
    assert [f.name for f in fields(ClosedLoopSentence)] == ["rows", "withheld"]
    assert [f.name for f in fields(SentenceRows)] == ["first_row", "start", "grid", "positions", "correction", "states",
                                                     "on_interval"]
    assert [f.name for f in fields(Withheld)] == [
        "runway", "runway_index", "landing_time_utc", "capture_row", "go_around_rows", "stratum", "outcome", "timed_out",
        "lateral_m", "vertical_m", "uncorrectable", "levelled_off", "observed_row", "matched_row", "crossing_lateral_m",
        "crossing_vertical_m", "ability_share"]


def test_a_label_refused_or_not_landed_is_flown_again_at_the_next_share_up_to_1(monkeypatch):
    """`read_labels` (the user, 2026-12-05: no label refused for the executor's ability): every flight at the spec's
    share; one refused or not landed again at 0.8, 0.9 and 1 in turn, the landed reading kept, else the first sentence
    (the smallest share; review 2026-12-05), else the refusal. A share below the spec's or above 1, or one with a
    variation seed, is refused by name."""
    words = Words(spec())
    assert closed_loop.shares(words) == [0.7, 0.8, 0.9, 1.0]
    batch, _, _ = _batch(4.0, end_n=0.0)
    flights = list(range(7))
    batch = replay.subset(batch, [0] * 7)
    # 3, 4, 5 never land; 2 is refused below 1, 4 above 0.7, 5 at 0.7 only
    lands_at = {0: 0.7, 1: 0.8, 2: 1.0, 3: math.inf, 4: math.inf, 5: math.inf}   # 6 refused at every share
    calls = []

    def read_chunked(part, params, words_, *, chunk, device, share):
        calls.append((share, len(part.sentences)))
        ids = [part.indices[k] for k in range(len(part.sentences))]
        return [Refused("altitude and angle incompatible", "")
                if (ids[k] == 2 and share < 1.0) or (ids[k] == 4 and share > 0.7) or (ids[k] == 5 and share == 0.7) or ids[k] == 6 else
                ClosedLoopSentence(None, Withheld(**{**{f.name: None for f in fields(Withheld)},
                                                     "outcome": "landed" if share >= lands_at[ids[k]] else "timeout",
                                                     "ability_share": share}))
                for k in range(len(ids))]

    monkeypatch.setattr(closed_loop, "read_chunked", read_chunked)
    batch = replace(batch, indices=flights)
    out = closed_loop.read_labels(batch, _params(), words, chunk=8, device=CPU)
    assert isinstance(out.pop(), Refused)                                          # refused at every share
    assert [o.withheld.ability_share for o in out] == [0.7, 0.8, 1.0, 0.7, 0.7, 0.8]  # never landed: the first sentence
    assert [o.withheld.outcome for o in out] == ["landed", "landed", "landed", "timeout", "timeout", "timeout"]
    assert calls == [(0.7, 7), (0.8, 6), (0.9, 5), (1.0, 5)]
    real, inputs, real_words = _batch(4.0, end_n=0.0)
    params = replace(_params(), variation_floor=0.7)
    monkeypatch.undo()
    for bad in (0.6, 1.1):
        with pytest.raises(ValueError, match="share .* of the executor's ability"):
            closed_loop.read(real, inputs, params, real_words, device=CPU, share=bad)
    with pytest.raises(ValueError, match="share .* of the executor's ability"):
        closed_loop.read(real, inputs, params, real_words, device=CPU, share=0.8, variation_seed=3)
    # `read` at a share flies the weakest draw at it and the corrector predicts with it
    seen, corrector = [], closed_loop.Corrector
    monkeypatch.setattr(closed_loop, "Corrector", lambda *a, **kw: seen.append(kw) or corrector(*a, **kw))
    params = replace(params, normal_accel_max_mps2=1.524)
    (one,) = closed_loop.read(real, inputs, params, real_words, device=CPU, share=1.0)
    assert seen[-1]["ability_share"] == 1.0 and seen[-1]["normal_accel_max_mps2"] == pytest.approx(1.524)
    assert one.withheld.ability_share == 1.0
    assert words.spec.flyable_angles_deg(1.0) == (-words.spec.climb_angle_max_deg, words.spec.descent_angle_max_deg)
    odd = Words(spec(ability_share=0.75))
    assert closed_loop.shares(odd) == [0.75, 0.85, 0.95, 1.0]


@pytest.mark.parametrize("runner", ["executor_replay", "closed_loop_start_check"])
def test_a_readout_that_serves_a_choice_reads_train_or_select_only(runner, capsys):
    """A37, D85: the val days are read once, in the stage's validation readout; a readout runner refuses them."""
    import importlib

    from labeller.artefact import READ_SPLITS, SEALED_READINGS

    assert READ_SPLITS == ("train", "select") and SEALED_READINGS == ("val", "test")
    module = importlib.import_module(f"ts_transformer.experiments.{runner}")
    with pytest.raises(SystemExit) as exited:
        module.main(["--instructions", "i", "--executor", "e", "--split", "val", "--row-interval-s", "4",
                     "--out", "o"])
    assert exited.value.code == 2 and "invalid choice: 'val'" in capsys.readouterr().err


def test_the_changed_types_are_those_whose_airframe_entry_differs_since_the_commit(tmp_path, monkeypatch):
    """`instruction_closed_loop.changed_types`: a type added, removed or changed in either of `AIRFRAME_FILES` between
    a commit and the working tree; the files' other keys do not count."""
    import json as json_module
    import subprocess

    from ts_transformer.experiments import instruction_closed_loop as runner

    def write(index, speeds):
        (tmp_path / "simulation" / "aircraft").mkdir(parents=True, exist_ok=True)
        for name, types in zip(runner.AIRFRAME_FILES, (index, speeds)):
            (tmp_path / name).write_text(json_module.dumps({"generated": "now", "types": types}))

    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q")
    write({"LJ45": {"decision": "substitute"}, "C56X": {"decision": "own"}}, {"LJ45": {"malw_kg": 1}})
    git("add", "-A")
    git("-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", "a")
    monkeypatch.setattr(runner, "REPO_ROOT", tmp_path)
    assert runner.changed_types("HEAD") == frozenset()
    write({"LJ45": {"decision": "own"}, "C56X": {"decision": "own"}, "ASTR": {"decision": "own"}}, {"LJ45": {"malw_kg": 1}})
    assert runner.changed_types("HEAD") == {"LJ45", "ASTR"}
    write({"C56X": {"decision": "own"}}, {"LJ45": {"malw_kg": 2}})
    assert runner.changed_types("HEAD") == {"LJ45"}


def test_a_reused_artefact_whose_commit_has_no_airframe_files_is_refused_by_name(tmp_path, monkeypatch):
    """`instruction_closed_loop.changed_types`: a commit without `AIRFRAME_FILES` at their paths (an artefact made
    before the code moved to `simulation/`, 2026-11-11) is refused by name, never read as "no type changed"."""
    import subprocess

    from ts_transformer.experiments import instruction_closed_loop as runner

    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q")
    (tmp_path / "aircraft").mkdir()
    (tmp_path / "aircraft" / "performance_index.json").write_text('{"types": {}}')
    git("add", "-A")
    git("-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", "a")
    monkeypatch.setattr(runner, "REPO_ROOT", tmp_path)
    with pytest.raises(SystemExit, match="is neither reused nor added to"):
        runner.changed_types("HEAD")


def test_a_reading_differs_from_a_stored_one_by_its_executor_intervals_or_format():
    """`instruction_closed_loop.reading_differs`: a test artefact (C32) and ``--reuse`` are read as the stored reading
    was — the same format and executor parameters, at row intervals it read."""
    from executor.spec import params_sha256
    from ts_transformer.experiments.instruction_closed_loop import reading_differs
    from labeller.artefact import CLOSED_LOOP_SCHEMA

    stored = {"schema": CLOSED_LOOP_SCHEMA, "executor_params_sha256": params_sha256(_params()),
              "row_intervals_s": [2.0, 4.0, 8.0]}
    assert reading_differs(stored, _params(), [4.0]) is None
    assert reading_differs(stored, replace(_params(), timeout_factor=_params().timeout_factor + 1.0), [4.0])
    assert reading_differs(stored, _params(), [4.0, 16.0])
    assert reading_differs({**stored, "schema": "ts-instruction-closed-loop-v10"}, _params(), [4.0])


def test_an_air_referenced_batch_is_read_in_closed_loop_in_each_flight_s_wind_from_its_first_predicted_step():
    """W6: a batch gives the executor each flight's field and the UTC time of the row it is flown from (its own cycle
    0; the closed loop's: its first predicted step); a ground-referenced batch gives none, and a spec of the other
    frame refuses it by name. The same words flown in a calm and in a wind differ."""
    from traffic_scene.grid import parse_utc

    batch, inputs, words = _batch(4.0)
    assert batch.flight_winds() is None
    observed, first = batch.observed[0], batch.sentences[0].first_row
    calm = replace(batch, wind_fields=[uniform_wind(0.0, 0.0, observed.entry_time_utc)])
    entry = parse_utc(observed.entry_time_utc).timestamp()
    assert calm.flight_winds().start_utc_s[0] == entry + observed.time_s[first]
    row = closed_loop.first_predicted_rows(batch, words.spec.step_s)[0]
    assert calm.flight_winds([row]).start_utc_s[0] == entry + observed.time_s[row]
    air = replace(_params(), words_frame="air")
    with pytest.raises(ValueError, match="the flights take no wind"):
        closed_loop.read(calm, inputs, _params(), words, device=CPU)
    with pytest.raises(ValueError, match="every flight needs its wind field"):
        closed_loop.read(batch, inputs, air, words, device=CPU)
    blown = replace(batch, wind_fields=[uniform_wind(0.0, 10.0, observed.entry_time_utc)])
    air_words = Words(replace(words.spec, words_frame="air"))
    with pytest.raises(ValueError, match="ground-referenced flight is judged with no wind"):
        closed_loop.read(blown, inputs, air, words, device=CPU)   # an air executor flying ground words: judged by none
    (still,), (moved,) = (closed_loop.read(b, inputs, air, air_words, device=CPU) for b in (calm, blown))
    rows = min(len(still.rows.states), len(moved.rows.states))
    assert not np.array_equal(still.rows.states[:rows], moved.rows.states[:rows])



def test_the_closed_loop_reads_a_rows_terrain_bounds_in_the_wind_at_that_rows_time_and_state(monkeypatch):
    """Rule 15 under air words (on in v9 since 2026-12-06): the corrector's bounds at said row s read the flight's
    wind field at its own time s·Δ from the first predicted step (the speaking loop's clock), at the flown state of
    that row (height MSL, track, ground speed)."""
    from executor.in_wind import FlightWinds
    from labeller.artefact import STATE_COLUMNS

    batch, inputs, words = _batch(4.0)
    observed = batch.observed[0]
    blown = replace(batch, wind_fields=[uniform_wind(0.0, 10.0, observed.entry_time_utc)])
    air_words = Words(replace(words.spec, words_frame="air"))
    asked, motion = [], FlightWinds.air_motion

    def recorded(self, own_s, height_msl_m, track_deg, ground_speed_mps):
        asked.append((float(own_s[0]), float(height_msl_m[0]), float(track_deg[0]), float(ground_speed_mps[0])))
        return motion(self, own_s, height_msl_m, track_deg, ground_speed_mps)

    monkeypatch.setattr(FlightWinds, "air_motion", recorded)
    (flown,) = closed_loop.read(blown, inputs, replace(_params(), words_frame="air"), air_words, device=CPU)
    bounds_read = [a for a in asked if a[0] % batch.row_interval_s == 0.0]
    interval, every = batch.row_interval_s, int(round(batch.row_interval_s / words.spec.step_s))
    times = sorted({a[0] for a in bounds_read})
    assert times[:3] == [0.0, interval, 2 * interval]
    states = flown.rows.states
    for own_s, height, track, speed in bounds_read:
        row = (flown.rows.start + int(round(own_s / interval))) * every      # the states' rows from row 0
        assert height == pytest.approx(states[row, STATE_COLUMNS.index("height_m")], abs=1e-6)
        assert track == pytest.approx(states[row, STATE_COLUMNS.index("track_deg")], abs=1e-6)
        assert speed == pytest.approx(states[row, STATE_COLUMNS.index("ground_speed_mps")], abs=1e-6)
    assert len(bounds_read) > 5


def test_with_exact_positions_the_heading_aims_at_the_observed_path_point_ahead():
    """v10 (handover §3; the user 2026-12-04): with positions in the vocabulary the heading said before the final is the
    exact track — the observed word's value turned toward the observed path's point `LATERAL_LOOKAHEAD_M` ahead — as a
    class and its position; in the class in force it is the position alone."""
    words = Words(spec())
    corrector = plain_corrector(_grid([_first(words), {}, {}]), 0, 0, 1, words, [90.0])
    corrector.row(0, 0.0, 900.0, unmeasured=False, **STILL)
    said, positions, added = corrector.row(1, 50.0, 900.0, unmeasured=False, **STILL)  # 50 m right
    held = int(_first(words)[HEADING])
    assert said[HEADING] == UNCHANGED and added[HEADING]                        # the track is still in the class held
    assert words.band_value(HEADING, held, float(positions[HEADING])) == pytest.approx(
        words.band_value(HEADING, held, MIDDLE) - math.degrees(math.atan2(50.0, LATERAL_LOOKAHEAD_M)))


def test_under_step_targets_the_angle_is_the_line_to_the_observed_target():
    """STEP TARGETS (handover §2.3, the user 2026-12-04, 12-07): under an observed angle class the corrector says an
    angle word: the straight line from the FLOWN height to the observed step target one step on at the flown ground
    speed, turned from the flown path angle by at most what the executor's normal acceleration turns in the step,
    within the flyable angles (``ability_share`` of the steepest climb and descent). Where the observed words say the
    final line and the aim is read, the angle to the final's aim point, also within a step of the threshold;
    elsewhere (no aim read, past the threshold) the line to the observed target. The word said is that angle."""
    words = Words(spec(ability_share=1.0))
    first = {**_first(words, 900.0), ALTITUDE: words.angle_word(3.0)[0]}
    target = 900.0                                                     # `observed_level`
    steepest, climb_max = words.spec.descent_angle_max_deg, words.spec.climb_angle_max_deg

    def said(height_m, final_angle_row=None, aim_deg=math.nan, accel=0.0, path_deg=0.0, speed=70.0,
             before_m=math.nan, share=1.0):
        """The second row's angle, flown at ``height_m``, the labels at ``share``; the word said is that angle."""
        observed = _grid([first, {}, {}])
        corrector = plain_corrector(observed, 0, 0, 1, words, [90.0], None, final_angle_row, normal_accel_max_mps2=accel,
                                    ability_share=share)
        corrector.row(0, 0.0, 1100.0, unmeasured=False, **STILL)
        corrector.row(1, 0.0, height_m, unmeasured=False,
                      **{**STILL, "ground_speed_mps": speed, "path_angle_deg": path_deg, "aim": Aim(aim_deg, before_m)})
        angle = int(corrector.said[ALTITUDE])
        assert not words.is_level_class(angle)
        assert words.band_value(ALTITUDE, angle, float(corrector.said_at[ALTITUDE])) == pytest.approx(corrector.angle_deg)
        return corrector.angle_deg

    for height in (target + 5.0, target - 5.0):            # no lag: the straight line over one step, 70 m/s × 2 s
        assert said(height) == pytest.approx(math.degrees(math.atan2(height - target, 140.0)))
    assert said(target + 5.0, accel=1.524) == pytest.approx(math.degrees(math.atan2(5.0, 140.0)))   # within the turn
    turn = math.degrees(1.524 / 70.0) * 2.0                                # what the normal acceleration turns in 2 s
    assert said(target + 100.0, accel=1.524) == pytest.approx(turn)        # out of reach: the turn
    assert said(target + 100.0, path_deg=12.0, accel=1.524) == pytest.approx(steepest)   # the end wins
    assert said(target + 100.0, path_deg=12.0, accel=1.524, share=0.7) == pytest.approx(0.7 * steepest)
    assert said(target - 500.0, share=0.7) == pytest.approx(-0.7 * climb_max)          # the climb end, a share
    # on the final line with the aim read: the aim's angle, also within a step of the threshold
    assert said(905.0, 0, 3.4) == pytest.approx(3.4)
    assert said(20.24, 0, 3.0, before_m=100.0) == pytest.approx(3.0)
    # no aim read on the final line (none, or past the threshold), or off it: the line to the observed target
    assert said(905.0, 0) == said(905.0) == said(905.0, 0, before_m=math.inf)
    assert said(target + 5.0, aim_deg=3.0, before_m=100.0) == said(target + 5.0)


def test_an_angle_within_the_hold_of_the_one_in_force_says_nothing_unless_the_interval_drops_it():
    """THE HOLD (the user, 2026-12-07; handover §2.3): with 3.0° in force, a row whose line is 3.05° says nothing (the
    angle in force held); one at 3.15° (past `angle_hold_deg`, 0.1°) says the new angle; and 3.05° under a ceiling that
    leaves 3.0° outside the row's interval says a new angle, inside it."""
    from vocabulary.reach import angle_interval_deg

    words = Words(spec(ability_share=1.0))
    first = {**_first(words, 900.0), ALTITUDE: words.angle_word(3.0)[0]}
    target, seconds = 900.0, 2.0

    def flown(angle_deg):                                    # the height whose line to the target is ``angle_deg``
        return target + 140.0 * math.tan(math.radians(angle_deg))

    def second(angle_deg, ceiling=math.nan):
        """(the second row's altitude word, its position, the angle in force after it)."""
        corrector = plain_corrector(_grid([first, {}, {}]), 0, 0, 1, words, [90.0])
        corrector.row(0, 0.0, flown(3.0), unmeasured=False, **{**STILL, "path_angle_deg": 3.0})
        assert corrector.angle_deg == pytest.approx(3.0)
        said, positions, _ = corrector.row(1, 0.0, flown(angle_deg), unmeasured=False, **{
            **STILL, "path_angle_deg": 3.0, "altitude_bounds": lambda *_: (math.nan, ceiling)})
        return int(said[ALTITUDE]), float(positions[ALTITUDE]), corrector.angle_deg

    word, position, angle = second(3.05)
    assert word == UNCHANGED and math.isnan(position) and angle == pytest.approx(3.0)       # held
    word, position, angle = second(3.15)
    assert not math.isnan(position) and angle == pytest.approx(3.15)                        # past the hold
    # flying at 3°, a ceiling between 3.0°'s ramp end and 3.05°'s: the interval starts between 3.0° and 3.05°
    h = flown(3.05)
    ceiling = h - 140.0 * math.tan(math.radians(3.0125))
    lowest, steepest = angle_interval_deg(h, 70.0, 3.0, seconds, 0.0, words.spec.flyable_angles_deg(1.0),
                                          (math.nan, ceiling))
    assert 3.0 < lowest < 3.05 <= steepest
    word, position, angle = second(3.05, ceiling)
    assert not math.isnan(position) and angle == pytest.approx(3.05)                        # 3.0° dropped: said


def test_the_angle_is_clamped_into_the_angle_interval_of_the_masks_bounds():
    """THE MASKS (the user, 2026-12-06, 12-07): the masks' altitude bounds of the row are read under the runway and G
    in force after the row's runway word with the class in force before it, within the step's reach
    (`within_reach`); the angle said is clamped into the angle classes' interval of those bounds
    (`reach::angle_interval_deg`: the ramp and its stop point within them); where no angle is permitted the row says
    the level class of the height the angle's ramp reaches one step on, clamped into the bounds
    (`Corrector.levelled_off`)."""
    from vocabulary.masks.procedure import within_reach
    from vocabulary.reach import angle_interval_deg, ramp_height_m, reach_m

    words = Words(spec(ability_share=1.0))
    first = {**_first(words, 900.0), ALTITUDE: words.angle_word(3.0)[0]}
    target, angles = 900.0, words.spec.flyable_angles_deg(1.0)
    asked = []

    def said(height_m, floor=math.nan, ceiling=math.nan, accel=1.524, path_deg=0.0):
        corrector = plain_corrector(_grid([first, {}, {}]), 0, 0, 1, words, [90.0], normal_accel_max_mps2=accel)
        corrector.row(0, 0.0, 1100.0, unmeasured=False, **STILL)

        def bounds(runway, go_around, altitude, heading):
            asked.append((runway, go_around, altitude == corrector.grammar.altitude))
            return floor, ceiling
        corrector.row(1, 0.0, height_m, unmeasured=False,
                      **{**STILL, "altitude_bounds": bounds, "path_angle_deg": path_deg})
        kept = within_reach((floor, ceiling), reach_m(height_m, 70.0, path_deg, 2.0, accel, angles))
        interval = angle_interval_deg(height_m, 70.0, path_deg, 2.0, accel, angles, kept)
        value = words.band_value(ALTITUDE, int(corrector.said[ALTITUDE]), float(corrector.said_at[ALTITUDE]))
        return value, interval, corrector.levelled_off

    line = math.degrees(math.atan2(-5.0, 140.0))
    assert said(target - 5.0) == (pytest.approx(line), pytest.approx(said(target - 5.0)[1]), False)   # the line
    assert asked[-1] == (0, False, True)                                      # R, G after the row; the class before
    value, (lowest, steepest), levelled = said(target - 5.0, ceiling=target - 4.0)   # a ceiling 1 m above
    assert not levelled and lowest <= value <= steepest and value > line       # clamped: a shallower climb
    assert value == pytest.approx(lowest)
    value, (lowest, steepest), levelled = said(target + 5.0, floor=target + 4.9)     # a floor 0.1 m under
    assert not levelled and value == pytest.approx(steepest) and steepest < math.degrees(math.atan2(5.0, 140.0))
    # a floor out of reach is the reach's highest height (`within_reach`): the steepest climb the step turns to
    value, (lowest, steepest), levelled = said(target + 50.0, floor=target + 100.0)
    assert not levelled and value == pytest.approx(lowest) == pytest.approx(-math.degrees(1.524 / 70.0) * 2.0)
    # no angle permitted: descending at 6°, 5 m above a floor — every angle's stop point lies under it; the level class
    # of the height the clamped line's ramp reaches, clamped into the bounds within the reach
    value, (lowest, steepest), levelled = said(target + 5.0, floor=target, path_deg=6.0)
    assert levelled and not lowest <= steepest
    kept = within_reach((target, math.nan), reach_m(target + 5.0, 70.0, 6.0, 2.0, 1.524, angles))
    turned = 6.0 - math.degrees(1.524 / 70.0) * 2.0                        # the line, turned at most a·Δ/V
    reached = ramp_height_m(target + 5.0, 70.0, 6.0, max(turned, math.degrees(math.atan2(5.0, 140.0))), 2.0)
    assert value == pytest.approx(words.band_value(ALTITUDE, *words.level_word(max(reached, kept[0]))))


def test_a_level_target_is_clamped_into_the_bounds_alone_not_into_the_reach():
    """THE MASKS under a level class (the user, 2026-12-06): an observed level target 200 m below an aircraft flying
    level at 70 m/s, beyond what a 2 s step reaches, is said as it is (the executor captures it over as many steps as
    it takes); a floor still clamps it; a floor the step cannot reach is still the reach's highest height."""
    from vocabulary.reach import reach_m

    words = Words(spec(ability_share=1.0))
    first = _first(words, 900.0)                                       # a level class
    target = words.band_value(ALTITUDE, first[ALTITUDE], MIDDLE)

    def said(height_m, floor=math.nan):
        corrector = plain_corrector(_grid([first, {}, {}]), 0, 0, 1, words, [90.0], normal_accel_max_mps2=1.524)
        corrector.row(0, 0.0, height_m, unmeasured=False, **STILL)
        corrector.row(1, 0.0, height_m, unmeasured=False,
                      **{**STILL, "altitude_bounds": lambda runway, go_around, altitude, heading: (floor, math.nan)})
        assert words.is_level_class(int(corrector.said[ALTITUDE]))
        return words.band_value(ALTITUDE, int(corrector.said[ALTITUDE]), float(corrector.said_at[ALTITUDE]))

    lower, upper = reach_m(target + 200.0, 70.0, 0.0, 2.0, 1.524, words.spec.flyable_angles_deg(1.0))
    assert target < lower - 150.0                                              # far beyond the step's reach
    assert said(target + 200.0) == pytest.approx(target)                       # said as it is
    assert said(target + 200.0, floor=target + 30.0) == pytest.approx(target + 30.0)   # a floor clamps it
    assert said(target + 200.0, floor=target + 300.0) == pytest.approx(upper)  # an unreachable floor: the reach


def test_the_due_errors_read_a_level_class_alone_and_require_due_names_the_row(monkeypatch):
    """`due_errors_m` (STEP TARGETS): an angle class in force has no due error (it is flown as said); a level class
    in force is read against the flown height one row on, from the row where the flight reaches it; the last row has
    none. `require_due` refuses a sentence one of whose errors is beyond `DUE_ERROR_MAX_M`, naming the row."""
    from executor import corrector as corrector_module
    from executor.corrector import due_errors_m, require_due

    words = Words(spec())
    grid = np.full((4, len(COLUMNS)), UNCHANGED, dtype=np.int64)
    positions = np.full(grid.shape, np.nan)
    grid[0, :] = 0
    grid[0, ALTITUDE], positions[0, ALTITUDE] = words.angle_word(3.0)
    positions[0, [HEADING, SPEED]] = MIDDLE
    grid[2, ALTITUDE], positions[2, ALTITUDE] = words.level_word(900.0)
    errors = due_errors_m(grid, positions, np.array([1100.0, 1000.5, 999.0, 903.0]), np.zeros(4), words)
    assert errors == pytest.approx([math.nan, math.nan, 3.0], nan_ok=True)    # the angle rows: nothing due
    require_due(errors)
    monkeypatch.setattr(corrector_module, "DUE_ERROR_MAX_M", 2.0)
    with pytest.raises(Refused, match="said row 2: \\+3.00 m"):
        require_due(errors)


def test_a_level_targets_due_errors_start_where_the_flight_reaches_it():
    """`due_errors_m` under a level class (no due row: the executor captures the target, `laws.hpp` THE CAPTURE): NaN
    until the height one row on comes within `DUE_ERROR_MAX_M` of the target with its vertical rate within
    `level_off_rate_mps` (captured), every row after (an excursion counts); a new level position said starts again
    (NaN until captured); the last row has none."""
    from executor.corrector import DUE_ERROR_MAX_M, due_errors_m

    words = Words(spec())
    grid = np.full((6, len(COLUMNS)), UNCHANGED, dtype=np.int64)
    positions = np.full(grid.shape, np.nan)
    grid[0, :] = 0
    grid[0, ALTITUDE], positions[0, ALTITUDE] = words.level_word(1000.0)
    positions[0, [HEADING, SPEED]] = MIDDLE
    _, positions[4, ALTITUDE] = words.level_word(1000.0 + 0.5 * float(words.width[ALTITUDE][grid[0, ALTITUDE]]))
    other = words.band_value(ALTITUDE, int(grid[0, ALTITUDE]), float(positions[4, ALTITUDE]))
    flown = np.array([1100.0, 1030.0, 1004.0, 1030.0, 1015.0, other + 30.0, other])
    errors = due_errors_m(grid, positions, flown[:6], np.zeros(6), words)
    assert 30.0 > DUE_ERROR_MAX_M
    assert errors == pytest.approx([math.nan, 4.0, 30.0, 15.0, math.nan], nan_ok=True)


def test_a_level_is_due_only_once_captured_so_the_capture_s_undershoot_is_not_a_miss():
    """The user, 2026-12-07: the capture's undershoot (the flight through the level while its descent still slows,
    10–16 m below for a few seconds, as on the select days at 2 s) is not a due error: a level is due from the first
    row within `DUE_ERROR_MAX_M` with its vertical rate within `level_off_rate_mps`, every row after (a later excursion
    counts); the rows within the distance but still descending faster have none."""
    from executor.corrector import DUE_ERROR_MAX_M, due_errors_m, require_due

    words = Words(spec())
    grid = np.full((8, len(COLUMNS)), UNCHANGED, dtype=np.int64)
    positions = np.full(grid.shape, np.nan)
    grid[0, :] = 0
    grid[0, ALTITUDE], positions[0, ALTITUDE] = words.level_word(1000.0)
    positions[0, [HEADING, SPEED]] = MIDDLE
    target = words.band_value(ALTITUDE, int(grid[0, ALTITUDE]), float(positions[0, ALTITUDE]))
    below = np.array([60.0, 9.5, -14.2, -12.9, -6.5, -0.2, 2.9, 15.0])      # an undershoot, then a later excursion
    rates = np.array([-6.0, -4.0, -2.5, 1.5, 1.2, 0.6, 0.2, 0.0])          # settled from row 5 on
    assert words.spec.level_off_rate_mps == 1.0 and 15.0 > DUE_ERROR_MAX_M
    errors = due_errors_m(grid, positions, target + below, rates, words)
    assert errors == pytest.approx([math.nan] * 4 + [-0.2, 2.9, 15.0], nan_ok=True)
    with pytest.raises(Refused, match="said row 6: \\+15.00 m"):
        require_due(errors)
    require_due(due_errors_m(grid[:7], positions[:7], (target + below)[:7], rates[:7], words))     # no excursion


def test_the_height_reached_turns_the_path_angle_at_the_normal_acceleration():
    """`reached_height_m`: with no limit the said angle at once; with one the path angle turns at a / V, so a turn from
    level to a descent drops less than the straight line, and one longer than the step never reaches the said angle."""
    from vocabulary.reach import reached_height_m

    assert reached_height_m(1000.0, 70.0, 0.0, 3.0, 4.0, 0.0) == pytest.approx(1000.0 - 280.0 * math.tan(math.radians(3)))
    rate = math.degrees(1.524 / 70.0)                                        # deg/s
    by_steps, n = 1000.0, 40000
    for k in range(n):                                                       # the turn and the hold, integrated
        t = (k + 0.5) * 4.0 / n
        by_steps -= 70.0 * math.tan(math.radians(min(rate * t, 3.0))) * 4.0 / n
    assert 3.0 / rate < 4.0
    assert reached_height_m(1000.0, 70.0, 0.0, 3.0, 4.0, 1.524) == pytest.approx(by_steps, abs=1e-4)
    assert reached_height_m(1000.0, 70.0, -5.0, 10.0, 2.0, 1.524) > 1000.0  # still climbing after one 2 s step


def test_the_closed_loop_of_the_labels_flies_the_weakest_draw_at_the_labels_share(monkeypatch):
    """The user, 2026-12-05: the labels are flown by the weakest drawn executor (`variation.at_floor`: every varied
    value at the floor), so every drawn flight can fly them; an executor spec whose floor is not the vocabulary's
    `ability_share` is refused by name; a variation seed draws each flight from the spec, as before."""
    from executor.variation import at_floor

    batch, inputs, words = _batch(4.0, end_n=0.0)
    params = replace(_params(), normal_accel_max_mps2=1.524, bank_rate_deg_s=5.0, variation_floor=0.7)
    flown, predicted = [], []
    loop, corrector = closed_loop.Loop, closed_loop.Corrector
    monkeypatch.setattr(closed_loop, "Loop", lambda *args, **kw: flown.append((args[4], kw["variation"])) or loop(*args, **kw))
    monkeypatch.setattr(closed_loop, "Corrector",
                        lambda *args, **kw: predicted.append(kw["normal_accel_max_mps2"]) or corrector(*args, **kw))
    closed_loop.read(batch, inputs, params, words, device=CPU)
    assert flown[-1] == (at_floor(params), None) and flown[-1][0].bank_rate_deg_s == pytest.approx(0.7 * 5.0)
    assert flown[-1][0].normal_accel_max_mps2 == 1.524                 # a comfort limit: not varied (the user 2026-12-05)
    closed_loop.read(batch, inputs, params, words, device=CPU, variation_seed=3)
    assert flown[-1][0] == params and flown[-1][1].seed == 3
    assert predicted == [1.524] * 2                             # the corrector predicts the executor's own, seed or not
    with pytest.raises(ValueError, match="variation floor 1.0 flies labels of ability share 0.7"):
        closed_loop.read(batch, inputs, replace(params, variation_floor=1.0), words, device=CPU)


@pytest.mark.parametrize("interval_s", [2.0, 4.0, 8.0])
def test_under_step_targets_the_closed_loop_flies_the_final_descent_it_says(interval_s):
    """STEP TARGETS through `closed_loop.read` (the wiring the corrector's own tests pass by hand): the flown path angle
    reaches the corrector descending positive, the aim only on the final, the executor's normal acceleration — so the
    synthetic straight-in final is said as angle words near its 3° (the angle held within `angle_hold_deg`), flown down
    to the threshold and landed; the level downwind before it is held within 1 m once reached (`due_errors_m`; 0.73 /
    0.69 / 0.26 m at 2 / 4 / 8 s, 2026-12-07), and the angle rows have no due error."""
    from executor.corrector import due_errors_m

    batch, inputs, words = _batch(interval_s)
    params = replace(_params(), normal_accel_max_mps2=1.524)
    (sentence,) = closed_loop.read(batch, inputs, params, words, device=CPU)
    assert sentence.withheld.outcome == "landed"
    held, at = in_force(sentence.rows.grid), positions_in_force(sentence.rows.grid, sentence.rows.positions)
    values = np.array([words.band_value(ALTITUDE, int(c), float(p)) for c, p in zip(held[:, ALTITUDE], at[:, ALTITUDE])])
    level = held[:, ALTITUDE] >= ANGLE_CLASSES
    assert not level[-10:].any() and (np.abs(values[-10:] - 3.0) < 0.5).all()    # the final said as angles near 3°
    flown = sentence.rows.states[sentence.rows.on_interval][sentence.rows.start:]
    height = flown[:, 2] - batch.geometries[0].elevation_m
    errors = due_errors_m(sentence.rows.grid, sentence.rows.positions, height, flown[:, 5], words)
    assert np.isnan(errors[~level[:-1]]).all()
    assert level.any() and np.abs(errors[level[:-1]]).max() < 1.0, np.nanmax(np.abs(errors))


def test_the_closed_loop_refuses_a_flight_that_misses_a_target_at_its_due_row(monkeypatch):
    """`closed_loop.read` refuses by name a flight whose executor misses a level target it has reached by more than
    `vocabulary.words.DUE_ERROR_MAX_M` (`require_due`): with the bound 0.005 m the level downwind's hold misses it."""
    import executor.corrector as corrector_module

    batch, inputs, words = _batch(8.0)
    params = replace(_params(), normal_accel_max_mps2=1.524)
    monkeypatch.setattr(corrector_module, "DUE_ERROR_MAX_M", 0.005)
    (refused,) = closed_loop.read(batch, inputs, params, words, device=CPU)
    assert refused.reason == "closed loop: an altitude target missed at its due row"


