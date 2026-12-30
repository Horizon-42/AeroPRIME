"""The positions of the words in their classes' bands and the decoy runway (v10; design
notes/two_tier4_offset_handover.zh.md §3, §3b): `vocabulary.words` THE BANDS, `vocabulary.positions`, `labeller.decoy`."""

from __future__ import annotations

import re

import numpy as np
import pytest

from labeller import decoy as decoy_module
from labeller import read as read_module
from labeller.read import read_flight
from vocabulary.positions import POSITION_REFUSAL, check_positions, positions_in_force
from vocabulary.records import Refused
from vocabulary.words import ALTITUDE, HEADING, RUNWAY, SPEED, UNCHANGED, Words
from ts_transformer.tests.support import (
    fly_legs, instruction_airport, instruction_flight, instruction_spec as spec, middle_positions, parallel_airport,
)

#: A downwind, a base and a final (as `test_instruction_air`'s): turns, a deceleration and a descent.
DOWNWIND_BASE_FINAL = [(60, 0.0, 100.0, 0.0), (15, -6.0, 100.0, 0.0), (20, 0.0, 90.0, 0.0), (15, -6.0, 85.0, 0.0),
                       (60, 0.0, 75.0, -3.5)]


def _flight():
    return instruction_flight(*fly_legs(DOWNWIND_BASE_FINAL, 270.0, 1110.0, -400.0, 0.0))


def test_a_value_in_a_band_is_said_back_exactly_and_a_heading_band_wraps_at_180():
    """A band's value at the position of a value inside it is that value; a value beyond the band reads at its edge; a
    heading band across ±180° compares the short way round."""
    words = Words(spec())
    speed = words.speed_index(72.0)
    assert words.band_value(SPEED, speed, words.band_position(SPEED, speed, 71.3)) == pytest.approx(71.3)
    assert words.band_position(SPEED, speed, 500.0) == 1.0 and words.band_position(SPEED, speed, 0.0) == 0.0
    back = words.heading_index(180.0)
    for value in (-179.0, 179.0):
        assert words.band_value(HEADING, back, words.band_position(HEADING, back, value)) == pytest.approx(value, abs=1e-9) \
            or words.band_value(HEADING, back, words.band_position(HEADING, back, value)) == pytest.approx(value - 360.0 * np.sign(value))


def _sentence(words):
    grid = np.full((3, 4), UNCHANGED, dtype=np.int64)
    grid[0] = [0, words.heading_index(0.0), words.altitude_index(600.0), words.speed_index(75.0)]
    return grid, middle_positions(grid, words)


@pytest.mark.parametrize("change, reason", [
    (lambda g, p, w: p.__setitem__((0, RUNWAY), 0.5), "a position in the runway column"),
    (lambda g, p, w: p.__setitem__((0, SPEED), np.nan), "a class said without its position: speed at row 0"),
    (lambda g, p, w: p.__setitem__((1, SPEED), 1.5), "a position outside [0, 1]"),
    (lambda g, p, w: (g.__setitem__((1, ALTITUDE), 3), p.__setitem__((1, ALTITUDE), np.nan)),
     "a class said without its position: altitude at row 1"),
    (lambda g, p, w: (g.__setitem__((0, SPEED), UNCHANGED)), "a position alone at the first row"),
])
def test_positions_that_break_a_rule_are_refused_by_name(change, reason):
    words = Words(spec())
    grid, positions = _sentence(words)
    check_positions(grid, positions)
    change(grid, positions, words)
    with pytest.raises(Refused, match=re.escape(reason)) as refused:
        check_positions(grid, positions)
    assert refused.value.reason == POSITION_REFUSAL


def test_a_position_alone_moves_the_value_in_force():
    """A position said alone keeps the class in force and moves its position, until a class is said again."""
    words = Words(spec())
    grid, positions = _sentence(words)
    positions[1, SPEED] = 0.9
    check_positions(grid, positions)
    grid[2, SPEED] = words.speed_index(70.0)
    positions[2, SPEED] = 0.2
    held = positions_in_force(grid, positions)
    assert held[0, SPEED] == positions[0, SPEED] and held[1, SPEED] == 0.9 and held[2, SPEED] == 0.2


def test_a_labelled_heading_word_says_its_measured_track_and_its_sentence_keeps_the_rules():
    """Each heading word kept says the track it was read for (its class at its position), and the sentence passes the
    position rules."""
    one = spec()
    words = Words(one)
    reading = read_flight(_flight(), instruction_airport(), one, words)
    check_positions(reading.words, reading.positions)
    held = positions_in_force(reading.words, reading.positions)
    for item in (i for i in reading.instructions if i.column == HEADING):
        said = words.band_value(HEADING, int(reading.words[item.row, HEADING]
                                             if reading.words[item.row, HEADING] != UNCHANGED else item.value),
                                float(held[item.row, HEADING]))
        assert (90.0 + said) % 360.0 == pytest.approx(float(item.info["target_deg"]) % 360.0, abs=1e-6)


def test_a_decoy_is_placed_by_the_flight_key_alone_and_every_other_flight_is_counted_by_its_reason():
    """`place`: the same flight draws the same decoy every time, its switch row inside [earliest, cutoff − margin];
    a go-around, no runway in use, no window and a draw at or above the share say why none is added."""
    one = spec(decoy_share=1.0)
    first = decoy_module.earliest_switch_row(one.step_s)
    cutoff = first + one.rows_exact(one.decoy_margin_s) + 40
    decoy, why = decoy_module.place("KXXX:A_09_abc_1", (1, 2), False, cutoff, one)
    assert why == decoy_module.ADDED and decoy == decoy_module.place("KXXX:A_09_abc_1", (1, 2), False, cutoff, one)[0]
    assert decoy.runway in (1, 2) and first <= decoy.row <= cutoff - one.rows_exact(one.decoy_margin_s)
    assert decoy_module.place("KXXX:A_09_abc_1", (1,), True, cutoff, one) == (None, decoy_module.GO_AROUND)
    assert decoy_module.place("KXXX:A_09_abc_1", (), False, cutoff, one) == (None, decoy_module.NO_RUNWAY_IN_USE)
    assert decoy_module.place("KXXX:A_09_abc_1", (1,), False, first, one) == (None, decoy_module.NO_WINDOW)
    assert decoy_module.place("KXXX:A_09_abc_1", (1,), False, cutoff, spec(decoy_share=1e-9)) == (
        None, decoy_module.NOT_DRAWN)
    takes = [decoy_module.drawn(f"KXXX:F{k}")[0] < 0.4 for k in range(2000)]
    assert 0.37 < np.mean(takes) < 0.43                               # the draw is even over flight keys


def test_a_decoy_flight_is_told_the_decoy_then_switched_to_its_own_runway_and_flies_the_same_words_otherwise(
        monkeypatch):
    """A flight with a decoy says the decoy at row 0 and its own runway once, at the switch row; its other columns are
    the plain reading's; with no runway in use the sentence is the plain one and the reason is recorded."""
    monkeypatch.setattr(read_module, "first_inside", lambda geometry, runway, e_m, n_m: None)
    geometry, one = parallel_airport(), spec(decoy_share=1.0)
    flight = _flight()
    plain = read_flight(flight, geometry, one, decoys=())
    assert plain.checks["decoy"] == {"reason": decoy_module.NO_RUNWAY_IN_USE}
    told = read_flight(flight, geometry, one, decoys=(1,))
    record = told.checks["decoy"]
    assert record["reason"] == decoy_module.ADDED and record["runway"] == 1
    runway = told.words[:, RUNWAY]
    assert runway[0] == 1 and np.flatnonzero(runway != UNCHANGED).tolist() == [0, record["row"]]
    assert runway[record["row"]] == plain.words[0, RUNWAY] == 0
    for column in (ALTITUDE, SPEED):
        np.testing.assert_array_equal(told.words[:, column], plain.words[:, column])
    with pytest.raises(ValueError, match="reads each flight's runways in use"):
        read_flight(flight, geometry, one)


def test_the_readout_counts_positions_by_part_of_the_band_and_reads_centres_exactly():
    """`instruction_closed_loop.positions_said`: a centre of one of 10 parts reads as itself (0.95 in the outer
    tenth), the quartiles are read from the parts, the runway column is not shown."""
    from ts_transformer.experiments.instruction_closed_loop import position_histogram, positions_said

    positions = np.full((4, 4), np.nan)
    positions[:, SPEED] = [0.05, 0.35, 0.55, 0.95]
    positions[0, HEADING] = 0.5
    said = positions_said(position_histogram([positions[:2], positions[2:]]))
    assert said["speed"] == {"n": 4, "share_near_0": 0.25, "share_near_1": 0.25, "q25": 0.05, "q50": 0.35,
                             "q75": 0.55}
    assert said["heading"]["n"] == 1 and said["altitude"] == {"n": 0} and "runway" not in said


def test_the_runways_in_use_are_other_arrivals_of_the_same_operating_day_within_the_window():
    """`decoy_roster.Roster.in_use` (`labeller.decoy` item 2): another arrival's runway within the window counts; the
    own runway, a runway more than 90° off, one that is no candidate, one outside the window and one of another
    operating day (a sealed test day is no context, C32) do not; the flight itself is not another arrival."""
    from types import SimpleNamespace

    from labeller.decoy_roster import Roster

    candidates = [SimpleNamespace(ident=i, course_deg=c) for i, c in (("09", 90.0), ("09L", 90.0), ("09R", 90.0),
                                                                      ("09C", 90.0), ("13", 130.0), ("27", 270.0))]
    geometry = SimpleNamespace(candidates=candidates)
    flight = {"dataset_id": "KXXX:A_09_abc_1", "runway": "09", "landing_time_utc": "2026-07-01T08:50:00Z"}
    records = [("A_09_abc_1", "09L", "08:50:00"),       # the flight itself (as if on another runway): not counted
               ("B", "09", "08:40:00"),                 # the own runway
               ("C", "13", "08:41:00"),                 # 40° off: counted
               ("D", "27", "08:42:00"),                 # the other direction
               ("E", "XX", "08:43:00"),                 # no candidate
               ("F", "09C", "08:10:00"),                # 40 min before: outside the window
               ("G", "09R", "09:10:00"),                # the next operating day (09Z)
               ("H", "09L", "09:19:00")]                # also the next operating day
    roster = Roster.of([{"flight_key": k, "runway": r, "landing_time_utc": f"2026-07-01T{t}Z"} for k, r, t in records])
    one = spec(decoy_share=0.4)
    assert roster.in_use(flight, geometry, one) == [4]
    later = {**flight, "landing_time_utc": "2026-07-01T09:05:00Z"}
    assert roster.in_use(later, geometry, one) == [1, 2]


def test_a_bounded_speed_follows_the_data_off_the_final_and_the_window_on_it():
    """`bounded_speed_value`: the class is the masks' (`bounded_speed_word`). Off the final (no ceiling) the position is
    the value's in that class's band, at its nearer edge where the class was moved, kept at or above the floor plus its
    margin (rule 107's part; the user 2026-12-07). On the final (a ceiling) the middle of the window is said, whatever
    the value (the user 2026-12-04)."""
    from vocabulary.masks.speed import SPEED_FLOOR_MARGIN_MPS, bounded_speed_value

    words = Words(spec(speed_step_mps=5.0))
    floor = 63.8 - SPEED_FLOOR_MARGIN_MPS                        # the lowest speed said on the final: 63.8 m/s
    index, position = bounded_speed_value(58.0, floor, np.nan, words)        # moved up a class, then to the margin
    assert index == words.speed_index(65.0) and words.band_value(SPEED, index, position) == pytest.approx(63.8)
    index, position = bounded_speed_value(63.0, floor, np.nan, words)        # in the class, below the margin
    assert index == words.speed_index(65.0) and words.band_value(SPEED, index, position) == pytest.approx(63.8)
    middle = (floor + 74.1) / 2                                  # 68.45 m/s
    for value in (58.0, 80.0, 68.0):                             # the data does not matter on the final
        index, position = bounded_speed_value(value, floor, 74.1, words)
        assert words.band_value(SPEED, index, position) == pytest.approx(middle)
    index, position = bounded_speed_value(68.3, floor, np.nan, words)    # off the final: the data's
    assert words.band_value(SPEED, index, position) == pytest.approx(68.3)
    with pytest.raises(ValueError, match="has a floor"):
        bounded_speed_value(70.0, np.nan, 74.1, words)


def test_a_sentence_s_words_say_to_the_judge_the_values_the_labelled_words_say():
    """The judge reads a stored sentence's words (`replay.instructions_of`: a class and its position, no measured
    value); each says the value the labelled word it came from says (`checks.word_value`)."""
    from ts_transformer.autopilot.replay import instructions_of
    from vocabulary.checks import word_value

    geometry = instruction_airport()
    one = spec()
    words = Words(one)
    reading = read_flight(_flight(), geometry, one, words)
    stored = {(i.row, i.column): word_value(i, words)
              for i in instructions_of(reading.words, reading.positions, geometry, words) if i.column in (ALTITUDE, SPEED)}
    labelled = {(i.row, i.column): word_value(i, words) for i in reading.instructions if i.column in (ALTITUDE, SPEED)}
    assert labelled and all(stored[key] == pytest.approx(value) for key, value in labelled.items())


# ---- when a word is said under positions: step by step, where the class or the position changes (handover §3 item 5)

def test_a_step_says_a_word_where_its_class_or_its_position_changes():
    """`steps.step_words`: each row's value as a class and the position it says; a row says a word where either differs
    from the word in force — at every new value — or where its frame changes; a value outside the classes is refused by
    the reason given."""
    from labeller.steps import step_words

    words = Words(spec())
    values = np.array([70.0, 70.0, 70.2, 70.4, 70.6, 71.0])
    assert [row for row, *_ in step_words(values, SPEED, words, "no")] == [0, 2, 3, 4, 5]
    assert [row for row, *_ in step_words(np.zeros(4), HEADING, words, "no", [0.0, 0.0, 90.0, 90.0])] == [0, 2]
    with pytest.raises(Refused, match="speed target out of range"):
        step_words(np.array([70.0, 500.0]), SPEED, words, "speed target out of range")


def test_a_speed_word_is_said_at_each_new_position_of_the_fitted_speed():
    """`speed.read_speed`: a change of speed says a word at each step whose fitted speed changes (its position alone
    inside the class in force, a class where it enters another band); no new class in a hold."""
    from labeller.speed import read_speed

    one = spec()
    words = Words(one)
    speed = np.concatenate([np.full(30, 101.2), 101.2 - np.arange(1, 21), np.full(30, 81.2)])
    said = read_speed(np.arange(len(speed)) * one.step_s, speed, one, words)
    assert said[0].row == 0 and said[0].measured == pytest.approx(101.2, abs=0.5)
    assert not [item for item in said if (0 < item.row < 28 or item.row > 52) and item.kind != "position"]
    assert all(item.value == words.word_of_value(SPEED, item.measured)[0] for item in said)
    assert said[-1].measured == pytest.approx(81.2, abs=0.5) and {item.kind for item in said[1:]} == {"step", "position"}


def test_a_flat_piece_is_a_descent_s_direction_not_a_climb():
    """The direction of a piece (`VerticalPiece.descending`): down unless it climbs by more than `level_angle_deg` (a
    flat piece is not a climb: 12-05d refused 439 train flights labelled by v29 as "climbing at the end")."""
    from labeller.vertical import MOVE, VerticalPiece

    one = spec()
    assert one.level_angle_deg == 0.5
    for angle, down in ((0.2, True), (-0.4, True), (-0.6, False), (3.0, True)):
        assert VerticalPiece(0, 5, MOVE, angle_deg=angle).descending(one) == down
