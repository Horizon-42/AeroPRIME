"""An instruction sequence (a sentence) read at the data's 2 s rows, put on a coarser grid of instruction steps Δ
apart (the Δ rows; the formal Δ is 4 s). This grid also serves the ablation of the instruction interval. One reading
gives every Δ; nothing is read again.

1. The Δ rows are the rows on UTC multiples of Δ, so the aircraft of a scene stay on one grid: the first is
   `first_interval_row`, then every Δ / step rows.
2. A Δ row says, for each column, the last word of the step rows up to its step target row (item 6) if it differs
   from the word in force: a go-around and the runway said again that go to one Δ row cancel. In the runway column the
   word in force is the column's last word, "go-around" included. The words keep their order, and the words of one
   step row stay in one Δ row. Words past the sentence's last Δ row's step target row are not said (the sentence ends
   there).
3. The first Δ row says the four words in force there (every word that goes to it); a sentence in a go-around at its
   first Δ row cannot say a runway there and is refused. The grammar (`vocabulary.grammar`) is checked again on the Δ
   rows (no reach: the words are observed).
4. A heading word is said in the frame where it is heard: the step rows' word says an absolute track (its
   class under the course of R at its row); the Δ row that says it gives the class nearest that track minus the course
   of the R in force at the Δ row (the same class when R did not change, or changed to a parallel runway). A Δ row says
   a heading word when a new heading word of the step rows goes to it and its track differs from the track the Δ rows
   have in force — also when its class is the class in force, said under another course (a class says a track only
   together with its course; the step rows say it too, `labeller.sentence`). A change of R alone says no heading word
   (the executor keeps its absolute track).

5. Positions (`vocabulary.positions`): a Δ row says each column's position in force where it says its class, and alone
   where the position in force moved under an unchanged class. A heading word's position goes with its track: the Δ
   row's class and position are those of the track it says (`Words.word_of_value`), and the row says the position
   alone when its class says the track of the Δ rows' class in force.

6. Step targets (notes/two_tier4_offset_handover.zh.md §3 item 5): each word of the step rows says the value at the next
   step, so a Δ row says the words in force one step before the next Δ row (`step_target_row`) — the values at the next
   Δ row — not the nearest. A level class is that word. An angle class (notes/two_tier4_offset_stage_b_handover.zh.md
   §2.3) is read again on the Δ grid: the path angle from the reading's height at the Δ row to its height at the next
   Δ row over the distance between them (`step_angle_deg`; past the end of the track the height on its final straight-in
   line, `step_target_m`), said as its angle class and position where it differs from the angle in force by
   `angle_hold_deg` or more (the hold, as the closed loop's corrector holds it), or where its class changes.

Δ must be a whole number of steps and divide the prior's 16 s observed history (Δ = 2, 4, 8 s; 6 s is refused); at
Δ = the step the sentence comes back unchanged.

Design: vocabulary.md §3.3, §4.8 (D11, D25, D45, D46, D48, D49, D51, D58).
"""

from __future__ import annotations

import math
from datetime import timedelta
from typing import NamedTuple, Sequence

import numpy as np

from traffic_scene.grid import first_interval_row, interval_rows, parse_utc
from vocabulary.positions import SAME_POSITION, check_positions, positions_in_force
from vocabulary.records import Refused
from vocabulary.sentence import check_grammar
from vocabulary.words import ALTITUDE, HEADING, RUNWAY, RUNWAY_GO_AROUND, UNCHANGED, Words, same_track, wrap180


def on_interval_rows(n_rows: int, every: int) -> np.ndarray:
    """[n_rows] bool: which of a sentence's step rows, from its first Δ row, are its Δ rows (every ``every``-th)."""
    return np.arange(n_rows) % every == 0


def step_target_row(row: float, every: int) -> int:
    """The step row whose words a Δ row at ``row`` (in step rows) says (module docstring item 6): one step before the
    next Δ row, whose values they say."""
    return int(math.ceil(row)) + every - 1


class FinalLine(NamedTuple):
    """A track's final straight-in line (`labeller.read.final_line`): its path angle, descending positive, and the
    height above E of its runway's threshold — the runway, which a target on the line never passes below."""

    angle_deg: float
    runway_m: float


def distance_at_m(distance_m: np.ndarray, row: int) -> float:
    """The distance flown to step row ``row``: the reading's, past its last row on at the last step's distance a row."""
    last = len(distance_m) - 1
    if row <= last:
        return float(distance_m[row])
    return float(distance_m[last]) + (row - last) * float(distance_m[last] - distance_m[last - 1])


def step_target_m(height_m: np.ndarray, distance_m: np.ndarray, final: FinalLine | None, row: int,
                  every: int) -> float:
    """The reading's height above E one Δ (``every`` step rows) after the step row ``row`` (module docstring item 6):
    ``height_m`` there; past the last row, on the final straight-in line ``final`` through the last row's height at
    the line's angle, never below the runway (a glidepath ends on the runway; the user, 2026-12-06), or with no final
    line (a track that ends level) the last step's slope continued."""
    last, at = len(height_m) - 1, row + every
    if at <= last:
        return float(height_m[at])
    beyond = distance_at_m(distance_m, at) - float(distance_m[last])
    if final is None:
        slope = float(height_m[last] - height_m[last - 1]) / float(distance_m[last] - distance_m[last - 1])
        return float(height_m[last]) + beyond * slope
    return max(float(height_m[last]) - beyond * math.tan(math.radians(final.angle_deg)), final.runway_m)


def step_angle_deg(height_m: np.ndarray, distance_m: np.ndarray, final: FinalLine | None, row: int,
                   every: int) -> float:
    """The path angle (descending positive) of the reading from its height at step row ``row`` to `step_target_m` one
    Δ on, over the distance between them (module docstring item 6)."""
    run = distance_at_m(distance_m, row + every) - distance_at_m(distance_m, row)
    return math.degrees(math.atan2(float(height_m[row]) - step_target_m(height_m, distance_m, final, row, every), run))


def later_utc(entry_time_utc: str, seconds: float) -> str:
    """The UTC time ``seconds`` after ``entry_time_utc``, in the artefact's form (whole seconds): a sentence's first row
    on a coarser grid starts there."""
    return (parse_utc(entry_time_utc) + timedelta(seconds=seconds)).strftime("%Y-%m-%dT%H:%M:%SZ")


def in_force(grid: np.ndarray) -> np.ndarray:
    """``[N, 4]``: each column's last word at or before each row (row 0 must say every column)."""
    if (grid[0] == UNCHANGED).any():
        raise ValueError("a sentence's row 0 says every column")
    written = grid != UNCHANGED
    last = np.maximum.accumulate(np.where(written, np.arange(len(grid))[:, None], 0), axis=0)
    return np.take_along_axis(grid, last, axis=0)


def on_utc_grid(grid: np.ndarray, positions: np.ndarray, entry_time_utc: str, interval_s: float, step_s: float,
                height_m: np.ndarray, distance_m: np.ndarray, final: FinalLine | None, words: Words,
                courses_deg: Sequence[float]) -> tuple[int, np.ndarray, np.ndarray]:
    """A labelled sentence on its UTC Δ grid (`first_interval_row` of its first row's UTC time, then `on_interval`): the
    2 s row of its first Δ row and its words and positions there. The replay and the labeller conformance read it
    alike."""
    first = first_interval_row(entry_time_utc, interval_s, step_s)
    return first, *on_interval(grid, positions, first, interval_s, step_s, height_m, distance_m, final, words,
                               courses_deg)


def on_interval(grid: np.ndarray, positions: np.ndarray, first_row: int, interval_s: float, step_s: float,
                height_m: np.ndarray, distance_m: np.ndarray, final: FinalLine | None, words: Words,
                courses_deg: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    """``grid`` and its ``positions`` (a sentence on its ``step_s`` rows) on the Δ rows ``first_row``, ``first_row + Δ /
    step_s``, …: one row each (module docstring); ``height_m`` and ``distance_m`` the reading's height above E and
    distance flown at each ``step_s`` row, ``final`` its final straight-in line (None: the track ends on none;
    `labeller.read.Reading`), which the last Δ row's target reads; ``courses_deg`` the candidates'
    courses."""
    every = interval_rows(interval_s, step_s)
    rows = np.arange(first_row, len(grid), every)
    if len(rows) == 0:
        raise Refused("too short", f"no row on the {interval_s:g} s grid")
    grid = np.asarray(grid)
    # item 2: Δ row k takes the step rows up to `last[k]`; item 6
    last = np.minimum([step_target_row(row, every) for row in rows], len(grid) - 1)
    force, placed = in_force(grid), positions_in_force(grid, positions)
    held, held_at = force[last], placed[last].copy()
    # item 6: an angle class read again on the Δ grid
    for k, row in enumerate(rows):
        if words.is_level_class(int(held[k, ALTITUDE])):
            continue
        angle = step_angle_deg(np.asarray(height_m), np.asarray(distance_m), final, int(row), every)
        try:
            held[k, ALTITUDE], held_at[k, ALTITUDE] = words.angle_word(angle)
        except ValueError as error:
            raise Refused("altitude angle out of range", f"row {int(row)} on the {interval_s:g} s grid: {error}") \
                from None
    if held[0, RUNWAY] == RUNWAY_GO_AROUND:
        raise Refused("go-around at the first row", f"row {first_row} on the {interval_s:g} s grid")
    changed = np.vstack([np.ones((1, held.shape[1]), dtype=bool), held[1:] != held[:-1]])
    out = np.where(changed, held, UNCHANGED).astype(np.int16)
    # item 5: a position where its class is said, or alone where it moved under the class
    moved = np.vstack([np.zeros((1, held.shape[1]), dtype=bool),
                       np.abs(held_at[1:] - held_at[:-1]) > SAME_POSITION])
    out_at = np.where(changed | moved, held_at, np.nan)
    # item 6: under an unchanged angle class a new angle only where it differs from the one in force by the hold
    spoken = math.nan
    for k in range(len(rows)):
        index = int(held[k, ALTITUDE])
        if words.is_level_class(index):
            continue
        angle = words.band_value(ALTITUDE, index, float(held_at[k, ALTITUDE]))
        if changed[k, ALTITUDE] or not abs(angle - spoken) < words.spec.angle_hold_deg:
            out_at[k, ALTITUDE], spoken = held_at[k, ALTITUDE], angle
        else:
            out_at[k, ALTITUDE] = np.nan
    out_at[:, RUNWAY] = np.nan
    # item 4: each step row's heading word in force as an absolute track (said under the course of R at its class's
    # row, at its position in force), and the Δ rows' heading words in the frame of the R in force where they are heard
    steps = np.arange(len(grid))
    runway = grid[np.maximum.accumulate(np.where(grid[:, RUNWAY] >= 0, steps, 0)), RUNWAY]
    said = np.maximum.accumulate(np.where((grid[:, HEADING] != UNCHANGED) | ~np.isnan(positions[:, HEADING]), steps, 0))
    framed = np.maximum.accumulate(np.where(grid[:, HEADING] != UNCHANGED, steps, 0))
    out[:, HEADING] = UNCHANGED
    out_at[:, HEADING] = np.nan
    track = source = class_track = None
    for position, step in enumerate(last):
        if said[step] == source:
            continue
        source = said[step]
        wanted = courses_deg[runway[framed[step]]] + words.band_value(HEADING, int(force[step, HEADING]),
                                                                     float(placed[step, HEADING]))
        if track is None or not same_track(wanted, track):
            course = courses_deg[runway[step]]
            index, at = words.word_of_value(HEADING, float(wrap180(wanted - course)))
            if class_track is None or not same_track(course + words.heading_relative_deg(index), class_track):
                out[position, HEADING] = index
                class_track = course + words.heading_relative_deg(index)
            out_at[position, HEADING] = at
            track = course + words.band_value(HEADING, index, at)
    check_grammar(out, out_at, words, len(courses_deg))
    check_positions(out, out_at)
    return out, out_at

