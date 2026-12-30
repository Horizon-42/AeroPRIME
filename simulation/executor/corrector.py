"""The corrections of the instruction labelling's closed-loop reading (the reading itself: `closed_loop`): the matched
point on the observed path (`ObservedPath`), the errors and tolerances, the corrector of a row (`Corrector`) and the
check of the due errors (`due_errors_m`). "The module docstring" below is `closed_loop`'s, which writes the rules out
(STEP TARGETS, ON THE FINAL).

POSITIONS (`vocabulary.positions`). The observed words are classes and positions; every value the corrections read or
say is the value a class says at its position (`Words.band_value`). A correction is an EXACT value said as the class
whose band holds it and its position there (`Words.word_of_value`): the heading the track toward a reference point
`LATERAL_LOOKAHEAD_M` ahead, the altitude the corrector's path angle (`Corrector._step_target`), the speed the observed
speed held within its bounds (`masks.speed.bounded_speed_value`). A row says a column's class where it differs from the
one in force, its position alone where only the position differs, and nothing where both are the ones in force.

ANGLE CLASSES (`Words`, THE TWO KINDS; the user, 2026-12-07). Outside the observed level runs the row says the
corrector's path angle as its angle class and position. It says no new angle while the angle is in the class in force,
differs from the one in force by less than `angle_hold_deg`, and the one in force is within the row's angles (THE
MASKS): the hold — the labeller's (`labeller.vertical`: a word where the class changes or the angle moves by the hold).

LEVEL CLASSES (the user, 2026-12-06). Where the observed altitude class in force is a level class (the labeller's level
run, `labeller.vertical`), the row says that level class at the observed target, clamped into the level classes'
heights (the masks' bounds: the executor captures a level target over as many steps as it takes, `laws.hpp` THE
CAPTURE); a row whose level class and position are those in force says nothing (the aircraft holds T) — unless the
bounds have moved off T, and the clamp says the moved target. Where no angle is permitted (no ramp keeps the stop point
within the masks' bounds), the row says the level class of the height its angle would reach instead
(`Corrector.levelled_off` marks these rows; the closed-loop sentence records them, `Withheld.levelled_off`).

THE MASKS. A label is a value the speaking loop's masks permit: it is clamped into its kind's interval (grammar rule 3,
`vocabulary.grammar.Reach`, as the prior's speaker reads them): the procedure masks' altitude bounds
(`masks.procedure.ProcedureMasks.bounds`, the rules of the closed loop's contract, `closed_loop.LABEL_CONTRACT`; an
unreachable floor or ceiling as `masks.procedure.within_reach` moves it) for a level, and for an angle the angles whose
ramp and stop point stay within them (`vocabulary.reach.angle_interval_deg`; the user, 2026-12-07). Before the clamp
(12-06, step targets), 6 % of the 2,298 smoke sentences at 2 s said a target outside them (0.6 % of the rows).
The bounds are read after the row's heading word, with the aircraft's track and, under an air-referenced vocabulary,
its airspeed and wind: the terrain floor (mask rules 15 and 16, in the contract since 2026-12-06, the user) is the
terrain ahead of that word, as the speaker reads it once the heading is drawn. (The 6 % above: before the terrain.)

THE PATH ANGLE said is flown by the executor's angle law (`executor.vertical`, the model of `vocabulary.reach`), so it
has no due error. A level target has no due row: the executor captures it, and `due_errors_m` reads it from the first
row the capture is done — the flight within `DUE_ERROR_MAX_M` of it and its vertical rate within
`VocabularySpec.level_off_rate_mps` (the user, 2026-12-07: read from the first row within the distance alone, the
capture's undershoot of 10–16 m, a few seconds long, refused 315 train sentences at 2 s, 20 at 4 s, none at 8 s).

Design: vocabulary.md §4.9 (D32, D34, D42, D44, D46, D50, D53, D58, D66, D83, D197, D199, D201, D203);
notes/two_tier4_offset_stage_b_handover.zh.md §2.3.
"""

from __future__ import annotations

import math
from typing import Callable, NamedTuple, Sequence

import numpy as np

from vocabulary.airport import AirportGeometry, published_glidepath_height_m, relative_to_runway
from vocabulary.grammar import InForce, Reach, Ungrammatical, apply
from vocabulary.interval import FinalLine, in_force, step_target_m, step_target_row
from vocabulary.masks.procedure import within_reach
from vocabulary.masks.speed import bounded_speed_value
from vocabulary.positions import SAME_POSITION, positions_in_force
from vocabulary.reach import angle_interval_deg, ramp_height_m, reach_m, step_angles_deg
from vocabulary.records import Refused
from vocabulary.words import (ALTITUDE, ANGLE_CLASSES, COLUMNS, DUE_ERROR_MAX_M, HEADING, RUNWAY, RUNWAY_GO_AROUND,
                              SPEED, UNCHANGED, Words, same_track, wrap180)


class Match(NamedTuple):
    """A flown position against the observed path (`ObservedPath.match`)."""

    lateral_m: float            # e_y, right of the observed track positive
    vertical_m: float           # e_h, the flown height minus the observed one
    row: float                  # the matched point's observed time, in the path's rows from its first
    along_m: float              # the matched point's distance along the path from its first row
    past_end: bool              # past the end of the path (e_h NaN)


#: A turn of the observed path at a vertex above this is a reversal (`ObservedPath._at_vertex`): there the two
#: normals nearly cancel and their sum gives no side, so the matched segment's line gives it. No aircraft turns this
#: much between two observed positions seconds apart; such a vertex is a fault of the observed track (repo
#: notes/open-items.md). A chosen value, not a measured one.
REVERSAL_TURN_DEG = 170.0


class ObservedPath:
    """An observed flight's path at the data's rows, and the forward search of the matched point (module docstring)."""

    def __init__(self, e_m: np.ndarray, n_m: np.ndarray, height_m: np.ndarray, first: int) -> None:
        e_m, n_m, height_m = (np.asarray(a, dtype=np.float64) for a in (e_m, n_m, height_m))
        # a row at the position of the one before is no segment: dropped (the matched segment counts the rows kept)
        moved = np.concatenate(([True], (np.diff(e_m) != 0.0) | (np.diff(n_m) != 0.0)))
        if moved.sum() < 2:
            raise ValueError("a path needs two positions")
        self.e, self.n, self.height = e_m[moved], n_m[moved], height_m[moved]
        # the observed times: a segment runs from the last row at its first point (when the observed aircraft left it)
        # to the first row at its second (when it arrived); past the path's end, its last row
        self.arrived = np.flatnonzero(moved)
        self.left = np.append(self.arrived[1:] - 1, len(e_m) - 1)
        #: the distance along the path at every row (a held position adds nothing)
        self.along_rows = np.concatenate(([0.0], np.cumsum(np.hypot(np.diff(e_m), np.diff(n_m)))))
        self.segment = min(int(moved[: first + 1].sum()) - 1, len(self.e) - 2)

    def _nearest(self, i: int, e_m: float, n_m: float) -> tuple[float, float]:
        """``(t, distance)``: the point of segment ``i`` nearest the position (``t`` along it, 0 to 1)."""
        de, dn = self.e[i + 1] - self.e[i], self.n[i + 1] - self.n[i]
        t = min(max(((e_m - self.e[i]) * de + (n_m - self.n[i]) * dn) / (de * de + dn * dn), 0.0), 1.0)
        return t, math.hypot(e_m - self.e[i] - t * de, n_m - self.n[i] - t * dn)

    def _across(self, i: int, e_m: float, n_m: float) -> float:
        """The signed distance of a position from segment ``i``'s line, right of the track positive."""
        de, dn = self.e[i + 1] - self.e[i], self.n[i + 1] - self.n[i]
        return ((e_m - self.e[i]) * dn - (n_m - self.n[i]) * de) / math.hypot(de, dn)

    def _at_vertex(self, vertex: int, matched: int, other: int, e_m: float, n_m: float, distance: float) -> float:
        """e_y where the matched segment's nearest point is ``vertex`` (between segments ``vertex`` − 1 and ``vertex``)
        and ``other`` is the segment on its far side: the smaller distance to the two, on the nearer one's side —
        the other segment's when its own nearest point is not the shared vertex; else the vertex is the nearest point of
        both (the outside of the turn) and the side is that of the sum of their normals, or the matched segment's where
        the path turns more than `REVERSAL_TURN_DEG` there (a reversal)."""
        t_other, d_other = self._nearest(other, e_m, n_m)
        if t_other != (1.0 if other < vertex else 0.0):          # the other's nearest point is not the shared vertex
            return math.copysign(d_other, self._across(other, e_m, n_m))
        units = []
        for k in (vertex - 1, vertex):
            de, dn = self.e[k + 1] - self.e[k], self.n[k + 1] - self.n[k]
            units.append((de / math.hypot(de, dn), dn / math.hypot(de, dn)))
        (e0, n0), (e1, n1) = units
        if math.degrees(math.acos(min(max(e0 * e1 + n0 * n1, -1.0), 1.0))) > REVERSAL_TURN_DEG:
            return math.copysign(distance, self._across(matched, e_m, n_m))
        normal_e, normal_n = 0.0 + n0 + n1, 0.0 - e0 - e1        # their normals' sum (right), from 0.0: a zero's sign kept
        return math.copysign(distance, (e_m - self.e[vertex]) * normal_e + (n_m - self.n[vertex]) * normal_n)

    def match(self, e_m: float, n_m: float, height_m: float) -> Match:
        """A flown position and height against the path (module docstring): the matched segment moves forward while the
        next one is no farther from the position, never back."""
        t, distance = self._nearest(self.segment, e_m, n_m)
        while self.segment + 2 < len(self.e):
            t_next, next_distance = self._nearest(self.segment + 1, e_m, n_m)
            if next_distance > distance:
                break
            self.segment, t, distance = self.segment + 1, t_next, next_distance
        i = self.segment
        de, dn = self.e[i + 1] - self.e[i], self.n[i + 1] - self.n[i]
        across = self._across(i, e_m, n_m)
        last = i == len(self.e) - 2 and t >= 1.0
        # the distance from the path's segments, on the side of the path the position is; at a vertex the two
        # segments around it (`_at_vertex`; the matched point stays where it is: it never moves back); past the end,
        # from the last segment's line
        if last:
            lateral = across
        elif t == 0.0 and i > 0:
            lateral = self._at_vertex(i, i, i - 1, e_m, n_m, distance)
        elif t == 1.0:                                           # a segment's end that is not the path's
            lateral = self._at_vertex(i + 1, i, i + 1, e_m, n_m, distance)
        else:
            lateral = math.copysign(distance, across)
        row = float(self.left[-1]) if last else float(self.left[i] + t * (self.arrived[i + 1] - self.left[i]))
        if last:                       # past the end: on along the last segment's line, no height (module docstring)
            t = ((e_m - self.e[i]) * de + (n_m - self.n[i]) * dn) / (de * de + dn * dn)
        along = float(self.along_rows[self.arrived[i]]) + t * math.hypot(de, dn)
        vertical = math.nan if last else height_m - float(self.height[i] + t * (self.height[i + 1] - self.height[i]))
        return Match(lateral, vertical, row, along, last)


def final_errors(state: np.ndarray, geometry: AirportGeometry, index: int) -> tuple[float, float]:
    """``(e_y, e_h)`` on the final of candidate ``index`` (module docstring, ON THE FINAL): the flown position's distance
    right of its extended centreline and the flown height above its published glidepath, m. ``state`` is a flown row
    (`STATE_COLUMNS`: position, MSL height, compass track)."""
    e_m, n_m, height_m, track_deg = (float(v) for v in state[:4])
    relative = relative_to_runway(e_m, n_m, track_deg, height_m, geometry.candidates[index])
    here = published_glidepath_height_m(geometry, index, np.array([float(relative.before_threshold_m)]))[0]
    return float(relative.right_of_course_m), float(relative.height_above_threshold_m - here)


#: How far ahead the lateral aim lies under positions, m (STEP TARGETS, `closed_loop` module docstring; the user,
#: 2026-12-04): at every row the heading said turns toward the reference point this far ahead — on the final the
#: centreline's (the threshold when nearer), before it the observed path's. A fixed 2.5° turn against a tolerance
#: (v29's class width) closed some 10 m per 4 s step and left flights that joined the final 200-280 m off the
#: centreline still off at the threshold.
LATERAL_LOOKAHEAD_M = 2000.0


class Aim(NamedTuple):
    """The aim on the final (`aim_point`); NaN everywhere where none is read (`NO_AIM`)."""

    angle_deg: float        # the path angle to the aim point, descending positive
    before_m: float         # the flown position's distance before the threshold, along the course


NO_AIM = Aim(math.nan, math.nan)
#: At or past the threshold on the final (`aim_point`): no aim angle; the lateral aim a whole lookahead ahead.
PAST_THRESHOLD = Aim(math.nan, math.inf)


def aim_point(state: np.ndarray, geometry: AirportGeometry, index: int) -> Aim:
    """`Aim`: the path angle, deg, descending positive, from the flown position ``state`` (a flown row,
    `STATE_COLUMNS`) to the aim point of candidate ``index`` — its published glidepath's point at the threshold (STEP
    TARGETS on the final, `closed_loop` module docstring; the user, 2026-12-04) — over the distance to the threshold,
    so an error is closed over the distance left, whatever the step; and that distance, which the lateral aim reads
    (`LATERAL_LOOKAHEAD_M`). At or past the threshold `PAST_THRESHOLD`: no aim point ahead (the angle toward the
    observed target) and the centreline aimed a whole lookahead ahead. Such rows occur (train, 2/4/8 s: 1, 2, 2 of 40,210
    flights of 12-05b): above the landing limit after the crossing (40–190 m past it, 15–17 m above it), and an
    overflight along the course at 2,500 m whose observed words say that runway's final."""
    e_m, n_m, height_m, track_deg = (float(v) for v in state[:4])
    relative = relative_to_runway(e_m, n_m, track_deg, height_m, geometry.candidates[index])
    before = float(relative.before_threshold_m)
    if before <= 0.0:
        return PAST_THRESHOLD
    aim = float(published_glidepath_height_m(geometry, index, np.array([0.0]))[0])
    return Aim(math.degrees(math.atan2(float(relative.height_above_threshold_m) - aim, before)), before)


def _clamped(value: float, lower: float, upper: float) -> float:
    """``value`` within [lower, upper] (NaN: no bound on that side)."""
    if value < lower:
        value = lower
    if value > upper:
        value = upper
    return value


def due_errors_m(grid: np.ndarray, positions: np.ndarray, height_m: np.ndarray, rate_mps: np.ndarray,
                 words: Words) -> np.ndarray:
    """``[N - 1]`` each row's due error: the flown height above E one row on, ``height_m[row + 1]`` (the flown heights
    at the rows), less the level in force after the row (its class at its position), where a level class is in force
    and the flight has captured its level at this row or an earlier one since the level was said — one row on, within
    `DUE_ERROR_MAX_M` of it and its vertical rate ``rate_mps[row + 1]`` (the flown vertical rates at the rows) within
    `VocabularySpec.level_off_rate_mps`: a level has no due row (the executor captures it, `laws.hpp` THE CAPTURE),
    and once captured it is held (the user, 2026-12-06; captured, not only near, the user 2026-12-07: module
    docstring); NaN elsewhere — an angle class is flown as said and has none. The last row has none (no row after
    it)."""
    held = in_force(grid)[:-1, ALTITUDE]
    held_at = positions_in_force(grid, positions)[:-1, ALTITUDE]
    targets = np.array([words.band_value(ALTITUDE, int(c), float(p)) for c, p in zip(held, held_at)])
    errors = np.asarray(height_m, dtype=np.float64)[1:] - targets
    settled = np.abs(np.asarray(rate_mps, dtype=np.float64)[1:]) <= words.spec.level_off_rate_mps
    level = held >= ANGLE_CLASSES
    out = np.full(len(errors), np.nan)
    reached = False
    for row in np.flatnonzero(level):
        if row == 0 or not level[row - 1] or held[row] != held[row - 1] or held_at[row] != held_at[row - 1]:
            reached = False                                     # a new level target
        reached = reached or (abs(errors[row]) <= DUE_ERROR_MAX_M and bool(settled[row]))
        if reached:
            out[row] = errors[row]
    return out


def require_due(errors_m: np.ndarray) -> None:
    """Refuse (`Refused`) a sentence one of whose altitude targets the flight missed at its due row by more than
    `DUE_ERROR_MAX_M` (NaN: a row with nothing due)."""
    missed = np.nan_to_num(np.abs(errors_m), nan=0.0)
    if missed.max(initial=0.0) > DUE_ERROR_MAX_M:
        row = int(np.argmax(missed))
        raise Refused("closed loop: an altitude target missed at its due row",
                      f"said row {row}: {float(errors_m[row]):+.2f} m, more than {DUE_ERROR_MAX_M:g} m")


def lateral_tolerance_m(words: Words, final: np.ndarray | bool) -> np.ndarray:
    """The lateral tolerance at each row (module docstring): Y_final on a final descent (``final``, the labeller's
    `Reading.final_rows`), Y elsewhere. The one definition the corrections and the row-interval readings read."""
    spec = words.spec
    return np.where(np.asarray(final, dtype=bool), spec.closed_loop_final_lateral_m, spec.closed_loop_lateral_m)


def vertical_tolerance_m(words: Words, final: np.ndarray | bool) -> np.ndarray:
    """The vertical tolerance at each row (module docstring): H_final on a final descent (``final``, the labeller's
    `Reading.final_rows`), H elsewhere. The one definition the corrections and the count of rows left outside
    (`ts_transformer.autopilot.closed_loop.outside_rows`) read."""
    spec = words.spec
    return np.where(np.asarray(final, dtype=bool), spec.closed_loop_final_vertical_m, spec.closed_loop_vertical_m)


def uncorrected_m(errors: np.ndarray, uncorrectable: np.ndarray) -> float:
    """The largest |error| on the rows where the closed-loop reading makes no correction (0 where there is none; a NaN
    error, past the end of the observed path, is no error)."""
    return float(np.nanmax(np.abs(errors[uncorrectable]), initial=0.0))


def observed_tracks(observed: np.ndarray, positions: np.ndarray, words: Words,
                    courses_deg: Sequence[float]) -> tuple[np.ndarray, ...]:
    """Each 2 s row of an open-loop reading (``observed``, from its row 0, and its ``positions``): its runway (its last
    runway word, the go-around aside), the row its heading word in force was said at (a class or a position alone), and
    the absolute track that word says — its class at its position under the course of the runway at its class's
    row."""
    rows = np.arange(len(observed))
    runway = observed[np.maximum.accumulate(np.where(observed[:, RUNWAY] >= 0, rows, 0)), RUNWAY]
    heading_row = np.maximum.accumulate(np.where((observed[:, HEADING] != UNCHANGED)
                                                 | ~np.isnan(positions[:, HEADING]), rows, 0))
    framed = np.maximum.accumulate(np.where(observed[:, HEADING] != UNCHANGED, rows, 0))
    placed = positions_in_force(observed, positions)[:, HEADING]
    track = np.asarray(courses_deg, dtype=np.float64)[runway[framed]] + np.array(
        [words.band_value(HEADING, int(c), float(p)) for c, p in zip(in_force(observed)[:, HEADING], placed)])
    return runway, heading_row, track


def largest_m(errors: np.ndarray) -> float:
    """The largest |error| of a sentence (a NaN error, past the end of the observed path, is no error)."""
    return float(np.nanmax(np.abs(errors), initial=0.0))


def last_words(rows: np.ndarray) -> np.ndarray:
    """Each column's last word in ``rows`` (``[n, 4]``; `UNCHANGED` where a column says none, or ``n`` is 0): what one
    said row says of the open-loop rows the matched point passed in it."""
    out = np.full(len(COLUMNS), UNCHANGED, dtype=np.int64)
    written = rows != UNCHANGED
    for column in np.flatnonzero(written.any(axis=0)):
        out[column] = rows[np.flatnonzero(written[:, column])[-1], column]
    return out


def last_positions(rows: np.ndarray) -> np.ndarray:
    """Each column's last position in ``rows`` (``[n, 4]`` positions; NaN where a column says none)."""
    out = np.full(len(COLUMNS), np.nan)
    written = ~np.isnan(rows)
    for column in np.flatnonzero(written.any(axis=0)):
        out[column] = rows[np.flatnonzero(written[:, column])[-1], column]
    return out


def _same(position: float, other: float) -> bool:
    """Two positions are one (both NaN: no position)."""
    return (math.isnan(position) and math.isnan(other)) or abs(position - other) <= SAME_POSITION


#: The masks' altitude bounds of a row (`ProcedureMasks.bounds` of one aircraft, its state taken on to the row):
#: ``(runway, go_around, altitude_in_force, heading_said) -> (floor, ceiling)``, metres above E, under the runway R and
#: G in force after the row's runway word, with the altitude class in force before the row (`UNCHANGED`: none) and the
#: row's heading word (`UNCHANGED`: none; rule 15's floor is the terrain ahead of it, as the speaker's once it has drawn
#: the heading). NaN: no bound.
AltitudeBounds = Callable[[int, bool, int, int], tuple[float, float]]


class Corrector:
    """One flight's words, row by row (module docstring): the open-loop reading's words on the 2 s rows (``observed``,
    from its row 0, and its ``positions`` and ``final_rows``, `Reading.final_rows`) from the sentence's first Δ row
    (``first_row``, a 2 s row), the first predicted step ``start`` 2 s rows after it and Δ = ``every`` 2 s rows; how far
    they have been said, the track the executor holds and the grammar's state of the said sentence; ``courses_deg`` the
    candidates' courses; ``ground_track_deg`` (exactly under an air-referenced vocabulary) the observed smoothed GROUND
    track on the 2 s rows from ``first_row``, which the lined-up check reads (`final_runway`; design
    `docs/wind_air_referenced_words.md` W6/W8: in a crosswind a lined-up aircraft's heading word is off the course by its
    drift); ``final_angle_row`` the row of the observed words from which they say the final line (`Reading
    .final_angle_row`; None: none); ``height_m``, ``distance_m`` and ``final_line`` the reading's height above E,
    distance flown and final straight-in line on its 2 s rows from its row 0 (`Reading`: the observed step target,
    `vocabulary.interval.step_target_m`); ``normal_accel_max_mps2`` the executor's largest normal acceleration (not varied,
    `variation.SCALED`; 0: none) and ``ability_share`` the share of the executor's flyable angles the labels use
    (`closed_loop.read`), which the step's angle and its reach read."""

    def __init__(self, observed: np.ndarray, positions: np.ndarray, final_rows: np.ndarray, first_row: int, start: int,
                 every: int, words: Words, courses_deg: Sequence[float], ground_track_deg: np.ndarray | None,
                 final_angle_row: int | None, height_m: np.ndarray, distance_m: np.ndarray,
                 final_line: FinalLine | None, *, normal_accel_max_mps2: float, ability_share: float) -> None:
        if (words.spec.words_frame == "air") != (ground_track_deg is not None):
            raise ValueError(f"{'an' if words.spec.words_frame == 'air' else 'a'} {words.spec.words_frame}-referenced corrector reads "
                             + ("the observed ground track" if ground_track_deg is None else "no ground track"))
        if len(final_rows) != len(observed):
            raise ValueError(f"{len(final_rows)} final rows for {len(observed)} observed rows")
        held = in_force(observed)
        runway, heading_row, track = observed_tracks(observed, positions, words, courses_deg)
        self.courses_deg = np.asarray(courses_deg, dtype=np.float64)
        self.observed, self.held, self.runway = observed[first_row:], held[first_row:], runway[first_row:]
        self.final = np.asarray(final_rows, dtype=bool)[first_row:]
        self.observed_positions = positions[first_row:]
        self.held_at = positions_in_force(observed, positions)[first_row:]
        self.heading_row, self.track = heading_row[first_row:], track[first_row:]
        #: the track the lined-up check reads: the observed heading word's under ground, the observed ground track's
        #: under air
        self.lined_up_track = self.track if ground_track_deg is None else np.asarray(ground_track_deg, dtype=np.float64)
        if len(self.lined_up_track) != len(self.track):
            raise ValueError(f"{len(self.lined_up_track)} ground track rows for {len(self.track)} observed rows")
        self.start, self.every, self.words = start, every, words
        self.first_row = first_row
        self.observed_height_m, self.observed_distance_m = (np.asarray(a, dtype=np.float64) for a in (height_m, distance_m))
        self.final_line = final_line
        self.normal_accel_max_mps2 = normal_accel_max_mps2
        self.ability_share = ability_share
        #: the row of the observed words from which the angle is the final line's, relative to ``first_row``
        self.final_angle_row = None if final_angle_row is None else final_angle_row - first_row
        self.next = start        # the first 2 s row not said yet
        self.rows_said = 0
        self.said: np.ndarray | None = None     # the said sentence's words in force (the heading column aside)
        self.said_at: np.ndarray | None = None  # and their positions
        self.heading_key: tuple | None = None    # the observed heading word and the aim last said
        self.heading_aim_deg: float | None = None  # the aimed track (`row`); None: the observed
        self.target_deg: float | None = None     # the absolute track the executor holds
        self.class_track: float | None = None    # the absolute track of the heading class in force (its own)
        self.grammar: InForce | None = None
        self.angle_deg = math.nan                # the row's path angle (`_step_target`), descending positive

    def row(self, matched_row: float, lateral_m: float, height_m: float, *, unmeasured: bool,
            speed_bounds_mps: tuple[float, float], ground_speed_mps: float, path_angle_deg: float,
            aim: Aim, altitude_bounds: AltitudeBounds) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The next said row's words, their positions (NaN where none is said) and which are corrections: the observed
        words not said before up to the row's step target row (`interval.step_target_row`) after the matched point's
        observed time ``matched_row`` (the first predicted step: after its own), with the corrections (module
        docstring, STEP TARGETS): the lateral error ``lateral_m`` (from the observed path, or on the final from the
        centreline), the flown height ``height_m`` above the airport elevation E, whether the lateral error has no
        reference (``unmeasured``: past the end of the observed path off the final), the speed bounds of the row
        (``speed_bounds_mps``: the window's lower edge, the floor's margin added by `masks.speed.bounded_speed_value`,
        and the ceiling, in the words' own speed, NaN where none binds; module docstring, THE SPEED BOUNDS), the flown
        ground speed and path angle (``ground_speed_mps``, ``path_angle_deg``, descending positive) and on the final the
        aim (``aim``, `aim_point`; `NO_AIM` where the errors are not read on a final), and the masks' altitude bounds
        of the row (``altitude_bounds``, module docstring THE MASKS). The grammar reads the row with the step's reach
        (`vocabulary.reach.reach_m`, the labels' share of the flyable angles); refused when it refuses the row."""
        first = self.said is None
        self.matched_row = float(self.start) if first else matched_row
        last = min(step_target_row(self.matched_row, self.every), len(self.observed) - 1)
        observed = last_words(self.observed[self.next: last + 1])
        observed_at = last_positions(self.observed_positions[self.next: last + 1])
        self.next = max(self.next, last + 1)
        self.observed_row = self.next - 1
        held = self.held[self.observed_row]
        wanted = held.astype(np.int64).copy()
        wanted_at = self.held_at[self.observed_row].copy()
        #: rows where the closed-loop reading makes no correction of each column (a row-interval reading): the first
        #: predicted step; laterally also past the end of the observed path off the final
        self.uncorrectable = np.array([first or unmeasured, first])
        #: whether the row says a level class where the target is level (module docstring, LEVEL CLASSES)
        self.levelled_off = False
        self.heading_aim_deg = None
        if not first:
            # at every row the heading turns toward the reference point `LATERAL_LOOKAHEAD_M` ahead, e_y right of the
            # reference turning left; on the final the course with the observed drift (heading word less ground track;
            # none under ground), the threshold when nearer; before it the observed word's track; past the end of the
            # observed path off the final, none
            if not math.isnan(aim.before_m):
                course = float(self.courses_deg[self.runway[self.observed_row]])
                drift = float(wrap180(self.track[self.observed_row] - self.lined_up_track[self.observed_row]))
                self.heading_aim_deg = course + drift - math.degrees(
                    math.atan2(lateral_m, min(LATERAL_LOOKAHEAD_M, aim.before_m)))
            elif not unmeasured:
                self.heading_aim_deg = float(self.track[self.observed_row]) - math.degrees(
                    math.atan2(lateral_m, LATERAL_LOOKAHEAD_M))
        seconds = self.every * self.words.spec.step_s
        angles = self.words.spec.flyable_angles_deg(self.ability_share)
        reach = reach_m(height_m, ground_speed_mps, path_angle_deg, seconds, self.normal_accel_max_mps2, angles)
        runway, go_around = self._runway_after(int(wanted[RUNWAY]))
        heading, heading_at = self._heading()            # before the altitude: rule 15's floor reads it
        bounds = within_reach(altitude_bounds(runway, go_around, UNCHANGED if first else self.grammar.altitude,
                                              heading), reach)
        # the values of both kinds: a MIRROR of `later_masks`' (compose.cpp): a level class the bounds, an angle class
        # the angles whose ramp and stop point stay within them
        heights = Reach(*bounds, *angle_interval_deg(height_m, ground_speed_mps, path_angle_deg, seconds,
                                                     self.normal_accel_max_mps2, angles, bounds))
        self._step_target(wanted, wanted_at, height_m, ground_speed_mps, path_angle_deg, seconds, angles,
                          NO_AIM if first else aim, heights)
        try:
            wanted[SPEED], wanted_at[SPEED] = bounded_speed_value(
                self.words.band_value(SPEED, int(wanted[SPEED]), float(wanted_at[SPEED])), *speed_bounds_mps,
                self.words)
        except ValueError as error:
            raise Refused("closed loop: speed outside its bounds", str(error)) from None
        if first:
            said, said_at = wanted.copy(), wanted_at.copy()
        else:
            same_class = wanted == self.said
            moved = np.array([not _same(a, b) for a, b in zip(wanted_at, self.said_at)])
            said = np.where(same_class, UNCHANGED, wanted)
            said_at = np.where(~same_class | moved, wanted_at, np.nan)
        said[HEADING], said_at[HEADING] = heading, heading_at
        said_at[RUNWAY] = np.nan
        k, self.rows_said = self.rows_said, self.rows_said + 1
        try:
            self.grammar = apply(self.grammar, said, self.words, len(self.courses_deg), float(said_at[ALTITUDE]),
                                 heights)
        except Ungrammatical as error:
            raise Refused(f"closed loop: {error.reason}", f"said row {k}: {error.detail}") from None
        self.said, self.said_at = wanted, wanted_at
        told = (said != UNCHANGED) | ~np.isnan(said_at)
        observed_told = (observed != UNCHANGED) | ~np.isnan(observed_at)
        as_observed = observed_told & np.where(said == UNCHANGED, observed == UNCHANGED, observed == said) & np.array(
            [_same(a, b) for a, b in zip(said_at, observed_at)])
        added = told & ~as_observed
        # a heading word is a correction unless it is the observed word said at its row (in the row's frame)
        added[HEADING] = told[HEADING] and (not observed_told[HEADING] or self.heading_aim_deg is not None)
        no_correction = np.zeros(len(COLUMNS), dtype=bool)
        return said.astype(np.int16), said_at, no_correction if first else added

    def _runway_after(self, word: int) -> tuple[int, bool]:
        """The runway in force R and G after the row's runway word ``word`` (the observed word in force): a candidate
        sets R and ends G; "go-around" keeps R and sets G (never at the first predicted step: `closed_loop.refusal`
        refuses such a flight before it is flown)."""
        if word != RUNWAY_GO_AROUND:
            return word, False
        return self.grammar.runway, True

    def _final_angle(self) -> bool:
        """Whether the observed words at the row say the final line (STEP TARGETS)."""
        return self.final_angle_row is not None and self.observed_row >= self.final_angle_row

    def _step_target(self, wanted: np.ndarray, wanted_at: np.ndarray, height_m: float, ground_speed_mps: float,
                     path_angle_deg: float, seconds: float, angles_deg: tuple[float, float], aim: Aim,
                     heights: Reach) -> None:
        """The altitude word a row says, written into ``wanted`` / ``wanted_at`` as a class and its position; the path
        angle in `angle_deg` (NaN under a level class). Under an observed level class the observed level, clamped into
        the level classes' heights. Otherwise the angle: where the observed words say the final line (`_final_angle`)
        and the aim is read, the angle to the final's aim point ``aim`` (`aim_point`); elsewhere (and at the first
        predicted step) the straight line from the flown height ``height_m`` to the observed step target one step on
        (`vocabulary.interval.step_target_m`). Either turns from the flown path angle ``path_angle_deg`` by at most what
        the executor's normal acceleration turns in the step (not varied; at 2 s the straight line turned the angle
        longer than the step in 17 % of the rows, chasing the observed height's noise), within ``angles_deg`` (the
        labels' share of the flyable angles; `vocabulary.reach.step_angles_deg`), then clamped into the angle classes'
        interval of ``heights`` (module docstring THE MASKS) and held where the hold allows (ANGLE CLASSES). Where no
        angle is permitted, the level class of the height the angle's ramp reaches one step on
        (`vocabulary.reach.ramp_height_m`), clamped into the level classes' heights (LEVEL CLASSES). A value outside
        its kind's classes is refused by name."""
        words = self.words
        self.angle_deg = math.nan
        if words.is_level_class(int(wanted[ALTITUDE])):
            self._said_level(wanted, wanted_at, words.band_value(ALTITUDE, int(wanted[ALTITUDE]),
                                                                 float(wanted_at[ALTITUDE])), heights)
            return
        if self._final_angle() and not math.isnan(aim.angle_deg):
            angle = aim.angle_deg
        else:
            target = step_target_m(self.observed_height_m, self.observed_distance_m, self.final_line,
                                   self.first_row + self.observed_row, 1)
            angle = math.degrees(math.atan2(height_m - target, ground_speed_mps * seconds))
        low, high = step_angles_deg(ground_speed_mps, path_angle_deg, seconds, self.normal_accel_max_mps2, angles_deg)
        angle = min(max(angle, low), high)
        if not heights.angle_lowest <= heights.angle_steepest:     # no angle permitted: +inf, -inf
            self.levelled_off = True
            self._said_level(wanted, wanted_at, ramp_height_m(height_m, ground_speed_mps, path_angle_deg, angle,
                                                              seconds), heights)
            return
        angle = _clamped(angle, heights.angle_lowest, heights.angle_steepest)
        try:
            index, position = words.angle_word(angle)
        except ValueError as error:
            raise Refused("closed loop: path angle outside the angle classes", str(error)) from None
        if self.said is not None and index == int(self.said[ALTITUDE]):     # the hold: in the class in force
            held = words.band_value(ALTITUDE, index, float(self.said_at[ALTITUDE]))
            if abs(angle - held) < words.spec.angle_hold_deg and heights.angle_lowest <= held <= heights.angle_steepest:
                wanted[ALTITUDE], wanted_at[ALTITUDE] = index, self.said_at[ALTITUDE]
                self.angle_deg = held
                return
        wanted[ALTITUDE], wanted_at[ALTITUDE] = index, position
        self.angle_deg = angle

    def _said_level(self, wanted: np.ndarray, wanted_at: np.ndarray, target: float, heights: Reach) -> None:
        """``target`` said with its level class, clamped into the level classes' heights (`_step_target`); a target
        outside the altitude levels is refused by name."""
        try:
            wanted[ALTITUDE], wanted_at[ALTITUDE] = self.words.level_word(_clamped(target, heights.lower, heights.upper))
        except ValueError as error:              # outside the levels: below the lowest, or above the top
            raise Refused("closed loop: step target outside the altitude levels", str(error)) from None

    def final_runway(self, matched_row: float) -> int | None:
        """The candidate whose centreline and glidepath the next row's errors are read from (module docstring, ON THE
        FINAL): the runway in force at the last observed row that row hears (as `row` finds it), while that row is on a
        final descent (`Reading.final_rows`) and the observed heading word in force says that runway's course (under
        air: the observed ground track is that course's class, `lined_up_track`). None: the errors from the observed
        path; also at the first predicted step, which reads no error."""
        if self.said is None:
            return None
        row = max(self.next, min(step_target_row(matched_row, self.every), len(self.observed) - 1) + 1) - 1
        runway = int(self.runway[row])
        final = bool(self.final[row])
        lined_up = self.words.heading_class(float(self.lined_up_track[row]), float(self.courses_deg[runway])) == 0
        return runway if final and lined_up else None

    def _heading(self) -> tuple[int, float]:
        """The row's heading word, class and position (module docstring): when the observed word in force or the aim
        changed, the aimed track (`row`, `LATERAL_LOOKAHEAD_M`; no aim: the observed word's track) as a class and
        position under the course of the runway in force at the row; said if its track is not the one the executor
        holds: its class where that differs from the class in force (under that course), else its position alone."""
        key = (int(self.heading_row[self.observed_row]), self.heading_aim_deg)
        if key == self.heading_key:
            return UNCHANGED, math.nan
        self.heading_key = key
        course = float(self.courses_deg[self.runway[self.observed_row]])
        wanted = (float(self.track[self.observed_row]) if self.heading_aim_deg is None else self.heading_aim_deg)
        word, position = self.words.word_of_value(HEADING, float(wrap180(wanted - course)))
        target = course + self.words.band_value(HEADING, word, position)
        if self.target_deg is not None and same_track(target, self.target_deg):
            return UNCHANGED, math.nan
        self.target_deg = target
        class_track = course + self.words.heading_relative_deg(word)
        if self.class_track is not None and same_track(class_track, self.class_track):
            return UNCHANGED, position
        self.class_track = class_track
        return word, position
