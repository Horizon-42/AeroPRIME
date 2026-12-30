"""The corrections of the instruction labelling's closed-loop reading (the reading itself: `closed_loop`): the
correction rule (`CorrectionRule`), the matched point on the observed path (`ObservedPath`), the errors and tolerances
in force, the rows without a correction and the corrector of a row (`Corrector`). "The module docstring" below is
`closed_loop`'s, which writes the rules out (THE CORRECTION RULE, THE LEAD, ON THE FINAL).

Design: vocabulary.md §4.9 (D32, D34, D42, D44, D46, D50, D53, D58, D66, D83, D197, D199, D201, D203).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, NamedTuple, Sequence

import numpy as np

from vocabulary.airport import AirportGeometry, published_glidepath_height_m, relative_to_runway
from vocabulary.grammar import InForce, Ungrammatical, apply
from vocabulary.interval import in_force, last_heard_row
from vocabulary.records import Refused
from vocabulary.words import ALTITUDE, ANGLE, COLUMNS, HEADING, RUNWAY, UNCHANGED, Words, same_track


#: where the lateral start reads ė_y from (module docstring, THE CORRECTION RULE)
START_RATES = ("flown", "commanded")


@dataclass(frozen=True)
class CorrectionRule:
    """The correction rule's settings (module docstring, THE CORRECTION RULE); each default is the rule without that
    setting."""

    overshoot_flip: bool = True
    start_rate: str = "flown"
    lateral_lead_extra_s: float = 0.0
    end_within: float = 0.0

    def __post_init__(self) -> None:
        if self.start_rate not in START_RATES:
            raise ValueError(f"start_rate {self.start_rate!r} is none of {START_RATES}")
        if not (math.isfinite(self.lateral_lead_extra_s) and self.lateral_lead_extra_s >= 0.0):
            raise ValueError(f"lateral_lead_extra_s {self.lateral_lead_extra_s} must be finite and at least 0")
        if not 0.0 <= self.end_within <= 1.0:
            raise ValueError(f"end_within {self.end_within} must be within [0, 1]")


def rule_of(payload: dict[str, Any]) -> CorrectionRule:
    """The rule a closed-loop summary or reference records; one written before the rule's settings, the default."""
    return CorrectionRule(**payload["correction_rule"]) if "correction_rule" in payload else CorrectionRule()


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
#: the open items). A chosen value, not a measured one.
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

    def rates(self, track_deg: float, ground_speed_mps: float, vertical_rate_mps: float) -> tuple[float, float]:
        """``(ė_y, ė_h)`` in m/s, how fast the errors of the last `match` change now (module docstring, THE LEAD): the
        flown velocity across the matched segment (right positive), and the flown vertical rate minus the matched
        segment's height slope times the flown velocity along it. ``track_deg`` is a compass track. Past the end of the
        path the corrections do not read ė_h (e_h is NaN there)."""
        i = self.segment
        de, dn = self.e[i + 1] - self.e[i], self.n[i + 1] - self.n[i]
        length = math.hypot(de, dn)
        v_e = ground_speed_mps * math.sin(math.radians(track_deg))
        v_n = ground_speed_mps * math.cos(math.radians(track_deg))
        slope = float(self.height[i + 1] - self.height[i]) / length
        return (v_e * dn - v_n * de) / length, vertical_rate_mps - slope * (v_e * de + v_n * dn) / length


def final_errors(state: np.ndarray, geometry: AirportGeometry, index: int) -> tuple[float, float, tuple[float, float]]:
    """``(e_y, e_h, (ė_y, ė_h))`` on the final of candidate ``index`` (module docstring, ON THE FINAL): the flown
    position's distance right of its extended centreline and the flown height above its published glidepath, m, and the
    rates at which they change now, m/s. ``state`` is a flown row (`STATE_COLUMNS`: position, MSL height, compass track,
    ground speed, vertical rate)."""
    e_m, n_m, height_m, track_deg, ground_speed_mps, vertical_rate_mps = (float(v) for v in state[:6])
    candidate = geometry.candidates[index]
    relative = relative_to_runway(e_m, n_m, track_deg, height_m, candidate)
    before = float(relative.before_threshold_m)
    # the glidepath's height here and its slope (a central difference: exact on the glidepath's quadratic)
    nearer, here, farther = published_glidepath_height_m(geometry, index, before + np.array([-1.0, 0.0, 1.0]))
    slope = float(farther - nearer) / 2.0
    off = math.radians(track_deg - candidate.course_deg)
    # along the course the distance to the threshold falls, and the glidepath's height falls with it
    return (float(relative.right_of_course_m), float(relative.height_above_threshold_m - here),
            (ground_speed_mps * math.sin(off), vertical_rate_mps + slope * ground_speed_mps * math.cos(off)))


def lateral_tolerance_m(words: Words, altitude: np.ndarray | int) -> np.ndarray:
    """The lateral tolerance in force under each altitude word in force (module docstring): Y_final under "no
    level-off", Y under a level. The one definition the corrections and the row-interval readings read."""
    spec = words.spec
    return np.where(np.asarray(altitude) == words.altitude_no_level_off, spec.closed_loop_final_lateral_m,
                    spec.closed_loop_lateral_m)


def vertical_tolerance_m(words: Words, altitude: np.ndarray | int) -> np.ndarray:
    """The vertical tolerance in force under each altitude word in force (module docstring): H_final under "no
    level-off", H under a level. The one definition the corrections and the count of rows left outside
    (`labeller.closed_loop.outside_rows`) read."""
    spec = words.spec
    return np.where(np.asarray(altitude) == words.altitude_no_level_off, spec.closed_loop_final_vertical_m,
                    spec.closed_loop_vertical_m)


def uncorrected_m(errors: np.ndarray, uncorrectable: np.ndarray) -> float:
    """The largest |error| on the rows where the closed-loop reading makes no correction (0 where there is none; a NaN
    error, past the end of the observed path, is no error)."""
    return float(np.nanmax(np.abs(errors[uncorrectable]), initial=0.0))


def observed_tracks(observed: np.ndarray, words: Words, courses_deg: Sequence[float]) -> tuple[np.ndarray, ...]:
    """Each 2 s row of an open-loop reading (``observed``, from its row 0): its runway (its last runway word, the
    go-around aside), the row its heading word in force was said at, and the absolute track that word says — its class
    under the course of the runway there."""
    rows = np.arange(len(observed))
    runway = observed[np.maximum.accumulate(np.where(observed[:, RUNWAY] >= 0, rows, 0)), RUNWAY]
    heading_row = np.maximum.accumulate(np.where(observed[:, HEADING] != UNCHANGED, rows, 0))
    track = np.asarray(courses_deg, dtype=np.float64)[runway[heading_row]] + np.array(
        [words.heading_relative_deg(int(c)) for c in in_force(observed)[:, HEADING]])
    return runway, heading_row, track


def largest_m(errors: np.ndarray) -> float:
    """The largest |error| of a sentence (a NaN error, past the end of the observed path, is no error)."""
    return float(np.nanmax(np.abs(errors), initial=0.0))


def _sign(value: float) -> int:
    return 1 if value > 0.0 else -1


def last_words(rows: np.ndarray) -> np.ndarray:
    """Each column's last word in ``rows`` (``[n, 5]``; `UNCHANGED` where a column says none, or ``n`` is 0): what one
    said row says of the open-loop rows the matched point passed in it."""
    out = np.full(len(COLUMNS), UNCHANGED, dtype=np.int64)
    written = rows != UNCHANGED
    for column in np.flatnonzero(written.any(axis=0)):
        out[column] = rows[np.flatnonzero(written[:, column])[-1], column]
    return out


class Corrector:
    """One flight's words, row by row (module docstring): the open-loop reading's words on the 2 s rows (``observed``,
    from its row 0) from the sentence's first Δ row (``first_row``, a 2 s row), the first predicted step ``start`` 2 s
    rows after it and Δ = ``every`` 2 s rows; how far they have been said, the corrections in force, the track the
    executor holds and the grammar's state of the said sentence; ``courses_deg`` the candidates' courses."""

    def __init__(self, observed: np.ndarray, first_row: int, start: int, every: int, words: Words,
                 courses_deg: Sequence[float], rule: CorrectionRule = CorrectionRule()) -> None:
        held = in_force(observed)
        runway, heading_row, track = observed_tracks(observed, words, courses_deg)
        self.courses_deg = np.asarray(courses_deg, dtype=np.float64)
        self.observed, self.held, self.runway = observed[first_row:], held[first_row:], runway[first_row:]
        self.heading_row, self.track = heading_row[first_row:], track[first_row:]
        self.start, self.every, self.words, self.rule = start, every, words, rule
        spec, half_interval_s = words.spec, every * words.spec.step_s / 2
        heading_lead_s = spec.heading_lead_s + rule.lateral_lead_extra_s
        #: how far ahead each correction reads the errors, s, heading and angle column (module docstring, THE LEAD): a
        #: start, to the full effect of a word said now; an end, to half the lead
        self.on_s = (half_interval_s + heading_lead_s, half_interval_s + spec.angle_lead_s)
        self.off_s = (half_interval_s + heading_lead_s / 2, half_interval_s + spec.angle_lead_s / 2)
        self.next = start        # the first 2 s row not said yet
        self.rows_said = 0
        self.turn = 0            # a heading correction in force: the sign of e_y it answers (0: none)
        self.slope = 0           # an angle correction in force: the sign of e_h it answers (0: none)
        self.said: np.ndarray | None = None     # the said sentence's words in force (the heading column aside)
        self.heading_key: tuple[int, int] | None = None   # the observed heading word and the correction last said
        self.target_deg: float | None = None     # the absolute track the executor holds
        self.grammar: InForce | None = None

    def row(self, matched_row: float, lateral_m: float, vertical_m: float, height_m: float, *, holding: bool,
            unmeasured: bool, rates_mps: tuple[float, float], start_lateral_mps: float
            ) -> tuple[np.ndarray, np.ndarray]:
        """The next said row's words and which are corrections: the observed words not said before up to (not at) Δ/2 after the
        matched point's observed time ``matched_row`` (the first predicted step: after its own), and the corrections from
        the errors and their rates ``rates_mps`` (ė_y, ė_h; `ObservedPath.rates`, or on the final `final_errors`),
        ė_y for the lateral start ``start_lateral_mps`` (THE CORRECTION RULE's ``start_rate``; the flown rate's by
        default), the flown height above the airport elevation E there, whether the executor holds the level in force
        (``holding``) and whether the errors have no reference (``unmeasured``: past the end of the observed path off
        the final, module docstring); refused when the grammar refuses the row."""
        first = self.said is None
        self.matched_row = float(self.start) if first else matched_row
        last = min(last_heard_row(self.matched_row, self.every), len(self.observed) - 1)
        observed = last_words(self.observed[self.next: last + 1])
        self.next = max(self.next, last + 1)
        self.observed_row = self.next - 1
        held = self.held[self.observed_row]
        wanted = held.astype(np.int64).copy()
        #: rows where the closed-loop reading makes no correction of each column (a row-interval reading): the first
        #: predicted step, past the end of the observed path off the final; vertically also a row that says a new
        #: observed altitude or angle word, a level hold, no descent class, no class beyond it
        self.uncorrectable = np.ones(2, dtype=bool)
        if not first:
            self.uncorrectable[0] = unmeasured
            # the errors ahead (THE LEAD): on, for a correction to start; off, for one in force to end
            lateral_on, vertical_on = (error + rate * ahead for error, rate, ahead in
                                       zip((lateral_m, vertical_m), (start_lateral_mps, rates_mps[1]), self.on_s,
                                           strict=True))
            lateral_off, vertical_off = (error + rate * ahead for error, rate, ahead in
                                         zip((lateral_m, vertical_m), rates_mps, self.off_s, strict=True))
            lateral_tolerance = float(lateral_tolerance_m(self.words, int(held[ALTITUDE])))     # in force at the row
            if unmeasured:
                self.turn = 0
            elif self.turn and lateral_off * self.turn <= self.rule.end_within * lateral_tolerance:
                # ended; an overshoot beyond the tolerance takes the opposite correction in the same row
                overshoot = lateral_off * self.turn < -lateral_tolerance
                self.turn = -self.turn if overshoot and self.rule.overshoot_flip else 0
            elif not self.turn and abs(lateral_on) > lateral_tolerance:
                self.turn = _sign(lateral_on)
            angle = int(held[ANGLE])
            tolerance = float(vertical_tolerance_m(self.words, int(held[ALTITUDE])))     # in force at the row
            ends = observed[ALTITUDE] != UNCHANGED or observed[ANGLE] != UNCHANGED or holding or unmeasured
            self.uncorrectable[1] = (ends or not self.words.is_descent(angle)
                                     or (abs(vertical_on) > tolerance
                                         and not self.words.is_descent(angle + _sign(vertical_on))))
            if ends:
                self.slope = 0
            elif self.slope and vertical_off * self.slope <= self.rule.end_within * tolerance:
                overshoot = vertical_off * self.slope < -tolerance                       # an overshoot
                self.slope = (-self.slope if overshoot and self.rule.overshoot_flip
                              and self.words.is_descent(angle - self.slope) else 0)
            elif (not self.slope and self.words.is_descent(angle) and abs(vertical_on) > tolerance
                  and self.words.is_descent(angle + _sign(vertical_on))):
                self.slope = _sign(vertical_on)
            if self.slope:                                 # too high: a steeper class; two while far too high
                far = (self.slope * vertical_on > self.words.spec.closed_loop_two_class_factor * tolerance
                       and self.words.is_descent(angle + 2 * self.slope))
                wanted[ANGLE] = angle + self.slope * (2 if far else 1)
        said = wanted.copy() if first else np.where(wanted != self.said, wanted, UNCHANGED)
        said[HEADING] = self._heading()
        k, self.rows_said = self.rows_said, self.rows_said + 1
        try:
            self.grammar = apply(self.grammar, said, height_m, self.words, len(self.courses_deg))
        except Ungrammatical as error:
            raise Refused(f"closed loop: {error.reason}", f"said row {k}: {error.detail}") from None
        self.said = wanted
        added = (said != UNCHANGED) & ~((observed != UNCHANGED) & (observed == said))
        # a heading word is a correction unless it is the observed word said at its row (in the row's frame)
        added[HEADING] = said[HEADING] != UNCHANGED and (observed[HEADING] == UNCHANGED or self.turn != 0)
        return said.astype(np.int16), np.zeros(len(COLUMNS), dtype=bool) if first else added

    def final_runway(self, matched_row: float) -> int | None:
        """The candidate whose centreline and glidepath the next row's errors are read from (module docstring, ON THE
        FINAL): the runway in force at the last observed row that row hears (as `row` finds it), while "no level-off" is
        in force there and the observed heading word in force says that runway's course. None: the errors from the
        observed path; also at the first predicted step, which reads no error."""
        if self.said is None:
            return None
        row = max(self.next, min(last_heard_row(matched_row, self.every), len(self.observed) - 1) + 1) - 1
        runway = int(self.runway[row])
        final = int(self.held[row][ALTITUDE]) == self.words.altitude_no_level_off
        lined_up = self.words.heading_class(float(self.track[row]), float(self.courses_deg[runway])) == 0
        return runway if final and lined_up else None

    def _heading(self) -> int:
        """The row's heading word (module docstring): when the observed word in force or the correction changed,
        the class nearest the observed word's track under the course of the runway in force at the row, one class
        toward the path while a correction is in force — said if its track is not the one the executor holds."""
        key = (int(self.heading_row[self.observed_row]), self.turn)
        if key == self.heading_key:
            return UNCHANGED
        self.heading_key = key
        course = float(self.courses_deg[self.runway[self.observed_row]])
        # right of the path (turn +1): one class to the left
        word = (self.words.heading_class(float(self.track[self.observed_row]), course) - self.turn) % self.words.n_heading
        target = course + self.words.heading_relative_deg(word)
        if self.target_deg is not None and same_track(target, self.target_deg):
            return UNCHANGED
        self.target_deg = target
        return word
