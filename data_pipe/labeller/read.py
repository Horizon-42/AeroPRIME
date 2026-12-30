"""The instruction labelling of one flight: its signals → its instruction sequence (its sentence), or a refusal with
its reason.

A flight is read APPROACH BY APPROACH: an approach runs from row 0, or from the runway word that ends a go-around, to
the landing or to the row of the next go-around's climb. Each go-around inside the sentence (`go_around.go_arounds`)
ends one: "go-around" is said in the row its climb words are said at (`vertical.read_vertical`: the angle lead L_γ
before the row the climb is read at), and the approach ends at the row the climb is READ at (`go_around_read_rows`), so
the approaches' ends, their capture rows and the speed words do not move with L_γ (each column's lead is measured on its
own) — only the runway word that ends a go-around can, below, where it comes with a "no level-off". The approach before
it flies to the runway of its low pass; the last approach to the landed runway (the harvest's assignment). Row 0 says
the first approach's runway, and the runway word that ends each go-around the next approach's: at the first level-off
after the climb (the first level piece of the altitude reading after the climb's read row held at least
`go_around_min_climb_m` above the lowest point), and not later than the row the next "no level-off" is SAID at (grammar
rule 5: the runway word, said first in its row, ends the go-around before it — so where no level-off comes first, the
runway word comes with the final descent's words, L_γ before that descent is read). The heading words read the course of
the runway in force at each row; the capture row, "unspecified" and the speed words are each approach's own.

Design: vocabulary.md §3.7, §4 (D18, D19, D26, D58, D227, D228, D229). The go-around census: ts_transformer
`CLAUDE.md` (R40).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Sequence

import numpy as np

from final_approach.crossing import plane_crossing, within_landing_structure
from final_approach.fit import fit_projected_segment
from final_approach.frame import Projected
from vocabulary import envelope
from vocabulary.airport import (
    AirportGeometry,
    RunwayCandidate,
    RunwayRelative,
    landing_cross_limit_m,
    relative_to_runway,
)
from labeller.go_around import GoAround, go_arounds
from labeller.lateral import Approach, read_lateral
from vocabulary.records import Instruction, Refused, said_earlier
from vocabulary.sentence import assemble
from labeller.speed import read_speed
from labeller.vertical import LEVEL, VerticalReading, held_height, read_vertical
from vocabulary.signals import ROW_FIELDS, FlightSignals
from vocabulary.spec import VocabularySpec
from vocabulary.words import ALTITUDE, HEADING, RUNWAY, RUNWAY_GO_AROUND, Words
from vocabulary.checks import Smoothed, smooth, span_checks, tube_checks

#: The refusals of the labeller that read the flight's track alone: what the track is (its rows, its runway, its
#: landing, its speeds, its final line, where it ends), never which word could say it. A flight refused for one of these
#: may not be commanded in a traffic window (`traffic_windows.commandable`); a flight refused for any other reason
#: (a word out of range, a rule of the grammar) is a limit of the vocabulary, and the flight may be commanded. A new
#: refusal that reads the track alone is added here.
TRACK_REFUSALS = frozenset({
    "step mismatch",                        # the rows are not one step apart (`admit`)
    "runway not a candidate",               # the landed runway is not one of the airport's candidates (`admit`)
    "too short",                            # fewer than two rows before the threshold (`admit`)
    "impossible ground speed",              # a raw row's ground speed outside the physical bounds (`admit`)
    "touch-and-go",                         # a go-around on the runway (`flight_go_arounds`)
    "threshold passed before the landing",  # a landing passage that no go-around explains (`flight_go_arounds`)
    "not on the final at the end",          # the last row is off the final of the landed runway (`lateral`)
    "climbing at the end",                  # the last run of the height climbs (`vertical`)
    "no final straight-in line",            # no straight line 5000–300 m before the threshold (`vertical`)
})
#: Every other refusal of the labeller: a word out of range, or a rule of the grammar or of the sentence, broken. These
#: are limits of the vocabulary; a flight refused for one may be commanded. A refusal in neither set is refused by name
#: where the two are read (`traffic_windows.commandable`), so a new refusal is added to one of them.
VOCABULARY_REFUSALS = frozenset({
    "altitude target on the wrong side", "altitude target out of range", "path angle out of range",  # `vertical`
    "go-around without a climb word",                                                                # `vertical`
    "ground speed outside the speed words", "go-around not ended",                                   # `read`
    "speed target out of range", "unspecified past the approach",                                    # `speed`
    "instruction outside the sentence", "two instructions in one step",                              # `vocabulary.sentence`
    "first step incomplete", "runway word not permitted", "go-around without a level above",         # `vocabulary.grammar`
    "no level-off during a go-around", "no level-off without a descent", "altitude and angle incompatible",
})


@dataclass(frozen=True)
class ApproachReading:
    """One approach (`lateral.Approach`) as read: its capture row and the row "unspecified" is said at (L_v before the
    row it is read at; both None where it ends at a go-around outside the corridor)."""

    first: int
    end: int
    runway_index: int
    capture_row: int | None
    unspecified_row: int | None


@dataclass
class Reading:
    dataset_id: str
    airport: str
    runway_index: int                     # the landed runway: the last approach's
    words: np.ndarray                     # [N, 5] int16, UNCHANGED = -1
    instructions: list[Instruction]
    #: The landing approach's capture row and "unspecified" row (the last of ``approaches``).
    capture_row: int
    unspecified_row: int
    #: Each go-around's row ("go-around" said) and the row the next approach's runway is said, in order.
    go_around_rows: list[int]
    runway_again_rows: list[int]
    approaches: list[ApproachReading]
    #: The sentence covers the signal rows before the threshold crossing: ``len(words)`` rows.
    cut_at_crossing: bool
    #: The height above the airport elevation E each row's words were checked at (`vertical.held_height`): what
    #: the grammar is read at again.
    held_height_m: np.ndarray
    checks: dict[str, Any] = field(default_factory=dict)


def landing_passages(relative: RunwayRelative, cross_limit_m: float, spec: VocabularySpec) -> list[int]:
    """Rows at which the flight lands on this runway, as the harvest judges a landing
    (`trajectory_data_process.harvest.threshold_event`): the previous row is ahead of the threshold
    plane and this one on or past it, and the crossing between them (`final_approach.plane_crossing`)
    lies within the landing structure (`final_approach.within_landing_structure`: ``cross_limit_m``
    of the centreline, `landing_max_height_m` of the threshold's height)."""
    before, right, height = (relative.before_threshold_m, relative.right_of_course_m,
                             relative.height_above_threshold_m)
    rows = []
    for row in np.nonzero((before[:-1] > 0.0) & (before[1:] <= 0.0))[0]:
        crossing = plane_crossing((-float(before[row]), -float(before[row + 1])),
                                  (float(right[row]), float(right[row + 1])), (float(height[row]), float(height[row + 1])))
        if within_landing_structure(crossing, cross_limit_m, spec.landing_max_height_m):
            rows.append(int(row) + 1)
    return rows


@dataclass(frozen=True)
class Admitted:
    """A flight the labeller reads: its rows before the landing, smoothed, relative to its runway."""

    signals: FlightSignals
    runway_index: int
    candidate: RunwayCandidate
    smoothed: Smoothed
    relative: RunwayRelative       # on the smoothed track and altitude
    #: Every candidate's frame on the same rows (``relatives[runway_index]`` is ``relative``).
    relatives: tuple[RunwayRelative, ...]
    cut_at_crossing: bool
    #: The go-arounds on its rows (`flight_go_arounds`): every landing passage it came back from lies in one's low pass.
    go_arounds: tuple[GoAround, ...]


def admit(signals: FlightSignals, geometry: AirportGeometry, spec: VocabularySpec) -> Admitted:
    """The one gate in front of both the labeller and the spec's measurements: the step, the
    runway, the cut before the landing, the go-arounds (and the passages they must explain), and the
    ground-speed refusals.

    The data plane cuts a flight at its landing, so a series normally ends short of the threshold and
    holds no landing passage at all. A landing passage (`landing_passages`, as the harvest judges a
    landing) the flight never comes back ahead of the threshold from is its landing: the sentence is cut
    there. Every other passage is a low pass the flight came back from, which `read_flight` reads as a
    go-around or refuses (``passages_before``). A crossing of the plane too high or too far off the
    centreline to be a landing (an overflight, a downwind abeam) is not a landing at all."""
    if not np.allclose(np.diff(signals.time_s), spec.step_s, atol=1e-6):
        raise Refused("step mismatch", f"rows are not {spec.step_s:g} s apart")
    try:
        runway_index = geometry.candidate_index(signals.runway)
    except KeyError as error:
        raise Refused("runway not a candidate", str(error)) from None
    candidate = geometry.candidates[runway_index]
    raw = relative_to_runway(signals.e_m, signals.n_m, signals.track_deg, signals.altitude_m, candidate)
    limit = landing_cross_limit_m(geometry, runway_index, spec.landing_cross_limit_m, spec.parallel_course_delta_deg)
    passages = landing_passages(raw, limit, spec)
    crossing = passages[-1] if passages and not (raw.before_threshold_m[passages[-1]:] > 0.0).any() else None
    passages_before = passages[:-1] if crossing is not None else passages
    if crossing is not None:
        signals = truncated(signals, crossing)
    if signals.n_rows < 2:
        raise Refused("too short", f"{signals.n_rows} rows before the threshold")
    speed = signals.ground_speed_mps
    if speed.min() < spec.ground_speed_floor_mps or speed.max() > spec.ground_speed_ceiling_mps:
        raise Refused("impossible ground speed", f"raw rows {speed.min():.1f}–{speed.max():.1f} m/s")
    smoothed = smooth(signals, spec)
    speed = smoothed.ground_speed_mps
    low, high = spec.speed_min_mps - spec.speed_tolerance_mps, spec.speed_max_mps + spec.speed_tolerance_mps
    if speed.min() < low or speed.max() > high:
        raise Refused("ground speed outside the speed words", f"smoothed {speed.min():.1f}–{speed.max():.1f} m/s")
    relatives = tuple(relative_to_runway(signals.e_m, signals.n_m, smoothed.track_deg, smoothed.altitude_m, c)
                      for c in geometry.candidates)
    return Admitted(signals=signals, runway_index=runway_index, candidate=candidate, smoothed=smoothed,
                    relative=relatives[runway_index], relatives=relatives, cut_at_crossing=crossing is not None,
                    go_arounds=tuple(flight_go_arounds(signals, smoothed, relatives, passages_before, spec)))


def flight_go_arounds(signals: FlightSignals, smoothed: Smoothed, relatives: Sequence[RunwayRelative],
                      passages_before: list[int], spec: VocabularySpec) -> list[GoAround]:
    """A flight's go-arounds (`go_around.go_arounds`) on its smoothed altitude, every candidate's frame
    (``relatives``); refused when one is on the runway (a touch-and-go) or when a landing passage it came back from
    (``passages_before``) is not inside a go-around's low pass."""
    found = go_arounds(signals.time_s, smoothed.altitude_m, relatives, spec)
    for item in found:
        if item.on_runway:
            raise Refused("touch-and-go", f"row {item.point}: {item.along_m:.0f} m past the threshold, "
                                          f"{item.height_m:.0f} m up")
    for row in passages_before:
        if not any(item.low_pass.first <= row <= item.low_pass.last + 1 for item in found):
            raise Refused("threshold passed before the landing",
                          f"a landing passage at row {row} that no go-around explains")
    return found


def runway_again_rows(found: Sequence[GoAround], vertical: VerticalReading, height_m: np.ndarray, n_rows: int,
                      spec: VocabularySpec, words: Words) -> list[int]:
    """The row of the runway word that ends each go-around (module docstring): the first level piece after its climb's
    read row held at least `go_around_min_climb_m` above its lowest point (the go-around census's climb; a level flown
    at the low point before the climb is not it), at the latest the next "no level-off" as said; refused when it comes
    at or after the next go-around's climb."""
    no_level_off = [item.row for item in vertical.instructions
                    if item.column == ALTITUDE and item.value == words.altitude_no_level_off]
    read_rows = vertical.go_around_read_rows
    out = []
    for position, (item, row, said) in enumerate(zip(found, read_rows, vertical.go_around_rows)):
        climbed = float(height_m[item.point]) + spec.go_around_min_climb_m
        levels = [piece.start for piece in vertical.pieces
                  if piece.kind == LEVEL and piece.start > row and piece.median_m >= climbed]
        candidates = levels[:1] + [start for start in no_level_off if start >= said]
        if not candidates:
            raise Refused("go-around not ended", f"row {row}: no level-off and no final descent after it")
        again = min(candidates)
        following = read_rows[position + 1] if position + 1 < len(read_rows) else n_rows
        if again >= following:
            raise Refused("go-around not ended", f"row {row}: the next go-around at row {following} comes first")
        out.append(again)
    return out


def final_path_angle_deg(relative: RunwayRelative, height_m: np.ndarray, runway: str) -> float | None:
    """The path angle (descending positive) of the final straight-in line on these rows, or None when they hold none:
    `final_approach.fit_projected_segment` — the line the harvest extrapolates an observed crossing with, over the last
    inbound run, straight on the centreline, 5000–300 m before the threshold — on the smoothed track in the runway's
    frame. The last angle word's angle (`vertical` module docstring)."""
    projected = [Projected(-float(before), float(right), float(height)) for before, right, height
                 in zip(relative.before_threshold_m, relative.right_of_course_m, height_m)]
    fit = fit_projected_segment(projected, runway)
    return None if fit is None else fit.glidepath_deg


def read_heights(flight: Admitted, height_m: np.ndarray, spec: VocabularySpec,
                 words: Words) -> tuple[VerticalReading, list[int]]:
    """An admitted flight's vertical reading (`vertical.read_vertical`) on ``height_m``, its smoothed heights above E,
    and the row of the runway word that ends each go-around (`runway_again_rows`): G is true from each go-around row to
    its runway word. Refused as `read_flight` refuses them."""
    found = list(flight.go_arounds)
    vertical = read_vertical(flight.smoothed.distance_m, height_m, spec, words, [item.point for item in found],
                             final_path_angle_deg(flight.relative, height_m, flight.candidate.ident))
    again = runway_again_rows(found, vertical, height_m, flight.signals.n_rows, spec, words)
    return vertical, again


def read_flight(signals: FlightSignals, geometry: AirportGeometry, spec: VocabularySpec,
                words: Words | None = None) -> Reading:
    words = words or Words(spec)
    flight = admit(signals, geometry, spec)
    signals, smoothed = flight.signals, flight.smoothed
    found = list(flight.go_arounds)
    n_rows = signals.n_rows
    height = smoothed.altitude_m - geometry.elevation_m          # the altitude words: heights above E
    vertical, again = read_heights(flight, height, spec, words)
    rows, read_rows = vertical.go_around_rows, vertical.go_around_read_rows
    runways = [item.low_pass.candidate for item in found] + [flight.runway_index]
    approaches = [Approach(first, end, runway) for first, end, runway in zip([0, *again], [*read_rows, n_rows], runways)]
    runway_rows = np.full(n_rows, runways[0], dtype=np.int64)
    for row, runway in zip(again, runways[1:]):
        runway_rows[row:] = runway
    courses = [candidate.course_deg for candidate in geometry.candidates]
    lateral = read_lateral(smoothed.track_deg, list(flight.relatives), courses, approaches, runway_rows, spec, words)

    # the runway column (module docstring), and each approach's speed reading on its own rows
    idents = [geometry.candidates[runway].ident for runway in runways]
    instructions = [Instruction(RUNWAY, runways[0], 0, "initial", {"ident": idents[0]}),
                    *[Instruction(RUNWAY, RUNWAY_GO_AROUND, row, "go-around") for row in rows],
                    *[Instruction(RUNWAY, runway, row, "runway again", {"ident": ident})
                      for row, runway, ident in zip(again, runways[1:], idents[1:])]]
    approach_readings, speeds = [], []
    speed_lead = spec.rows_exact(spec.speed_lead_s)
    for position, (approach, capture) in enumerate(zip(approaches, lateral.capture_rows)):
        start = read_rows[position - 1] if position else 0
        span = slice(start, approach.end)
        reading = read_speed(signals.time_s[span], smoothed.ground_speed_mps[span],
                             flight.relatives[approach.runway_index].before_threshold_m[span],
                             None if capture is None else capture - start, spec, words)
        for item in reading.instructions:          # a later approach's reading starts at its go-around row
            moved = replace(item, row=item.row + start)
            speeds.append(replace(moved, kind="approach") if position and item.row == 0 else moved)
        # the row "unspecified" is said at: L_v before it is read (`speed` module docstring)
        unspecified = None if reading.unspecified_row is None else max(reading.unspecified_row + start - speed_lead, 0)
        approach_readings.append(ApproachReading(approach.first, approach.end, approach.runway_index, capture,
                                                 unspecified))
    instructions += [*said_earlier(speeds, speed_lead), *lateral.instructions, *vertical.instructions]
    held = held_height(vertical.pieces, height)
    grid, kept = assemble(n_rows, instructions, held, words, courses)

    # every check runs on the sentence as kept: a word the assembly dropped is not judged
    landing = approach_readings[-1]
    heading = [(item.row, float(item.info["target_deg"])) for item in kept if item.column == HEADING]
    checks = {
        "heading": envelope.heading_words_inside(smoothed.track_deg, heading, spec.rows_exact(spec.heading_lead_s),
                                                 n_rows, spec.heading_tolerance_deg),
        "turning_deg": lateral.turning_deg,
        "capture_before_threshold_m": float(flight.relative.before_threshold_m[landing.capture_row]),
        "go_arounds": [{"row": row, "point": item.point, "candidate": item.low_pass.candidate,
                        "height_m": item.height_m, "along_m": item.along_m, "drop_m": item.drop_m,
                        "climb_m": item.climb_m} for item, row in zip(found, rows)],
        "vertical": tube_checks(kept, smoothed.distance_m, height, spec, words),
        "speed": span_checks(kept, smoothed.ground_speed_mps, spec, words),
    }
    return Reading(dataset_id=signals.dataset_id, airport=signals.airport, runway_index=flight.runway_index,
                   words=grid, instructions=kept, capture_row=landing.capture_row,
                   unspecified_row=landing.unspecified_row, go_around_rows=list(rows), runway_again_rows=again,
                   approaches=approach_readings, cut_at_crossing=flight.cut_at_crossing, held_height_m=held,
                   checks=checks)


def truncated(signals: FlightSignals, rows: int) -> FlightSignals:
    """The first ``rows`` rows of a flight."""
    return replace(signals, **{name: getattr(signals, name)[:rows] for name in ROW_FIELDS})
