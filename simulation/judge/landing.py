"""The landing judge: did the executor fly the instruction sequence (the sentence)? Three layers, read off what it
flew; a landing is the evaluation package's verdict (THE LANDING).

Layer 1, every cycle: which limit bound, and by how much the rate the laws wanted differs from the rate the dynamics
gave (the rate each limit costs: bank → track rate, load factor and the path-angle rate limit → path-angle rate, thrust
and the stall floor → speed rate).

Layer 3, the flight, read first because it decides where the flight ends. The runway in force R and the go-around state
G are read per cycle (`executor.Flown.runway`, mode ``go_around``): a state row is judged under the R and G of the cycle
that ended at it (row 0 under the first cycle's). A threshold plane crossed is bracketed and interpolated as the harvest
does (`final_approach.crossing.plane_crossing`). An APPROACH CROSSING is a crossing of R's plane with G false, LINED
UP (the track within the vocabulary's lined-up angle of R's course) and within the landing screen's lateral limit
(`vocabulary.airport.landing_cross_limit_m`: 1,000 m and half the spacing to a parallel). The events, the earliest of
which is the outcome (at one row, in `EVENT_ORDER`, the table's order):

- ``dynamics_failure``: a non-finite state, no airspeed, or a cycle the dynamics' own stall cut-off bound;
- ``ground_contact``: below R's threshold elevation while before R's threshold;
- ``landed``: an approach crossing that the evaluation package passes (THE LANDING, below);
- ``landing_failed``: an approach crossing that the evaluation package fails;
- ``crossed_other_runway``: G false, the threshold plane of a candidate other than R crossed lined up with it, inside that
  runway's own limit (`runway_lateral_limit_m`: the final approach segment's full-scale half-width at the threshold,
  106.7 m, never beyond half the spacing to a parallel), at any height (the flight ends there; what it flew after is not
  the flight's);
- ``timeout``: none of these within the flight's time limit.

A crossing that is not lined up (abeam a threshold on a downwind) is not an event, and while G is true no crossing is one,
of R or of another candidate: the flight flies on.

THE LANDING: there is one landing judgement, the evaluation package's. The judge does not decide where a
flight ends by the evaluation: `ends` does, as above. At an approach crossing, the evaluation decides if it is a landing
(`landing_verdict`): `judge.metrics.evaluate_record` on the flown state at the interpolated crossing, against the
runway's assessment context (the candidate's ``evaluation``, built by `trajectory_data_process.harvest.assessment_context.assessment_for_runway`). The
verdict passes when the lateral offset is in half the runway's width, the height is in ±22 m of LTP + TCH, and the speed
is in the flown type's published window. The judge adds no bound of its own.

THE DECISION-ALTITUDE CHECK: a record on every approach crossing; it decides no outcome (a landing is the evaluation's
verdict alone, THE LANDING). The approach of an approach crossing is the run of cycles before it with R the crossed
runway and G false; its DA POINT is the first state row of that run where the aircraft, on R's final (before the
threshold, lined up, within the landing screen's lateral limit), descends through the decision altitude (the row before
it above, this one at or below; the candidate's `VerticalPath.decision_height_m`, from `candidates.json`). There the
lateral offset must lie inside the FAS cone at that distance (`final_approach.fas_geometry`, FAA Order 8260.58D
Formula 3-1-1) and the height within the evaluation module's vertical bound
(`judge.thresholds.RNAV_TERMINAL_VERTICAL_BOUND_M`, ±22 m, ICAO Doc 9613) of the published glidepath, the
straight-line reference (`vocabulary.airport.published_glidepath_height_m`). Neither is a parameter: one definition
with the evaluation. Quality beyond that is the evaluation module's.

Layer 2, every word: the sentence's words checked against what was FLOWN, with the labeller's own checks. The flown
track is read at the data's 2 s rows (the labeller's smoothing, no landing cut: the flight is read up to where it ended)
and judged from the flown row each word was heard at: a heading word over its rows to the end of the flight
(`envelope.heading_words_inside`), altitude and angle words in their tubes on the height above E
(`vocabulary.checks.tube_checks`), speed words in their spans (`vocabulary.checks.span_checks`). A word whose row the
flight never reached is counted as ``not_reached`` and not judged.

Design: vocabulary.md §5.8 (D3, D33, D38, D57, D58, D61, D79).
"""

from __future__ import annotations

from datetime import datetime, timezone
from dataclasses import dataclass, replace
from typing import Any, Sequence

import numpy as np

from judge.metrics import evaluate_record
from judge.records import STATE_KEYS, record_from_dict
from judge.thresholds import RNAV_TERMINAL_VERTICAL_BOUND_M, AssessmentContext
from judge.wind import WindTable
from final_approach.crossing import interpolate_channels, plane_crossing
from final_approach.fas_geometry import course_halfwidth_m, fas_course_geometry
from aerodynamic_model.actuators import ACTUATOR_NAMES
from executor.ends import crossing_ends, dynamics_failure, ground_contact, plane_crossed, runway_lateral_limit_m
from executor.executor import LIMITS, Flown
from executor.frame import ALT, GAMMA, LAT, LON, MASS, PSI, SPEED
from executor.sentence import row_at
from vocabulary import envelope
from vocabulary.airport import (
    AirportGeometry,
    RunwayRelative,
    landing_cross_limit_m,
    published_glidepath_height_m,
    relative_to_runway,
)
from vocabulary.checks import Smoothed, smooth
from vocabulary.records import Instruction
from vocabulary.checks import span_checks
from vocabulary.checks import tube_checks
from vocabulary.signals import FlightSignals
from vocabulary.spec import VocabularySpec
from vocabulary.words import HEADING, Words, compass_from_math_rad, math_rad_from_compass

#: The outcome of a flight with no event before its executor was done: it reached its time limit.
TIMEOUT = "timeout"
#: An approach crossing, by the evaluation's verdict on it (THE LANDING).
LANDED, LANDING_FAILED = "landed", "landing_failed"
OUTCOMES = (LANDED, LANDING_FAILED, "crossed_other_runway", "ground_contact", TIMEOUT, "dynamics_failure")
#: Which event is the outcome when two happen at the same row: the order of the events in the module docstring.
EVENT_ORDER = ("dynamics_failure", "ground_contact", LANDING_FAILED, LANDED, "crossed_other_runway")
CROSSINGS = (LANDED, LANDING_FAILED, "crossed_other_runway")
#: The gates of the evaluation's landing verdict, as its violations name them. MIRROR of the names
#: `judge.metrics.evaluate_record` writes inline (it has no constant to import).
LANDING_GATES = ("lateral", "vertical", "speed")
#: The flown state's column of each state channel of an evaluation record.
RECORD_COLUMNS = {"lat": LAT, "lon": LON, "alt": ALT, "V": SPEED, "psi": PSI, "gamma": GAMMA, "m": MASS}
assert tuple(RECORD_COLUMNS) == STATE_KEYS
#: The actuators' column of the load factor, the one control the evaluation reads (its speed gate).
LOAD_FACTOR = ACTUATOR_NAMES.index("load_factor")
#: Which wanted rate (track, path angle, speed) a limit costs.
LIMIT_RATE = {"bank_cap": 0, "bank_rate": 0, "load_factor": 1, "stall_floor": 2, "thrust_max": 2, "thrust_min": 2,
              "stall": 2}
assert set(LIMIT_RATE) == set(LIMITS)


@dataclass(frozen=True)
class CrossingWind:
    """The METAR table of the flight's airport, given to read its flown speed as a GROUND speed (the executor flies
    without wind: its one speed is, in the world, a ground speed; the evaluation's ``ground_speed_wind``), and the UTC
    of the flight's state row 0, seconds since the epoch, which places the crossing on the METAR clock. Off by default:
    a caller that gives none is judged with no wind correction (``ground_speed_wind`` None)."""

    table: WindTable
    row0_utc_s: float


@dataclass
class Verdict:
    outcome: str
    #: the state row the outcome is read at (a crossing's first row past the plane)
    end_row: int
    #: at the interpolated threshold crossing, for a crossing outcome: metres right of the centreline and above the
    #: threshold, the (fractional) state row, the candidate crossed (``runway_index``) and, for an approach crossing,
    #: its decision-altitude check (``decision``, None without a DA point; a record) and the evaluation's verdict on it
    #: (``evaluation``, `landing_verdict`)
    crossing: dict[str, Any] | None
    #: layer 1: per limit, the cycles it bound and the mean |wanted − given| of the rate it costs then
    limits: dict[str, dict[str, float]]
    #: layer 2 (None when fewer than two flown rows are left to read)
    words: dict[str, Any] | None
    flown_rows: int

    @property
    def flew_the_sentence(self) -> bool:
        """Landed (the evaluation's verdict passed), every word said to it inside its envelope (a word after the
        landing was never said: `not_reached`), no dynamics failure."""
        return self.outcome == "landed" and self.words is not None and self.words["all_contained"]


def flown_track(states: np.ndarray, geometry: AirportGeometry) -> dict[str, np.ndarray]:
    """A flown state sequence ``[T, 7]`` read in the airport frame, as the words read a flight."""
    e, n = geometry.frame.horizontal_from_latlon(states[:, LAT], states[:, LON])
    speed, gamma = states[:, SPEED], states[:, GAMMA]
    return {"e": e, "n": n, "height": states[:, ALT], "speed": speed, "gamma": gamma, "mass": states[:, MASS],
            "track": np.degrees(np.unwrap(np.radians(compass_from_math_rad(states[:, PSI])))),
            "ground_speed": speed * np.cos(gamma), "vertical_rate": speed * np.sin(gamma)}


def _crossing(relative: RunwayRelative, row: int, runway_index: int) -> tuple[dict[str, Any], float]:
    """The crossing of ``relative``'s threshold plane between state rows ``row − 1`` and ``row``, interpolated, and the
    fraction of the way from ``row − 1`` to ``row`` it lies at."""
    before, right, height = relative.before_threshold_m, relative.right_of_course_m, relative.height_above_threshold_m
    crossing = plane_crossing((-float(before[row - 1]), -float(before[row])), (float(right[row - 1]), float(right[row])),
                              (float(height[row - 1]), float(height[row])))
    return {"cross_m": crossing.cross_m, "height_m": crossing.height_m, "at_row": float(row - 1 + crossing.fraction),
            "runway_index": runway_index}, crossing.fraction


def decision_check(relative: RunwayRelative, rows: range, geometry: AirportGeometry, index: int,
                   spec: VocabularySpec) -> dict[str, Any] | None:
    """The decision-altitude check on candidate ``index`` over the state ``rows`` of one approach (module docstring):
    None when the aircraft never descends through the DA on its final there."""
    before, right = relative.before_threshold_m, relative.right_of_course_m
    height, off = relative.height_above_threshold_m, relative.track_minus_course_deg
    limit = landing_cross_limit_m(geometry, index, spec.landing_cross_limit_m, spec.parallel_course_delta_deg)
    candidate = geometry.candidates[index]
    path = candidate.vertical_path
    for row in rows:
        if row == 0 or not (before[row] > 0.0 and abs(off[row]) <= spec.lined_up_deg and abs(right[row]) <= limit
                            and height[row - 1] > path.decision_height_m >= height[row]):
            continue
        cone = float(course_halfwidth_m(float(before[row]), fas_course_geometry(candidate.length_m)))
        glidepath = float(published_glidepath_height_m(geometry, index, before[row]))
        lateral_ok = abs(float(right[row])) <= cone
        vertical_ok = abs(float(height[row]) - glidepath) <= RNAV_TERMINAL_VERTICAL_BOUND_M
        return {"row": row, "right_m": float(right[row]), "cone_half_width_m": cone,
                "above_glidepath_m": float(height[row]) - glidepath, "lateral_ok": lateral_ok,
                "vertical_ok": vertical_ok, "passed": lateral_ok and vertical_ok}
    return None


def threshold_target(context: AssessmentContext, state: dict[str, float]) -> dict[str, float]:
    """The evaluation record's target on ``context``'s runway: its threshold at LTP + TCH, ψ its course; the speed, path
    angle and mass are ``state``'s (the evaluation grades none of them)."""
    return {"lat": context.threshold_lat, "lon": context.threshold_lon, "alt": context.desired_threshold_altitude_msl_m,
            "V": state["V"], "psi": float(math_rad_from_compass(context.runway_course_deg)), "gamma": state["gamma"],
            "m": state["m"]}


def landing_verdict(states: np.ndarray, actuators: np.ndarray, row: int, fraction: float, cycle_s: float,
                    context: AssessmentContext, typecode: str, wind: CrossingWind | None = None) -> dict[str, Any]:
    """The evaluation's verdict on an approach crossing of ``context``'s runway at ``fraction`` of the way from state row
    ``row − 1`` to ``row`` (module docstring, THE LANDING); ``states`` ``[T, 7]`` and ``actuators`` ``[T, 3]`` from the
    flight's first cycle, ``cycle_s`` apart; ``typecode`` the airframe flown.

    The record is the flight's first state and its state at the crossing, blended as the evaluation blends a crossing
    (`final_approach.crossing.interpolate_channels`, ψ on the short arc), so that the evaluation reads its terminal
    state. Its load factor is the actuators' at the start of the crossing's cycle, as in a replay record's controls
    (`campaign.executor_records.executor_track`). Its target is the threshold at LTP + TCH; the target's speed,
    path angle and mass are the crossing's own, because the evaluation grades none of them. A verdict other than pass or
    fail, or a crossing the evaluation does not read as the terminal state, is refused.

    ``wind`` (default none): the crossing's speed is judged as a ground speed plus the METAR headwind at the crossing's
    UTC (`CrossingWind`); the verdict then also gives the criterion, the airspeed estimate and the wind block."""
    def state(k: int) -> dict[str, float]:
        return {"t": k * cycle_s, **{key: float(states[k, column]) for key, column in RECORD_COLUMNS.items()}}

    crossing = interpolate_channels(state(row - 1), state(row), fraction, keys=("t", *STATE_KEYS), angular_keys=("psi",))
    target = threshold_target(context, crossing)
    first = state(0)
    del first["t"]
    source = {"subject": "predicted", "arr_airport": context.airport, "runway": context.runway,
              "target_source": "runway_threshold", "dynamics_typecode": typecode}
    if wind is not None:
        crossing_utc = datetime.fromtimestamp(wind.row0_utc_s + crossing["t"], tz=timezone.utc)
        source["landing_time_utc"] = crossing_utc.isoformat()
    record = record_from_dict({
        "source": source, "initial_state": first, "target_state": target, "final_time_s": crossing["t"],
        "states": [crossing], "controls": [{"load_factor": float(actuators[row - 1, LOAD_FACTOR])}]})
    graded = evaluate_record(record, context=context, ground_speed_wind=None if wind is None else wind.table)
    if graded.event_status != "terminal_state" or graded.verdict not in ("pass", "fail"):
        raise ValueError(f"{context.airport} {context.runway}: the evaluation reads the crossing at row "
                         f"{row - 1 + fraction:.3f} as {graded.event_status}, verdict {graded.verdict} ({graded.reason})")
    deviation, bounds = graded.deviation, graded.speed_bounds
    return {"verdict": graded.verdict, "violations": list(graded.violations),
            "lateral_m": deviation.cross_track_m, "lateral_bound_m": graded.lateral_bound_m,
            "vertical_m": deviation.vertical_m,
            "vertical_bounds_m": [graded.vertical_lower_bound_m, graded.vertical_upper_bound_m],
            "speed_mps": deviation.crossing_speed_ms, "speed_bounds_mps": [bounds.lower_ms, bounds.upper_ms],
            "load_factor": deviation.crossing_load_factor,
            **({} if wind is None else {"speed_criterion": graded.speed_criterion,
                                        "airspeed_estimate_mps": graded.crossing_airspeed_estimate_ms,
                                        "wind": graded.wind})}


def _outcome(states: np.ndarray, actuators: np.ndarray, cycle_s: float, track: dict[str, np.ndarray],
             runway_cycle: np.ndarray, go_around_cycle: np.ndarray, stalled: np.ndarray, geometry: AirportGeometry,
             spec: VocabularySpec, typecode: str, wind: CrossingWind | None = None
             ) -> tuple[str, int, dict[str, Any] | None]:
    """``actuators`` per state row (`landing_verdict`); ``runway_cycle`` / ``go_around_cycle``: R and G during each
    cycle (one fewer than the state rows); ``stalled`` per state row: the dynamics' stall cut-off having bound in the
    cycle that ended at the row; ``typecode`` the airframe flown. The events (module docstring; their tests `ends`,
    which the executor reads too), the earliest the outcome."""
    rows = len(states)
    runway_row = np.concatenate((runway_cycle[:1], runway_cycle))[:rows]
    go_around_row = np.concatenate((go_around_cycle[:1], go_around_cycle))[:rows]
    relatives = [relative_to_runway(track["e"], track["n"], track["track"], track["height"], candidate)
                 for candidate in geometry.candidates]
    events: list[tuple[int, str, dict[str, Any] | None]] = []
    bad = np.nonzero(dynamics_failure(np.isfinite(states).all(axis=1), states[:, SPEED], stalled))[0]
    if len(bad):
        events.append((int(bad[0]), "dynamics_failure", None))
    before_r = np.array([relatives[k].before_threshold_m[r] for r, k in enumerate(runway_row)])
    height_r = np.array([relatives[k].height_above_threshold_m[r] for r, k in enumerate(runway_row)])
    ground = np.nonzero(ground_contact(before_r, height_r))[0]
    if len(ground):
        events.append((int(ground[0]), "ground_contact", None))
    for index, relative in enumerate(relatives):
        before = relative.before_threshold_m
        landing_limit = landing_cross_limit_m(geometry, index, spec.landing_cross_limit_m, spec.parallel_course_delta_deg)
        on_runway_m = runway_lateral_limit_m(geometry, index, spec)
        for row in (np.nonzero(plane_crossed(before[:-1], before[1:]))[0] + 1).tolist():
            crossing, fraction = _crossing(relative, row, index)
            approach, other = crossing_ends(crossing["cross_m"], float(relative.track_minus_course_deg[row]),
                                            bool(go_around_row[row]), bool(runway_row[row] == index), landing_limit,
                                            on_runway_m, spec)
            if other:
                events.append((row, "crossed_other_runway", crossing))
                break
            if not approach:
                continue                       # no event: G true, not lined up, or outside the landing screen
            start = row - 1                                # the approach: the cycles before it under R, G false
            while start > 0 and runway_cycle[start - 1] == index and not go_around_cycle[start - 1]:
                start -= 1
            crossing["decision"] = decision_check(relative, range(start + 1, row + 1), geometry, index, spec)
            crossing["evaluation"] = landing_verdict(states, actuators, row, fraction, cycle_s,
                                                     geometry.candidates[index].evaluation, typecode, wind)
            events.append((row, LANDED if crossing["evaluation"]["verdict"] == "pass" else LANDING_FAILED, crossing))
            break
    if not events:
        return TIMEOUT, rows - 1, None
    row, kind, crossing = min(events, key=lambda event: (event[0], EVENT_ORDER.index(event[1])))
    return kind, row, crossing


def _limits(flown: Flown, index: int, states: np.ndarray, end_row: int) -> dict[str, dict[str, float]]:
    cycles = max(end_row, 1)
    dt = flown.cycle_s
    track = np.degrees(np.unwrap(np.radians(compass_from_math_rad(states[: cycles + 1, PSI]))))
    given = np.column_stack((np.diff(track), np.diff(states[: cycles + 1, GAMMA]),
                             np.diff(states[: cycles + 1, SPEED]))) / dt
    wanted = flown.wanted[index, :cycles].cpu().numpy()
    out = {}
    for name in LIMITS:
        bound = flown.limits[name][index, :cycles].cpu().numpy()
        gap = np.abs(wanted[bound, LIMIT_RATE[name]] - given[bound, LIMIT_RATE[name]])
        out[name] = {"cycles": int(bound.sum()), "wanted_minus_given": float(gap.mean()) if len(gap) else 0.0}
    out["cycles"] = {"cycles": cycles, "wanted_minus_given": 0.0}
    return out


def flown_signals(track: dict[str, np.ndarray], end_row: int, reference: FlightSignals, step_rows: int,
                  step_s: float) -> FlightSignals:
    """What was flown up to ``end_row``, at the data's step (every ``step_rows`` cycles, ``step_s`` apart). Its clock and
    day are the observed flight's (the flight starts at the same entry; its landing time names the day, not the
    replay's own landing)."""
    rows = np.arange(0, end_row + 1, step_rows)
    return FlightSignals(dataset_id=reference.dataset_id, airport=reference.airport, runway=reference.runway,
                         typecode=reference.typecode, entry_time_utc=reference.entry_time_utc,
                         landing_time_utc=reference.landing_time_utc, time_s=np.arange(len(rows)) * step_s,
                         e_m=track["e"][rows], n_m=track["n"][rows], altitude_m=track["height"][rows],
                         track_deg=track["track"][rows], ground_speed_mps=track["ground_speed"][rows],
                         vertical_rate_mps=track["vertical_rate"][rows])


@dataclass(frozen=True)
class Said:
    """How the sentence's words reached the executor: ``cycles``, one per word, the cycle it was heard at
    (``n_cycles`` for a word the flight never reached); ``moved``, the words heard, at the flown rows (the data's
    step) they were heard at — each sentence row on its own flown row, so no two words of a column share one."""
    cycles: list[int]
    n_cycles: int
    moved: list[Instruction]


def words_said(flown: Flown, index: int, instructions: Sequence[Instruction], sentence_step_s: float,
               spec: VocabularySpec, end_row: int) -> Said:
    """Each word (its ``row`` a sentence row, ``sentence_step_s`` apart) at the flown row where the executor heard it,
    as the executor looked it up (`sentence.Sentences.at`, one reading of a sentence time, `sentence.row_at`): the first
    cycle that starts a sentence row whose sentence time's row reaches the word's; the flown row is that cycle on the
    data's step. Only the cycles before the outcome's state row ``end_row`` count (the executor ends a flight at its
    outcome: a record flown on past it is not the flight's)."""
    last = min(int(flown.done_cycle[index]) + 1, max(end_row, 1))
    sentence_rows = int(round(sentence_step_s / flown.cycle_s))
    data_rows = int(round(spec.step_s / flown.cycle_s))
    step_start_rows = row_at(flown.sentence_s[index, :last].cpu().numpy(), sentence_step_s)[::sentence_rows]
    cycles = [min(int(np.searchsorted(step_start_rows, word.row)) * sentence_rows, last) for word in instructions]
    moved = [replace(word, row=cycle // data_rows) for word, cycle in zip(instructions, cycles) if cycle < last]
    return Said(cycles, last, moved)


def read_flown(flown: Flown, index: int, outcome: str, end_row: int, geometry: AirportGeometry,
               observed: FlightSignals, spec: VocabularySpec) -> Smoothed | None:
    """The flown track at the data's step, smoothed as the labeller smooths, on the rows before a crossing — where the
    labeller ends a sentence — and before a failed state; None when fewer than two rows are left."""
    last = int(flown.done_cycle[index]) + 1
    track = flown_track(flown.states[index, : last + 1].cpu().numpy(), geometry)
    read_to = end_row - 1 if outcome in (*CROSSINGS, "dynamics_failure") else end_row
    signals = flown_signals(track, read_to, observed, int(round(spec.step_s / flown.cycle_s)), spec.step_s)
    return smooth(signals, spec) if signals.n_rows >= 2 else None


@dataclass
class Outcome:
    """Layers 1 and 3 of a verdict — how the flight ended, where, and the limits."""
    outcome: str
    end_row: int
    crossing: dict[str, Any] | None
    limits: dict[str, dict[str, float]]


def outcome_of(flown: Flown, index: int, geometry: AirportGeometry, spec: VocabularySpec, typecode: str,
               wind: CrossingWind | None = None) -> Outcome:
    """Flight ``index`` of ``flown``: its outcome, the state row it is read at, the crossing (with the evaluation's
    verdict on an approach crossing, ``typecode`` the airframe flown) and the limits. The judge ends the flight where the
    executor ended it (the executor's C++ `ends.hpp` and `ends` are one set of tests): a flight the executor ended
    later than the judge does is refused. One side only: a flight the executor ended EARLIER, at an end the judge's tests
    do not see, reads as a timeout at the executor's end (`Flown` does not record why a flight ended; open item,
    the open items). ``wind`` (default none): an approach crossing's speed read as a ground speed
    (`landing_verdict`)."""
    last = int(flown.done_cycle[index]) + 1
    states = flown.states[index, : last + 1].cpu().numpy()
    track = flown_track(states, geometry)
    stalled = np.concatenate(([False], flown.limits["stall"][index, :last].cpu().numpy()))
    outcome, end_row, crossing = _outcome(states, flown.actuators[index, : last + 1].cpu().numpy(), flown.cycle_s, track,
                                          flown.runway[index, :last].cpu().numpy(),
                                          flown.modes["go_around"][index, :last].cpu().numpy(), stalled, geometry,
                                          spec, typecode, wind)
    if end_row != last:
        raise ValueError(f"D79: the judge ends flight {index} at state row {end_row} ({outcome}), the executor at row "
                         f"{last}: the executor's ends and the judge's differ")
    return Outcome(outcome, end_row, crossing, _limits(flown, index, states, end_row))


def outcome_of_track(states: np.ndarray, load_factor: np.ndarray, row_s: float, runway_index: int,
                     geometry: AirportGeometry, spec: VocabularySpec, typecode: str, wind: CrossingWind | None = None
                     ) -> tuple[str, int, dict[str, Any] | None]:
    """The outcome, its state row and its crossing of a track the executor did not fly (a position-only baseline,
    rolled): ``states`` ``[T, 7]`` in the executor's columns, ``row_s`` apart, ``load_factor`` ``[T]`` the load factor
    at each row (the one control the evaluation reads). The events are the executor's (module docstring) on the same
    tests, with R = ``runway_index`` on every row, G false (a track says no go-around) and no stall cut-off (no
    dynamics bound it): a dynamics failure is a state not finite or no speed. ``wind``: `landing_verdict`'s."""
    rows = len(states)
    if rows < 2 or load_factor.shape != (rows,):
        raise ValueError(f"a track of {rows} state rows needs at least 2, and one load factor a row")
    actuators = np.full((rows, 3), np.nan)            # thrust and bank: not known of a track; NaN if anything reads them
    actuators[:, LOAD_FACTOR] = load_factor
    return _outcome(states, actuators, row_s, flown_track(states, geometry), np.full(rows - 1, runway_index),
                    np.zeros(rows - 1, dtype=bool), np.zeros(rows, dtype=bool), geometry, spec, typecode, wind)


def judge(flown: Flown, index: int, geometry: AirportGeometry, instructions: Sequence[Instruction], sentence_step_s: float, observed: FlightSignals, spec: VocabularySpec,
          words: Words, typecode: str) -> Verdict:
    """Flight ``index`` of ``flown``: its outcome, its limits, and its words — ``instructions`` the sentence the
    executor flew (rows ``sentence_step_s`` apart; a heading word's ``info["target_deg"]`` the compass track it says
    under the runway in force), ``observed`` the flight's observed signals (its clock and identity), ``typecode`` the
    airframe flown (the evaluation's speed gate)."""
    ended = outcome_of(flown, index, geometry, spec, typecode)
    outcome, end_row, crossing, limits = ended.outcome, ended.end_row, ended.crossing, ended.limits
    smoothed = read_flown(flown, index, outcome, end_row, geometry, observed, spec)
    if smoothed is None:
        return Verdict(outcome, end_row, crossing, limits, None, flown_rows=end_row + 1)
    rows = len(smoothed.track_deg)
    said = words_said(flown, index, instructions, sentence_step_s, spec, end_row)
    reached = [word for word in said.moved if word.row < rows]
    never = len(instructions) - len(reached)
    headings = envelope.heading_words_inside(
        smoothed.track_deg, [(word.row, float(word.info["target_deg"])) for word in reached if word.column == HEADING],
        spec.rows_exact(spec.heading_lead_s), rows, spec.heading_tolerance_deg)
    vertical = tube_checks(reached, smoothed.distance_m, smoothed.altitude_m - geometry.elevation_m, spec, words)
    speed = span_checks(reached, smoothed.ground_speed_mps, spec, words)
    contained = (all(h["inside"] == h["rows"] for h in headings) and all(v["contained"] for v in vertical)
                 and all(v["contained"] for v in speed))
    return Verdict(outcome, end_row, crossing, limits, flown_rows=end_row + 1, words={
        "not_reached": never, "heading": headings,
        "vertical": vertical, "speed": speed, "all_contained": bool(contained)})
