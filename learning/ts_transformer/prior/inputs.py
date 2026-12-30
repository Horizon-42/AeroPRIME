"""The inputs of a row: from the aircraft's kinematic states on the data's 2 s rows to the inputs of the instruction
steps (Δ rows) of one aircraft.

**Scales**: every input is a physical value divided by a constant in SI units, never a statistic of the data.
The distance along a candidate goes in as asinh(d / `DISTANCE_SCALE_M`): linear within a few hundred metres of the
threshold, logarithmic out to the 25 km of the slice. The two offsets from a final's path, across (right of the
centreline) and in height (above the glidepath), go in on one finer scale, asinh(d / `PATH_OFFSET_SCALE_M`): the
landing asks for the same accuracy in both.

**Motion**: the ground speed, the vertical rate and the direction of motion of a row come from the
displacement between the 2 s row before it and the row, at every Δ — only positions and heights, never the stored
track, ground speed or vertical rate of the states (on the observed rows the velocity of the closed loop's start
rule, which at row 0 reads the row after it; the signals hold a fit over 15 s centred on the row, 7.5 s of it after).
Row 0 of an aircraft has no state before it: its motion is 0 and ``no_motion`` 1. The one definition is
`traffic_windows.motion`, which the separation judge of a traffic window reads too.

Design: prior.md §2, §7 (D13, D17, D23, D24, D25, D39, D41, D58, D60, D65, D96, D106, D204, D206); vocabulary.md
(D32, D46, D77, D82); post_training.md (D98).
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from traffic_scene.grid import interval_rows, parse_utc
from vocabulary.airport import AirportGeometry, published_glidepath_height_m, relative_to_runway
from labeller.artefact import STATE_COLUMNS
from traffic_windows.motion import motion
from labeller.artefact import SentenceRows as ClosedLoopRows
from vocabulary.grammar import InForce, apply
from vocabulary.interval import on_interval_rows
from vocabulary.words import ALTITUDE, COLUMNS, HEADING, RUNWAY, UNCHANGED, Words
from ts_transformer.prior.batch import (
    IN_FORCE_WORDS, OWN_FEATURES, POSITION_COLUMNS, WIND_FEATURES, SentenceRows, variant_features,
)
from wind.field import WindField, course_components

#: Fixed scales of the inputs, SI.
DISTANCE_SCALE_M = 1_000.0
HEIGHT_SCALE_M = 1_000.0
#: The offsets from a final's path, right of the centreline and above the glidepath, go in as asinh(d /
#: `PATH_OFFSET_SCALE_M`): linear near the path, compressed far from it.
PATH_OFFSET_SCALE_M = 100.0
SPEED_SCALE_MPS = 100.0
VERTICAL_RATE_SCALE_MPS = 10.0
#: The wind's components (`batch.WIND_FEATURES`) go in divided by this, m/s.
WIND_SCALE_MPS = 10.0
#: The time since a word (since each primitive was last updated): log(1 + t / `SINCE_TIME_S`) / `SINCE_DIVISOR`.
#: Thesis: a_i is the t here, one per primitive (design symbols.md).
SINCE_TIME_S = 2.0
SINCE_DIVISOR = 5.0


def since_input(seconds: np.ndarray) -> np.ndarray:
    """The input of the times ``seconds`` since a column said its word in force (module constants `SINCE_TIME_S`,
    `SINCE_DIVISOR`)."""
    return np.log1p(np.asarray(seconds, dtype=np.float64) / SINCE_TIME_S) / SINCE_DIVISOR


def scaled_distance(d_m: np.ndarray) -> np.ndarray:
    return np.arcsinh(np.asarray(d_m, dtype=np.float64) / DISTANCE_SCALE_M)


def direction_inputs(track_deg: np.ndarray, course_deg: float, known: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The sine and cosine of the direction of motion minus a course, 0 where the motion is not known."""
    angle = np.radians(np.asarray(track_deg, dtype=np.float64) - course_deg)
    return np.where(known, np.sin(angle), 0.0), np.where(known, np.cos(angle), 0.0)


def reads_wind(variant: str) -> bool:
    """Whether a prior of ``variant`` reads the wind (`batch.WIND_FEATURES`)."""
    return set(WIND_FEATURES) <= set(variant_features(variant))


def row0_utc_s(flight: Mapping[str, Any], first_row: int, step_s: float) -> float:
    """The UTC epoch (s) of a sentence's row 0: the flight's ``entry_time_utc`` plus its sentence's first 2 s row
    (``first_row``, `step_s` apart). The one clock the wind of a prior's rows is read on, in training (`sentence_rows`)
    and in the loop (`campaign.speaking_loop`)."""
    return parse_utc(flight["entry_time_utc"]).timestamp() + first_row * step_s


def row_winds(field: WindField, row0_utc_s, time_s: np.ndarray, height_m: np.ndarray) -> np.ndarray:
    """``[rows, 2]``: the wind (east, north, the vector the air moves to, m/s) of rows ``time_s`` seconds after a row
    0 at UTC epoch ``row0_utc_s`` (one epoch, or one for each row: the rows of several flights), at MSL heights
    ``height_m``, from the airport's ``field`` (`wind.field.WindField`; a point it knows no wind at raises
    `NoWindKnown`). A flight reads the wind of its own recorded time."""
    east, north = field.at(np.asarray(row0_utc_s, dtype=np.float64) + np.asarray(time_s, dtype=np.float64),
                           np.asarray(height_m, dtype=np.float64))
    return np.stack([east, north], axis=-1)


def wind_components(wind: np.ndarray, course_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """The headwind along ``course_deg`` (compass) and the crosswind blowing to its right, of winds ``wind`` ``[rows,
    2]`` (east, north, m/s, the vector the air moves to), m/s (`wind.field.course_components`)."""
    return course_components(wind[:, 0], wind[:, 1], course_deg)


def state_inputs(at: np.ndarray, before: np.ndarray, known: np.ndarray, geometry: AirportGeometry, variant: str,
                 step_s: float, wind: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The inputs of rows that come from the aircraft's kinematic states (its own state and the candidate runway
    vectors).

    The one function of the prior's public interface for the states: the training sentences call it on every row at
    once, a loop on its newest row.

    Args:
        at: each row's state, ``[rows, 3]`` = (e, n in the airport frame, MSL height), metres.
        before: the state of the row ``step_s`` earlier, same layout and frame as ``at``.
        known: ``[rows]`` bool, whether that earlier row exists (``motion`` reads speed, track and vertical rate off
            the pair, so a row without one has no motion).
        geometry: the airport — its candidate runway ends (K of them) and its elevation.
        variant: which candidate-feature set to build (chosen by cross-validation); ``batch.VARIANTS``, any other name
            raises. It fixes the columns of ``candidates`` and so F; ``own`` does not depend on it.
            ``"full"``: the 6 ``CANDIDATE_FEATURES`` (position and height in the candidate's runway frame, heading
            minus course as sine/cosine, height above the glidepath; no landings). The control arm ``"constants"``
            (1.3731 against ``"full"``'s 1.3601 in the cross-validation) is archived (`batch.ARCHIVED_VARIANTS`).
        step_s: seconds between ``before`` and ``at`` (the 2 s row spacing); the divisor of the speeds.
        wind: ``[rows, 2]`` the wind at each row (`row_winds`), given exactly when ``variant`` reads it (`reads_wind`).

    Returns:
        ``(own, candidates)``:
        own: ``[rows, len(OWN_FEATURES)]``, the features of the aircraft itself (height above the airport elevation,
            ground speed, vertical rate, no-motion flag), scaled.
        candidates: ``[rows, K, F]``, the features of the aircraft relative to each candidate runway, in
            ``variant_features(variant)`` order, scaled.
    """
    if reads_wind(variant) != (wind is not None):
        raise ValueError(f"variant {variant!r} reads {'the' if reads_wind(variant) else 'no'} wind")
    move = motion(at, before, known, step_s)
    e, n, h = at.T
    count = len(at) # how many rows we have as input
    own = np.zeros((count, len(OWN_FEATURES)))
    own[:, OWN_FEATURES.index("height_above_elevation")] = (h - geometry.elevation_m) / HEIGHT_SCALE_M     # above E
    own[:, OWN_FEATURES.index("ground_speed")] = move.ground_speed_mps / SPEED_SCALE_MPS
    own[:, OWN_FEATURES.index("vertical_rate")] = move.vertical_rate_mps / VERTICAL_RATE_SCALE_MPS
    own[:, OWN_FEATURES.index("no_motion")] = ~move.known
    features = variant_features(variant)
    candidates = np.zeros((count, len(geometry.candidates), len(features)))
    for k, candidate in enumerate(geometry.candidates):
        relative = relative_to_runway(e, n, move.track_deg, h, candidate)
        sine, cosine = direction_inputs(move.track_deg, candidate.course_deg, move.known)
        glidepath = published_glidepath_height_m(geometry, k, relative.before_threshold_m)
        headwind, crosswind = wind_components(wind, candidate.course_deg) if wind is not None else (None, None)
        values = {"before_threshold": scaled_distance(relative.before_threshold_m),
                  "right_of_final": np.arcsinh(relative.right_of_course_m / PATH_OFFSET_SCALE_M),
                  "height_above_threshold": relative.height_above_threshold_m / HEIGHT_SCALE_M,
                  "motion_minus_course_sin": sine, "motion_minus_course_cos": cosine,
                  "height_above_glidepath": np.arcsinh((relative.height_above_threshold_m - glidepath)
                                                       / PATH_OFFSET_SCALE_M)}
        if wind is not None:
            values.update(headwind=headwind / WIND_SCALE_MPS, crosswind=crosswind / WIND_SCALE_MPS)
        candidates[:, k] = np.stack([values[name] for name in features], axis=-1)
    return own, candidates


class Heard:
    """The instructions in force (words in force) of one aircraft as its instruction sequence goes on.

    The words-side counterpart of `state_inputs`: training sentences and loops both walk it row by row
    (`hear` a said row, then read `inputs` of the next). Before the first predicted step, nothing is in force.
    A word is a class and its position in the class's band (design notes/two_tier4_offset_stage_b_handover.zh.md §2.1): the
    positions in force of `batch.POSITION_COLUMNS` are kept beside the classes, and the heading in force is the one
    its class and position say.

    Args:
        geometry: the airport; its candidate runways' courses are what a heading word is read against.
        vocabulary: the vocabulary's encoder / decoder (`vocabulary.words.Words`): class number <-> physical value;
            a fixed dictionary with no state (the words in force are ``self.state``).
    """

    def __init__(self, geometry: AirportGeometry, vocabulary: Words) -> None:
        self.geometry, self.vocabulary = geometry, vocabulary
        self.state: InForce | None = None 
        #: the heading word's track (compass): a heading word keeps the track it said under the runway in force where it
        #: was heard
        self.track_deg = 0.0
        self.said_s = np.zeros(len(COLUMNS))
        #: the position in force of each column of `POSITION_COLUMNS`, 0 none yet
        self.positions = np.zeros(len(POSITION_COLUMNS))

    def copy(self) -> Heard:
        """The same words in force, apart from this one's (a speaker's copy)."""
        out = Heard(self.geometry, self.vocabulary)
        out.state, out.track_deg, out.said_s = self.state, self.track_deg, self.said_s.copy()
        out.positions = self.positions.copy()
        return out

    def hear(self, step: np.ndarray, positions: np.ndarray, time_s: float) -> None:
        """The row ``step`` said at ``time_s`` (the aircraft's own seconds), with ``positions`` [4] (`COLUMNS`) the
        positions it says, NaN none (the runway's always). A position said alone (its class unchanged) moves the value
        of the class in force; the heading's under the runway in force. The grammar reads no reach here: the row was
        said under its masks (a speaker's) or flown by the closed-loop reading."""
        self.state = apply(self.state, step, self.vocabulary, len(self.geometry.candidates),
                           float(positions[ALTITUDE]))
        said = ~np.isnan(np.asarray(positions, dtype=np.float64)[RUNWAY + 1:])
        self.positions[said] = np.asarray(positions, dtype=np.float64)[RUNWAY + 1:][said]
        if step[HEADING] != UNCHANGED or said[HEADING - RUNWAY - 1]:
            relative = self.vocabulary.band_value(HEADING, self.state.heading,
                                                  float(self.positions[HEADING - RUNWAY - 1]))
            self.track_deg = (self._course() + relative) % 360.0
        # the runway column's time is the time since a candidate was said, not "go-around"; a column's time is the time
        # since its class or its position was said
        heard = [c for c in range(len(COLUMNS)) if (step[c] != UNCHANGED and not (c == RUNWAY and step[c] < 0))
                 or (c > RUNWAY and said[c - RUNWAY - 1])]
        self.said_s[heard] = time_s

    def inputs(self, time_s: float) -> tuple[int, bool, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """``(runway in force, G, heading in force relative to the course of that runway (sine, cosine), the words of
        `batch.IN_FORCE_WORDS`, the `since_input` of each column, the positions in force of `batch.POSITION_COLUMNS`)``
        of a row at ``time_s``: −1, (0, 0) and 0 before anything is said."""
        if self.state is None:
            return (-1, False, np.zeros(2), np.full(len(IN_FORCE_WORDS), -1), np.zeros(len(COLUMNS)),
                    np.zeros(len(POSITION_COLUMNS)))
        relative = np.radians(self.track_deg - self._course())
        return (self.state.runway, self.state.go_around, np.array([np.sin(relative), np.cos(relative)]),
                np.array([self.state.altitude, self.state.speed]), since_input(time_s - self.said_s),
                self.positions.copy())

    def _course(self) -> float:
        return self.geometry.candidates[self.state.runway].course_deg


def sentence_rows(sentence: ClosedLoopRows, flight: Mapping[str, Any], geometry: AirportGeometry, words: Words, *,
                  interval_s: float, split: str, variant: str, wind: WindField | None = None) -> SentenceRows:
    """The inputs and targets of one closed-loop (labelled) instruction sequence on its Δ rows.

    Rows before the first predicted step are observed; rows from it are flown (the artefact's states, flown by the
    closed-loop reading). The state
    inputs come from `state_inputs` for all rows at once, the words-in-force inputs from `Heard` walked row by row.

    Args:
        sentence: the sentence's rows alone — what a model may read, never the withheld fields.
        flight: its record in the split's signals (`labeller.artefact.signals_flights`); gives its key.
        geometry: the flight's airport (candidate runways, elevation).
        words: the vocabulary's encoder / decoder (see `Heard`), also the 2 s row step.
        interval_s: seconds between Δ rows; the sentence's rows must be every such row of the 2 s data.
        split: the split's name, carried into the result.
        variant: the candidate-feature set (see `state_inputs`).
        wind: the airport's wind field, given exactly when ``variant`` reads it; a row's wind is the field's at the
            row's own UTC time (the flight's ``entry_time_utc`` plus the sentence's first 2 s row and the row's) and
            MSL height.

    Returns:
        `SentenceRows`: per Δ row, ``own``, ``candidates``, the words-in-force inputs and the ``targets`` words.
    """
    every = interval_rows(interval_s, words.spec.step_s)
    if not np.array_equal(sentence.on_interval, on_interval_rows(len(sentence.states), every)):
        raise ValueError(f"{flight['dataset_id']}: the sentence's Δ rows are not every {every}-th 2 s row")
    positions = sentence.states[:, [STATE_COLUMNS.index(name) for name in ("e_m", "n_m", "height_m")]]
    rows = np.flatnonzero(sentence.on_interval)
    count, start = len(rows), sentence.start
    winds = None
    if wind is not None:
        winds = row_winds(wind, row0_utc_s(flight, sentence.first_row, words.spec.step_s), rows * words.spec.step_s,
                          positions[rows, 2])
    own, candidates = state_inputs(positions[rows], positions[np.maximum(rows - 1, 0)], rows > 0, geometry, variant,
                                   words.spec.step_s, winds)
    targets = np.full((count, len(COLUMNS)), UNCHANGED, dtype=np.int64)
    targets[start:] = sentence.grid
    said = np.full((count, len(COLUMNS)), np.nan)
    said[start:] = sentence.positions
    runway = np.full(count, -1, dtype=np.int64)
    go_around = np.zeros(count, dtype=bool)
    heading = np.zeros((count, 2))
    levels = np.full((count, len(IN_FORCE_WORDS)), -1, dtype=np.int64)
    since = np.zeros((count, len(COLUMNS)))
    held = np.zeros((count, len(POSITION_COLUMNS)))
    heard = Heard(geometry, words)
    for j in range(count):
        runway[j], go_around[j], heading[j], levels[j], since[j], held[j] = heard.inputs(j * interval_s)
        if j >= start:
            heard.hear(targets[j], said[j], j * interval_s)
    return SentenceRows(flight_key=flight["dataset_id"], airport=geometry.code, split=split, first_step=start,
                        time_s=(np.arange(count) * interval_s).astype(np.float32), own=own.astype(np.float32),
                        candidates=candidates.astype(np.float32), runway_in_force=runway, go_around=go_around,
                        heading_in_force=heading.astype(np.float32), words_in_force=levels,
                        since=since.astype(np.float32), positions_in_force=held.astype(np.float32), targets=targets,
                        target_positions=said[:, RUNWAY + 1:].astype(np.float32))


def own_flight_key(flight: Mapping[str, Any]) -> str:
    """The tracks roster's key of a flight of the signals: its ``dataset_id`` is ``<airport>:<flight_key>`` (a MIRROR
    of `data.dataset`'s ``dataset_id``, which the prior cannot import: the training plane;
    `tests/test_prior_inputs.py` pins the two)."""
    airport, _, key = str(flight["dataset_id"]).partition(":")
    if airport != flight["airport"] or not key:
        raise ValueError(f"{flight['dataset_id']} is not <airport>:<flight key> of {flight['airport']}")
    return key
