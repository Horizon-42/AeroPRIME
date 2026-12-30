"""Stage A's Training sets for the Training view (instruction labelling and the executor): a flight's observed track,
its labelled open-loop instruction sequence, its labelled closed-loop instruction sequence (closed-loop sentence) and
that sequence flown again by the executor; the vocabulary and candidate-runway blocks, the formats, the split's flights
and an airport's samples. Stage B's and C's exports reuse them.

Design: vocabulary.md §6 (D8, D25, D27, D58, D70, D74, D78, D82, D86); prior.md (D127); frontend.md (D135);
outline.md §6.2.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from data_roots import CIFP_FILE, RUNWAY_THRESHOLDS_CONFIG
from trajectory_data_process.harvest.airports import load_airport
from ts_transformer.autopilot import replay
from executor.executor import Flown, read_rows
from executor.frame import ALT, LAT, LON, AirportCharts
from landing_judge import FlownWind, Verdict, flown_track, read_flown, words_said
from executor.spec import EXECUTOR_SPEC_SCHEMA
from ts_transformer.autopilot.start import state_rows
from ts_transformer.campaign import training_flights
from ts_transformer.campaign.training_attitude import attitude_payload, executor_attitude, observed_attitude
from labeller import training_files as files
from vocabulary.airport import AirportGeometry
from labeller.artefact import (
    CANDIDATES_SCHEMA,
    CLOSED_LOOP_SCHEMA,
    SENTENCES_SCHEMA,
    ClosedLoopSentence,
    closed_loop_indices,
    load_sentences,
    signals_flights,
)
from labeller.read import Reading, admit
from vocabulary.records import Instruction
from vocabulary.checks import span_checks
from vocabulary.checks import Ramp, tube_bounds, tube_checks
from labeller.readout import KINDS, STRATA as READOUT_STRATA
from vocabulary.signals import FlightSignals
from vocabulary.word_frame import air_rows
from traffic_scene.grid import parse_utc
from wind.field import WindField
from vocabulary.spec import READING_RULE, SPEC_SCHEMA, VocabularySpec
from vocabulary.words import ALTITUDE, COLUMNS, HEADING, RUNWAY, RUNWAY_GO_AROUND, UNCHANGED, Words
from io_utils import file_sha256


#: The instruction steps Δ of the ablation, each a closed-loop sentence of every exported flight.
ROW_INTERVALS_S = (2.0, 4.0, 8.0)


#: The strata a split's flights are drawn by (the sentence file's), each ``--per-stratum`` flights.
STRATA = READOUT_STRATA


def choose(indices: list[set[int]], strata: dict[int, str], records: list[dict[str, Any]], airport: str,
           per_stratum: int, seed: int) -> list[str]:
    """The airport's flights of the split (module docstring): ``per_stratum`` of each stratum (``strata``: the sentence
    file's by signal index) among those with a closed-loop sentence at every Δ (``indices``: each Δ's flights,
    `artefact.closed_loop_indices`; ``records``: the split's flight records, `artefact.signals_flights`), in a seeded
    permutation of their sorted ids; refused when a stratum has too few."""
    common = set.intersection(*indices)
    chosen = []
    for stratum in STRATA:
        pool = sorted(records[i]["dataset_id"] for i in common
                      if records[i]["airport"] == airport and strata[i] == stratum)
        if len(pool) < per_stratum:
            raise ValueError(f"{airport}: {len(pool)} {stratum} flights with a closed-loop sentence at every row interval, "
                             f"{per_stratum} asked")
        order = np.random.default_rng(seed).permutation(len(pool))
        chosen += [pool[i] for i in order[:per_stratum]]
    return chosen


# ---- the envelopes of a sentence's words on a track (the views draw them)
def envelopes(instructions: list[Instruction], heading_deg: np.ndarray, distance_m: np.ndarray, altitude_msl_m: np.ndarray,
              word_speed_mps: np.ndarray, geometry: AirportGeometry, spec: VocabularySpec, words: Words, *, every: int,
              ramp: Ramp | None) -> dict[str, list[dict[str, Any]]]:
    """The words' envelopes on a smoothed track (its 2 s rows) read in the words' frame (`vocabulary.word_frame`: the
    track and the ground speed under ``ground``, the heading and the indicated airspeed under ``air``): the heading
    bands (`envelope.heading_words_inside`'s rows and verdicts), the altitude tubes (`labeller.vertical`, on the height
    above the airport elevation E) and the speed spans — the labeller's own checks, on the observed track, and the
    judge's, on a flown one; ``every`` the sentence's 2 s rows a step: a word has its value one step later, where its
    band starts (as `landing_judge` judges it); ``ramp`` the executor's angle law on a flown track, None on an observed
    one (`checks.tube_bounds`)."""
    rows = len(heading_deg)
    heading = [(word.row, float(word.info["target_deg"])) for word in instructions if word.column == HEADING]
    height = np.asarray(altitude_msl_m) - geometry.elevation_m
    tubes = [files.tube_payload(word.row, first, end,
                                words.altitude_level_m(word.value) if words.is_level_class(word.value) else None,
                                low, high, geometry.elevation_m, check)
             for (word, first, end, low, high), check in zip(tube_bounds(instructions, distance_m, height, spec, words, every=every,
                                                                  ramp=ramp),
                                                      tube_checks(instructions, distance_m, height, spec, words,
                                                                  every=every, ramp=ramp))]
    spans = [files.speed_payload(check, check["target_mps"], spec.speed_tolerance_mps)
             for check in span_checks(instructions, word_speed_mps, spec, words, every=every)]
    return {"heading": files.heading_bands(heading_deg, heading, every, rows,
                                           spec.heading_tolerance_deg),
            "altitude": tubes, "speed": spans}


def said(column: int, value: int, runway_index: int, geometry: AirportGeometry, words: Words) -> dict[str, Any]:
    """What a word says, decoded with the vocabulary (`Words`) so the views decode nothing: the runway word its candidate
    or go-around; a heading word its class relative to the course of the runway in force (``runway_index``) and the
    compass track that makes (``trackDeg``; under an air-referenced spec the compass heading, ``headingDeg``); an
    altitude word its level above the airport elevation E and in MSL, or "no level-off"; a speed word its ground speed (``speedMps``; under air the indicated
    airspeed, ``iasMps``)."""
    air = words.spec.words_frame == "air"
    if column == RUNWAY:
        return {"goAround": True} if value == RUNWAY_GO_AROUND else {"runway": geometry.candidates[value].ident,
                                                                      "runwayIndex": value}
    if column == HEADING:
        course = geometry.candidates[runway_index].course_deg
        return {"relativeDeg": words.heading_relative_deg(value),
                "headingDeg" if air else "trackDeg": round(words.heading_track_deg(value, course), 3)}
    if column == ALTITUDE:
        # an angle class says no level (the display format's "no level-off"; its angle waits for the frontend step)
        level = words.altitude_level_m(value) if words.is_level_class(value) else None
        return {"noLevelOff": level is None, "levelM": level,
                "mslM": None if level is None else round(words.altitude_msl_m(value, geometry.elevation_m), 1)}
    return {"iasMps" if air else "speedMps": words.speed_mps(value)}


def events(grid: np.ndarray, correction: np.ndarray | None, geometry: AirportGeometry, words: Words
           ) -> list[dict[str, Any]]:
    """Every word said in a sentence's grid (``[rows, 4]``, row 0 says every primitive), each with its row, primitive
    and value, whether the closed-loop reading added it (``correction``; an open-loop sentence has none) and what it
    says (`said`, a heading word with the runway in force at its row: go-around changes no runway)."""
    out, runway = [], -1
    for row in range(len(grid)):
        if grid[row, RUNWAY] >= 0:
            runway = int(grid[row, RUNWAY])
        for column in np.flatnonzero(grid[row] != UNCHANGED):
            value = int(grid[row, column])
            out.append({"row": row, "column": int(column), "value": value,
                        "correction": bool(correction is not None and correction[row, column]),
                        "says": said(int(column), value, runway, geometry, words)})
    return out


# ---- one flight
def air_payload(utc_s: np.ndarray, height_msl_m: np.ndarray, track_deg: np.ndarray, ground_speed_mps: np.ndarray,
                climb_mps: np.ndarray, wind: WindField) -> dict[str, Any]:
    """A drawn track's rows in the air of an air-referenced set (`vocabulary.word_frame.air_rows`): the compass heading,
    the indicated airspeed and the wind (east, north: the direction the air moves TO), what the view draws the heading
    and speed words against."""
    air = air_rows(utc_s, height_msl_m, track_deg, ground_speed_mps, climb_mps, wind)
    return {"headingDeg": files.rounded(np.mod(air.heading_deg, 360.0), 2), "iasMps": files.rounded(air.ias_mps, 2),
            "windEastMps": files.rounded(air.wind_east_mps, 2), "windNorthMps": files.rounded(air.wind_north_mps, 2)}


def observed_payload(flight: FlightSignals, geometry: AirportGeometry, attitude: dict[str, np.ndarray | None],
                     wind: WindField | None = None) -> dict[str, Any]:
    """The observed track on its 2 s rows, with the attitude of each row (`observed_attitude`, of the same rows);
    under an air-referenced set (``wind``, its airport's field) its rows in the air (``air``, `air_payload`)."""
    if len(attitude["headingDeg"]) != flight.n_rows:
        raise ValueError(f"{flight.dataset_id}: {len(attitude['headingDeg'])} attitude rows for {flight.n_rows} observed rows")
    lat, lon = geometry.frame.latlon_from_horizontal(flight.e_m, flight.n_m)
    air = {} if wind is None else {"air": air_payload(
        parse_utc(flight.entry_time_utc).timestamp() + flight.time_s, flight.altitude_m, flight.track_deg,
        flight.ground_speed_mps, flight.vertical_rate_mps, wind)}
    return {"rows": flight.n_rows, "timeS": files.rounded(flight.time_s, 1), "eM": files.rounded(flight.e_m, 1),
            "nM": files.rounded(flight.n_m, 1), "latDeg": files.rounded(lat, 7), "lonDeg": files.rounded(lon, 7),
            "altitudeMslM": files.rounded(flight.altitude_m, 1), "trackDeg": files.rounded(flight.track_deg, 2),
            "groundSpeedMps": files.rounded(flight.ground_speed_mps, 2),
            "verticalRateMps": files.rounded(flight.vertical_rate_mps, 2), "attitude": attitude_payload(attitude), **air}


def open_loop_payload(flight: FlightSignals, reading: Reading, geometry: AirportGeometry, spec: VocabularySpec,
                      words: Words, wind: WindField | None = None) -> dict[str, Any]:
    """The labelled (open-loop) sentence on the 2 s rows, with the labeller's envelopes on the observed track, read in
    the words' frame (``wind``: the airport's field, exactly under an air-referenced spec)."""
    admitted = admit(flight, geometry, spec, wind)
    smoothed, frame = admitted.smoothed, admitted.frame
    return {"rows": len(reading.words), "words": reading.words.astype(int).tolist(), "events": events(reading.words, None, geometry, words),
            "kinds": [{"row": item.row, "column": item.column, "kind": item.kind} for item in reading.instructions],
            "captureRow": reading.capture_row,
            "goAroundRows": list(reading.go_around_rows), "runwayAgainRows": list(reading.runway_again_rows),
            "envelopes": envelopes(reading.instructions, frame.heading_deg, smoothed.distance_m, smoothed.altitude_m,
                                   frame.word_speed_mps, geometry, spec, words, every=1, ramp=None)}


def flight_head(flight: FlightSignals, flight_key: str, split: str, stratum: str, kind: str, group: str, reading: Reading,
                geometry: AirportGeometry, attitude: dict[str, np.ndarray | None], words: Words,
                wind: WindField | None = None) -> dict[str, Any]:
    """A set's flight before its closed-loop sentences: who it is, its observed track and its open-loop sentence
    (``wind``: its airport's field, exactly under an air-referenced spec)."""
    return {"datasetId": flight.dataset_id, "flightKey": flight_key, "split": split, "stratum": stratum, "kind": kind,
            "typecode": flight.typecode, "group": group, "runway": flight.runway, "runwayIndex": reading.runway_index,
            "entryTimeUtc": flight.entry_time_utc, "observed": observed_payload(flight, geometry, attitude, wind),
            "openLoop": open_loop_payload(flight, reading, geometry, words.spec, words, wind), "closedLoop": {}}


def flown_states_row_cycles(sentence: ClosedLoopSentence, cycle_s: float, step_s: float) -> np.ndarray:
    """The cycle of each flown 2 s row of a stored sentence, from its first predicted step (the replay's cycle 0)."""
    return np.arange(len(sentence.rows.flown_states)) * int(round(step_s / cycle_s))


def flown_sentence(flown: Flown, j: int, geometry: AirportGeometry, reference: FlightSignals, said: np.ndarray,
                   said_positions: np.ndarray, sentence_step_s: float, aero: np.ndarray, words: Words, *,
                   outcome: str, end_cycle: int, last_cycle: int, crossing: dict[str, Any] | None, flown_wind: FlownWind | None) -> dict[str, Any]:
    """The block of a sentence the executor flew, in every stage:
    flight ``j`` of ``flown``, told the words ``said`` (``[rows, 4]``, rows ``sentence_step_s`` apart, the executor's own
    sentence rows) at ``said_positions`` (`vocabulary.positions`); ended in ``outcome`` at the state row ``end_cycle``,
    drawn to the state ``last_cycle``
    (`training_flights.last_state_cycle`; a window ended at a loss of separation: the end of its row), with its
    ``crossing`` (`training_flights.crossing_payload`; None when it crossed nothing or no judge ended it). Its outcome and
    end cycle, the crossing with the DA check, the flight to its outcome on the 2 s rows from the first predicted step,
    unrounded (``track``, for every stage; with its ``attitude``), and the judge's envelopes of the words on it
    (`envelopes`: each word from the flown row where the executor heard it, `judge.words_said`; None when fewer than two
    rows were flown), refused unless they end within the track. ``reference``: the observed flight, of which only the
    identity is read (`judge.flown_signals`). ``flown_wind``: the wind the executor flew it in (`landing_judge.FlownWind`,
    exactly under an air-referenced spec): the envelopes read the words in the air, as the judge does, and the track
    adds its rows in the air (``air``, `air_payload`) and the UTC of its cycle 0 (``cycle0UtcS``). A stage adds its own
    fields beside it."""
    spec = words.spec
    cycles = np.arange(0, last_cycle + 1, int(round(spec.step_s / flown.cycle_s)))
    whole = flown_track(flown.states[j, : last_cycle + 1].cpu().numpy(), geometry)
    states = flown.states[j, cycles].cpu().numpy()
    judged = None
    read = read_flown(flown, j, outcome, end_cycle, geometry, reference, spec, flown_wind)
    if read is not None:
        smoothed, frame = read
        instructions = replay.instructions_of(said, said_positions, geometry, words)
        heard = words_said(flown, j, instructions, sentence_step_s, spec, end_cycle)
        reached = [word for word in heard.moved if word.row < len(smoothed.track_deg)]
        judged = envelopes(reached, frame.heading_deg, smoothed.distance_m, smoothed.altitude_m,
                           frame.word_speed_mps, geometry, spec, words,
                           every=int(round(sentence_step_s / spec.step_s)),
                           ramp=Ramp(smoothed.ground_speed_mps, spec.step_s))
        # a heading word whose lead runs past the flight's end has an empty band (``firstRow == stopRow``, maybe past
        # the track): not judged, and nothing to draw (`envelope.heading_word_rows`)
        ends = ([band["stopRow"] for band in judged["heading"] if band["stopRow"] > band["firstRow"]]
                + [tube["endRow"] for tube in judged["altitude"]] + [span["endRow"] for span in judged["speed"]])
        if max(ends, default=0) > len(cycles):
            raise ValueError(f"{reference.dataset_id}: an envelope ends at row {max(ends)}, past the flown track's "
                             f"{len(cycles)} rows")
    air = {} if flown_wind is None else {
        "cycle0UtcS": flown_wind.start_utc_s,
        "air": air_payload(flown_wind.start_utc_s + cycles * flown.cycle_s, states[:, ALT], whole["track"][cycles],
                           whole["ground_speed"][cycles], whole["vertical_rate"][cycles], flown_wind.field)}
    return {"outcome": outcome, "endCycle": int(end_cycle), "crossing": crossing,
            "track": {"rows": len(cycles), "lastCycle": int(last_cycle), "eM": files.unrounded(whole["e"][cycles]),
                      "nM": files.unrounded(whole["n"][cycles]), "latDeg": files.unrounded(states[:, LAT]),
                      "lonDeg": files.unrounded(states[:, LON]), "heightMslM": files.unrounded(states[:, ALT]),
                      "trackDeg": files.unrounded(np.mod(whole["track"][cycles], 360.0)),
                      "groundSpeedMps": files.unrounded(whole["ground_speed"][cycles]),
                      "verticalRateMps": files.unrounded(whole["vertical_rate"][cycles]), **air},
            "attitude": attitude_payload(executor_attitude(flown, j, cycles, aero)), "envelopes": judged}


#: How far a closed-loop sentence flown again may lie from its stored states (each 2 s row's position and height).
#: The stored sentences of `instruction_language/v24_20261101` were flown by the executor before D293 (its observer,
#: kept by the user's leave), and today's executor flies them a few millimetres apart (2026-11-12: 1.7 and 8.6 mm at
#: KRDU); D293's measurement on the 285 reference flights found at most 0.25 m. A Training set holds the flight that
#: today's executor flies (the live executor checks a segment against the stored states within this bound too); a flight farther
#: than this bound or flown to another outcome is left out of the set and named in it (`ChangedFlight`). The user,
#: 2026-11-12 (vocabulary D305).
STORED_SENTENCE_BOUND_M = 0.25


@dataclass(frozen=True)
class ChangedFlight:
    """A flight that today's executor flies otherwise than its stored closed-loop sentence at one Δ: farther than
    `STORED_SENTENCE_BOUND_M` from its stored states or to another outcome. A Training set leaves it out and names it
    (``changedByExecutor``)."""

    dataset_id: str
    row_interval_s: float
    apart_m: float
    stored: str
    flown: str

    def to_json(self) -> dict[str, Any]:
        return {"datasetId": self.dataset_id, "rowIntervalS": self.row_interval_s, "apartM": round(self.apart_m, 4),
                "storedOutcome": self.stored, "flownOutcome": self.flown}


def flown_again(flown: Flown, j: int, part: replay.Batch, sentence: ClosedLoopSentence, spec: VocabularySpec
                ) -> ClosedLoopSentence:
    """The stored closed-loop sentence ``j`` with its flown 2 s rows (from the first predicted step) the ones flown
    again, read as the closed-loop reading reads its rows (`start.state_rows` of the executor's reading in the airport
    frame): the sentence today's executor flies (D305); its observed rows before the first predicted step as stored."""
    rows = flown_states_row_cycles(sentence, flown.cycle_s, spec.step_s)
    charts = AirportCharts.of([part.geometries[j]], dtype=torch.float64, device=torch.device("cpu"))
    again = state_rows(read_rows(flown.states[j: j + 1, rows].cpu().numpy(), charts))[0]
    states = sentence.rows.states.copy()
    states[len(states) - len(again):] = again
    return replace(sentence, rows=replace(sentence.rows, states=states))


def changed_flight(flown: Flown, j: int, verdict: Verdict, part: replay.Batch, sentence: ClosedLoopSentence,
                   spec: VocabularySpec) -> ChangedFlight | None:
    """The closed-loop sentence ``j`` flown again (`flown_again`) against its stored states on every 2 s row and its
    stored outcome (the landing judge's): None when it lies within `STORED_SENTENCE_BOUND_M` of them and ends the same,
    else what changed. A state that is not finite is refused by name (a dynamics failure the stored sentence did not
    have)."""
    again = flown_again(flown, j, part, sentence, spec).rows.flown_states[:, :3]
    apart = float(np.abs(again - sentence.rows.flown_states[:, :3]).max())
    if not np.isfinite(apart):
        raise ValueError(f"{part.signals[j].dataset_id}: flown again to a state that is not finite")
    if apart <= STORED_SENTENCE_BOUND_M and verdict.outcome == sentence.withheld.outcome:
        return None
    return ChangedFlight(part.signals[j].dataset_id, part.row_interval_s, apart, sentence.withheld.outcome,
                         verdict.outcome)


def replay_payload(flown: Flown, j: int, verdict: Verdict, part: replay.Batch, aero: np.ndarray, words: Words
                   ) -> dict[str, Any]:
    """The closed-loop sentence flown again (module docstring; checked against its stored one by `changed_flight`):
    its block (`flown_sentence`: the flight to its outcome, a dynamics failure's failed state left out, as the live
    executor draws it) and stage A's own fields: whether it flew the sentence and the words not reached."""
    geometry = part.geometries[j]
    block = flown_sentence(flown, j, geometry, part.signals[j], part.sentences[j].grid, part.sentences[j].positions,
                           part.row_interval_s, aero, words,
                           outcome=verdict.outcome, end_cycle=verdict.end_row,
                           last_cycle=training_flights.last_state_cycle(verdict.outcome, verdict.end_row),
                           crossing=training_flights.crossing_payload(verdict, flown, j, geometry),
                           flown_wind=FlownWind.of(part.flight_winds(), j))
    return {**block, "flewTheSentence": bool(verdict.flew_the_sentence),
            "notReached": 0 if verdict.words is None else int(verdict.words["not_reached"])}


def closed_loop_payload(stored: ClosedLoopSentence, replayed: dict[str, Any], interval_s: float,
                        geometry: AirportGeometry, words: Words) -> dict[str, Any]:
    """A closed-loop sentence as the Training view draws it: its rows, and — for the view's readouts, never a model's
    input — what is withheld."""
    sentence, withheld = stored.rows, stored.withheld
    states = sentence.states
    lat, lon = geometry.frame.latlon_from_horizontal(states[:, 0], states[:, 1])
    return {"rowIntervalS": interval_s, "firstRow": sentence.first_row, "startRow": sentence.start,
            # the row of ``states`` the executor flew from (the first predicted step; the replay's cycle 0)
            "flownFromRow": int(np.flatnonzero(sentence.on_interval)[sentence.start]),
            "words": sentence.grid.astype(int).tolist(), "events": events(sentence.grid, sentence.correction, geometry, words),
            "states": {"rows": len(states), "eM": files.rounded(states[:, 0], 1), "nM": files.rounded(states[:, 1], 1),
                       "latDeg": files.rounded(lat, 7), "lonDeg": files.rounded(lon, 7),
                       "heightMslM": files.rounded(states[:, 2], 1), "trackDeg": files.rounded(states[:, 3], 2),
                       "groundSpeedMps": files.rounded(states[:, 4], 2), "verticalRateMps": files.rounded(states[:, 5], 2),
                       "onInterval": [int(v) for v in sentence.on_interval]},
            "lateralM": files.nullable(withheld.lateral_m, 1), "verticalM": files.nullable(withheld.vertical_m, 1),
            "uncorrectable": withheld.uncorrectable.astype(int).tolist(),
            "observedRow": [int(v) for v in withheld.observed_row], "matchedRow": files.rounded(withheld.matched_row, 2),
            "timedOut": bool(withheld.timed_out), "replay": replayed}


# ---- the set's head
def vocabulary_block(spec: VocabularySpec, words: Words) -> dict[str, Any]:
    """The vocabulary block of a Training set: refused by name. The four-column vocabulary (no angle column, no leads,
    positions) has no Training-view format yet: the frontend's step comes after stage B, on the user's word
    (notes/two_tier4_offset_stage_b_handover.zh.md §4 step 4)."""
    raise ValueError("the Training sets of the four-column vocabulary wait for the frontend step (stage B handover §4 "
                     "step 4): no export before it")


def runway_hae_minus_msl_m(runway_ends_from: dict[str, str], geometry: AirportGeometry) -> dict[str, float]:
    """Each published runway's HAE − MSL offset at ``geometry``'s airport, metres by ident, from the CIFP its candidates
    were read from (the artefact's ``signals.json`` ``runway_ends_from``, refused unless the CIFP is that file, by
    sha256): what the data plane subtracts from the reported heights of a flight landing on it or departing from it
    (`flight_scenarios.datum`). A flight's MSL height plus its runway's offset is the height its aircraft reported — the
    ellipsoid height Cesium draws in. Every runway, not only the candidates: a recorded departure's runway need not be a
    candidate (`recorded_traffic_kinds.md` §2). Refused by name for a candidate the published data gives no offset (a
    candidate needs no arrival, so the arrival manifest's runway targets cannot give it). The runway configuration's
    bytes are not checked: it gives the runway ends, not an offset (every runway fact comes from the CIFP), and a
    candidate not in it is refused below."""
    if file_sha256(CIFP_FILE) != runway_ends_from["cifp_sha256"]:
        raise ValueError(f"{CIFP_FILE} is not the CIFP the artefact's candidates were read from "
                         f"(sha256 {runway_ends_from['cifp_sha256'][:12]} recorded)")
    published = {str(runway.ident).upper(): float(runway.hae_minus_msl_m)
                 for runway in load_airport(geometry.code, config_file=RUNWAY_THRESHOLDS_CONFIG, cifp_file=CIFP_FILE).runways}
    missing = [c.ident for c in geometry.candidates if c.ident not in published]
    if missing:
        raise ValueError(f"{geometry.code}: the published runway data gives no height offset for candidate(s) {missing}")
    return published


def candidate_hae_minus_msl_m(runway_ends_from: dict[str, str], geometry: AirportGeometry) -> dict[str, float]:
    """Each candidate's HAE − MSL offset, metres by ident (`runway_hae_minus_msl_m`, the candidates only)."""
    published = runway_hae_minus_msl_m(runway_ends_from, geometry)
    return {c.ident: published[c.ident] for c in geometry.candidates}


def candidates_block(geometry: AirportGeometry, hae_minus_msl_m: dict[str, float]) -> list[dict[str, Any]]:
    out = []
    for index, candidate in enumerate(geometry.candidates):
        lat, lon = geometry.frame.latlon_from_horizontal(candidate.threshold_e_m, candidate.threshold_n_m)
        path = candidate.vertical_path
        out.append({"index": index, "ident": candidate.ident, "thresholdEM": round(candidate.threshold_e_m, 1),
                    "thresholdNM": round(candidate.threshold_n_m, 1), "latDeg": round(float(lat), 7),
                    "lonDeg": round(float(lon), 7), "courseDeg": round(candidate.course_deg, 3),
                    "elevationM": round(candidate.elevation_m, 2), "lengthM": round(candidate.length_m, 1),
                    "haeMinusMslM": hae_minus_msl_m[candidate.ident],
                    "verticalPath": {"crossingHeightM": path.crossing_height_m, "glidepathDeg": path.glidepath_deg,
                                     "decisionHeightM": path.decision_height_m}})
    return out


FORMATS = {"spec": SPEC_SCHEMA, "sentences": SENTENCES_SCHEMA, "closedLoop": CLOSED_LOOP_SCHEMA,
           "candidates": CANDIDATES_SCHEMA, "executorSpec": EXECUTOR_SPEC_SCHEMA}


def airport_head(geometry: AirportGeometry, hae_minus_msl_m: dict[str, float], words: Words, cycle_s: float
                 ) -> dict[str, Any]:
    """The part of a set's head that every stage's sample has, in its order: the vocabulary, the
    executor's control cycle (a replay's ``endCycle`` and a DA point's ``cycle`` count these), the airport frame and the
    candidates with their HAE − MSL."""
    return {"vocabulary": vocabulary_block(words.spec, words), "executor": {"cycleS": cycle_s},
            "airportFrame": {"code": geometry.code, "lat": geometry.frame.lat0, "lon": geometry.frame.lon0,
                             "elevationM": geometry.elevation_m},
            "candidatesSha256": files.candidates_sha256(geometry),
            "candidates": candidates_block(geometry, hae_minus_msl_m)}


def sample_of(set_id: str, geometry: AirportGeometry, hae_minus_msl_m: dict[str, float], source: dict[str, Any],
              cohort: dict[str, Any], words: Words, cycle_s: float, flights: list[dict[str, Any]]) -> dict[str, Any]:
    """A set's sample: its head (formats, source, cohort, vocabulary, the airport frame, the candidates with their
    HAE − MSL) and its flights, each given its runway's HAE − MSL (the height its observed track is drawn at, and every
    flown track of it)."""
    for flight in flights:
        flight["haeMinusMslM"] = hae_minus_msl_m[flight["runway"]]
    return {"schema": files.SAMPLE_SCHEMA, "setId": set_id, "airport": geometry.code, "readingRule": READING_RULE,
            "formats": FORMATS, "source": source, "cohort": cohort,
            **airport_head(geometry, hae_minus_msl_m, words, cycle_s), "flights": flights}


def index_entry(set_id: str, name: str, sample: dict[str, Any]) -> dict[str, Any]:
    """A set as its airport's index lists it, under the ``name`` its exporter gave it."""
    return {"id": set_id, "name": name, "kind": files.SET_KIND, "readingRule": READING_RULE,
            "title": f"{READING_RULE} · closed loop at Δ 2/4/8 s · train + select",
            "file": f"{set_id}/{files.SAMPLE_FILE}", "flights": len(sample["flights"]), "formats": sample["formats"],
            "cohort": sample["cohort"], "source": sample["source"]}


def heads(flights: training_flights.SetFlights, stored: dict[int, ClosedLoopSentence], split: str,
          geometry: AirportGeometry, words: Words) -> dict[str, dict[str, Any]]:
    """Each flight's head (`flight_head`) by dataset id: its stratum its stored closed-loop sentence's (the sentence
    file's) and its kind whether that sentence says a go-around."""
    drawn, out = flights.drawn, {}
    for j, (index, flight, series, reading) in enumerate(zip(drawn.indices, drawn.signals, drawn.series,
                                                             flights.readings)):
        sentence = stored[index]
        said_go_around = bool((sentence.rows.grid[:, RUNWAY] == RUNWAY_GO_AROUND).any())
        out[flight.dataset_id] = flight_head(flight, series.scenario.source["flight_key"], split,
                                             sentence.withheld.stratum, KINDS[said_go_around], drawn.groups[j], reading,
                                             geometry, observed_attitude(series), words,
                                             flights.winds.of(flight.airport))
    return out


@dataclass(frozen=True)
class SplitFlights:
    """`split_flights`' answer: the payloads of the flights kept, in the order chosen, their airport's geometry, and
    the flights left out because today's executor flies one of their sentences otherwise (`changed_flight`)."""

    payloads: list[dict[str, Any]]
    geometry: AirportGeometry
    changed: list[ChangedFlight]

    def kept(self, chosen: Sequence[str]) -> list[str]:
        """The ids of ``chosen`` that were kept, in that order."""
        left = {c.dataset_id for c in self.changed}
        return [d for d in chosen if d not in left]


def split_flights(instructions: Path, split: str, chosen: list[str], intervals: tuple[float, ...], params: Any,
                  words: Words, *, device: torch.device) -> SplitFlights:
    """The payloads of the flights ``chosen`` of ``split`` (one airport's; any split), in that order: each one's head
    (`flight_head`, its stratum the stored sentence's at the first Δ given, and its kind whether that closed-loop
    sentence says a go-around) and its closed-loop sentence at
    each Δ of ``intervals``, flown again and checked against its stored states and outcome (`changed_flight`); a flight
    that today's executor flies otherwise at any Δ is left out and named (`SplitFlights.changed`). Shared with the
    Training exports of the prior and of stages C and D."""
    spec = words.spec
    if not intervals or not chosen:
        raise ValueError(f"{split}: split_flights needs at least one row interval and one flight")
    flights = training_flights.open_flights(instructions, split, chosen, words)
    drawn = flights.drawn
    airports = sorted({flight.airport for flight in drawn.signals})
    if len(airports) != 1:
        raise ValueError(f"{split}: the chosen flights land at {airports}, not at one airport")
    geometry = drawn.geometries[airports[0]]
    having = [closed_loop_indices(instructions, split, interval, spec) for interval in intervals]
    missing = sorted(flight.dataset_id for index, flight in zip(drawn.indices, drawn.signals)
                     if any(index not in one for one in having))
    if missing:
        raise ValueError(f"{split}: {missing[:3]} have no closed-loop sentence at every row interval of {list(intervals)}")
    per_flight: dict[str, dict[str, Any]] = {}
    changed: list[ChangedFlight] = []
    for interval in intervals:          # one Δ's sentences of the chosen flights, read at a time
        stored = training_flights.stored_closed_loop(instructions, split, interval, words, places=drawn.indices)
        if not per_flight:
            per_flight = heads(flights, stored, split, geometry, words)
        batch, sentences = training_flights.closed_loop_batch(instructions, split, flights, stored, interval, params,
                                                              words)
        del stored
        flown, verdicts = replay.fly_batch(batch, params, words, device=device)
        aero = batch.inputs(params.start_rule, device, params.airframe).aero_params.cpu().numpy()
        for j, (flight, verdict) in enumerate(zip(batch.signals, verdicts)):
            found = changed_flight(flown, j, verdict, batch, sentences[j], spec)
            if found is not None:
                changed.append(found)
                continue
            replayed = replay_payload(flown, j, verdict, batch, aero[j], words)
            per_flight[flight.dataset_id]["closedLoop"][f"{interval:g}"] = closed_loop_payload(
                flown_again(flown, j, batch, sentences[j], spec), replayed, interval, geometry, words)
    left = {c.dataset_id for c in changed}
    return SplitFlights([per_flight[d] for d in chosen if d not in left], geometry, changed)


def build_airport(airport: str, instructions: Path, params: Any, words: Words, *, per_stratum: int,
                  seed: int, device: torch.device) -> dict[str, Any]:
    """The airport's set payload (without its head): its flights, its geometry, each split's count of flights kept and
    the flights left out as today's executor flies them otherwise (`split_flights`)."""
    flights_out: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    changed: list[ChangedFlight] = []
    geometry: AirportGeometry | None = None
    for split in files.SPLITS:
        labelled = load_sentences(instructions, split, words.spec, ("signal_index",))
        strata = dict(zip(labelled["signal_index"].tolist(), labelled["stratum"].tolist()))
        chosen = choose([closed_loop_indices(instructions, split, interval, words.spec) for interval in ROW_INTERVALS_S],
                        strata, signals_flights(instructions, split), airport, per_stratum, seed)
        found = split_flights(instructions, split, chosen, ROW_INTERVALS_S, params, words, device=device)
        flights_out += found.payloads
        counts[split] = len(found.payloads)
        changed += found.changed
        geometry = found.geometry
    return {"flights": flights_out, "geometry": geometry, "counts": counts, "changed": changed}
