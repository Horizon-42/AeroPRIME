"""The closed-loop reading: the second pass of the instruction labelling (the labeller). It flies each open-loop
instruction sequence (the observed words, the labeller's first pass) with the executor and adds CORRECTION WORDS where the
flown path leaves the observed one; the result is the labelled instruction sequence (the closed-loop sentence), and the
prior trains on the flown states of these sentences. The corrections — the matched point, the errors and tolerances,
the corrector of a row, the check of the due errors — are in `corrector`; this module holds the flight, the reading of a batch, its
conformance and its replay.

THE FLIGHT. A batch of sentences on one row interval Δ (`replay.batch_of`) is flown from the FIRST PREDICTED STEP, Δ row
``OBSERVATION_S / Δ`` (16 s after the sentence's first Δ row), from its start state there (`flights.start_state`: the
row's position and height, its velocity by the executor spec's start rule from the rows at or before it); the rows
before it stay observed and say nothing, their velocity by the same rule (`flights.observed_rows`). The words are said a
step at a time, as in free generation (`sentence.Spoken`): at each Δ row the reading finds the matched point, decides
the row's words — the observed words the matched point has reached, with the corrections — and the executor hears them
on the cycle that starts the row (the sentence's own clock: a row is Δ seconds). The flight ends at the end of the cycle
in which the executor is done (a crossing, the ground, the dynamics, or the replay's time limit: the remaining observed
time × the timeout factor, `replay.time_limits_s`, and each go-around's extra time), not at the open-loop sentence's
last row: the closed-loop sentence has the flown rows. A sentence that is in a go-around at its first predicted step, or
has fewer than two rows from there, is refused.

WHEN THE OBSERVED WORDS ARE SAID. The observed words are the open-loop reading's at the data's 2 s rows (not the Δ grid
of `labeller.interval`), each with its 2 s time; each says the value at the next step (STEP TARGETS). The observed time
of the matched point is the time at which the observed aircraft was there (`ObservedPath.match`). At each Δ row the
reading says every observed word up to the step row one step before the next Δ row after the matched point's observed
time (`interval.step_target_row`: the words whose values are due at the next Δ row) that was not said before. Of
several words of a column, the last (`last_words`). While the flown aircraft is behind the observed one the observed
words wait; ahead of it, they come sooner. The first predicted step says every column (grammar rule 1). A heading word
is said in the frame where it is heard: the observed word says an absolute track (its class under the course of the
runway in force at its 2 s row), and the row that says it gives the class nearest that track minus the course of the
runway in force at that row — the observed runway words up to there are said with it, the runway column first. A
heading word is said when the observed word in force or the aim changes, and its track differs from the one the
executor holds; a change of runway alone says none (the executor keeps its absolute track).

THE COMPARISON (`ObservedPath.match`). The observed path is the observed flight at the data's 2 s rows, its positions as
observed and its height and track as the labeller reads them (`vocabulary.checks.smooth`). The matched point is the point of
the path nearest the flown position, searched forward from the row before's: the matched segment advances while the next
segment is no farther from the flown position, so a path that crosses itself does not jump. At the matched point the
lateral error e_y is the flown position's distance from the path — from the matched segment, not from its line beyond
it, so a position on the outside of a turn is as far from the path as it is from the turn's vertex — on the right
positive, the vertical error e_h the flown height minus the observed height. A difference along the path (in time) is
not corrected, so the speed words stay the observed ones, within THE SPEED BOUNDS. PAST THE END of the observed path
(an observed slice stops short of the threshold, the flown aircraft flies on to it), off the final, the path goes on
along its last segment's line and e_y is measured against that line, for the readouts only; e_h is NaN there (no observed height: the slope of
one 2 s segment is no measurement), the reading says no correction, a correction in force ends, and the rows count as
rows without correction. On the final the errors have the runway's references there (below).

ON THE FINAL: while the observed aircraft is on a final descent (the labeller's `Reading.final_rows`: from the row
the descent to the end of its approach is said; no word says it, and neither the model nor the executor reads it) and the observed heading word in force says the course of the runway in
force (the observed aircraft is lined up on its final), e_y is the flown position's distance right of that runway's
extended centreline; e_h is the flown height above that runway's published glidepath
(`vocabulary.airport.published_glidepath_height_m`: LTP + TCH at the threshold, the evaluation's reference there;
`Corrector.final_runway`, `final_errors`). The corrections there aim at the centreline and the glidepath, not at the
observed path: a prior sees the centreline and the glidepath and never the observed path, and against them corrections
that follow the observed path are soft (readouts `2026-10-13_b15_prior.zh.md`, `2026-10-14_glidepath_labels.zh.md`).
These references go on past the end of the observed path, so on the final the corrections go on to the threshold. The
matched point is unchanged: it times the observed words.

THE TOLERANCES, with Y the lateral tolerance in force (`lateral_tolerance_m`) and H the vertical tolerance in force
(`vertical_tolerance_m`): `closed_loop_final_lateral_m` (Y_final) and `closed_loop_final_vertical_m` (H_final) on a
final descent (`Reading.final_rows`, the labeller's) and `closed_loop_lateral_m` and `closed_loop_vertical_m`
elsewhere. The corrections read none; the readouts count the rows outside them (`outside_rows`).

STEP TARGETS (notes/two_tier4_offset_stage_b_handover.zh.md §2.3; `Corrector`). Each word says the value at the next
step. Neither column is corrected against a tolerance:

- the altitude (an angle class; the user, 2026-12-07): the corrector's path angle, said, is the straight line from the
  FLOWN height to the observed target (the observed height at the next step, `vocabulary.interval.step_target_m`) over
  the distance one step flies at the flown ground speed; where the observed words say the final line (`Reading.final_angle_row`) and the errors are read on the
  final, the angle from the flown position to the final's aim point, its published glidepath's point at the threshold
  (`corrector.aim_point`; the user, 2026-12-04: an error is closed over the distance left, whatever the step). The angle
  turns from the flown path angle by at most what the executor's normal acceleration turns in the step (not varied),
  within the labels' share of the flyable angles (`VocabularySpec.flyable_angles_deg`; the user 2026-12-05: the weakest
  drawn executor follows the labels too) — `vocabulary.reach.step_angles_deg` —, and into the angles the masks permit
  (`corrector` THE MASKS); a new angle is said only where it differs from the one in force by `angle_hold_deg` or more
  (`corrector` ANGLE CLASSES). The executor flies the angle said (THE ANGLE LAW, `executor.vertical`). Under an
  observed level run the observed level class, captured by the executor; the flown sentence is refused where a level
  captured (within `vocabulary.words.DUE_ERROR_MAX_M` of it, its vertical rate within
  `VocabularySpec.level_off_rate_mps`) is left by more than that distance (`corrector.due_errors_m`). The grammar reads every
  row with the row's interval (grammar rule 3);
- the heading: at every row it turns toward the reference point `corrector.LATERAL_LOOKAHEAD_M` ahead (the user
  2026-12-04; a fixed 2.5° turn left flights that joined the final far off still off) — on the final, where the aim is
  read, from the course plus the observed drift toward the centreline point (the threshold when nearer); before it, from
  the observed word's track toward the observed path's; past the end of the observed path off the final, the observed
  word.

THE SPEED BOUNDS (the user, 2026-12-01: the labels keep within the speed masks of generation, rules 101 and 106 of
`vocabulary.masks.speed`; stricter than the floor's mask, which never masks "unchanged": a label's word IN FORCE is held
at or above the floor). Each row's speed word in force is the observed one, unless it lies outside the flight's
approach-speed window (`Loop.approach_window`: its flown type's at the mass the executor flies it at): below the floor
(the lower edge plus `vocabulary.masks.speed.SPEED_FLOOR_MARGIN_MPS`) anywhere, or above the ceiling on the final
(`masks.speed.ceiling_binds`) — inside the region of the runway in force before the row (`masks.procedure.Final.inside`,
the airport's finals `labeller.procedure.airport_finals`) and out of a go-around. There the nearest word within the
window is in force instead (`masks.speed.bounded_speed_value`), said when it changes and counted as a correction. The
edges are in the words' own speed: the indicated airspeed under an air-referenced vocabulary, else the true airspeed at
the flown height (`ApproachWindow.edges_mps`, as `campaign.speaking_loop` reads them). A type with no published approach
speed has no bound. Without the bounds, a 465-flight sample of v29 at Δ 2 s landed 87 % (with them 99 %, as v28): most
speed corrections are the ceiling's (on select at 2 s, 4221 of 4263; the said word a median 10 m/s under the observed
one).

THE ALTITUDE BOUNDS (the user, 2026-12-06): the labels keep within the procedure masks' altitude bounds of the speaking
loop (`corrector` THE MASKS), the rules of `LABEL_CONTRACT`. Each flight has its own masks (`ProcedureMasks`), their
state taken on over the observed Δ rows before the first predicted step (out of G) and then over the flown rows, as
the speaking loop takes it on: `track` before a row with G before it, `after_row` after it with G after its runway word.

POSITIONS (`vocabulary.positions`; `corrector` module docstring): the observed words carry their positions, a
correction is an exact value said as a class and its position (the position alone under the class in force), and the
executor flies each class at its position. The words said and their positions are the closed-loop sentence's.

A correction word is an ordinary word of its column: the grammar (`vocabulary.grammar`) reads every row, and a row it
refuses refuses the flight (counted by reason). A class equal to the
one in force is not said (the sentence's own rule, `labeller.sentence`); a new altitude position alone is said under
the class in force (`corrector` ANGLE CLASSES, LEVEL CLASSES). The capture, the runway words and the go-around
rows are the open-loop reading's; the executor reads only words.

THE RESULT (`ClosedLoopSentence`): the said words from the first predicted step (each word the reading added marked a
correction: every word that is not an observed word said at its row), the states on the data's 2 s rows from the
sentence's first row to its last said row, the Δ rows marked — observed before the first predicted step, flown from it
(position in the airport frame, MSL height, track, ground speed, vertical rate; a flown 2 s row between two Δ rows is
the executor's state at the end of its cycle there) — e_y and e_h at each said row (the ones the corrections read: from
the observed path, or on the final from the centreline and the glidepath), the matched point's observed time and the
last 2 s row whose observed words have been said at each row, whether its outcome is a timeout, and its OUTCOME (the
judge's, `judge.outcome_of`, on what the reading's executor flew from the first predicted step to its end). Flown again
from the same state on its own rows (the replay: `replay_batch`, under the same time limit), a closed-loop sentence
gives the same states on every 2 s row.

Design: vocabulary.md §4.9, §7.2 (D32, D34, D42, D44, D45, D46, D51, D53, D58, D66, D67, D69, D73, D74, D77, D83, D90,
D201, D203, D227, D228, D229); prior.md §2.
"""

from __future__ import annotations

import json
import math
import platform
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from ts_transformer.autopilot import replay
from ts_transformer.autopilot.conformance import DEVICE, ROUNDOFF, STATE_BOUND_M
from executor.corrector import (
    NO_AIM, AltitudeBounds, Corrector, ObservedPath, aim_point, due_errors_m, final_errors, lateral_tolerance_m,
    observed_tracks, require_due, vertical_tolerance_m,
)
from executor.inputs import FlightInputs
from labeller.flights import flight_inputs, observed_rows
from landing_judge import LANDED, TIMEOUT
from executor.params import ExecutorParams
from executor.variation import Variation, at_floor
from ts_transformer.autopilot.replay import Batch, subset
from executor.spec import params_sha256
from ts_transformer.autopilot.start import Loop, start_row
from labeller.artefact import (
    CLOSED_LOOP_DIRECTORY,
    STATE_COLUMNS,
    ClosedLoopSentence,
    SentenceRows,
    Withheld,
    reference_artefact,
)
from vocabulary.interval import in_force, interval_rows, on_interval_rows, step_target_row
from labeller.procedure import airport_finals
from labeller.read import Reading, truncated
from vocabulary.masks.contracts import DEFAULT_CONTRACT
from vocabulary.masks.procedure import ProcedureMasks, ProcedureRules
from vocabulary.masks.speed import ceiling_binds
from vocabulary.positions import positions_in_force
from vocabulary.checks import smooth
from vocabulary.records import Refused
from labeller.readout import stratum
from vocabulary.words import ALTITUDE, COLUMNS, HEADING, RUNWAY, RUNWAY_GO_AROUND, UNCHANGED, Words, wrap180
from io_utils import utc_now


def first_predicted_rows(batch: Batch, step_s: float) -> list[int]:
    """Each flight's first predicted step: the 2 s row of its observed flight (from row 0) the closed loop starts at."""
    every, start = interval_rows(batch.row_interval_s, step_s), start_row(batch.row_interval_s)
    return [s.first_row + start * every for s in batch.sentences]


def start_inputs(batch: Batch, params: ExecutorParams, step_s: float, *, device: torch.device) -> FlightInputs:
    """Every flight's physical context at its first predicted step (`flights.flight_inputs` at that 2 s row,
    `first_predicted_rows`; its start state by the executor spec's start rule)."""
    return flight_inputs(batch.series, batch.observed, first_predicted_rows(batch, step_s), batch.geometries,
                         params.start_rule, device=device, airframe=params.airframe)


def _rows(inputs: FlightInputs, flights: list[int]) -> FlightInputs:
    return FlightInputs(**{f.name: getattr(inputs, f.name)[flights] for f in fields(FlightInputs)})


def refusal(sentence: replay.Sentence, reading: Reading, row_interval_s: float, words: Words) -> Refused | None:
    """Why a sentence cannot be read in closed loop before it is flown, or None (module docstring): fewer than two Δ
    rows from the first predicted step, or a go-around in force in the words the first predicted step says."""
    start = start_row(row_interval_s)
    if len(sentence.grid) - start < 2:
        return Refused("too short for the closed loop", f"{len(sentence.grid)} rows of {row_interval_s:g} s")
    every = interval_rows(row_interval_s, words.spec.step_s)
    first = min(sentence.first_row + step_target_row(start * every, every), len(reading.words) - 1)
    if in_force(reading.words)[first, RUNWAY] == RUNWAY_GO_AROUND:
        return Refused("go-around at the first predicted step", f"row {start} of {row_interval_s:g} s")
    return None


def refusals(batch: Batch, words: Words) -> list[Refused | None]:
    """`refusal` of every flight of ``batch``, in its order."""
    return [refusal(s, r, batch.row_interval_s, words) for s, r in zip(batch.sentences, batch.readings, strict=True)]


def crossing_deviation(crossing: dict[str, Any] | None) -> dict[str, float]:
    """``crossing_lateral_m`` and ``crossing_vertical_m`` of a `Withheld`: the evaluation's deviations at an approach
    crossing (`landing_judge.landing_verdict`), NaN where the judge reads no approach crossing."""
    if crossing is None or "evaluation" not in crossing:
        return {"crossing_lateral_m": math.nan, "crossing_vertical_m": math.nan}
    return {"crossing_lateral_m": float(crossing["evaluation"]["lateral_m"]),
            "crossing_vertical_m": float(crossing["evaluation"]["vertical_m"])}


#: The contract whose procedure masks bound the labels' altitude targets (THE ALTITUDE BOUNDS): the default, the one a
#: base's free generation speaks under (the user, 2026-12-06).
LABEL_CONTRACT = DEFAULT_CONTRACT


def row_bounds(masks: ProcedureMasks, state: np.ndarray, elevation_m: float,
               air: tuple[np.ndarray, np.ndarray, np.ndarray] | None) -> AltitudeBounds:
    """One aircraft's altitude bounds at the state row ``state`` (`STATE_COLUMNS`; its masks' state taken on to the
    row), as the corrector reads them (`corrector.AltitudeBounds`); ``air``: under an air-referenced vocabulary its
    airspeed and the wind at it (`FlightWinds.air_motion`, one flight), as the speaker's masks read them."""
    e, n, height, track, speed = (np.array([float(state[c])]) for c in (0, 1, 2, 3, 4))
    height = height - elevation_m

    def bounds(runway: int, go_around: bool, altitude: int, heading: int) -> tuple[float, float]:
        floor, ceiling = masks.bounds(np.array([runway]), np.array([go_around]), e, n, height, speed,
                                      np.array([altitude]), air=air, track_deg=track, heading_said=np.array([heading]))
        return float(floor[0]), float(ceiling[0])
    return bounds


def take_on(masks: ProcedureMasks, state: np.ndarray, elevation_m: float, go_around: bool, *, after: bool) -> None:
    """``masks`` taken on to the state row ``state`` (`STATE_COLUMNS`): `ProcedureMasks.track` before a row
    (``go_around`` G before it), `ProcedureMasks.after_row` after it (``after``; G after its runway word)."""
    e, n, height = (np.array([float(state[c])]) for c in (0, 1, 2))
    (masks.after_row if after else masks.track)(e, n, height - elevation_m, np.array([go_around]))


def read(batch: Batch, inputs: FlightInputs, params: ExecutorParams, words: Words, *, device: torch.device,
         variation_seed: int | None = None, share: float | None = None) -> list[ClosedLoopSentence | Refused]:
    """Every flight of ``batch`` read in closed loop (module docstring), in the batch's order: its sentence, or why it
    has none; ``inputs`` every flight's physical context at its first predicted step (`start_inputs`; any rows for the
    flights `refusal` refuses, which are not flown); ``variation_seed``: the executor's one seed, each flight drawn by
    its ``dataset_id`` (`executor.variation`; None: every flight the weakest draw, `variation.at_floor` — the labels'
    flight); ``share``: the share of the executor's ability the labels use, at least the spec's `ability_share` (None:
    that one; `read_labels`): the weakest draw's floor and the corrector's flyable angles, recorded in each sentence
    (`Withheld.ability_share`)."""
    spec, interval = words.spec, batch.row_interval_s
    every, start = interval_rows(interval, spec.step_s), start_row(interval)
    # the labels are flown by the weakest draw, which every drawn flight can follow (`VocabularySpec.ability_share`)
    if params.variation_floor != spec.ability_share:
        raise ValueError(f"an executor spec of variation floor {params.variation_floor} flies labels of ability share "
                         f"{spec.ability_share}: the closed loop flies the weakest draw at that share")
    if share is not None and not (spec.ability_share <= share <= 1.0 and variation_seed is None):
        raise ValueError(f"a share {share} of the executor's ability: from the spec's {spec.ability_share} to 1, and "
                         f"no variation seed")
    share = params.variation_floor if share is None else share
    weakest = at_floor(replace(params, variation_floor=share))
    out: list[ClosedLoopSentence | Refused | None] = refusals(batch, words)
    flying = [j for j, result in enumerate(out) if result is None]
    if not flying:
        return out  # type: ignore[return-value]
    # each flight's wind from its first predicted step, where the loop starts it (none: a ground-referenced artefact)
    winds = batch.flight_winds(first_predicted_rows(batch, spec.step_s))
    paths, correctors, said, said_at, added, blocked, levelled, reached, matched, errors, states, limits = (
        [] for _ in range(12))
    heights: list[list[float]] = []
    rates: list[list[float]] = []
    between: list[list[np.ndarray]] = [[] for _ in flying]   # the flown 2 s rows since the last Δ row
    for j in flying:
        signals, reading, sentence = batch.signals[j], batch.readings[j], batch.sentences[j]
        span = len(reading.words) - sentence.first_row          # the observed rows the sentence covers
        smoothed = smooth(truncated(signals, span), spec)
        paths.append(ObservedPath(signals.e_m[:span], signals.n_m[:span], smoothed.altitude_m, start * every))
        correctors.append(Corrector(reading.words, reading.positions, reading.final_rows, sentence.first_row,
                                    start * every, every, words,
                                    [candidate.course_deg for candidate in batch.geometries[j].candidates],
                                    smoothed.track_deg if spec.words_frame == "air" else None,
                                    reading.final_angle_row, reading.height_m, reading.distance_m, reading.final_line,
                                    normal_accel_max_mps2=params.normal_accel_max_mps2,
                                    ability_share=share))
        limits.append(replay.time_limit_s(len(reading.words), sentence.first_row + start * every, params, spec.step_s))
        # the observed 2 s rows, their velocity by the start rule
        states.append([*observed_rows(batch.observed[j], sentence.first_row + np.arange(start * every),
                                      params.start_rule, batch.geometries[j])])
        said.append([])
        said_at.append([])
        heights.append([])
        rates.append([])
        added.append([])
        blocked.append([])
        levelled.append([])
        reached.append([])
        matched.append([])
        errors.append([])
    # the most go-arounds a flight can say: its reading's from the first predicted step (the cycles' layout)
    go_arounds = max(int((batch.readings[j].words[batch.sentences[j].first_row + start * every:, RUNWAY]
                          == RUNWAY_GO_AROUND).sum()) for j in flying)
    airports = {batch.geometries[j].code: batch.geometries[j] for j in flying}
    finals_of = {code: airport_finals(geometry) for code, geometry in airports.items()}     # once an airport
    finals = [finals_of[batch.geometries[j].code] for j in flying]
    rules = ProcedureRules.of(LABEL_CONTRACT, interval)
    masks = [ProcedureMasks([finals[f]], words, rules) for f in range(len(flying))]   # THE ALTITUDE BOUNDS
    for f, j in enumerate(flying):                      # the observed Δ rows before the first predicted step
        for state in states[f][::every]:
            take_on(masks[f], state, batch.geometries[j].elevation_m, False, after=False)
    air = spec.words_frame == "air"
    loop = Loop(_rows(inputs, flying), [batch.geometries[j] for j in flying],
                [batch.typecodes[j] for j in flying], limits, params if variation_seed is not None else weakest,
                words, interval_s=interval, most_go_arounds=go_arounds, device=device,   # the start of a closed loop
                variation=None if variation_seed is None else
                Variation(variation_seed, tuple(batch.signals[j].dataset_id for j in flying)),
                winds=None if winds is None else winds.take(flying))
    windows = [loop.approach_window(f) for f in range(len(flying))]     # each flight's, at its mass
    live = np.ones(len(flying), dtype=bool)
    s = 0
    now = loop.rows()
    while live.any():
        step = np.full((len(flying), len(COLUMNS)), UNCHANGED, dtype=np.int64)
        step_at = np.full((len(flying), len(COLUMNS)), np.nan)
        for f, j in enumerate(flying):
            if not live[f]:
                continue
            flown = now[f]
            match = paths[f].match(float(flown[0]), float(flown[1]), float(flown[2]))
            runway = correctors[f].final_runway(match.row)
            if runway is None:
                lateral, vertical = match.lateral_m, match.vertical_m
            else:                                       # on the final: the centreline and the glidepath
                lateral, vertical = final_errors(flown, batch.geometries[j], runway)
            # THE SPEED BOUNDS: the floor everywhere, the ceiling on the final of the runway in force before the row
            floor, ceiling = windows[f].edges_mps(float(flown[2]), air)
            if not ceiling_binds(correctors[f].grammar, finals[f], float(flown[0]), float(flown[1])):
                ceiling = math.nan
            elevation = batch.geometries[j].elevation_m
            grammar = correctors[f].grammar
            take_on(masks[f], flown, elevation, grammar is not None and grammar.go_around, after=False)
            try:
                height = float(flown[2]) - elevation                             # above E, as the grammar reads it
                words_row, positions_row, mask = correctors[f].row(
                    match.row, lateral, height, unmeasured=match.past_end and runway is None,
                    speed_bounds_mps=(floor, ceiling), ground_speed_mps=float(flown[4]),
                    path_angle_deg=-math.degrees(math.atan2(float(flown[5]), float(flown[4]))),
                    aim=NO_AIM if runway is None else aim_point(flown, batch.geometries[j], runway),
                    altitude_bounds=row_bounds(masks[f], flown, elevation, winds.take([j]).air_motion(
                        np.array([s * interval]), flown[None, 2], flown[None, 3], flown[None, 4]) if air else None))
            except Refused as refused:
                out[j] = refused
                live[f] = False
                loop.halt(~live)
                if s == 0:                                  # the cycle starts with every column said
                    held, held_at = correctors[f].held, correctors[f].held_at
                    row = min(step_target_row(start * every, every), len(held) - 1)
                    step[f], step_at[f] = held[row], held_at[row]
                continue
            take_on(masks[f], flown, elevation, correctors[f].grammar.go_around, after=True)
            step[f], step_at[f] = words_row, positions_row
            states[f] += between[f]
            said[f].append(words_row)
            said_at[f].append(positions_row)
            heights[f].append(height)
            rates[f].append(float(flown[5]))                                    # the vertical rate, m/s
            added[f].append(mask)
            blocked[f].append(correctors[f].uncorrectable)
            levelled[f].append(correctors[f].levelled_off)
            reached[f].append(correctors[f].observed_row)
            matched[f].append(correctors[f].matched_row)
            errors[f].append((lateral, vertical))
            states[f].append(flown)
        if not live.any():
            break
        rows, done = loop.step(step, step_at)
        between = [[*rows[f, :-1]] if live[f] else [] for f in range(len(flying))]   # the 2 s rows between two Δ rows
        now = rows[:, -1]
        live &= ~done
        s += 1
    for f, j in enumerate(flying):
        if out[j] is not None:
            continue
        lateral, vertical = (np.array([e[c] for e in errors[f]]) for c in (0, 1))
        reading, signals = batch.readings[j], batch.observed[j]
        grid = np.array(said[f], dtype=np.int16)
        positions = np.array(said_at[f], dtype=np.float64).reshape(-1, len(COLUMNS))
        correction = np.array(added[f], dtype=bool)
        try:                             # each level reached is held (STEP TARGETS)
            require_due(due_errors_m(grid, positions, np.array(heights[f]), np.array(rates[f]), words))
        except Refused as refused:
            out[j] = refused
            continue
        out[j] = ClosedLoopSentence(
            rows=SentenceRows(first_row=batch.sentences[j].first_row, start=start,
                              grid=grid, positions=positions, correction=correction,
                              states=np.array(states[f], dtype=np.float64),
                              on_interval=on_interval_rows(len(states[f]), every)),
            withheld=Withheld(runway=signals.runway, runway_index=reading.runway_index,
                              landing_time_utc=signals.landing_time_utc, capture_row=reading.capture_row,
                              go_around_rows=np.asarray(reading.go_around_rows, dtype=np.int64),
                              stratum=stratum(reading),
                              outcome=loop.outcome(f).outcome,      # the judge's, on what it flew
                              timed_out=loop.outcome(f).outcome == TIMEOUT,     # the judge's too
                              **crossing_deviation(loop.outcome(f).crossing), ability_share=share,
                              lateral_m=lateral, vertical_m=vertical,
                              uncorrectable=np.array(blocked[f], dtype=bool),
                              levelled_off=np.array(levelled[f], dtype=bool),
                              observed_row=np.array(reached[f], dtype=np.int64),
                              matched_row=np.array(matched[f], dtype=np.float64)))
    return out  # type: ignore[return-value]


def read_chunked(batch: Batch, params: ExecutorParams, words: Words, *, chunk: int, device: torch.device,
                 variation_seed: int | None = None, share: float | None = None) -> list[ClosedLoopSentence | Refused]:
    """`read` over ``batch`` in chunks of ``chunk`` flights (each flown on its own executor), in the batch's order."""
    out: list[ClosedLoopSentence | Refused | None] = refusals(batch, words)
    flying = [j for j, result in enumerate(out) if result is None]     # only these have a first predicted step
    for first in range(0, len(flying), chunk):
        members = flying[first: first + chunk]
        part = subset(batch, members)
        for j, result in zip(members, read(part, start_inputs(part, params, words.spec.step_s, device=device), params,
                                           words, device=device, variation_seed=variation_seed, share=share)):
            out[j] = result
    return out  # type: ignore[return-value]


#: The step between the shares of the executor's ability a label is flown at again (`read_labels`).
SHARE_STEP = 0.1


def shares(words: Words) -> list[float]:
    """The shares of the executor's ability the labels are flown at in turn: the spec's `ability_share`, then each
    `SHARE_STEP` more up to 1."""
    out = [words.spec.ability_share]
    while out[-1] + SHARE_STEP < 1.0 - 1e-9:
        out.append(round(out[-1] + SHARE_STEP, 9))
    return out if out[-1] == 1.0 else [*out, 1.0]


def needs_more(result: ClosedLoopSentence | Refused) -> bool:
    """A flight flown again at a larger share: refused (by the closed loop; a flight refused before it is flown is
    refused again, unflown) or not landed."""
    return not isinstance(result, ClosedLoopSentence) or result.withheld.outcome != LANDED


def read_labels(batch: Batch, params: ExecutorParams, words: Words, *, chunk: int, device: torch.device
                ) -> list[ClosedLoopSentence | Refused]:
    """The labels' closed loop (the user, 2026-12-05: "我们的标注 不应该因为执行器能力拒绝航班"): every flight read at the
    spec's `ability_share` (`read_chunked`); one refused or not landed (`needs_more`) read again at the next of
    `shares`, until it lands or the share is 1; each keeps its landed sentence, else its first sentence (the smallest
    share: a sentence every draw can fly; review 2026-12-05: 51 train flights at 8 s landed at no share), else its
    refusal; its share in `Withheld.ability_share`."""
    ladder = shares(words)
    out = read_chunked(batch, params, words, chunk=chunk, device=device, share=ladder[0])
    for share in ladder[1:]:
        again = [j for j, result in enumerate(out) if needs_more(result)]
        if not again:
            break
        for j, result in zip(again, read_chunked(subset(batch, again), params, words, chunk=chunk, device=device,
                                                 share=share)):
            landed = isinstance(result, ClosedLoopSentence) and result.withheld.outcome == LANDED
            if landed or (isinstance(result, ClosedLoopSentence) and not isinstance(out[j], ClosedLoopSentence)):
                out[j] = result
    return out


# ---- the conformance: the closed-loop reading checked by what it reads, as the labeller's and the
# executor's are. A fixed REFERENCE sample — the train split's first `REFERENCE_PER_AIRPORT` flown flights of each
# airport in a permutation seeded by `REFERENCE_SEED`, at every row interval the closed-loop sentences were written at —
# is read by the code that wrote the artefact's closed-loop sentences, in the same run, and stored; the CHECK reads it
# again with the code in the process and compares: the same flights, the same refusals, the same words and corrections,
# and states and errors no further apart than the executor's conformance bound. It runs with the labeller's and the
# executor's checks (`require_conforming_closed_loop`) in the tests, by `learning/run_ts.py conformance` and at the
# start of a campaign — not in every process that reads closed-loop sentences (the user, 2026-11-16: a check of the
# code runs where the code is checked, not in every run); a difference refuses by name. There is no passed record and
# no digest of code.
#: The format of the reference: the words above E, each flight's outcome compared, the closed-loop format v8, and the
#: train flights with a labelled go-around; no digest of code; v9: the words' positions (`vocabulary.positions`).
REFERENCE_SCHEMA = "ts-closed-loop-conformance-reference-v12"   # v10: the labels' shares; v11: four columns; v12: angle words
REFERENCE_SPLIT, REFERENCE_PER_AIRPORT, REFERENCE_SEED = "train", 10, 1337
#: Besides them, up to this many of each airport with a labelled go-around.
REFERENCE_GO_AROUND_PER_AIRPORT = 10
CONFORMANCE = "conformance"


def _reference_results(instructions: Path, params: ExecutorParams, words: Words, intervals: Sequence[float], *,
                       device: torch.device) -> dict[float, tuple[list[str], list[ClosedLoopSentence | Refused]]]:
    drawn, readings = replay.draw_readings(instructions, REFERENCE_SPLIT, words.spec, words,
                                           per_airport=REFERENCE_PER_AIRPORT, seed=REFERENCE_SEED,
                                           groups=(replay.OWN, replay.STAND_IN),
                                           go_around_per_airport=REFERENCE_GO_AROUND_PER_AIRPORT)
    out = {}
    for interval in intervals:
        batch = replay.batch_of(drawn, list(range(len(readings))), readings, interval, words)
        out[interval] = ([s.dataset_id for s in batch.signals],
                         read_labels(batch, params, words, chunk=len(batch.sentences), device=device))
    return out


def _result_json(result: ClosedLoopSentence | Refused) -> dict[str, Any]:
    if isinstance(result, Refused):
        return {"refused": result.reason}
    return {"rows": len(result.rows.grid), "timed_out": result.withheld.timed_out, "outcome": result.withheld.outcome,
            "ability_share": result.withheld.ability_share}


def write_reference(instructions: Path, params: ExecutorParams, words: Words, intervals: Sequence[float], *,
                    git: dict[str, Any], target: Path) -> Path:
    """Write the reference into ``target`` (`CONFORMANCE` inside the closed-loop directory being written), at every row
    interval of ``intervals`` (the closed-loop sentences')."""
    target.mkdir()
    payload: dict[str, Any] = {"schema": REFERENCE_SCHEMA, "written_utc": utc_now(), "git": git,
                               "python": platform.python_version(),
                               "spec_sha256": words.spec.sha256, "executor_params_sha256": params_sha256(params),
                               "split": REFERENCE_SPLIT, "per_airport": REFERENCE_PER_AIRPORT,
                               "go_around_per_airport": REFERENCE_GO_AROUND_PER_AIRPORT, "seed": REFERENCE_SEED,
                               "intervals": {}}
    for interval, (flights, results) in _reference_results(instructions, params, words, intervals,
                                                           device=DEVICE).items():
        payload["intervals"][f"{interval:g}"] = {"flights": flights, "results": [_result_json(r) for r in results]}
        read_ok = [r for r in results if isinstance(r, ClosedLoopSentence)]
        with (target / f"reference_{interval:g}s.npz").open("xb") as handle:
            np.savez_compressed(handle, **_stacked(read_ok))
    (target / "reference.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return target


def _stacked(results: Sequence[ClosedLoopSentence]) -> dict[str, np.ndarray]:
    def cat(name: str, width: int, dtype: Any) -> np.ndarray:
        rows = [getattr(r.rows if hasattr(r.rows, name) else r.withheld, name) for r in results]
        return np.concatenate(rows).astype(dtype) if rows else np.zeros((0, width) if width else 0, dtype=dtype)

    return {"words": cat("grid", len(COLUMNS), np.int16), "positions": cat("positions", len(COLUMNS), np.float64),
            "correction": cat("correction", len(COLUMNS), bool),
            "uncorrectable": cat("uncorrectable", 2, bool), "observed_row": cat("observed_row", 0, np.int64),
            "matched_row": cat("matched_row", 0, np.float64),
            "states": cat("states", len(STATE_COLUMNS), np.float64), "on_interval": cat("on_interval", 0, bool),
            "lateral_m": cat("lateral_m", 0, np.float64),
            "vertical_m": cat("vertical_m", 0, np.float64)}


@dataclass
class Checked:
    flights: int
    largest_state_difference_m: float = 0.0
    mismatches: dict[str, list[str]] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return not self.mismatches


def check(instructions: Path, params: ExecutorParams, words: Words) -> Checked:
    """Read the reference again with the code in this process and compare (the section's comment)."""
    directory = instructions / CLOSED_LOOP_DIRECTORY / CONFORMANCE
    payload = json.loads((directory / "reference.json").read_text(encoding="utf-8"))
    if payload["schema"] != REFERENCE_SCHEMA:
        raise ValueError(f"{directory / 'reference.json'} is not a {REFERENCE_SCHEMA} file")
    if payload["spec_sha256"] != words.spec.sha256 or payload["executor_params_sha256"] != params_sha256(params):
        raise ValueError(f"{directory} was read with another vocabulary spec or executor spec")
    checked = Checked(flights=0)
    intervals = [float(name) for name in payload["intervals"]]
    for interval, (flights, results) in _reference_results(instructions, params, words, intervals,
                                                           device=DEVICE).items():
        stored = payload["intervals"][f"{interval:g}"]
        if flights != stored["flights"]:
            checked.mismatches.setdefault(f"{interval:g} s", []).append(
                "other flights than the reference's: the data moved, or the row interval refuses others")
            continue
        with np.load(directory / f"reference_{interval:g}s.npz") as data:
            reference = {name: data[name] for name in data.files}
        again = _stacked([r for r in results if isinstance(r, ClosedLoopSentence)])
        checked.flights += len(flights)
        for flight, result, expected in zip(flights, results, stored["results"], strict=True):
            if _result_json(result) != expected:
                checked.mismatches.setdefault(f"{flight} at {interval:g} s", []).append(
                    f"{_result_json(result)}, the reference {expected}")
        if checked.mismatches:
            continue
        for name in ("words", "correction", "uncorrectable", "observed_row", "on_interval"):
            if not np.array_equal(again[name], reference[name]):
                checked.mismatches.setdefault(f"{interval:g} s", []).append(f"the {name} differ")
        if any(again[n].shape != reference[n].shape for n in ("states", "lateral_m", "vertical_m", "matched_row")):
            checked.mismatches.setdefault(f"{interval:g} s", []).append("the states have another shape")
            continue

        def apart(a: np.ndarray, b: np.ndarray) -> float:
            """The largest difference, infinite where one is NaN and the other not (both NaN: equal)."""
            if not np.array_equal(np.isnan(a), np.isnan(b)):
                return math.inf
            return float(np.abs(np.nan_to_num(a) - np.nan_to_num(b)).max(initial=0.0))

        if apart(again["positions"], reference["positions"]) > ROUNDOFF:
            checked.mismatches.setdefault(f"{interval:g} s", []).append("the positions differ")
        difference = apart(again["states"][:, :3], reference["states"][:, :3])
        others = max(apart(again[n], reference[n]) for n in ("lateral_m", "vertical_m"))
        # the matched point's observed time, in 2 s rows: a state difference of the bound moves it by far less than a row
        later = apart(again["matched_row"], reference["matched_row"])
        rest = apart(again["states"][:, 3:], reference["states"][:, 3:])
        checked.largest_state_difference_m = max(checked.largest_state_difference_m, difference, others)
        if not (difference <= STATE_BOUND_M and others <= STATE_BOUND_M and rest <= ROUNDOFF and later <= ROUNDOFF):
            checked.mismatches.setdefault(f"{interval:g} s", []).append(
                f"states {difference:.3g} m, errors {others:.3g} m, other columns {rest:.3g}, "
                f"matched times {later:.3g} rows")
    return checked


def require_conforming_closed_loop(instructions: Path, executor: Path) -> tuple[ExecutorParams, dict[str, Any], Words]:
    """The executor spec in ``executor`` opened for ``instructions`` (`replay.open_executor`: the labeller's and the
    executor's checks), refused by name unless the closed-loop reading in this process reads the artefact's closed-loop
    reference as it was read (the section's comment; once a process, as `replay.open_executor`'s): a campaign's start,
    the `conformance` runner and the tests. Returns what `replay.open_executor` returns, its record's ``checks`` with
    the closed loop's."""
    params, record, words = replay.open_executor(executor, instructions)
    key = ("closed_loop", executor.resolve(), instructions.resolve())
    if key not in replay.CHECKED:
        checked = check(reference_artefact(instructions), params, words)      # a test artefact's: its source's
        if not checked.passed:
            shown = "; ".join(f"{name}: {', '.join(problems[:3])}"
                              for name, problems in list(checked.mismatches.items())[:5])
            raise ValueError(f"the closed-loop reading reads {instructions.name}'s closed-loop reference otherwise: {shown}")
        replay.CHECKED[key] = {"flights": checked.flights,
                               "largest_state_difference_m": checked.largest_state_difference_m}
        print(f"checks: the closed-loop reading reads {checked.flights} reference flights as they were read, largest "
              f"state difference {checked.largest_state_difference_m:.2g} m", flush=True)
    return params, {**record, "checks": {**record["checks"], "closed_loop": replay.CHECKED[key]}}, words


def open_closed_loop(instructions: Path, executor: Path) -> tuple[ExecutorParams, dict[str, Any], Words]:
    """The executor spec in ``executor`` opened for ``instructions`` (`replay.open_spec`: refused unless it was measured
    against this artefact's vocabulary), with no check of the code: what every reader of closed-loop sentences opens
    (`require_conforming_closed_loop` runs the checks)."""
    return replay.open_spec(executor, instructions)


def replay_batch(batch: Batch, stored: dict[int, ClosedLoopSentence], words: Words) -> tuple[Batch, int]:
    """``batch``'s flights that have a closed-loop sentence in ``stored`` (`artefact.closed_loop_sentences`), each to
    be flown on it from its first predicted step (its sentence's first row and its observed flight moved there), and how many had none."""
    every, start = interval_rows(batch.row_interval_s, words.spec.step_s), start_row(batch.row_interval_s)
    kept = [j for j, index in enumerate(batch.indices) if index in stored]
    out = subset(batch, kept)
    for position, j in enumerate(kept):
        rows = stored[batch.indices[j]].rows
        grid = rows.grid
        if rows.first_row != batch.sentences[j].first_row:
            raise ValueError(f"{batch.signals[j].dataset_id}: the closed-loop sentence starts at 2 s row "
                             f"{rows.first_row}, the labelled one at {batch.sentences[j].first_row}")
        out.sentences[position] = replay.Sentence(
            grid=grid, positions=rows.positions,
            instructions=replay.instructions_of(grid, rows.positions, batch.geometries[j], words),
            first_row=batch.sentences[j].first_row + start * every)
        out.signals[position] = replay.from_row(batch.signals[j], start * every)
    return out, len(batch.indices) - len(kept)


def heading_lateness_rows(sentence: ClosedLoopSentence, observed: np.ndarray, observed_positions: np.ndarray
                          ) -> np.ndarray:
    """The lateness of each observed heading word a closed-loop sentence says after its first row: the
    matched point's observed time at the row that says it minus the word's 2 s time, in 2 s rows; ``observed`` the
    open-loop reading's words from the sentence's first row and ``observed_positions`` their positions. A row says an
    observed word when it passes a new observed heading word (a class or a position) and says a heading word: while a
    correction is in force, that word is the new word's track moved toward the path, and it comes at the row where the
    observed word is heard."""
    rows = np.arange(len(observed))
    word_row = np.maximum.accumulate(np.where((observed[:, HEADING] != UNCHANGED)
                                             | ~np.isnan(observed_positions[:, HEADING]), rows, 0))
    rows, withheld = sentence.rows, sentence.withheld
    heard = word_row[withheld.observed_row]
    told = (rows.grid[:, HEADING] != UNCHANGED) | ~np.isnan(rows.positions[:, HEADING])
    says = told & np.r_[False, np.diff(heard) != 0]
    return withheld.matched_row[says] - heard[says]


def outside_rows(sentence: ClosedLoopSentence, observed: np.ndarray, observed_positions: np.ndarray,
                 final_rows: np.ndarray, first_row: int, words: Words,
                 courses_deg: Sequence[float]) -> dict[str, np.ndarray]:
    """Read from the stored sentence and its open-loop reading (``observed``, from its row 0; the sentence starts at its
    2 s row ``first_row``; ``final_rows`` its `Reading.final_rows`): the rows where the closed-loop reading permits a correction, those where the flown path is
    outside the tolerance (|e_y| > Y, |e_h| > the vertical tolerance in force at the row; their share is a reading of
    the row-interval ablation), and of those the rows after which no correction TOWARD the path is in force: the heading
    word in force says a track on the path's side of the observed word's (said in the frame of the word in force), the
    altitude word in force says a lower path than the observed one when too high and a higher one when too low — a
    steeper or a shallower angle than an observed angle, a lower or a higher level than an observed level; a row whose
    word in force is of the other kind than the observed one has no direction and counts as not toward. A record, not zero
    by construction: the corrections are limited by the executor's turn and flyable angles. By column, ``lateral`` and
    ``vertical``, each ``[3, M]``."""
    _, _, track = observed_tracks(observed, observed_positions, words, courses_deg)
    grid, withheld = sentence.rows.grid, sentence.withheld
    seen = withheld.observed_row + first_row
    rows = np.arange(len(grid))
    runway = grid[np.maximum.accumulate(np.where(grid[:, RUNWAY] >= 0, rows, 0)), RUNWAY]
    heading_row = np.maximum.accumulate(np.where(grid[:, HEADING] != UNCHANGED, rows, 0))
    course = np.asarray(courses_deg, dtype=np.float64)[runway[heading_row]]    # the frame of the word in force
    placed = positions_in_force(grid, sentence.rows.positions)[:, HEADING]
    said = course + np.array([words.band_value(HEADING, int(c), float(p))
                              for c, p in zip(in_force(grid)[:, HEADING], placed)])
    # the observed word as that frame says it (a class and a position: the track itself, as the vocabulary says it)
    plain = np.array([c + words.band_value(HEADING, *words.word_of_value(HEADING, float(wrap180(a - c))))
                      for a, c in zip(track[seen], course)])
    # right of the path (e_y > 0): a track left of the observed word's; too high (e_h > 0): a lower path
    def heights(classes: np.ndarray, positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Each row's altitude word in force as a height-like value (a level; an angle negated: steeper is lower) and
        whether it is a level."""
        held = list(zip(in_force(classes)[:, ALTITUDE], positions_in_force(classes, positions)[:, ALTITUDE]))
        level = np.array([words.is_level_class(int(c)) for c, _ in held])
        value = np.array([words.band_value(ALTITUDE, int(c), float(p)) for c, p in held])
        return np.where(level, value, -value), level

    observed_value, observed_level = heights(observed, observed_positions)
    said_value, said_level = heights(grid, sentence.rows.positions)
    toward = (np.sign(np.round(wrap180(said - plain), 9)) == -np.sign(withheld.lateral_m),
              (observed_level[seen] == said_level)
              & (np.sign(np.round(observed_value[seen] - said_value, 9)) == np.sign(np.nan_to_num(withheld.vertical_m))))
    final = final_rows[seen]                    # on a final descent at the observed row each row reads
    tolerances = (lateral_tolerance_m(words, final), vertical_tolerance_m(words, final))
    out = {}
    for k, (name, errors) in enumerate((("lateral", withheld.lateral_m), ("vertical", withheld.vertical_m))):
        correctable = ~withheld.uncorrectable[:, k]
        outside = correctable & (np.nan_to_num(np.abs(errors)) > tolerances[k])
        out[name] = np.stack((correctable, outside, outside & ~toward[k]))
    return out
