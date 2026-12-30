"""The closed-loop reading: the second pass of the instruction labelling (the labeller). It flies each open-loop
instruction sequence (the observed words, the labeller's first pass) with the executor and adds CORRECTION WORDS where the
flown path leaves the observed one; the result is the labelled instruction sequence (the closed-loop sentence), and the
prior trains on the flown states of these sentences. The corrections — the rule, the matched point, the errors and
tolerances, the corrector of a row — are in `corrector`; this module holds the flight, the reading of a batch, its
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
of `labeller.interval`), each with its 2 s time. The observed time of the matched point is the time at which the
observed aircraft was there (`ObservedPath.match`). At each Δ row the reading says every observed word whose time is
less than Δ/2 after the matched point's observed time and that was not said before (the Δ grid's own rule,
`labeller.interval.last_heard_row`: a word exactly Δ/2 after waits for the next row): a word comes at the Δ row nearest
the place where the observed aircraft heard it, and its mean lateness is zero. Of several words of a column, the last
(`last_words`). While the flown aircraft is behind the observed one the observed words wait; ahead of it, they come
sooner. The first predicted step says every column (grammar rule 1): the observed words in force before Δ/2 after its
observed time. A heading word is said in the frame where it is heard: the observed word says an absolute track (its
class under the course of the runway in force at its 2 s row), and the row that says it gives the class nearest that
track minus the course of the runway in force at that row — the observed runway words up to there are said with it, the
runway column first. A heading word is said when the observed word in force or the correction changes, and its track
differs from the one the executor holds; a change of runway alone says none (the executor keeps its absolute track).

THE COMPARISON (`ObservedPath.match`). The observed path is the observed flight at the data's 2 s rows, its positions as
observed and its height and track as the labeller reads them (`vocabulary.checks.smooth`). The matched point is the point of
the path nearest the flown position, searched forward from the row before's: the matched segment advances while the next
segment is no farther from the flown position, so a path that crosses itself does not jump. At the matched point the
lateral error e_y is the flown position's distance from the path — from the matched segment, not from its line beyond
it, so a position on the outside of a turn is as far from the path as it is from the turn's vertex — on the right
positive, the vertical error e_h the flown height minus the observed height. A difference along the path (in time) is
not corrected, so the speed words stay the observed ones. PAST THE END of the observed path (an observed slice stops
short of the threshold, the flown aircraft flies on to it), off the final, the path goes on along its last segment's
line and e_y is measured against that line, for the readouts only; e_h is NaN there (no observed height: the slope of
one 2 s segment is no measurement), the reading says no correction, a correction in force ends, and the rows count as
rows without correction. On the final the errors have the runway's references there (below).

ON THE FINAL: while "no level-off" is in force and the observed heading word in force says the course of the runway in
force (the observed aircraft is lined up on its final), e_y is the flown position's distance right of that runway's
extended centreline and ė_y the flown velocity across it; e_h is the flown height above that runway's published
glidepath (`vocabulary.airport.published_glidepath_height_m`: LTP + TCH at the threshold, the evaluation's reference
there) and ė_h the flown vertical rate minus the rate at which the glidepath's height under the aircraft changes
(`Corrector.final_runway`, `final_errors`). The corrections there aim at the centreline and the glidepath, not at the
observed path: a prior sees the centreline and the glidepath and never the observed path, and against them corrections
that follow the observed path are soft (readouts `2026-10-13_b15_prior.zh.md`, `2026-10-14_glidepath_labels.zh.md`).
These references go on past the end of the observed path, so on the final the corrections go on to the threshold. The
matched point is unchanged: it times the observed words.

THE CORRECTIONS (`Corrector`), with Y the lateral tolerance in force (`lateral_tolerance_m`) and H the vertical
tolerance in force (`vertical_tolerance_m`): `closed_loop_final_lateral_m` (Y_final) and `closed_loop_final_vertical_m`
(H_final) while "no level-off" is in force — the final descent, told by the words — and `closed_loop_lateral_m` and
`closed_loop_vertical_m` elsewhere.

THE LEAD. A word said at a Δ row has its full effect one lead later (a heading word: L, `heading_lead_s`; an angle word:
L_γ, `angle_lead_s`), and the next row comes Δ later. Thus the corrections read each error AHEAD, at the rate ė at which
it changes now (`ObservedPath.rates`, on the final `final_errors`: from the flown track, ground speed and vertical
rate). A correction starts on the error Δ/2 + L ahead, e_on = e + ė (Δ/2 + L): the word comes at the Δ row nearest the
time it must be said, as an observed word does. A correction ends on the error Δ/2 + L/2 ahead, e_off = e + ė (Δ/2 +
L/2): the turn back to the observed word takes L, and in that time the aircraft moves half as far as at the rate now. It
ends at the Δ row nearest the time at which the turn back leaves no error, the row where e_off reaches zero or has the
other sign (the end aims at the path, not at a part of the tolerance). With ė = 0 a correction starts on the error now:

- lateral: when |e_y,on| > Y, the heading class one step (5°) from the observed word in force, toward the path (on the
  final, toward the centreline: ON THE FINAL); the observed word again when e_y,off is zero or has the other sign —
  except an OVERSHOOT: e_y,off has the other sign beyond Y, and the opposite correction is said in the same row. A new
  observed heading word does not stop a correction: while one is in force, the row says the new word one class toward
  the path, and that word is a correction; a heading correction in force where "no level-off" is said goes on against
  the tolerance in force at each row;
- vertical: only while a descent class of the observed words is in force — when e_h,on > H (too high above the observed
  path; on the final, above the glidepath: ON THE FINAL) the next steeper descent class, when e_h,on < −H the next
  shallower (none beyond descent 4 or descent 1); while the error ahead on the side the correction answers is more than
  `closed_loop_two_class_factor` × H, two classes where that class exists; the observed class again when e_h,off is zero
  or has the other sign — an overshoot beyond H takes the opposite class in the same row where it exists; a new observed
  altitude or angle word ends a correction (so a correction never runs across a change of the tolerance: the altitude
  word changes there). A level hold and a climb get none. A level reached by a descent says no angle word (the descent
  class stays in force, `labeller.vertical`), so a LEVEL HOLD is the executor's: the level in force captured
  (`vertical.Vertical.captured`, the level-off begun) — there no correction starts and one in force ends (the rounding
  of the level to the grid is not corrected).

THE CORRECTION RULE (`CorrectionRule`; the settings that the relabelling variants changed): four settings, each at its
default the rule above. ``overshoot_flip`` False: an overshoot ends the correction and says no opposite one in the same
row (both columns; a new one may start at the next row). ``start_rate`` "commanded": the lateral start reads ė_y from
the track the executor holds (`Corrector.target_deg`) at the flown ground speed instead of the flown track — the turn
already asked for counts before the aircraft flies it; the end and the vertical column read the flown rates.
``lateral_lead_extra_s``: the heading lead L the corrections read is L plus this (an executor that turns slower takes
longer to show a word's effect). ``end_within``: a correction ends where the error ahead on its side is within this
share of the tolerance in force, not where it reaches the path (0: the end aims at the path; 1: the whole band), both
columns. The closed-loop summary and reference record the rule (``correction_rule``); one written before it reads as the
default rule.

A correction word is an ordinary word of its column: the grammar (`vocabulary.grammar`) reads every row at the flown
height above the airport elevation E, and a row it refuses refuses the flight (counted by reason). A word equal to the
one in force is not said (the sentence's own rule, `labeller.sentence`). The capture, the runway words and the go-around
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
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from ts_transformer.autopilot import replay
from ts_transformer.autopilot.conformance import DEVICE, ROUNDOFF, STATE_BOUND_M
from executor.corrector import (
    CorrectionRule, Corrector, ObservedPath, final_errors, lateral_tolerance_m, observed_tracks, rule_of,
    vertical_tolerance_m,
)
from executor.inputs import FlightInputs
from labeller.flights import flight_inputs, observed_rows
from judge.landing import TIMEOUT
from executor.params import ExecutorParams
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
from vocabulary.interval import in_force, interval_rows, last_heard_row, on_interval_rows
from labeller.read import Reading, truncated
from vocabulary.checks import smooth
from vocabulary.records import Refused
from labeller.readout import stratum
from vocabulary.words import ALTITUDE, ANGLE, COLUMNS, HEADING, RUNWAY, RUNWAY_GO_AROUND, UNCHANGED, Words, wrap180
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


def refusal(sentence: replay.Sentence, reading: Reading, row_interval_s: float, step_s: float) -> Refused | None:
    """Why a sentence cannot be read in closed loop before it is flown, or None (module docstring): fewer than two Δ
    rows from the first predicted step, or a go-around in force in the words the first predicted step says."""
    start = start_row(row_interval_s)
    if len(sentence.grid) - start < 2:
        return Refused("too short for the closed loop", f"{len(sentence.grid)} rows of {row_interval_s:g} s")
    every = interval_rows(row_interval_s, step_s)
    first = min(sentence.first_row + last_heard_row(start * every, every), len(reading.words) - 1)
    if in_force(reading.words)[first, RUNWAY] == RUNWAY_GO_AROUND:
        return Refused("go-around at the first predicted step", f"row {start} of {row_interval_s:g} s")
    return None


def refusals(batch: Batch, step_s: float) -> list[Refused | None]:
    """`refusal` of every flight of ``batch``, in its order."""
    return [refusal(s, r, batch.row_interval_s, step_s) for s, r in zip(batch.sentences, batch.readings, strict=True)]


def read(batch: Batch, inputs: FlightInputs, params: ExecutorParams, words: Words, *, device: torch.device,
         rule: CorrectionRule = CorrectionRule()) -> list[ClosedLoopSentence | Refused]:
    """Every flight of ``batch`` read in closed loop (module docstring), in the batch's order: its sentence, or why it
    has none; ``inputs`` every flight's physical context at its first predicted step (`start_inputs`; any rows for the
    flights `refusal` refuses, which are not flown); the corrections by ``rule``."""
    spec, interval = words.spec, batch.row_interval_s
    every, start = interval_rows(interval, spec.step_s), start_row(interval)
    out: list[ClosedLoopSentence | Refused | None] = refusals(batch, spec.step_s)
    flying = [j for j, result in enumerate(out) if result is None]
    if not flying:
        return out  # type: ignore[return-value]
    paths, correctors, said, added, blocked, reached, matched, errors, states, limits = ([] for _ in range(10))
    between: list[list[np.ndarray]] = [[] for _ in flying]   # the flown 2 s rows since the last Δ row
    for j in flying:
        signals, reading, sentence = batch.signals[j], batch.readings[j], batch.sentences[j]
        span = len(reading.words) - sentence.first_row          # the observed rows the sentence covers
        smoothed = smooth(truncated(signals, span), spec)
        paths.append(ObservedPath(signals.e_m[:span], signals.n_m[:span], smoothed.altitude_m, start * every))
        correctors.append(Corrector(reading.words, sentence.first_row, start * every, every, words,
                                    [candidate.course_deg for candidate in batch.geometries[j].candidates], rule))
        limits.append(replay.time_limit_s(len(reading.words), sentence.first_row + start * every, params, spec.step_s))
        # the observed 2 s rows, their velocity by the start rule
        states.append([*observed_rows(batch.observed[j], sentence.first_row + np.arange(start * every),
                                      params.start_rule, batch.geometries[j])])
        said.append([])
        added.append([])
        blocked.append([])
        reached.append([])
        matched.append([])
        errors.append([])
    # the most go-arounds a flight can say: its reading's from the first predicted step (the cycles' layout)
    go_arounds = max(int((batch.readings[j].words[batch.sentences[j].first_row + start * every:, RUNWAY]
                          == RUNWAY_GO_AROUND).sum()) for j in flying)
    loop = Loop(_rows(inputs, flying), [batch.geometries[j] for j in flying],
                [batch.approach_speeds[j] for j in flying], [batch.typecodes[j] for j in flying], limits, params,
                words, interval_s=interval, most_go_arounds=go_arounds, device=device)   # the start of a closed loop
    live = np.ones(len(flying), dtype=bool)
    s = 0
    now = loop.rows()
    while live.any():
        captured = loop.executor.level_captured
        step = np.full((len(flying), len(COLUMNS)), UNCHANGED, dtype=np.int64)
        for f, j in enumerate(flying):
            if not live[f]:
                continue
            flown = now[f]
            match = paths[f].match(float(flown[0]), float(flown[1]), float(flown[2]))
            runway = correctors[f].final_runway(match.row)
            if runway is None:
                lateral, vertical = match.lateral_m, match.vertical_m
                rates = paths[f].rates(float(flown[3]), float(flown[4]), float(flown[5]))
            else:                                       # on the final: the centreline and the glidepath
                lateral, vertical, rates = final_errors(flown, batch.geometries[j], runway)
            start_lateral = rates[0]
            # the track the executor holds, once a row has said one (the first row reads no error)
            if rule.start_rate == "commanded" and correctors[f].target_deg is not None:
                commanded = flown.copy()
                commanded[3] = correctors[f].target_deg
                start_lateral = (paths[f].rates(*(float(v) for v in commanded[3:6]))[0] if runway is None
                                 else final_errors(commanded, batch.geometries[j], runway)[2][0])
            try:
                height = float(flown[2]) - batch.geometries[j].elevation_m       # above E, as the grammar reads it
                words_row, mask = correctors[f].row(match.row, lateral, vertical, height, holding=bool(captured[f]),
                                                    unmeasured=match.past_end and runway is None, rates_mps=rates,
                                                    start_lateral_mps=start_lateral)
            except Refused as refused:
                out[j] = refused
                live[f] = False
                loop.halt(~live)
                if s == 0:                                  # the cycle starts with every column said
                    held = correctors[f].held
                    step[f] = held[min(last_heard_row(start * every, every), len(held) - 1)]
                continue
            step[f] = words_row
            states[f] += between[f]
            said[f].append(words_row)
            added[f].append(mask)
            blocked[f].append(correctors[f].uncorrectable)
            reached[f].append(correctors[f].observed_row)
            matched[f].append(correctors[f].matched_row)
            errors[f].append((lateral, vertical))
            states[f].append(flown)
        if not live.any():
            break
        rows, done = loop.step(step)
        between = [[*rows[f, :-1]] if live[f] else [] for f in range(len(flying))]   # the 2 s rows between two Δ rows
        now = rows[:, -1]
        live &= ~done
        s += 1
    for f, j in enumerate(flying):
        if out[j] is not None:
            continue
        lateral, vertical = (np.array([e[c] for e in errors[f]]) for c in (0, 1))
        reading, signals = batch.readings[j], batch.observed[j]
        out[j] = ClosedLoopSentence(
            rows=SentenceRows(first_row=batch.sentences[j].first_row, start=start,
                              grid=np.array(said[f], dtype=np.int16), correction=np.array(added[f], dtype=bool),
                              states=np.array(states[f], dtype=np.float64),
                              on_interval=on_interval_rows(len(states[f]), every)),
            withheld=Withheld(runway=signals.runway, runway_index=reading.runway_index,
                              landing_time_utc=signals.landing_time_utc, capture_row=reading.capture_row,
                              go_around_rows=np.asarray(reading.go_around_rows, dtype=np.int64),
                              stratum=stratum(reading),
                              outcome=loop.outcome(f).outcome,      # the judge's, on what it flew
                              timed_out=loop.outcome(f).outcome == TIMEOUT,     # the judge's too
                              lateral_m=lateral, vertical_m=vertical,
                              uncorrectable=np.array(blocked[f], dtype=bool),
                              observed_row=np.array(reached[f], dtype=np.int64),
                              matched_row=np.array(matched[f], dtype=np.float64)))
    return out  # type: ignore[return-value]


def read_chunked(batch: Batch, params: ExecutorParams, words: Words, *, chunk: int, device: torch.device,
                 rule: CorrectionRule = CorrectionRule()) -> list[ClosedLoopSentence | Refused]:
    """`read` over ``batch`` in chunks of ``chunk`` flights (each flown on its own executor), in the batch's order."""
    out: list[ClosedLoopSentence | Refused | None] = refusals(batch, words.spec.step_s)
    flying = [j for j, result in enumerate(out) if result is None]     # only these have a first predicted step
    for first in range(0, len(flying), chunk):
        members = flying[first: first + chunk]
        part = subset(batch, members)
        for j, result in zip(members, read(part, start_inputs(part, params, words.spec.step_s, device=device), params,
                                           words, device=device, rule=rule)):
            out[j] = result
    return out  # type: ignore[return-value]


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
#: train flights with a labelled go-around; no digest of code.
REFERENCE_SCHEMA = "ts-closed-loop-conformance-reference-v8"
REFERENCE_SPLIT, REFERENCE_PER_AIRPORT, REFERENCE_SEED = "train", 10, 1337
#: Besides them, up to this many of each airport with a labelled go-around.
REFERENCE_GO_AROUND_PER_AIRPORT = 10
CONFORMANCE = "conformance"


def _reference_results(instructions: Path, params: ExecutorParams, words: Words, intervals: Sequence[float], *,
                       device: torch.device, rule: CorrectionRule) -> dict[float, tuple[list[str], list[ClosedLoopSentence | Refused]]]:
    drawn, readings = replay.draw_readings(instructions, REFERENCE_SPLIT, words.spec, words,
                                           per_airport=REFERENCE_PER_AIRPORT, seed=REFERENCE_SEED,
                                           groups=(replay.OWN, replay.STAND_IN),
                                           go_around_per_airport=REFERENCE_GO_AROUND_PER_AIRPORT)
    out = {}
    for interval in intervals:
        batch = replay.batch_of(drawn, list(range(len(readings))), readings, interval, words)
        out[interval] = ([s.dataset_id for s in batch.signals],
                         read_chunked(batch, params, words, chunk=len(batch.sentences), device=device, rule=rule))
    return out


def _result_json(result: ClosedLoopSentence | Refused) -> dict[str, Any]:
    if isinstance(result, Refused):
        return {"refused": result.reason}
    return {"rows": len(result.rows.grid), "timed_out": result.withheld.timed_out, "outcome": result.withheld.outcome}


def write_reference(instructions: Path, params: ExecutorParams, words: Words, intervals: Sequence[float], *,
                    git: dict[str, Any], target: Path, rule: CorrectionRule) -> Path:
    """Write the reference into ``target`` (`CONFORMANCE` inside the closed-loop directory being written), at every row
    interval of ``intervals`` (the closed-loop sentences'), read by the correction rule ``rule`` (theirs)."""
    target.mkdir()
    payload: dict[str, Any] = {"schema": REFERENCE_SCHEMA, "written_utc": utc_now(), "git": git,
                               "python": platform.python_version(),
                               "spec_sha256": words.spec.sha256, "executor_params_sha256": params_sha256(params),
                               "split": REFERENCE_SPLIT, "per_airport": REFERENCE_PER_AIRPORT,
                               "go_around_per_airport": REFERENCE_GO_AROUND_PER_AIRPORT, "seed": REFERENCE_SEED,
                               "correction_rule": asdict(rule), "intervals": {}}
    for interval, (flights, results) in _reference_results(instructions, params, words, intervals,
                                                           device=DEVICE, rule=rule).items():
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

    return {"words": cat("grid", 5, np.int16), "correction": cat("correction", 5, bool),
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
    for interval, (flights, results) in _reference_results(instructions, params, words, intervals, device=DEVICE,
                                                           rule=rule_of(payload)).items():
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
            grid=grid, instructions=replay.instructions_of(grid, batch.geometries[j], words),
            first_row=batch.sentences[j].first_row + start * every)
        out.signals[position] = replay.from_row(batch.signals[j], start * every)
    return out, len(batch.indices) - len(kept)


def heading_lateness_rows(sentence: ClosedLoopSentence, observed: np.ndarray) -> np.ndarray:
    """The lateness of each observed heading word a closed-loop sentence says after its first row: the
    matched point's observed time at the row that says it minus the word's 2 s time, in 2 s rows; ``observed`` the
    open-loop reading's words from the sentence's first row. A row says an observed word when it passes a new observed
    heading word and says a heading word: while a correction is in force, that word is the new word one class toward the
    path, and it comes at the row where the observed word is heard."""
    rows = np.arange(len(observed))
    word_row = np.maximum.accumulate(np.where(observed[:, HEADING] != UNCHANGED, rows, 0))
    rows, withheld = sentence.rows, sentence.withheld
    heard = word_row[withheld.observed_row]
    says = (rows.grid[:, HEADING] != UNCHANGED) & np.r_[False, np.diff(heard) != 0]
    return withheld.matched_row[says] - heard[says]


def outside_rows(sentence: ClosedLoopSentence, observed: np.ndarray, first_row: int, words: Words,
                 courses_deg: Sequence[float]) -> dict[str, np.ndarray]:
    """Read from the stored sentence and its open-loop reading (``observed``, from its row 0; the sentence starts at its
    2 s row ``first_row``): the rows where the closed-loop reading permits a correction, those where the flown path is
    outside the tolerance (|e_y| > Y, |e_h| > the vertical tolerance in force at the row; their share is a reading of
    the row-interval ablation), and of those the rows after which no correction TOWARD the path is in force: the heading
    word in force says a track on the path's side of the observed word's (said in the frame of the word in force), the
    angle in force is steeper than the observed class when too high and shallower when too low. The corrections read the
    errors ahead (module docstring, THE LEAD): a row outside the tolerance whose error closes fast gets no correction,
    so this count is a record, not zero by construction; the vertical rows that permit a correction read the stored
    marker, which reads the start error. By column, ``lateral`` and ``vertical``, each ``[3, M]``."""
    _, _, track = observed_tracks(observed, words, courses_deg)
    grid, withheld = sentence.rows.grid, sentence.withheld
    seen = withheld.observed_row + first_row
    rows = np.arange(len(grid))
    runway = grid[np.maximum.accumulate(np.where(grid[:, RUNWAY] >= 0, rows, 0)), RUNWAY]
    heading_row = np.maximum.accumulate(np.where(grid[:, HEADING] != UNCHANGED, rows, 0))
    course = np.asarray(courses_deg, dtype=np.float64)[runway[heading_row]]    # the frame of the word in force
    said = course + np.array([words.heading_relative_deg(int(c)) for c in in_force(grid)[:, HEADING]])
    # the observed word as that frame says it (a word moved across a runway word is up to half a class off its
    # observed track, which is no correction)
    plain = np.array([words.heading_track_deg(words.heading_class(float(a), float(c)), float(c))
                      for a, c in zip(track[seen], course)])
    # right of the path (e_y > 0): a track left of the observed word's; too high (e_h > 0): a steeper class
    toward = (np.sign(np.round(wrap180(said - plain), 9)) == -np.sign(withheld.lateral_m),
              np.sign(in_force(grid)[:, ANGLE].astype(int) - in_force(observed)[seen, ANGLE].astype(int))
              == np.sign(np.nan_to_num(withheld.vertical_m)))
    altitude = in_force(grid)[:, ALTITUDE]
    tolerances = (lateral_tolerance_m(words, altitude), vertical_tolerance_m(words, altitude))
    out = {}
    for k, (name, errors) in enumerate((("lateral", withheld.lateral_m), ("vertical", withheld.vertical_m))):
        correctable = ~withheld.uncorrectable[:, k]
        outside = correctable & (np.nan_to_num(np.abs(errors)) > tolerances[k])
        out[name] = np.stack((correctable, outside, outside & ~toward[k]))
    return out
