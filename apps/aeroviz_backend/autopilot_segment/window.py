"""``POST /autopilot/window-segment``: a word's segment of a commanded aircraft's sentence in a window of a Training set
of stage C or D (post-training §8 C11, frontend §5.5), flown live by the same single-flight executor as stage A's
(`backend.AutopilotSegmentBackend`, whose request lock, page numbering, executor spec and flown-set caches this shares).

WHICH SENTENCE. The request names a window set (``stage`` C or D, ``airport``, ``setId``: `STAGE_FILES`' ``listed_set``,
the airport's ``training/index_post_v5.json`` or ``training/index_multi_v3.json``), a window of it (``window``: its place in the set's ``windows``), one of the window's
commanded aircraft (``aircraft``: its ``datasetId``; the window format of stages C and D holds a list of them, frontend
D156 — stage C's one) and ``round``: a round of the set's ``model.rounds`` (``"start"`` or a round's number). The
commanded flight is the set's flight of that ``datasetId``; the sentence's Δ is the set's ``model.rowIntervalS``. The
other aircraft, commanded or recorded, fly their states of the round and do not react (frontend §5.5).

THE SENTENCE IS FLOWN AS THE EXPORT FLEW IT. The export flew the window through the start of a closed loop
(`autopilot.start.start_moved`) from the commanded flight's first predicted step, its start moved for window B; here the
same flight is set up on its stored closed-loop sentence (`training_flights`, A23's setup), window B's observed rows to
the first predicted step moved as the start moves them (`traffic_windows.motion.moved_signals`, from which the start
rule reads the start state), and the sentence's words grid replaced by the round's words (`prior.on_words`). An aircraft
taken over K Δ rows after its first predicted step (D232; K from the round's ``flownFromRow``) is flown from its K-th Δ
row, told the round's words from there, the words in force after its given rows their seed (`taken_over`), and its
answer is put on its closed-loop sentence's clock, as the view reads every answer (`on_sentence_clock`); a word of its
given rows was not flown (refused by name). The other aircraft are not flown: the executor reads only the words
(vocabulary §6 item 5). The answer is checked against the export's flown track, written unrounded
(`fly.apart_from_exported`, prior D127 followed for windows: refused by name past the executor's bound, or at another
outcome or end cycle). A word after the aircraft's end (its outcome, or the end of the row of its loss of separation)
has no segment. An aircraft whose flight ended at a loss of separation ends there live too (`fly_window_segment`): no
segment runs past its last state, and none is judged — the judge has no outcome for a flight its caller ended
(post-training D93).

WARMED UP AT START (`warm_up`, run beside stage A's and stage B's): every listed window set opened at its Δ, each under
its own lock (stage A's `set_flown`), never the request lock.
"""

from __future__ import annotations

import dataclasses
import json
import time
from collections.abc import Callable
from typing import Any

import numpy as np

from ts_transformer.autopilot import replay
from ts_transformer.campaign import training_flights
from executor.params import ExecutorParams
from ts_transformer.autopilot.start import takeover_of
from traffic_windows.motion import Move, NO_MOVE, moved_signals
from ts_transformer.post.reward import LOST_SEPARATION
from labeller import training_files
from labeller.training_files import rounded
from vocabulary.words import COLUMNS
from ts_transformer.post import training_files as post_files
from traffic_scene.grid import interval_rows

from aeroviz_backend.autopilot_segment.errors import NotListed, RequestRefused, Superseded
from aeroviz_backend.autopilot_segment.fly import FlownSegment, apart_from_exported, fly_segment, segment_of
from aeroviz_backend.autopilot_segment.payload import segment_payload
from aeroviz_backend.autopilot_segment.prior import on_words
from aeroviz_backend.autopilot_segment.request import (Flight, page_request, require_airport, require_split,
                                                       required_field, whole)

#: MIRROR of `apps/frontend/src/data/trainingWindowAutopilot.ts` (`TRAINING_WINDOW_AUTOPILOT_SCHEMA`); the reader refuses
#: anything else by name. A name changes with the payload's shape, on both sides, in one change. v1 (C11, 2026-10-05):
#: stage A's segment answer with the window and the round whose sentence it flew. v2 (frontend D156, 2026-10-07): the
#: request names the commanded aircraft (``aircraft``), the answer gives it back with the window's end in that round. v3
#: (frontend F3, 2026-10-08): the request names the stage whose index lists the set (``stage``, C or D). v4 (the user,
#: 2026-10-12): a crossing's ``evaluation`` (the evaluation's verdict on an approach crossing, `judge.landing_verdict`)
#: beside its ``decision`` (the decision-altitude check, a record); the outcomes ``landed`` / ``landing_failed``.
SCHEMA = "aeroviz-autopilot-window-segment-v4"
#: Each stage's window sets (frontend §5.7: one format, the stage the index file's).
STAGE_FILES = {"C": post_files.FILES, "D": post_files.MULTI_FILES}
#: The round of a set's ``model.rounds`` that names the model at the start of the campaign (`window_training_export.START`).
START = "start"


def move_of(move: dict[str, float]) -> Move:
    """A window's ``startMove`` (``turnDeg``, ``heightM``, ``speedScale``) as `traffic_windows.motion.Move`."""
    return Move(turn_deg=move["turnDeg"], height_m=move["heightM"], speed_scale=move["speedScale"])


def moved_start(batch: replay.Batch, j: int, move: dict[str, float], params: ExecutorParams
                ) -> tuple[replay.Batch, Any]:
    """Flight ``j`` of ``batch`` with its observed rows to its first predicted step moved by ``move`` (a window's
    ``startMove``, `move_of`), and the batch's inputs from them (the executor spec's start rule and airframe)."""
    observed = list(batch.observed)
    observed[j] = moved_signals(observed[j], batch.sentences[j].first_row, move_of(move))
    moved = dataclasses.replace(batch, observed=observed)
    return moved, moved.inputs(params.start_rule, replay_device(), params.airframe)


def taken_over(batch: replay.Batch, j: int, sentence: Any, grid: np.ndarray, given: int, words: Any
               ) -> tuple[replay.Batch, Any]:
    """Flight ``j`` of ``batch`` (set up on its stored closed-loop ``sentence``) taken over ``given`` (K ≥ 1) Δ rows after
    its first predicted step (multi-aircraft control D232), told the round's words ``grid`` (from the first predicted
    step; its first K rows are the given rows, the closed-loop sentence's): the batch and the sentence of what the
    executor flew in the export (`autopilot.start`, "Takeovers") — flown from the 2 s row of its K-th Δ row (the start
    rule reads the observed rows to it; its time limit, `Start.time_limit_s`'s, is counted from it), told the round's
    words from row K, the words in force after the given rows its seed (`takeover_of`; the single-flight executor
    hears it as `Spoken` does: row K written over it, a go-around there keeping the seed's runway in force). Refused by
    name when the round's given rows are not the closed-loop sentence's."""
    if not np.array_equal(grid[:given], sentence.rows.grid[:given]):
        raise ValueError(f"{batch.signals[j].dataset_id}: the round's {given} given rows are not its closed-loop "
                         f"sentence's first {given} rows")
    seed = takeover_of(sentence, given, words, batch.geometries[j]).words
    heard = grid[given:].astype(np.int64)
    every = interval_rows(batch.row_interval_s, words.spec.step_s)
    told = replay.Sentence(grid=heard, instructions=replay.instructions_of(heard, batch.geometries[j], words, seed),
                           first_row=batch.sentences[j].first_row + given * every, seed=seed, given_rows=given * every)
    sentences = list(batch.sentences)
    sentences[j] = told
    return (dataclasses.replace(batch, sentences=sentences),
            dataclasses.replace(sentence, rows=dataclasses.replace(sentence.rows, grid=heard,
                                                                   correction=np.zeros(heard.shape, dtype=bool))))


def on_sentence_clock(answer: dict[str, Any], given: int, row_cycles: int, cycle_s: float) -> dict[str, Any]:
    """The answer (`segment_payload`) of a flight taken over ``given`` Δ rows after its first predicted step, flown from
    there (`taken_over`), on the clock the view reads every answer on: its closed-loop sentence's, cycle 0 its first
    predicted step, the word's row a row of the round's words (``row_cycles`` cycles a Δ row)."""
    shift = given * row_cycles
    segment = answer["segment"]
    segment["row"] += given
    segment["startCycle"] += shift
    segment["endCycle"] += shift
    if segment["stopCycle"] is not None:
        segment["stopCycle"] += shift
    track = answer["track"]
    track["cycle"] = [c + shift for c in track["cycle"]]
    track["tS"] = rounded(np.array(track["cycle"]) * cycle_s, 3)
    crossing = answer["crossing"]
    if crossing is not None:
        crossing["atCycle"] = round(crossing["atCycle"] + shift, 3)
        if crossing["decision"] is not None:
            crossing["decision"]["cycle"] += shift
    return answer


def replay_device() -> Any:
    """The device the live executor's inputs are made on (stage A's setup's: `training_flights.CPU`)."""
    from ts_transformer.campaign import training_flights

    return training_flights.CPU


def fly_window_segment(batch: replay.Batch, inputs: Any, j: int, sentence: Any, column: int, row: int, params: Any,
                       words: Any, superseded: Callable[[], bool], end_cycle: int | None) -> FlownSegment:
    """`fly.fly_segment` for a window: ``end_cycle`` None, the same (a window the executor ended); else the window
    ended at a loss of separation at its state ``end_cycle`` (the export's ``track.lastCycle``), and the segment stops
    there at the latest, unjudged."""
    if end_cycle is None:
        return fly_segment(batch, inputs, j, sentence, column, row, params, words, superseded)
    segment = segment_of(sentence, column, row, batch.row_interval_s, params, words)
    stop = end_cycle if segment.stop_cycle is None else min(segment.stop_cycle, end_cycle)
    segment = dataclasses.replace(segment, stop_cycle=stop)
    started = time.perf_counter()
    try:
        flown, stopped = training_flights.fly_single(batch, inputs, j, params, words, stop_cycle=stop,
                                                     superseded=superseded)
    except InterruptedError as error:
        raise Superseded(f"a newer request came in: {error}") from None
    if not stopped:
        raise ValueError(f"the window's flight ended before its loss at cycle {end_cycle}: not the export's flight")
    return FlownSegment(segment, flown, True, None, time.perf_counter() - started, 0.0)


def is_moved(move: dict[str, float]) -> bool:
    """Whether a window's ``startMove`` moves anything (`NO_MOVE`: no turn, no height, speed scale 1)."""
    return move_of(move) != NO_MOVE


class WindowSegments:
    """``fly(payload)`` for ``POST /autopilot/window-segment``: ``{clientId, seq, stage, airport, setId, window, aircraft,
    round, column, row}``, on ``backend``'s caches, lock and page numbering."""

    def __init__(self, backend: Any) -> None:
        self.backend = backend

    def listed(self, stage: str, airport: str, set_id: str) -> dict[str, Any]:
        """The window set's sample, listed in ``stage``'s index (`STAGE_FILES`; kept: the backend's `listed_sets`)."""
        if stage not in STAGE_FILES:
            raise RequestRefused(f"stage {stage!r} is none of {sorted(STAGE_FILES)}")
        require_airport(airport)
        try:
            return self.backend.listed_sets.listed_set(STAGE_FILES[stage], self.backend.airports_root / airport / "training",
                                                       airport, set_id)[1]
        except training_files.NotListed as error:
            raise NotListed(str(error)) from None

    def warm_up(self, log: Callable[[str], None] = print) -> None:
        """Every window set opened at its Δ ahead of its first request (as stage A's warm-up does its sets): each set under
        its own lock (stage A's `set_flown`), never under the request lock; a set it cannot open is skipped with its
        reason."""
        started, opened_sets = time.perf_counter(), 0
        indexes = [(stage, index) for stage, files in STAGE_FILES.items()
                   for index in sorted(self.backend.airports_root.glob(f"*/training/{files.index_file}"))]
        for stage, index in indexes:
            airport = index.parent.parent.name
            try:
                sets = STAGE_FILES[stage].index_sets(json.loads(index.read_text(encoding="utf-8")), index, airport)
            except Exception as error:       # noqa: BLE001 — a prefetch: logged; a request gets it whole
                log(f"window warm-up: {airport} skipped — {index}: {type(error).__name__}: {error}")
                continue
            for entry in sets:
                began = time.perf_counter()
                try:
                    sample = self.listed(stage, airport, entry["id"])
                    instructions, _, params, _, words = self.backend.executor_for(sample)
                    self.backend.set_flown(sample, sample["cohort"]["split"], float(sample["model"]["rowIntervalS"]),
                                           instructions, params, words)
                except Exception as error:   # noqa: BLE001 — a prefetch: logged by type; a request gets it whole
                    log(f"window warm-up: {airport} {entry['id']} skipped — {type(error).__name__}: "
                        f"{str(error).split('; ')[0]}")
                    continue
                opened_sets += 1
                log(f"window warm-up: {airport} {entry['id']}: {len(sample['windows'])} windows opened in "
                    f"{time.perf_counter() - began:.1f} s")
        log(f"window warm-up: {opened_sets} sets ready in {time.perf_counter() - started:.1f} s")

    def fly(self, payload: dict[str, Any]) -> dict[str, Any]:
        backend = self.backend
        client, seq = page_request(payload)
        stage = str(required_field(payload, "stage"))
        airport = str(required_field(payload, "airport"))
        set_id = str(required_field(payload, "setId"))
        place = whole(required_field(payload, "window"), "window")
        named = str(required_field(payload, "aircraft"))
        which = required_field(payload, "round")
        column_name = required_field(payload, "column")
        row = whole(required_field(payload, "row"), "row")
        if column_name not in COLUMNS:
            raise RequestRefused(f"column {column_name!r} is none of {COLUMNS}")
        if which != START:
            whole(which, "round")

        def find() -> Flight:
            sample = self.listed(stage, airport, set_id)
            interval = float(sample["model"]["rowIntervalS"])
            if place >= len(sample["windows"]):
                raise NotListed(f"Training set {set_id} at {airport} has {len(sample['windows'])} windows, no window "
                                f"{place}")
            window = sample["windows"][place]
            commanded = [a for a in window["commanded"] if a["datasetId"] == named]
            if len(commanded) != 1:
                raise NotListed(f"window {place} of set {set_id} commands no aircraft {named!r} (it commands "
                                f"{', '.join(a['datasetId'] for a in window['commanded'])})")
            aircraft = commanded[0]
            said = [r for r in aircraft["rounds"] if r["round"] == which]
            ended = [r for r in window["rounds"] if r["round"] == which]
            if len(said) != 1 or len(ended) != 1:
                raise NotListed(f"window {place} of set {set_id} has no round {which!r}")
            said, ended = said[0], ended[0]
            items = [item for item in sample["flights"] if item["datasetId"] == named]
            if len(items) != 1:
                raise ValueError(f"set {set_id} holds {len(items)} flights of window {place}'s {named}")
            item = items[0]
            require_split(item["split"], backend.splits)        # before any check runs (A37)
            instructions, executor, params, record, words = backend.executor_for(sample)
            # a taken-over aircraft (D232) is flown from its K-th Δ row: the export's flight starts after its given rows
            every = interval_rows(interval, words.spec.step_s)
            given, rest = divmod(said["flownFromRow"] - item["closedLoop"][f"{interval:g}"]["flownFromRow"], every)
            if given < 0 or rest:
                raise ValueError(f"window {place}'s {named} is flown from state row {said['flownFromRow']}, not a Δ row "
                                 f"at or after its closed-loop sentence's first predicted step")
            if row < given:
                raise RequestRefused(f"the word at Δ row {row} is one of the {given} rows given to the model before "
                                     f"the aircraft was taken over: the executor did not fly it")
            row_cycles = int(round(interval / params.cycle_s))
            heard = (row - given) * row_cycles
            if heard > said["track"]["lastCycle"]:
                raise RequestRefused(f"the word at Δ row {row} is said at cycle {heard} of the flight, after the "
                                     f"window's end at cycle {said['track']['lastCycle']}")
            flown_set = backend.set_flown(sample, item["split"], interval, instructions, params, words)
            j = flown_set.position[item["datasetId"]]
            batch, inputs, sentence = flown_set.batch, flown_set.inputs, flown_set.sentences[j]
            grid = np.array(said["words"], dtype=np.int16)
            if given:
                if is_moved(aircraft["startMove"]):
                    raise ValueError(f"window {place}'s {named} is taken over and its start moved: a taken-over "
                                     f"aircraft is never moved (D232)")
                batch, sentence = taken_over(batch, j, sentence, grid, given, words)
                inputs = batch.inputs(params.start_rule, replay_device(), params.airframe)
            else:
                if is_moved(aircraft["startMove"]):
                    batch, inputs = moved_start(batch, j, aircraft["startMove"], params)
                batch, sentence = on_words(batch, j, sentence, grid, words)
            lost = said["outcome"] == LOST_SEPARATION

            def answer(result: FlownSegment) -> tuple[dict[str, Any], dict[str, Any]]:
                apart = apart_from_exported(result, said, batch, j, words.spec.step_s)
                segment = on_sentence_clock(
                    segment_payload(result, batch.geometries[j], float(item["haeMinusMslM"]),
                                    np.asarray(inputs.aero_params[j].cpu().numpy()), apart),
                    given, row_cycles, params.cycle_s)
                return ({"airport": airport, "setId": set_id, "window": place, "aircraft": named, "round": which,
                         "datasetId": item["datasetId"], "rowIntervalS": interval},
                        {"reward": said["reward"],
                         "windowEnd": {"losses": ended["losses"], "faultySteps": ended["faultySteps"]}, **segment})

            return Flight(SCHEMA, instructions, executor, record, params,
                          lambda superseded: fly_window_segment(batch, inputs, j, sentence, COLUMNS.index(column_name),
                                                                row - given, params, words, superseded,
                                                                said["track"]["lastCycle"] if lost else None),
                          answer)

        return backend.serve(client, seq, find)
