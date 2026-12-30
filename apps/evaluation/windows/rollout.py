"""A position-only baseline rolled over the commanded aircraft of traffic windows, all of a window's commanded aircraft
together (the user, 2026-11-15: MAIFormer on the fixed multi-aircraft test windows, on the GPU).

**Each commanded aircraft** (`windows.flights.Flyer`) starts where every method of the windows starts it, with the
``history_rows`` rows of its record up to that time as its first history (window B's anchor: its moved record). From there it is rolled as `baselines/rollout.py` rolls one flight: each step
the model predicts ``future_rows`` rows from its last ``history_rows`` rows, the rows are appended, up to its
``limit_rows`` predicted rows.

**The scene of a step.** Each aircraft keeps its own step: its anchors are its start and every ``future_rows`` rows
after it. At an anchor time τ the model reads one scene of the window: the commanded aircraft anchored at τ first (it
predicts them together), then every other aircraft of the window in the air at τ with ``history_rows`` rows up to it
(MAIFormer's membership rule, `baselines/scenes.py`: by the past only) — a commanded aircraft not anchored at τ by its
rows up to τ (its record before its start, its rolled rows after it), a recorded aircraft by its record as the window
replays it (moved, inserted, compressed by the window's kind). No row after τ is read. A single-aircraft model reads
the anchored aircraft alone.

**The end of an aircraft.** After each step the caller's ``ended`` reads the aircraft's rows and gives the row of its
outcome once it is decided; the aircraft is then rolled no further and leaves every scene after that row's time, as a
recorded aircraft leaves at its last row before the threshold. One that reaches its limit leaves after its last row.

**The outcome while rolling** (`Ends`, the read's ``ended``): after each rolled step the position-only judge
(`baseline_judge.judge_track`, the window judge's landing judge on the states it derives) reads the rows from two rows
before the first row not yet decided, with the two rows before them (a velocity is a central difference of the
positions, a load factor one of the velocities: two rows on each side give a row the states and load factors of the
whole track), its clock moved to the first row read. An event at a row before the last is decided: its states, and the
load factor of the row before it, are those the whole track gives it. The roll stops there, and the judge of the whole
track (`outcome`) must find the same row; an event the rolling did not decide must lie at the last row (both refused
by name otherwise).

Windows are rolled side by side on one clock of Δ ticks from each window's earliest start (every start of a window is
a whole number of Δ from it), and the scenes of all windows at one tick go to the model as one batch.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Callable, Sequence

import numpy as np
import torch
import torch.nn as nn

from judge.landing import TIMEOUT
from traffic_windows.recorded import Recorded
from ts_transformer.baselines.config import BaselineConfig
from ts_transformer.baselines.frame import decode, encode
from ts_transformer.campaign.baseline_judge import Judged, judge_track
from vocabulary.spec import VocabularySpec

from evaluation.windows.flights import Flyer, Landing, RunwayFields, WindowFlight

#: ``ended(window, member, track)`` → the row of the aircraft's outcome in ``track`` (row 0 its start, its observed
#: position; the predicted rows after it), once decided; None while it is not.
Ended = Callable[[int, int, np.ndarray], "int | None"]


class _Rolled:
    """The rows of one commanded aircraft: its ``history_rows`` record rows up to its start, then its predicted rows."""

    def __init__(self, flyer: Flyer, history_rows: int) -> None:
        start = flyer.record.row_at(flyer.start_s)
        if start < history_rows - 1:
            raise ValueError(f"{flyer.key}: no {history_rows} rows of its record up to its start")
        self.flyer, self.h = flyer, history_rows
        r = flyer.record
        self.rows = [np.array([r.e_m[k], r.n_m[k], r.height_m[k]], dtype=np.float64)
                     for k in range(start - history_rows + 1, start + 1)]
        self.first_s = flyer.start_s - (history_rows - 1) * r.step_s     # the time of rows[0]
        self.end_row: int | None = None                                  # in the track (row 0 the start)

    @property
    def predicted(self) -> int:
        return len(self.rows) - self.h

    def done(self) -> bool:
        return self.end_row is not None or self.predicted >= self.flyer.limit_rows

    def end_s(self) -> float:
        """The time of its last row in the scene: its outcome's row, or its last predicted row."""
        last = self.end_row if self.end_row is not None else self.predicted
        return self.flyer.start_s + last * self.flyer.record.step_s

    def track(self) -> np.ndarray:
        return np.asarray(self.rows[self.h - 1:])


def _history(rows: Sequence[np.ndarray] | np.ndarray, last: int, h: int) -> np.ndarray | None:
    return None if last < h - 1 else np.asarray(rows[last - h + 1: last + 1], dtype=np.float64)


def _record_history(record: Recorded, time_s: float, h: int) -> np.ndarray | None:
    """``record``'s ``h`` rows up to ``time_s`` (east, north, height), None when it has fewer or is not in the air."""
    row = (time_s - record.start_s) / record.step_s
    if abs(row - round(row)) > 1e-6 or not 0 <= round(row) < len(record.e_m):
        return None
    last = int(round(row))
    if last < h - 1:
        return None
    k = slice(last - h + 1, last + 1)
    return np.column_stack((record.e_m[k], record.n_m[k], record.height_m[k])).astype(np.float64)


def _scene(flight: WindowFlight, rolled: Sequence[_Rolled], anchored: Sequence[int], time_s: float, h: int,
           reads_scene: bool) -> tuple[list[np.ndarray], list[RunwayFields]]:
    """The members' histories and runways at ``time_s`` (module docstring), the ``anchored`` aircraft first."""
    histories = [rolled[k].rows[-h:] for k in anchored]
    runways = [rolled[k].flyer.runway for k in anchored]
    if not reads_scene:
        return [np.asarray(x) for x in histories], runways
    commanded = set()
    for k, item in enumerate(rolled):
        commanded.add(item.flyer.key)
        if k in anchored:
            continue
        if time_s <= item.flyer.start_s:
            past = _record_history(item.flyer.record, time_s, h)
        elif item.done() and time_s > item.end_s() + 1e-6:
            past = None                                     # past its outcome or its limit: it has left the scene
        else:
            past = _history(item.rows, int(round((time_s - item.first_s) / item.flyer.record.step_s)), h)
        if past is not None:
            histories.append(past)
            runways.append(item.flyer.runway)
    for other in flight.window.scene.in_air(time_s):
        if other.key in commanded:
            continue
        past = _record_history(other, time_s, h)
        if past is not None:
            histories.append(past)
            runways.append(flight.runways[other.runway_index])
    return [np.asarray(x) for x in histories], runways


@torch.no_grad()
def roll_windows(model: nn.Module, config: BaselineConfig, flights: Sequence[WindowFlight], ended: Ended, *,
                 interval_s: float, device: torch.device, batch_scenes: int = 512) -> list[list[np.ndarray]]:
    """Each window's commanded aircraft's tracks ``[rows, 3]`` (row 0 its start, then its predicted rows to its limit,
    or to the row after its outcome's row, so that the judge reads that row's velocity as ``ended`` read it; metres,
    east, north, height MSL), in the windows' and their aircraft's order (module docstring). ``interval_s`` is Δ, the
    grid of the starts."""
    h, s, row_s = config.history_rows, config.future_rows, config.step_s
    step_s = s * row_s
    if abs(step_s / interval_s - round(step_s / interval_s)) > 1e-9:
        raise ValueError(f"a step of {step_s:g} s is not a whole number of Δ = {interval_s:g} s")
    model.eval()
    rolled = [[_Rolled(f, h) for f in flight.flyers] for flight in flights]
    base = [min(f.start_s for f in flight.flyers) for flight in flights]
    for flight, b in zip(flights, base):
        for f in flight.flyers:
            if abs((f.start_s - b) / interval_s - round((f.start_s - b) / interval_s)) > 1e-6:
                raise ValueError(f"{f.key}: its start is not a whole number of Δ from its window's first start")
    tick = 0
    while any(not item.done() for window in rolled for item in window):
        jobs = []                                  # (window, anchored aircraft, histories, runways)
        for w, (flight, window) in enumerate(zip(flights, rolled)):
            time_s = base[w] + tick * interval_s
            anchored = [k for k, item in enumerate(window) if not item.done() and time_s >= item.flyer.start_s - 1e-6
                        and abs(((time_s - item.flyer.start_s) / step_s) - round((time_s - item.flyer.start_s) / step_s))
                        < 1e-6]
            if anchored:
                jobs.append((w, anchored, *_scene(flight, window, anchored, time_s, h, config.reads_scene)))
        for first in range(0, len(jobs), batch_scenes):
            part = jobs[first: first + batch_scenes]
            n_max = max(len(job[2]) for job in part)
            history_m = np.zeros((len(part), n_max, h, 3))
            runways = np.zeros((len(part), n_max, 4))
            mask = np.zeros((len(part), n_max), dtype=bool)
            for b, (_, _, histories, fields) in enumerate(part):
                history_m[b, : len(histories)] = np.stack(histories)
                runways[b, : len(fields)] = fields
                mask[b, : len(histories)] = True
            history, _ = encode(history_m, None, mask, runways, frame=config.frame, scene=config.reads_scene)
            predicted = model(torch.from_numpy(history).to(device), torch.from_numpy(mask).to(device))
            metres = decode(predicted.double().cpu().numpy(), history_m, runways, frame=config.frame)
            for b, (w, anchored, _, _) in enumerate(part):
                for slot, k in enumerate(anchored):
                    item = rolled[w][k]
                    item.rows.extend(metres[b, slot, : item.flyer.limit_rows - item.predicted])
                    item.end_row = ended(w, k, item.track())
        tick += 1
    return [[item.track()[: None if item.end_row is None else item.end_row + 2] for item in window] for window in rolled]


class Ends:
    """The ``ended`` of `roll_windows` (module docstring): ``landings`` by window and aircraft; ``rows`` the row of each
    aircraft's outcome as decided (None: none decided)."""

    def __init__(self, landings: Sequence[Sequence[Landing]], spec: VocabularySpec) -> None:
        self.landings, self.spec = landings, spec
        self.decided = [[0] * len(window) for window in landings]     # the rows before it hold no event
        self.rows: list[list[int | None]] = [[None] * len(window) for window in landings]

    def __call__(self, w: int, k: int, track: np.ndarray) -> int | None:
        landing = self.landings[w][k]
        start = max(0, self.decided[w][k] - 2)
        full = np.concatenate((landing.before, track))
        first = len(landing.before) + start                 # the first row read, in ``full``
        wind = replace(landing.wind, row0_utc_s=landing.wind.row0_utc_s + start * self.spec.step_s)
        judged = judge_track(full[first - 2: first], track[start:], landing.geometry, landing.runway_index,
                             landing.mass_kg, landing.typecode, self.spec, wind)
        row = start + judged.end_row
        if judged.outcome != TIMEOUT and row <= len(track) - 2:
            self.rows[w][k] = row
            return row
        self.decided[w][k] = len(track) - 1
        return None


def outcome(track: np.ndarray, landing: Landing, decided: int | None, spec: VocabularySpec) -> Judged:
    """The judge of the whole track ``track`` (module docstring); ``decided`` the row `Ends` decided (None: none), which
    it must find again."""
    judged = judge_track(landing.before, track, landing.geometry, landing.runway_index, landing.mass_kg,
                         landing.typecode, spec, landing.wind)
    if decided is not None and judged.end_row != decided:
        raise ValueError(f"the whole track's outcome {judged.outcome} at row {judged.end_row}, not at row {decided} "
                         "as decided while rolling")
    if decided is None and judged.outcome != TIMEOUT and judged.end_row <= len(track) - 2:
        raise ValueError(f"the whole track's outcome {judged.outcome} at row {judged.end_row}: an event the rolling "
                         "missed")
    return judged
