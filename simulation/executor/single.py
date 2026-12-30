"""The executor, one flight at a time — the executor's SINGLE-FLIGHT way to fly: the executor check's ``single`` way
and the frontend's live executor (`campaign.training_flights.fly_single`, the backend's segments).

THE CODE IS C++ (`simulation/executor/cpp/`, `Single`). It is the same per-flight core as the batch
(`executor.Executor`): one `Flight` flown alone. This module hands the flight's inputs to it and reads the record back as
the batch's `Flown` (a batch of one) for the judge. The sentence lookup (`Sentence`) stays in Python: it decodes a word
grid into the values the executor takes.

CHECKED BY WHAT IT FLIES: it is one of the ways the spec's reference tracks are flown again (`autopilot.conformance`,
``single``), so a change here is found by the check, never by a pin on its source.

Design: vocabulary.md §5.9, §7.2.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Callable, Sequence

import numpy as np
import torch

from executor.executor import Flown, config_of, cpp, flown_of, require_airframe
from executor.inputs import FlightInputs
from executor.params import ExecutorParams
from executor.lateral import runway_table
from executor.sentence import ROW_ROUNDING, _filled, law_values
from vocabulary.airport import AirportGeometry
from vocabulary.words import ALTITUDE, ANGLE, HEADING, RUNWAY, RUNWAY_GO_AROUND, SPEED, Words


class Sentence:
    """One sentence (``grid``: ``[N, 5]``, rows ``step_s`` apart) looked up at any sentence time (`Sentences.at`);
    ``seed``: the words in force before its row 0 of a flight taken over, heard as `Spoken` hears them (`_filled`)."""

    def __init__(self, grid: np.ndarray, words: Words, *, step_s: float, seed: np.ndarray | None = None) -> None:
        value, issued, runway = _filled(np.asarray(grid, dtype=np.int64), seed)
        self.value, self.issued, self.runway, self.rows = value.tolist(), issued.tolist(), runway.tolist(), len(grid)
        self.step_s = step_s
        self.heading, self.level, self.angle, self.speed = (v.tolist() for v in law_values(words))
        self.no_level_off, self.unspecified = words.altitude_no_level_off, words.speed_unspecified

    def at(self, heard_s: float) -> "cpp.WordsNow":
        row = min(max(math.floor(heard_s / self.step_s + ROW_ROUNDING), 0), self.rows - 1)
        value = self.value[row]
        return cpp.WordsNow(runway=self.runway[row], go_around=value[RUNWAY] == RUNWAY_GO_AROUND,
                            heading_rel_deg=self.heading[value[HEADING]], level_m=self.level[value[ALTITUDE]],
                            no_level_off=value[ALTITUDE] == self.no_level_off, angle_class=value[ANGLE],
                            angle_deg=self.angle[value[ANGLE]], speed_mps=self.speed[value[SPEED]],
                            unspecified=value[SPEED] == self.unspecified, issued_step=tuple(self.issued[row]))


class SingleExecutor:
    """One flight, one cycle at a time: ``cycle`` flies the words given, ``done`` says the flight is over, ``flown``
    hands the record over as the batch's `Flown` (a batch of one) for the judge."""

    def __init__(self, inputs: FlightInputs, geometry: AirportGeometry, approach_speeds: Sequence[float],
                 params: ExecutorParams, words: Words, *, step_s: float, time_limit_s: float, reserve_s: float) -> None:
        """``inputs``: the flight's physical context as the batch's executor takes it (`flights.flight_inputs`, a batch
        of one, built for the spec's airframe); ``step_s`` the sentence's row interval; ``reserve_s`` the time its
        go-arounds may add."""
        params.check(words.spec, step_s)
        if len(inputs.initial_state) != 1:
            raise ValueError(f"the single-flight executor flies one flight, got {len(inputs.initial_state)}")
        bypass = inputs.bypass_ratio.detach().cpu().numpy().astype(np.float64)
        require_airframe(params, bypass)

        def row(tensor: torch.Tensor) -> np.ndarray:
            return np.ascontiguousarray(tensor[0].detach().cpu().numpy(), dtype=np.float64)

        self.flight = cpp.Single(config_of(params, words), initial_state=row(inputs.initial_state),
                                 aero_params=row(inputs.aero_params), frame_params=row(inputs.frame_params),
                                 max_thrust_n=float(inputs.max_thrust_n[0]), bypass_ratio=float(bypass[0]),
                                 chart=np.array([geometry.frame.lat0, geometry.frame.lon0, geometry.frame.m_per_deg_lon,
                                                 geometry.elevation_m], dtype=np.float64),
                                 runways=runway_table(geometry, words.spec),
                                 approach_speeds=np.asarray(approach_speeds, dtype=np.float64),
                                 time_limit_s=time_limit_s, reserve_s=reserve_s)

    @property
    def cycles(self) -> int:
        return self.flight.cycles

    @property
    def count(self) -> int:
        return self.flight.count

    @property
    def done(self) -> bool:
        return self.flight.done

    def cycle(self, force: "cpp.WordsNow", sentence_s: float) -> None:
        self.flight.cycle(force, sentence_s)

    def flown(self) -> Flown:
        return flown_of(self.flight.flown())


def fly(inputs: FlightInputs, geometry: AirportGeometry, approach_speeds: Sequence[float], grid: np.ndarray,
        params: ExecutorParams, words: Words, *, step_s: float, time_limit_s: float, reserve_s: float,
        stop_cycle: int | None = None, superseded: Callable[[], bool] = lambda: False,
        seed: np.ndarray | None = None) -> tuple[Flown, bool]:
    """One flight's sentence ``grid`` (rows ``step_s`` apart; ``seed``: the words in force before its row 0 of a flight
    taken over, `Spoken`'s) flown alone, a row's words heard on the cycle that starts it, to its end — or stopped before cycle ``stop_cycle``: the flown record (stopped: ``done_cycle`` the last cycle
    flown) and whether the stop ended it. ``superseded`` is asked before each cycle; when it says so, `InterruptedError`.
    The one single-flight loop: the executor's check (`conformance.fly_single`) and the live executor
    (`campaign.training_flights.fly_single`) drive it."""
    executor = SingleExecutor(inputs, geometry, approach_speeds, params, words, step_s=step_s,
                              time_limit_s=time_limit_s, reserve_s=reserve_s)
    sentence = Sentence(grid, words, step_s=step_s, seed=seed)
    stopped = False
    for cycle in range(executor.cycles):
        if stop_cycle is not None and cycle >= stop_cycle:
            stopped = True
            break
        if superseded():
            raise InterruptedError(f"superseded after {cycle} cycles")
        sentence_s = cycle * params.cycle_s
        executor.cycle(sentence.at(sentence_s), sentence_s)
        if executor.done:
            break
    flown = executor.flown()
    if stopped:
        flown = replace(flown, done_cycle=torch.full_like(flown.done_cycle, executor.count - 1))
    return flown, stopped
