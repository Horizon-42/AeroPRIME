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
from typing import Callable

import numpy as np
import torch

from executor.executor import Flown, config_of, cpp, flown_of, require_airframe
from executor.in_wind import FlightWinds, require_winds
from executor.inputs import FlightInputs
from executor.params import ExecutorParams
from executor.frame import ground_of
from executor.lateral import runway_table
from executor.sentence import (LAW_COLUMNS, ROW_ROUNDING, Seed, altitude_values, band_values, filled, heading_wrapped,
                               law_bands)
from vocabulary.airport import AirportGeometry
from vocabulary.words import ALTITUDE, RUNWAY, RUNWAY_GO_AROUND, Words


class Sentence:
    """One sentence (``grid``: ``[N, 4]``, rows ``step_s`` apart, and its ``positions``) looked up at any sentence time
    (`Sentences.at`); ``seed``: the words in force before its row 0 of a flight taken over, heard as `Spoken` hears them
    (`filled`)."""

    def __init__(self, grid: np.ndarray, positions: np.ndarray, words: Words, *, step_s: float,
                 seed: Seed | None = None) -> None:
        value, position, issued, runway = filled(np.asarray(grid, dtype=np.int64),
                                                 np.asarray(positions, dtype=np.float64), words, seed)
        bands = law_bands(words)
        # each row's values (`WordTables.now`): heading, altitude (an angle or a level), speed
        values = [band_values(lower[value[:, c]], width[value[:, c]], position[:, c])
                  for lower, width, c in zip(bands.lower, bands.width, LAW_COLUMNS)]
        values[0] = heading_wrapped(values[0])
        self.values = np.stack(values, axis=1).tolist()
        self.value, self.issued, self.runway, self.rows = value.tolist(), issued.tolist(), runway.tolist(), len(grid)
        self.step_s = step_s

    def at(self, heard_s: float) -> "cpp.WordsNow":
        row = min(max(math.floor(heard_s / self.step_s + ROW_ROUNDING), 0), self.rows - 1)
        value = self.value[row]
        heading, altitude, speed = self.values[row]
        angle, level = altitude_values(value[ALTITUDE], altitude)
        return cpp.WordsNow(runway=self.runway[row], go_around=value[RUNWAY] == RUNWAY_GO_AROUND,
                            heading_rel_deg=heading, angle_deg=angle, level_m=level, speed_mps=speed,
                            issued_step=tuple(self.issued[row]))


class SingleExecutor:
    """One flight, one cycle at a time: ``cycle`` flies the words given, ``done`` says the flight is over, ``flown``
    hands the record over as the batch's `Flown` (a batch of one) for the judge."""

    def __init__(self, inputs: FlightInputs, geometry: AirportGeometry, params: ExecutorParams, words: Words, *,
                 step_s: float, time_limit_s: float, reserve_s: float, winds: FlightWinds | None = None) -> None:
        """``inputs``: the flight's physical context as the batch's executor takes it (`flights.flight_inputs`, a batch
        of one, built for the spec's airframe); ``step_s`` the sentence's row interval; ``reserve_s`` the time its
        go-arounds may add; ``winds`` its wind, exactly under an air-referenced spec (`in_wind`, one flight)."""
        params.check(words.spec, step_s)
        if len(inputs.initial_state) != 1:
            raise ValueError(f"the single-flight executor flies one flight, got {len(inputs.initial_state)}")
        bypass = inputs.bypass_ratio.detach().cpu().numpy().astype(np.float64)
        require_airframe(params, bypass)
        start_utc_s, grids = require_winds(params, winds, np.array([geometry.elevation_m + words.highest_height_m]))

        def row(tensor: torch.Tensor) -> np.ndarray:
            return np.ascontiguousarray(tensor[0].detach().cpu().numpy(), dtype=np.float64)

        self.flight = cpp.Single(config_of(params, words, step_s), initial_state=row(inputs.initial_state),
                                 aero_params=row(inputs.aero_params), frame_params=row(inputs.frame_params),
                                 max_thrust_n=float(inputs.max_thrust_n[0]), bypass_ratio=float(bypass[0]),
                                 chart=np.array([geometry.frame.lat0, geometry.frame.lon0, geometry.frame.m_per_deg_lon,
                                                 geometry.elevation_m], dtype=np.float64),
                                 runways=runway_table(geometry, words.spec),
                                 time_limit_s=time_limit_s, reserve_s=reserve_s, start_utc_s=float(start_utc_s[0]),
                                 wind=grids[0] if grids else None, ground=ground_of(geometry))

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

    def set_wind(self, winds: FlightWinds) -> None:
        """The wind from the next cycle on (one flight's, of an air-referenced spec; refused under a ground one): the
        state is kept, so the ground velocity goes on and the airspeed steps by the change of the wind."""
        self.flight.set_wind(winds.grids()[0])

    def flown(self) -> Flown:
        return flown_of(self.flight.flown())


def fly(inputs: FlightInputs, geometry: AirportGeometry, grid: np.ndarray, positions: np.ndarray,
        params: ExecutorParams, words: Words, *, step_s: float, time_limit_s: float, reserve_s: float, stop_cycle: int | None = None,
        superseded: Callable[[], bool] = lambda: False, seed: Seed | None = None,
        winds: FlightWinds | None = None, then: tuple[int, FlightWinds] | None = None) -> tuple[Flown, bool]:
    """One flight's sentence ``grid`` and its ``positions`` (rows ``step_s`` apart; ``seed``: the words in force before
    its row 0 of a flight taken over, `Spoken`'s) flown alone, a row's words heard on the cycle that starts it, to its end — or stopped before
    cycle ``stop_cycle``: the flown record (stopped: ``done_cycle`` the last cycle flown) and whether the stop ended it.
    ``then`` (a cycle, winds): from that cycle on it flies in those winds (`SingleExecutor.set_wind`). ``superseded`` is
    asked before each cycle; when it says so, `InterruptedError`. The one single-flight loop: the executor's check
    (`conformance.fly_single`) and the live executor (`campaign.training_flights.fly_single`) drive it."""
    executor = SingleExecutor(inputs, geometry, params, words, step_s=step_s,
                              time_limit_s=time_limit_s, reserve_s=reserve_s, winds=winds)
    sentence = Sentence(grid, positions, words, step_s=step_s, seed=seed)
    stopped = False
    for cycle in range(executor.cycles):
        if stop_cycle is not None and cycle >= stop_cycle:
            stopped = True
            break
        if superseded():
            raise InterruptedError(f"superseded after {cycle} cycles")
        if then is not None and cycle == then[0]:
            executor.set_wind(then[1])
        sentence_s = cycle * params.cycle_s
        executor.cycle(sentence.at(sentence_s), sentence_s)
        if executor.done:
            break
    flown = executor.flown()
    if stopped:
        flown = replace(flown, done_cycle=torch.full_like(flown.done_cycle, executor.count - 1))
    return flown, stopped
