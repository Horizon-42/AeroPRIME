"""The lateral law: the heading value in force (a heading word). Nothing else — no capture, no turn onto the
final, no centreline tracking: the instructions fly the aircraft onto the final, and "go-around" changes no heading
target: the word in force stays, and the model turns the aircraft with heading words as at every row.

The law returns a compass TRACK RATE and the heading error for the inverse (`executor.inverse.bank`) to fly; the bank
it flies at, the bank it can still roll out of before the error is gone, and the roll rate are the inverse's. Nothing
here limits the rate: no turn-rate cap, no bank cap of the vocabulary —

- a heading word says a track RELATIVE to the course of the runway in force R. When the executor hears a new
  word it converts it with the course of R at that moment, θ = course(R) + 5k°, and keeps that absolute target until
  the next heading word: a change of R alone does not turn the aircraft. Each word says the track a lead ``L`` later,
  so the law arrives on it then — ``χ̇* = e / max(t_heard + L − t, Δt)``: the error over the time left until the
  lead runs out, measured on the executor's own clock from the cycle it heard the word (heard on a cycle that starts
  a row, `sentence`; the judge reads each word from that row), at least one cycle, the shortest time the executor can
  act in. The error ``e`` is measured from the word in force: a new word turns ``wrap180(θ_new − θ_old)``
  further than the old one, so a turn said word by word keeps its way even while the aircraft lags it; the first word
  turns the shorter way.

Positions are the airport frame's (`executor.frame`), the runway geometry the artefact's candidate runways.

THE CODE IS C++ (`cpp/src/laws.cpp`, `Lateral`, `word_rate`). This module keeps `Runways`, each
flight's candidate runways as the executor is given them, and `runway_table`, one airport's table of them.

Design: vocabulary.md §5.4 (D2, D3, D8, D9, D27, D79).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch

from executor.ends import runway_lateral_limit_m
from vocabulary.airport import AirportGeometry, landing_cross_limit_m
from vocabulary.spec import VocabularySpec


#: The columns of an airport's runway table (`runway_table`), each a field of `Runways`.
RUNWAY_FIELDS = ("threshold_e_m", "threshold_n_m", "course_deg", "elevation_m", "landing_limit_m", "on_runway_m",
                 "missed_altitude_m")


def runway_table(geometry: AirportGeometry, spec: VocabularySpec) -> np.ndarray:
    """``[C, 7]`` float64: the airport's candidates in the columns `RUNWAY_FIELDS` — threshold e, n, course, elevation,
    the landing screen's lateral limit, the runway limit and the missed approach altitude M (MSL; a go-around climbs
    under it, `flight.cpp` `go_around_climb`). The one table of them: the batch's
    `Runways` pads it per flight, the single flight (`single.SingleExecutor`) takes it as it is."""
    return np.array([[c.threshold_e_m, c.threshold_n_m, c.course_deg, c.elevation_m,
                      landing_cross_limit_m(geometry, index, spec.landing_cross_limit_m, spec.parallel_course_delta_deg),
                      runway_lateral_limit_m(geometry, index, spec), c.vertical_path.missed_altitude_m]
                     for index, c in enumerate(geometry.candidates)], dtype=np.float64)


@dataclass(frozen=True)
class Runways:
    """Each flight's candidate runways, padded to the batch's widest airport (NaN): ``[B, C]`` each — the threshold, the
    course, the elevation, how far off the centreline a crossing may lie and be an approach crossing (the landing
    screen's lateral limit, `vocabulary.airport.landing_cross_limit_m`) and how far a crossing of another candidate
    may lie and end the flight (its runway limit, `ends.runway_lateral_limit_m`), and the missed approach altitude M."""

    threshold_e_m: torch.Tensor
    threshold_n_m: torch.Tensor
    course_deg: torch.Tensor
    elevation_m: torch.Tensor
    landing_limit_m: torch.Tensor
    on_runway_m: torch.Tensor
    missed_altitude_m: torch.Tensor

    @classmethod
    def of(cls, geometries: Sequence[AirportGeometry], spec: VocabularySpec, *, dtype: torch.dtype,
           device: torch.device) -> Runways:
        tables = [runway_table(g, spec) for g in geometries]
        full = np.full((len(tables), max(len(t) for t in tables), len(RUNWAY_FIELDS)), math.nan)
        for row, table in zip(full, tables):
            row[: len(table)] = table
        return cls(**{name: torch.tensor(full[..., k], dtype=dtype, device=device)
                      for k, name in enumerate(RUNWAY_FIELDS)})
