"""The wind each flight flies in (design `docs/wind_air_referenced_words.md` W3): under an executor spec whose
``words_frame`` is ``air`` every flight takes its airport's wind field (`wind.WindField`) and the UTC time of its own
cycle 0; under ``ground`` no flight takes one. The C++ core reads the field at the flight's time and height each cycle
(`cpp/src/frame.cpp`, `WindGrid::at`, the reading of `WindField.at`) and refuses a point the field does not know.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from executor.params import ExecutorParams
from wind.field import HEIGHT_STEP_M, TIME_STEP_S, WindField, air_velocity

from executor import _executor_cpp as cpp


@dataclass(frozen=True)
class FlightWinds:
    """Each flight's wind field (its airport's) and the UTC time of its own cycle 0, s; one entry per flight."""

    fields: Sequence[WindField]
    start_utc_s: np.ndarray

    def __post_init__(self) -> None:
        if len(self.fields) != len(self.start_utc_s):
            raise ValueError(f"{len(self.fields)} wind fields for {len(self.start_utc_s)} start times")

    def take(self, flights: Sequence[int]) -> "FlightWinds":
        """The winds of ``flights`` (indices, repeats permitted), in that order."""
        index = np.asarray(flights, dtype=np.int64)
        return FlightWinds([self.fields[i] for i in index], np.asarray(self.start_utc_s)[index])

    def air_motion(self, own_s: np.ndarray, height_msl_m: np.ndarray, track_deg: np.ndarray,
                   ground_speed_mps: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The motion the procedure masks read of each flight under an air-referenced vocabulary (`masks.procedure`
        `AirMotion`; design `docs/wind_air_referenced_words.md` W6): its horizontal true airspeed and the wind at it
        (east, north), ``[B]`` each — the wind at the flight's own time ``own_s`` (s from its cycle 0) and its MSL
        height, the airspeed its ground velocity (``track_deg``, ``ground_speed_mps``) less that wind. The speaking
        loop's and the labels' closed loop's one reading."""
        times = np.asarray(self.start_utc_s, dtype=np.float64) + np.asarray(own_s, dtype=np.float64)
        heights = np.asarray(height_msl_m, dtype=np.float64)
        wind = np.zeros((len(self.fields), 2))
        for field in {id(f): f for f in self.fields}.values():   # the flights of one airport's field at once
            k = np.flatnonzero([f is field for f in self.fields])
            wind[k, 0], wind[k, 1] = field.at(times[k], heights[k])
        airspeed = np.hypot(*air_velocity(np.asarray(ground_speed_mps, dtype=np.float64),
                                          np.radians(np.asarray(track_deg, dtype=np.float64)), wind[:, 0], wind[:, 1]))
        return airspeed, np.ascontiguousarray(wind[:, 0]), np.ascontiguousarray(wind[:, 1])

    def grids(self) -> list["cpp.WindGrid"]:
        """The fields as the C++ core takes them; each airport's field is handed over once."""
        made: dict[int, cpp.WindGrid] = {}
        return [made.setdefault(id(f), grid(f)) for f in self.fields]


def grid(field: WindField) -> "cpp.WindGrid":
    return cpp.WindGrid(t0_utc_s=float(field.times_s[0]), dt_s=float(TIME_STEP_S), h0_m=float(field.heights_m[0]),
                        dh_m=float(HEIGHT_STEP_M), east=np.ascontiguousarray(field.east_mps, dtype=np.float64),
                        north=np.ascontiguousarray(field.north_mps, dtype=np.float64))


def require_winds(params: ExecutorParams, winds: FlightWinds | None, highest_m: np.ndarray
                  ) -> tuple[np.ndarray, list]:
    """The C++ arguments ``(start_utc_s, winds)`` of the flights: a wind for each flight exactly under an
    air-referenced spec, its field reaching ``highest_m`` (``[B]``, MSL m: the highest height each flight's words can
    hold, its airport's elevation + `Words.highest_height_m`), so that no word flies a flight out of its field."""
    flights = len(highest_m)
    if (params.words_frame == "air") != (winds is not None):
        raise ValueError(f"words_frame {params.words_frame!r}: "
                         + ("every flight needs its wind field" if winds is None else "the flights take no wind"))
    if winds is None:
        return np.zeros(flights, dtype=np.float64), []
    if len(winds.fields) != flights:
        raise ValueError(f"{len(winds.fields)} wind fields for {flights} flights")
    tops = np.array([f.heights_m[-1] for f in winds.fields])
    low = np.flatnonzero(tops < highest_m)
    if low.size:
        f = int(low[0])
        raise ValueError(f"{low.size} flight(s)' wind field ends under the highest height their words can hold, the "
                         f"first ({winds.fields[f].airport}) at {tops[f]:.0f} m under {highest_m[f]:.0f} m MSL")
    return np.ascontiguousarray(winds.start_utc_s, dtype=np.float64), winds.grids()
