"""One flight's per-step signals in the airport frame (`FlightSignals`): what the labeller reads, the prior reads as
its state input, and the landing judge checks a flown sentence on.

Torch-free and free of the data plane: the signals are built from a flight by the labeller
(`labeller.signals.signals_from_series`); this module only says what they are.
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np


#: The per-row arrays, in storage order.
ROW_FIELDS = ("time_s", "e_m", "n_m", "altitude_m", "track_deg", "ground_speed_mps", "vertical_rate_mps")


@dataclass
class FlightSignals:
    dataset_id: str
    airport: str
    runway: str
    typecode: str | None          # the flight's ICAO type; None = identity unresolved
    #: ISO UTC of row 0 (``time_s`` = 0): the arrival slice's entry, its first kept sample — NOT the
    #: track's ``start_time_utc``, which is a median 45 s earlier (the repo's two-window trap)
    entry_time_utc: str
    landing_time_utc: str         # ISO UTC; the flight's operating day is this one's (`data.day_split`)
    time_s: np.ndarray            # [N] seconds from the built flight's first row, uniform step
    e_m: np.ndarray               # [N] airport frame, metres
    n_m: np.ndarray
    altitude_m: np.ndarray        # [N] geometric MSL
    track_deg: np.ndarray         # [N] compass, true north, UNWRAPPED along time
    ground_speed_mps: np.ndarray  # [N]
    vertical_rate_mps: np.ndarray  # [N] climbing positive

    @property
    def n_rows(self) -> int:
        return len(self.time_s)

    def horizontal_distance_m(self) -> np.ndarray:
        """Cumulative horizontal path from the first row (trapezoid on ground speed)."""
        dt = np.diff(self.time_s)
        steps = 0.5 * (self.ground_speed_mps[1:] + self.ground_speed_mps[:-1]) * dt
        return np.concatenate(([0.0], np.cumsum(steps)))
