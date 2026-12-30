"""The optimizer's recorded traffic (`RecordedFlight`, `Traffic`): the flights of a window that the commanded aircraft
must stay separated from, each on its MSL samples.

Every window comes from the shared window layer (`traffic.layer_window`, architecture plan steps 4.5b and 4.5e): the
batch's and the Solve view's job alike; no roster is read. A flight is in the air from its first sample to its last;
between samples its position is the linear interpolation. `Traffic.to_json` carries a window's traffic to the Solve
view's job process.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class RecordedFlight:
    """One recorded arrival: UTC sample times (s), its MSL track, and at each sample its runway in force R (None: none
    in force) and its go-around flag G, which the separation judge reads (``traffic.check``; `traffic_scene.final`
    leaves both to its caller): its artefact's, as the window layer gives them
    (`traffic.layer_window.flight_of_record`)."""

    flight_key: str
    runway: str                   # its landed runway
    typecode: str | None          # None: the identity resolver found no ICAO type
    t_utc_s: np.ndarray
    lat_deg: np.ndarray
    lon_deg: np.ndarray
    alt_m: np.ndarray
    runway_in_force: tuple[str | None, ...]
    go_around: np.ndarray         # [samples] bool

    def __post_init__(self) -> None:
        if not len(self.runway_in_force) == len(self.go_around) == len(self.t_utc_s):
            raise ValueError(f"{self.flight_key}: one R and one G for each sample")

    def sample_at(self, t_utc_s: float) -> int:
        """The sample at or before ``t_utc_s`` (inside the span): the one whose R and G are in force then."""
        return int(np.searchsorted(self.t_utc_s, t_utc_s, side="right")) - 1

    @property
    def start_utc_s(self) -> float:
        return float(self.t_utc_s[0])

    @property
    def end_utc_s(self) -> float:
        return float(self.t_utc_s[-1])

    def at(self, t_utc_s: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(lat, lon, alt)`` at the given UTC times, linear between samples (inside the span only)."""
        return (np.interp(t_utc_s, self.t_utc_s, self.lat_deg),
                np.interp(t_utc_s, self.t_utc_s, self.lon_deg),
                np.interp(t_utc_s, self.t_utc_s, self.alt_m))

    def to_json(self) -> dict[str, Any]:
        """The flight as JSON values; `from_json` reads it back unchanged (a float keeps its value through JSON)."""
        return {"flight_key": self.flight_key, "runway": self.runway, "typecode": self.typecode,
                "t_utc_s": self.t_utc_s.tolist(), "lat_deg": self.lat_deg.tolist(), "lon_deg": self.lon_deg.tolist(),
                "alt_m": self.alt_m.tolist(), "runway_in_force": list(self.runway_in_force),
                "go_around": self.go_around.tolist()}

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "RecordedFlight":
        """A flight as `to_json` writes it."""
        return cls(data["flight_key"], data["runway"], data["typecode"], np.asarray(data["t_utc_s"], dtype=float),
                   np.asarray(data["lat_deg"], dtype=float), np.asarray(data["lon_deg"], dtype=float),
                   np.asarray(data["alt_m"], dtype=float), tuple(data["runway_in_force"]),
                   np.asarray(data["go_around"], dtype=bool))


@dataclass(frozen=True)
class Traffic:
    """An airport's recorded arrivals and the runway targets they land on (``runway_targets``:
    runway -> ``{lat, lon, course_deg, ...}``, the manifest's)."""

    airport: str
    flights: tuple[RecordedFlight, ...]
    runway_targets: dict

    def flight(self, flight_key: str) -> RecordedFlight:
        """The recorded flight ``flight_key`` (a commanded scenario's own record)."""
        found = [f for f in self.flights if f.flight_key == flight_key]
        if len(found) != 1:
            raise KeyError(f"{len(found)} recorded flight(s) with flight_key {flight_key!r} at {self.airport}")
        return found[0]

    def airborne(self, start_utc_s: float, end_utc_s: float, *, exclude: str) -> list[RecordedFlight]:
        """The flights in the air at some time in ``[start, end]``, less the flight ``exclude``."""
        return [f for f in self.flights
                if f.start_utc_s <= end_utc_s and f.end_utc_s >= start_utc_s and f.flight_key != exclude]

    def to_json(self) -> dict[str, Any]:
        """The traffic as JSON values (`RecordedFlight.to_json`); `from_json` reads it back unchanged."""
        return {"airport": self.airport, "flights": [f.to_json() for f in self.flights],
                "runway_targets": self.runway_targets}

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "Traffic":
        """The traffic as `to_json` writes it."""
        return cls(data["airport"], tuple(RecordedFlight.from_json(f) for f in data["flights"]),
                   dict(data["runway_targets"]))
