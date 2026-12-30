"""The optimizer's recorded traffic (`RecordedFlight`, `Traffic`): the flights of a window that the commanded aircraft
must stay separated from, each on its MSL samples.

Every window comes from the shared window layer (`traffic.layer_window`, architecture plan steps 4.5b and 4.5e): the
batch's and the Solve view's job alike; no roster is read. A flight is in the air from its first sample to its last;
between samples its position is the linear interpolation. `Traffic.to_json` carries a window's traffic to the Solve
view's job process.
"""

from __future__ import annotations

import math

from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from trajectory_data_process.identity import ARRIVAL, DEPARTURE, OTHER
from vocabulary.airport import AirportGeometry


@dataclass(frozen=True)
class RecordedFlight:
    """One recorded aircraft: UTC sample times (s), its MSL track, and at each sample its runway in force R (None: none
    in force) and its go-around flag G, which the separation judge reads (``traffic.check``; `traffic_scene.final`
    leaves both to its caller): its artefact's, as the window layer gives them
    (`traffic.layer_window.flight_of_record`). ``kind`` (`trajectory_data_process.identity`): an arrival, which lands at its
    last sample (a landing slot, a crossing), or a departure or ``other`` track of the recorded-traffic artefact
    (design `docs/data_pipe/traffic_windows/recorded_traffic_kinds.md` S7): traffic to separate from, no landing, R
    none, no runway; a departure has its runway (``departure_runway``) and its estimated lift-off (``liftoff_utc_s``,
    `labeller.recorded_traffic`: at or before its first sample)."""

    flight_key: str
    runway: str | None            # its landed runway; None for a departure or other track
    typecode: str | None          # None: the identity resolver found no ICAO type
    t_utc_s: np.ndarray
    lat_deg: np.ndarray
    lon_deg: np.ndarray
    alt_m: np.ndarray
    runway_in_force: tuple[str | None, ...]
    go_around: np.ndarray         # [samples] bool
    kind: str
    departure_runway: str | None  # a departure's runway (S1's); None for every other kind
    liftoff_utc_s: float = math.nan   # a departure's lift-off (UTC, s); NaN for every other kind

    def __post_init__(self) -> None:
        if not len(self.runway_in_force) == len(self.go_around) == len(self.t_utc_s):
            raise ValueError(f"{self.flight_key}: one R and one G for each sample")
        if self.kind not in (ARRIVAL, DEPARTURE, OTHER):
            raise ValueError(f"{self.flight_key}: kind {self.kind!r} is none of {(ARRIVAL, DEPARTURE, OTHER)}")
        if (self.runway is not None) != (self.kind == ARRIVAL) or (self.departure_runway is not None) != (
                self.kind == DEPARTURE):
            raise ValueError(f"{self.flight_key}: an arrival has its landed runway and a departure its runway, "
                             f"only they")
        if math.isfinite(self.liftoff_utc_s) != (self.kind == DEPARTURE) or self.liftoff_utc_s > self.t_utc_s[0]:
            raise ValueError(f"{self.flight_key}: a departure, and only a departure, lifts off, at or before its "
                             f"first sample")

    @property
    def arrival(self) -> bool:
        """It lands at its last sample."""
        return self.kind == ARRIVAL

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
                "go_around": self.go_around.tolist(), "kind": self.kind, "departure_runway": self.departure_runway,
                "liftoff_utc_s": self.liftoff_utc_s if self.kind == DEPARTURE else None}

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "RecordedFlight":
        """A flight as `to_json` writes it."""
        return cls(data["flight_key"], data["runway"], data["typecode"], np.asarray(data["t_utc_s"], dtype=float),
                   np.asarray(data["lat_deg"], dtype=float), np.asarray(data["lon_deg"], dtype=float),
                   np.asarray(data["alt_m"], dtype=float), tuple(data["runway_in_force"]),
                   np.asarray(data["go_around"], dtype=bool), data["kind"], data["departure_runway"],
                   math.nan if data["liftoff_utc_s"] is None else data["liftoff_utc_s"])


@dataclass(frozen=True)
class Traffic:
    """An airport's recorded aircraft and the runway targets its arrivals land on (``runway_targets``:
    runway -> ``{lat, lon, course_deg, ...}``, the manifest's); the window layer's ``geometry`` of the airport and its
    rows' step ``row_s``, which the separation judge reads (``traffic.check``), and the judge contract of the window's
    scene by name (``judge``, `traffic_scene.judge_rules`; `traffic_windows.scene.Scene.judge`)."""

    geometry: AirportGeometry
    flights: tuple[RecordedFlight, ...]
    runway_targets: dict
    row_s: float
    judge: str

    @property
    def airport(self) -> str:
        return self.geometry.code

    def with_flights(self, flights: tuple[RecordedFlight, ...]) -> "Traffic":
        """The same airport with ``flights``."""
        return replace(self, flights=tuple(flights))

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
        return {"geometry": self.geometry.to_dict(), "flights": [f.to_json() for f in self.flights],
                "runway_targets": self.runway_targets, "row_s": self.row_s, "judge": self.judge}

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "Traffic":
        """The traffic as `to_json` writes it."""
        return cls(AirportGeometry.from_dict(data["geometry"]),
                   tuple(RecordedFlight.from_json(f) for f in data["flights"]), dict(data["runway_targets"]),
                   float(data["row_s"]), data["judge"])
