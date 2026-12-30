"""Horizontal coordinate frames: an ENU chart anchored at the runway threshold, and one anchored at the airport.

``ENUFrame`` puts the origin at the assigned runway threshold, so the target IS the origin and the position channels
are distance-to-go (a flight's series, `FlightSeries.frame`). ``AirportENUFrame`` puts the origin at the airport
reference point instead: one chart per airport, shared by every runway, in which the target is an ordinary point
(``FlightSeries.target_chart``; the vocabulary's airport frame). Nothing downstream may equate the origin with the
threshold.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass

from aerodynamic_model.common import GeodeticState
from geokit import METRES_PER_DEG_LAT, WGS84_A, metres_per_deg_lon, wgs84_curvature_radii


@dataclass(frozen=True)
class CoordinateFrame(ABC):
    """Projection utilities shared by concrete horizontal coordinate frames."""

    lat0: float
    lon0: float
    alt0: float

    @classmethod
    def for_state(cls, state: GeodeticState) -> CoordinateFrame:
        return cls(lat0=state.latitude, lon0=state.longitude, alt0=state.altitude)

    @property
    def m_per_deg_lon(self) -> float:
        return metres_per_deg_lon(self.lat0)

    def latlon_from_horizontal(self, first: float, second: float) -> tuple[float, float]:
        """Configured horizontal coordinates in metres -> ``(lat, lon)`` degrees."""
        east, north = self.to_world_horizontal(first, second)
        return (
            self.lat0 + north / METRES_PER_DEG_LAT,
            self.lon0 + east / self.m_per_deg_lon,
        )

    def horizontal_from_latlon(self, lat_deg, lon_deg):
        """``(lat, lon)`` degrees -> this frame's horizontal coordinates in metres.

        The exact inverse of :meth:`latlon_from_horizontal` (same projection, same
        constants); works element-wise on numpy arrays."""
        return self.from_world_horizontal(
            (lon_deg - self.lon0) * self.m_per_deg_lon,
            (lat_deg - self.lat0) * METRES_PER_DEG_LAT,
        )

    def chart_velocity_factors(self, lat_deg: float, alt_m: float) -> tuple[float, float]:
        """Transport factors from physical ENU velocity to chart derivatives."""
        r_m, r_n = wgs84_curvature_radii(lat_deg)
        cos_lat0 = math.cos(math.radians(self.lat0))
        cos_lat = math.cos(math.radians(lat_deg))
        return (
            WGS84_A * cos_lat0 / ((r_n + alt_m) * cos_lat),
            WGS84_A / (r_m + alt_m),
        )

    @abstractmethod
    def from_world_horizontal(self, east: float, north: float) -> tuple[float, float]:
        """World EN chart components -> this frame's horizontal axes."""

    @abstractmethod
    def to_world_horizontal(self, first: float, second: float) -> tuple[float, float]:
        """This frame's horizontal axes -> world EN chart components."""


@dataclass(frozen=True)
class ENUFrame(CoordinateFrame):
    """Unrotated local east/north/up frame anchored at the runway threshold."""

    def from_world_horizontal(self, east: float, north: float) -> tuple[float, float]:
        return east, north

    def to_world_horizontal(self, first: float, second: float) -> tuple[float, float]:
        return first, second


@dataclass(frozen=True)
class AirportReference:
    """An airport reference point — the anchor of the airport-fixed frame (MSL metres)."""

    code: str
    lat: float
    lon: float
    elevation_msl_m: float


@dataclass(frozen=True)
class AirportENUFrame(ENUFrame):
    """Unrotated east/north/up frame anchored at the AIRPORT reference point.

    Same projection as :class:`ENUFrame`; only the anchor differs, and that difference is
    the experiment: every runway of one airport shares ONE chart, so the physical airspace
    (downwinds, STARs) lands at the same chart coordinates whichever runway is assigned —
    and the target is no longer the origin. Consumers measure distance-to-go, crossing
    planes and approach geometry from ``FlightSeries.target_chart``, never from ``(0, 0)``.
    """

    code: str

    @classmethod
    def for_state(cls, state: GeodeticState) -> AirportENUFrame:
        raise TypeError(
            "AirportENUFrame is anchored at an airport reference point, not at a state; "
            "build it with for_airport"
        )

    @classmethod
    def for_airport(cls, reference: AirportReference) -> AirportENUFrame:
        return cls(
            lat0=reference.lat,
            lon0=reference.lon,
            alt0=reference.elevation_msl_m,
            code=reference.code,
        )


#: The name a settings record gives the threshold-anchored ENU chart (`SeriesSettings.record`).
COORDINATE_FRAME_ENU = "enu"
