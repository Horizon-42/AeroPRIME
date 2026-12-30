"""The target-anchored metric frame: fixes and recorded positions (lat/lon) in the optimizer's ``(n, e)`` metres.

The ONE frame of the optimizer: the procedure legs (``procedure.segments``), the multi-aircraft judge and its separation
rows (``traffic``) all put positions in it. It is the ``*Normalized`` collocation schemes' own change of variables
(``collocation.schemes.normalization_cb``), computed with the same numbers in the same order, so a point's ``(n, e)`` is
bit for bit what the solver's decision variables are at that point:

    n = (lat - lat_t) / c_n,   c_n = 1 / R                  # north metres
    e = (lon - lon_t) / c_e,   c_e = 1 / (R · cos(lat_t))   # east  metres (cos of the *target* latitude)

(lat, lon in radians; ``R = geokit.WGS84_A``). The LTP maps to the origin. It is a local equirectangular frame: an east
distance is off by about ``tan(lat_t)·Δlat`` (Δlat from the target, radians) — 0.46 % at 36° N and 40 km
(:meth:`TargetFrame.east_scale_error`; multi-aircraft design §4.4).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from geokit import WGS84_A


@dataclass(frozen=True)
class TargetFrame:
    """The flat metric frame anchored at the target (the LTP), in the solver's own numbers."""

    lat_t_deg: float
    lon_t_deg: float

    @property
    def _b(self) -> tuple[float, float]:
        return math.radians(self.lat_t_deg), math.radians(self.lon_t_deg)

    @property
    def _c(self) -> tuple[float, float]:
        return 1.0 / WGS84_A, 1.0 / (WGS84_A * math.cos(math.radians(self.lat_t_deg)))

    def to_ne(self, lat_deg, lon_deg) -> np.ndarray:
        """Convert geodetic ``lat/lon`` (degrees) to ``(n, e)`` metres in this frame.

        Accepts scalars or array-likes; returns shape ``(..., 2)`` (``(2,)`` for scalars).

        Raises for input on the far side of the antimeridian from the target: the raw
        ``lon − lon_t`` difference maps such a fix tens of thousands of km away, and the
        optimizer's ``normalization_cb`` shares the same non-wrapping assumption — a TMA
        straddling ±180° needs BOTH transforms taught to wrap, not a silent fix here.
        """
        lat = np.asarray(lat_deg, dtype=float)
        lon = np.asarray(lon_deg, dtype=float)
        if np.any(np.abs(lon - self.lon_t_deg) > 180.0):
            raise ValueError(
                "TargetFrame does not span the antimeridian: |lon - lon_t| > 180 deg "
                f"(target lon {self.lon_t_deg})"
            )
        (b_lat, b_lon), (c_n, c_e) = self._b, self._c
        return np.stack([(np.radians(lat) - b_lat) / c_n, (np.radians(lon) - b_lon) / c_e], axis=-1)

    def to_latlon(self, ne) -> np.ndarray:
        """Inverse of :meth:`to_ne`: ``(n, e)`` metres back to ``(lat, lon)`` degrees, shape ``(..., 2)``."""
        ne = np.asarray(ne, dtype=float)
        (b_lat, b_lon), (c_n, c_e) = self._b, self._c
        return np.stack([np.degrees(ne[..., 0] * c_n + b_lat), np.degrees(ne[..., 1] * c_e + b_lon)], axis=-1)

    def east_scale_error(self, lat_deg) -> float:
        """The largest relative east-distance error of the frame at the given latitudes."""
        lat_t = math.radians(self.lat_t_deg)
        return float(np.max(np.abs(np.tan(lat_t) * (np.radians(lat_deg) - lat_t))))
