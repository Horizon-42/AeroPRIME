"""Earth-centred earth-fixed positions, the local east-north-up rotation and the curvature radii on numpy arrays
(architecture review 3.2, the user 2026-11-20: geokit takes numpy). Any shape broadcasts; float64 throughout.

The one numeric form of each: `ecef_m` and `local_enu_rotation` moved from `ts_transformer/geometry/ground.py`,
`curvature_radii` is `geodesy.wgs84_curvature_radii` on arrays (written with numpy, so a float input gives a numpy
float). The casadi forms (`aerodynamic_model.casadi_coordinates_converter`, `casadi_simulator`) are symbolic mirrors.
"""

from __future__ import annotations

import numpy as np

from .constants import WGS84_A, WGS84_E2


def ecef_m(lat_deg, lon_deg, height_m) -> np.ndarray:
    """``[..., 3]`` earth-centred earth-fixed position (WGS84, metres) of geodetic positions (degrees, metres above
    the ellipsoid)."""
    lat, lon = np.radians(np.asarray(lat_deg, dtype=np.float64)), np.radians(np.asarray(lon_deg, dtype=np.float64))
    height = np.asarray(height_m, dtype=np.float64)
    radius_n = WGS84_A / np.sqrt(1.0 - WGS84_E2 * np.sin(lat) ** 2)
    return np.stack([(radius_n + height) * np.cos(lat) * np.cos(lon),
                     (radius_n + height) * np.cos(lat) * np.sin(lon),
                     (radius_n * (1.0 - WGS84_E2) + height) * np.sin(lat)], axis=-1)


def local_enu_rotation(lat_deg, lon_deg) -> np.ndarray:
    """``[..., 3, 3]``: the rotation from an earth-centred earth-fixed vector to east, north and up at ``(lat_deg,
    lon_deg)`` (its rows the three unit vectors)."""
    lat, lon = np.radians(np.asarray(lat_deg, dtype=np.float64)), np.radians(np.asarray(lon_deg, dtype=np.float64))
    zero = np.zeros_like(lat)
    east = np.stack([-np.sin(lon), np.cos(lon), zero], axis=-1)
    north = np.stack([-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)], axis=-1)
    up = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1)
    return np.stack([east, north, up], axis=-2)


def curvature_radii(lat_rad) -> tuple[np.ndarray, np.ndarray]:
    """``(R_M, R_N)``: the WGS84 meridional and prime-vertical curvature radii, metres, at latitudes in RADIANS (the
    closed forms of `geodesy.wgs84_curvature_radii`)."""
    denominator = 1.0 - WGS84_E2 * np.square(np.sin(lat_rad))
    return WGS84_A * (1.0 - WGS84_E2) / denominator**1.5, WGS84_A / np.sqrt(denominator)
