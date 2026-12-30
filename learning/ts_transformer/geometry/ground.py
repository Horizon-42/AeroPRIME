"""Distances on the ground: every distance a measurement reads, from geodetic positions (the user, 2026-11-08).

The airport frame (`data.coordinate_frames`) is an equirectangular chart: ``e = (λ − λ0) · a · cos φ0`` and
``n = (φ − φ0) · a``, ``a`` the WGS84 semi-major axis. It is an exact, invertible representation of a position, but one
metre of ``e`` or ``n`` is not one metre on the ground: at 30–39° of latitude a north–south chart distance is 0.28–0.42 %
longer than the ground distance and an east–west one 0.08–0.13 % shorter (``geokit.wgs84_curvature_radii``). The
executor and the model's channels convert velocities with the exact factors (`CoordinateFrame.chart_velocity_factors`),
so a flown track is right; only a distance read as ``hypot(Δe, Δn)`` is not.

A measurement therefore reads a position as its geodetic position ``(latitude °, longitude °, height m)``
(`chart_geodetic`) and measures each quantity where it applies, on no common plane:

- **a 3D distance** (`distance_3d_m`): the straight distance between the two points' earth-centred earth-fixed (WGS84)
  positions. No approximation.
- **a horizontal distance** (`horizontal_distance_m`): the distance on the ellipsoid, as the chord between the two
  points at height 0. The chord is shorter than the geodesic by ``d³ / (24 R²)`` (``R`` the earth's radius): 1 · 10⁻⁴ m
  at 5 km, 8 · 10⁻³ m at 20 km. A horizontal distance is on the ellipsoid, not at the aircraft's height (where it is
  ``H / R`` longer: 0.05 % at 3,000 m).
- **a height difference**: the heights subtracted.
- **horizontal components** (`east_north_m`): the horizontal offset of one point from another (the chord at height 0),
  east and north in the local frame at the other point (`local_enu_rotation`).

The three are each exact, so they do not satisfy ``3D² = horizontal² + height²`` exactly: their definitions differ.

`chart_on_ground` is the plane tangent to the ellipsoid at one reference point (a threshold), for the components of an
end point against a landing gate at that threshold: its horizontal distances are short by about ``(r / R)² / 2`` at ``r``
from the reference point.

The height enters the earth-centred position as an ellipsoidal height; a height above mean sea level is used for it,
which moves a 3D distance by ``N / R`` of it (``N`` ≈ −30 m, the geoid's separation over the US: 5 · 10⁻⁶) and a
horizontal distance not at all.
"""

from __future__ import annotations

import numpy as np

from geokit import WGS84_A, WGS84_E2
from aerodynamic_model.coordinate_frames import CoordinateFrame


def ecef_m(lat_deg, lon_deg, height_m) -> np.ndarray:
    """``[..., 3]`` earth-centred earth-fixed position (WGS84, metres) of geodetic positions (degrees, metres above
    the ellipsoid)."""
    lat, lon = np.radians(np.asarray(lat_deg, dtype=np.float64)), np.radians(np.asarray(lon_deg, dtype=np.float64))
    height = np.asarray(height_m, dtype=np.float64)
    radius_n = WGS84_A / np.sqrt(1.0 - WGS84_E2 * np.sin(lat) ** 2)
    return np.stack([(radius_n + height) * np.cos(lat) * np.cos(lon),
                     (radius_n + height) * np.cos(lat) * np.sin(lon),
                     (radius_n * (1.0 - WGS84_E2) + height) * np.sin(lat)], axis=-1)


def chart_geodetic(frame: CoordinateFrame, xyz: np.ndarray) -> np.ndarray:
    """``[N, 3]`` geodetic positions (latitude °, longitude °, height) of positions ``xyz`` ``[N, 3]`` of ``frame``
    (its horizontal axes, the height kept)."""
    xyz = np.asarray(xyz, dtype=np.float64)
    lat, lon = frame.latlon_from_horizontal(xyz[:, 0], xyz[:, 1])
    return np.column_stack([lat, lon, xyz[:, 2]])


def _surface(points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    return ecef_m(points[..., 0], points[..., 1], 0.0)


def distance_3d_m(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``[...]`` 3D distance between geodetic positions ``a`` and ``b`` ``[..., 3]`` (module docstring)."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return np.linalg.norm(ecef_m(a[..., 0], a[..., 1], a[..., 2]) - ecef_m(b[..., 0], b[..., 1], b[..., 2]), axis=-1)


def horizontal_distance_m(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``[...]`` horizontal distance on the ellipsoid between geodetic positions ``a`` and ``b`` ``[..., ≥ 2]``
    (latitude, longitude first; module docstring)."""
    return np.linalg.norm(_surface(a) - _surface(b), axis=-1)


def local_enu_rotation(lat_deg, lon_deg) -> np.ndarray:
    """``[..., 3, 3]``: the rotation from an earth-centred earth-fixed vector to east, north and up at ``(lat_deg,
    lon_deg)`` (its rows the three unit vectors)."""
    lat, lon = np.radians(np.asarray(lat_deg, dtype=np.float64)), np.radians(np.asarray(lon_deg, dtype=np.float64))
    zero = np.zeros_like(lat)
    east = np.stack([-np.sin(lon), np.cos(lon), zero], axis=-1)
    north = np.stack([-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)], axis=-1)
    up = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1)
    return np.stack([east, north, up], axis=-2)


def east_north_m(of: np.ndarray, at: np.ndarray) -> np.ndarray:
    """``[..., 2]``: the horizontal offset of the geodetic positions ``of`` from ``at`` ``[..., ≥ 2]`` (the chord at
    height 0), east and north in the local frame at ``at``."""
    at = np.asarray(at, dtype=np.float64)
    rotation = local_enu_rotation(at[..., 0], at[..., 1])
    return np.einsum("...ij,...j->...i", rotation[..., :2, :], _surface(of) - _surface(at))


def ground_offsets_m(lat_deg, lon_deg, height_m, lat0_deg: float, lon0_deg: float) -> np.ndarray:
    """``[..., 3]``: east and north of geodetic positions on the plane tangent to the ellipsoid at
    ``(lat0_deg, lon0_deg)`` (metres), and their height ``height_m`` unchanged (`chart_on_ground`)."""
    offset = ecef_m(lat_deg, lon_deg, height_m) - ecef_m(lat0_deg, lon0_deg, 0.0)
    east_north = np.einsum("ij,...j->...i", local_enu_rotation(lat0_deg, lon0_deg)[:2], offset)
    height = np.broadcast_to(np.asarray(height_m, dtype=np.float64), east_north.shape[:-1])
    return np.concatenate([east_north, height[..., None]], axis=-1)


def chart_on_ground(frame: CoordinateFrame, xyz: np.ndarray, lat0_deg: float, lon0_deg: float) -> np.ndarray:
    """``[N, 3]``: positions ``xyz`` ``[N, 3]`` of ``frame`` (its horizontal axes, height above mean sea level) on the
    plane tangent at ``(lat0_deg, lon0_deg)``, their height unchanged: only for the components of an end point against
    a landing gate at that point (module docstring)."""
    geodetic = chart_geodetic(frame, xyz)
    return ground_offsets_m(geodetic[:, 0], geodetic[:, 1], geodetic[:, 2], lat0_deg, lon0_deg)
