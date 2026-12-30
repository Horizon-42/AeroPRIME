"""A trajectory resampled at even steps of its horizontal arc length (`geometric_metrics` reads it).

The positions are geodetic (latitude °, longitude °, height m); the arc length is the sum of the steps' horizontal
distances on the ellipsoid (`geometry.ground.horizontal_distance_m`), and a resampled point is interpolated linearly in
latitude, longitude and height between its two rows (rows a few hundred metres apart: under a millimetre off the
ellipsoid's path).

The one-tier validation's arc-aligned metrics on normalised tensors (`arc_length_geometry_metrics`,
`arc_length_velocity_metrics`) are archived with the one-tier pipeline (2026-11-06).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ts_transformer.data.channels import POSITION_IDX
from ts_transformer.geometry.ground import horizontal_distance_m


@dataclass(frozen=True)
class _NumpyArcPlan:
    lower: np.ndarray
    upper: np.ndarray
    fraction: np.ndarray


def _horizontal_arc_plan_numpy(
    positions: np.ndarray, *, points: int
) -> _NumpyArcPlan:
    positions = np.asarray(positions, dtype=np.float64)
    if positions.ndim != 2 or positions.shape[1] != len(POSITION_IDX):
        raise ValueError("positions must be [P,3]")
    if len(positions) < 2:
        raise ValueError("arc-length curve must contain at least two points")
    if points <= 1:
        raise ValueError("arc-length grid points must be greater than one")

    segment_length = horizontal_distance_m(positions[1:], positions[:-1])
    cumulative = np.concatenate(([0.0], np.cumsum(segment_length)))
    targets = np.linspace(0.0, cumulative[-1], points, dtype=np.float64)
    upper = np.searchsorted(cumulative, targets, side="left")
    upper = np.clip(upper, 1, len(positions) - 1)
    lower = upper - 1
    denominator = np.maximum(
        cumulative[upper] - cumulative[lower], np.finfo(np.float64).eps
    )
    fraction = np.clip(
        (targets - cumulative[lower]) / denominator, 0.0, 1.0
    )
    return _NumpyArcPlan(lower, upper, fraction)


def _interpolate_numpy(values: np.ndarray, plan: _NumpyArcPlan) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    return values[plan.lower] + plan.fraction[:, None] * (
        values[plan.upper] - values[plan.lower]
    )


def resample_horizontal_arc_length_numpy(
    positions: np.ndarray,
    *,
    points: int,
) -> np.ndarray:
    """Geodetic positions ``positions`` [P, 3] at ``points`` even steps of their horizontal arc length, the ends
    included (module docstring)."""

    plan = _horizontal_arc_plan_numpy(positions, points=points)
    return _interpolate_numpy(positions, plan)
