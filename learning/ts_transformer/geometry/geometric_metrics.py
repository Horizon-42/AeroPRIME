"""The arc-aligned ADE (`arc_aligned_ade_m`): what a path's GEOMETRY got wrong, apart from when it flew it — the mean
3D distance between two geodetic paths at the same FRACTION of their own horizontal arc length (``ARC_POINTS``
fractions, the anchor excluded, the ADE grid's convention): order-preserving and speed-free, the closest cousin of ADE.

Every path is geodetic: rows of latitude (°), longitude (°), height (m) (`geometry.ground`, the user 2026-11-08: a
horizontal distance on the ellipsoid, a 3D distance between earth-centred positions). A path whose polyline reverses
heading at many of its nodes (a saw-tooth) has an arc length that parametrises nothing: read the metric on routes only
(`reversal_share` at most ``ARC_FAMILY_MAX_REVERSAL_SHARE``; `experiments/qualitative_cases.py` reads both).
The other time-free metrics of the one-tier readouts (chamfer, Fréchet, along-path lag, the table cells) were deleted on
2026-11-15 with no live caller.
"""

from __future__ import annotations

import numpy as np

from ts_transformer.geometry.arc_length_geometry import resample_horizontal_arc_length_numpy
from ts_transformer.geometry.ground import distance_3d_m, east_north_m

ARC_POINTS = 64
# A polyline whose consecutive steps reverse heading (> 90°) at more than this share of its
# nodes is a saw-tooth, not a route, and its arc length parametrises nothing (measured
# 2026-09-05: state arms p50 0.50, control arms and the truth 0.000, truth max 0.008).
ARC_FAMILY_MAX_REVERSAL_SHARE = 0.05


def arc_aligned_ade_m(pred_xyz: np.ndarray, truth_xyz: np.ndarray, *, points: int = ARC_POINTS) -> float:
    """Mean 3D distance at the same fractions of each geodetic path's own horizontal arc length
    (``1/points … 1``; the shared anchor at fraction 0 is not scored)."""
    pred = resample_horizontal_arc_length_numpy(np.asarray(pred_xyz)[:, :3], points=points + 1)[1:]
    truth = resample_horizontal_arc_length_numpy(np.asarray(truth_xyz)[:, :3], points=points + 1)[1:]
    return float(distance_3d_m(pred, truth).mean())


def reversal_share(xy: np.ndarray) -> float:
    """Share of a geodetic polyline's interior nodes at which the heading reverses (consecutive
    non-zero steps more than 90° apart) — ~0 on a route, ~0.5 on a node-scale saw-tooth. A step's heading is read in
    the local frame at its first row."""
    xy = np.asarray(xy, dtype=np.float64)
    step = east_north_m(xy[1:], xy[:-1])
    step = step[np.hypot(*step.T) > 0.0]
    heading = np.arctan2(step[:, 1], step[:, 0])
    turn = np.abs((np.diff(heading) + np.pi) % (2.0 * np.pi) - np.pi)
    return float((turn > 0.5 * np.pi).mean()) if len(turn) else 0.0
