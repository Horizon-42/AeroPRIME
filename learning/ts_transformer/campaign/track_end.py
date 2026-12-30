"""A flown track against its observed track and the landing gate of its runway in force (the user, 2026-11-07).

One flown track (the airport frame: east, north, height MSL; row 0 the start, which the observed track shares) is
measured on the ground (the user 2026-11-08; `geometry.ground`: the airport frame's chart metres are not ground metres,
0.1–0.4 %): the errors against the observed track from both tracks' geodetic positions (`geometry.ground.chart_geodetic`),
each where it applies; the end against the gate on the plane tangent to the ellipsoid at the threshold of R, the runway
in force at the end (`at_threshold`), heights MSL unchanged.

- **arc ADE**: `geometry.geometric_metrics.arc_aligned_ade_m`: the mean 3D distance at the fractions 1/64 … 1 of each
  path's own horizontal arc length on the ellipsoid (the start not scored). **arc FDE**: the 3D distance between the
  two paths' last points (arc fraction 1). The observed path runs from the start to the end of the arrival slice.
- **The end against the landing gate** (`gate_offsets`): the end point is the last row, or, when the last step crosses
  the threshold plane of R (the runway in force at the end, the runway the judge reads a landing on), the point on the
  plane.
  Its three components relative to the gate's centre (on the extended centreline, at the threshold, at LTP + TCH, the
  evaluation's target): metres before the threshold plane along the course (negative: past it), metres right of the
  centreline, metres above LTP + TCH; along and right of the course's true direction on the tangent plane (the end is
  close to the threshold, where the plane is the ground to millimetres, and the gate is defined there). The gate
  is the evaluation's landing gate on the threshold plane
  (`judge.thresholds.AssessmentContext.limits`): laterally the runway's half-width, vertically ±22 m about
  LTP + TCH. ``gate_distance_m`` is the 3D distance from the end point to that rectangle: 0 inside it.

A crossing of the gate is necessary for the evaluation's pass, not sufficient (its speed gate is not geometric).

- **The errors over a fixed horizon** (`horizon_errors`; the user, 2026-11-07: the papers' own measure, for a
  comparison with their numbers): time-aligned over the first ``rows`` 2 s rows after the start, the mean absolute
  error in east, north (the horizontal offset in the local frame at the observed point) and height, the ADE (mean 3D
  distance) and the FDE (3D distance at the last of those rows). A
  track or an observed track with fewer rows has no value (None): the measure is not stretched or cut.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from executor.ends import plane_crossed
from landing_judge import LANDED, LANDING_FAILED
from aerodynamic_model.coordinate_frames import CoordinateFrame
from ts_transformer.geometry.geometric_metrics import arc_aligned_ade_m
from ts_transformer.geometry.ground import chart_on_ground, distance_3d_m, east_north_m
from vocabulary.airport import RunwayCandidate
from vocabulary.words import RUNWAY
from traffic_scene.final import relative_to_threshold

#: The outcomes of an approach crossing: a crossing of the runway in force.
APPROACH_CROSSINGS = (LANDED, LANDING_FAILED)
#: The fields of `horizon_errors`.
HORIZON_FIELDS = ("mae_east_m", "mae_north_m", "mae_height_m", "ade_m", "fde_m")


def runway_in_force(words: np.ndarray) -> int:
    """The runway in force after the words ``words`` ``[M, 4]`` (`vocabulary.words.COLUMNS`) of a sentence whose first
    step says a runway: its last runway word that names a candidate (``UNCHANGED`` keeps R, and so does a go-around)."""
    said = np.asarray(words)[:, RUNWAY]
    named = said[said >= 0]
    if said[0] < 0:
        raise ValueError(f"the first step says no runway ({int(said[0])})")
    return int(named[-1])


def gate_runway(outcome: str, crossing: dict[str, Any] | None, in_force: int) -> int:
    """The candidate whose gate a track's end is read against: ``in_force``, the runway in force at the end. An approach
    crossing (landed, landing_failed) is a crossing of that runway, so one on another candidate is refused; a crossing of
    another runway (crossed_other_runway) is read against the runway in force."""
    if outcome in APPROACH_CROSSINGS and crossing["runway_index"] != in_force:
        raise ValueError(f"{outcome} on candidate {crossing['runway_index']}, not on the runway in force {in_force}")
    return in_force


def at_threshold(frame: CoordinateFrame, xyz: np.ndarray, candidate: RunwayCandidate) -> np.ndarray:
    """``[N, 3]``: a track ``xyz`` ``[N, 3]`` of the airport frame ``frame`` (east, north, height MSL) on the plane
    tangent to the ellipsoid at ``candidate``'s threshold (east, north, metres; the threshold at the origin), its
    height unchanged: the positions `gate_offsets` reads."""
    return chart_on_ground(frame, xyz, candidate.evaluation.threshold_lat, candidate.evaluation.threshold_lon)


def arc_errors(flown_xyz: np.ndarray, observed_xyz: np.ndarray) -> dict[str, float]:
    """arc ADE and arc FDE (module docstring) of a flown path ``[N, 3]`` against the observed path ``[M, 3]``, both
    geodetic (latitude, longitude, height)."""
    flown, observed = np.asarray(flown_xyz, dtype=np.float64), np.asarray(observed_xyz, dtype=np.float64)
    return {"arc_ade_m": arc_aligned_ade_m(flown, observed), "arc_fde_m": float(distance_3d_m(flown[-1], observed[-1]))}


def horizon_errors(flown_xyz: np.ndarray, observed_xyz: np.ndarray, rows: int) -> dict[str, float | None]:
    """The errors over the first ``rows`` rows after the start (module docstring) of a flown path ``[N, 3]`` against
    the observed path ``[M, 3]``, both geodetic (latitude, longitude, height) and on the same 2 s rows from the start
    (row 0); None for each when either path has fewer than ``rows + 1`` rows."""
    flown, observed = np.asarray(flown_xyz, dtype=np.float64), np.asarray(observed_xyz, dtype=np.float64)
    if len(flown) <= rows or len(observed) <= rows:
        return dict.fromkeys(HORIZON_FIELDS)
    flown, observed = flown[1:rows + 1], observed[1:rows + 1]
    distance = distance_3d_m(flown, observed)
    east, north = np.abs(east_north_m(flown, observed)).mean(axis=0)
    return {"mae_east_m": float(east), "mae_north_m": float(north),
            "mae_height_m": float(np.abs(flown[:, 2] - observed[:, 2]).mean()),
            "ade_m": float(distance.mean()), "fde_m": float(distance[-1])}


def gate_offsets(flown_xyz: np.ndarray, candidate: RunwayCandidate) -> dict[str, Any]:
    """The end point of a flown path ``[N, 3]`` (N >= 2) `at_threshold` of ``candidate`` against its landing gate
    (module docstring)."""
    context = candidate.evaluation
    limits = context.limits()
    target = context.desired_threshold_altitude_msl_m
    if limits.vertical_lower_m is None or limits.vertical_upper_m is None or target is None:
        raise ValueError(f"{candidate.ident}: the evaluation gives no vertical gate ({limits.vertical_reason})")
    flown = np.asarray(flown_xyz, dtype=np.float64)
    before, right, _ = relative_to_threshold(flown[-2:, 0], flown[-2:, 1], np.zeros(2), 0.0, 0.0, candidate.course_deg)
    height = flown[-2:, 2] - target
    on_plane = bool(plane_crossed(before[0], before[1]))
    if on_plane:
        fraction = before[0] / (before[0] - before[1])
        before_m, right_m = 0.0, float(right[0] + fraction * (right[1] - right[0]))
        above_m = float(height[0] + fraction * (height[1] - height[0]))
    else:
        before_m, right_m, above_m = float(before[1]), float(right[1]), float(height[1])
    lateral_out = max(0.0, abs(right_m) - limits.lateral_m)
    vertical_out = max(0.0, above_m - limits.vertical_upper_m, limits.vertical_lower_m - above_m)
    return {"before_threshold_m": before_m, "right_of_course_m": right_m, "above_gate_centre_m": above_m,
            "gate_distance_m": float(np.sqrt(before_m ** 2 + lateral_out ** 2 + vertical_out ** 2)),
            "on_threshold_plane": on_plane}
