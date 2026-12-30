"""What the separation rules need of an aircraft beside its position, measured against its runway.

For an aircraft at ``(n, e)`` with a track (compass degrees) and its runway in force: the distance
still before the threshold along the landing direction, its distance right of the extended
centreline, its track less the runway course, and whether it is ESTABLISHED on the final — the
two-tier design's D92 and D279 as geometry, defined in ``traffic_scene.final`` (the two-tier scene computes
the final's region in C++, held equal by a test): before the threshold and either inside the FAF (the CIFP FAF projected on
the course, as the two-tier finals measure it) and the LPV cone of the runway's length, or beyond the FAF, at most
10 NM before the threshold, within half the cone's full-scale half-width; its track within 20° of the course. (D92 also needs "no go-around": the optimizer flies none, and a recorded go-around is not
marked here; design §1.2.) A runway without an RNAV(GPS) procedure has no final region, so no
aircraft is established on it; :func:`runway_frame` reports which.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from final_approach.fas_geometry import FasCourseGeometry, fas_course_geometry
from flight_scenarios.procedure_final import procedure_skeleton, rnav_gps_procedure_path
from traffic_scene.final import established as on_final, relative_to_threshold
from trajectory_data_process.harvest.airports import runway_lengths_m
from evaluation.cli import DEFAULT_CIFP

from approach_constraints import TargetFrame


@dataclass(frozen=True)
class Runway:
    ident: str
    threshold_n: float
    threshold_e: float
    course_deg: float               # compass: 0 = north, clockwise
    d_faf_m: float | None           # the FAF's distance before the threshold along the course; None: no procedure
    cone: FasCourseGeometry         # the LPV cone of the runway's length


def runway_frame(runway_targets: dict, frame: TargetFrame, airport: str, procedure_root: str | Path) -> dict[str, Runway]:
    """Every runway of the manifest in the window frame, with its FAF distance and its cone."""
    lengths = runway_lengths_m(airport, cifp_file=DEFAULT_CIFP)   # the CIFP's runway records (TD29)
    runways = {}
    for ident, target in runway_targets.items():
        n, e = frame.to_ne(target["lat"], target["lon"])
        runway = Runway(ident, float(n), float(e), float(target["course_deg"]), None,
                        fas_course_geometry(lengths[ident.upper()]))
        try:
            rnav_gps_procedure_path(airport, ident, root=procedure_root)
        except ValueError:              # the runway has no RNAV(GPS) procedure: no coded final
            runways[ident] = runway
            continue
        faf = procedure_skeleton(airport, ident, root=procedure_root).faf     # it has one: its FAF must read
        faf_n, faf_e = frame.to_ne(faf.lat_deg, faf.lon_deg)
        runways[ident] = replace(runway, d_faf_m=float(relative(runway, faf_n, faf_e, 0.0)[0]))
    return runways


def relative(runway: Runway, n, e, track_deg):
    """``(distance before the threshold, distance right of the centreline, track less course)``
    (`traffic_scene.final.relative_to_threshold`)."""
    return relative_to_threshold(e, n, track_deg, runway.threshold_e, runway.threshold_n, runway.course_deg)


def established(runway: Runway, before_m, right_m, track_minus_course_deg):
    """Established on ``runway``'s final (`traffic_scene.final.established`); never on a runway without a final, nor
    past its threshold (the judge measures an aircraft at its crossing AT its threshold, `check._scene`)."""
    if runway.d_faf_m is None:
        return np.zeros(np.shape(before_m), dtype=bool)
    return on_final(before_m, right_m, track_minus_course_deg, runway.d_faf_m, runway.cone)
