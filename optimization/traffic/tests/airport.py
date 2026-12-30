"""A synthetic airport for the traffic judge's tests: an `AirportGeometry` whose candidates are given by their
thresholds (latitude, longitude, course), and their finals with one FAF distance (no procedure legs)."""

from __future__ import annotations

from aerodynamic_model.coordinate_frames import AirportENUFrame, AirportReference
from final_approach.fas_geometry import fas_course_geometry
from judge.thresholds import AssessmentContext
from vocabulary.airport import AirportGeometry, RunwayCandidate, RunwayEnd, VerticalPath
from vocabulary.masks.procedure import Final

ELEVATION_M = 100.0
LENGTH_M = 3000.0
TCH_M = 15.0
MISSED_M = 900.0


def airport(lat0: float, lon0: float, runways: dict[str, tuple[float, float, float]], code: str = "KXXX"
            ) -> AirportGeometry:
    """The airport ``code`` with its frame at ``(lat0, lon0)`` and one candidate for each of ``runways`` (ident →
    threshold latitude, longitude, compass course), each `LENGTH_M` long at `ELEVATION_M` with a 3° LPV path."""
    frame = AirportENUFrame.for_airport(AirportReference(code=code, lat=lat0, lon=lon0, elevation_msl_m=ELEVATION_M))
    candidates, ends = [], []
    for ident, (lat, lon, course) in runways.items():
        e, n = (float(v) for v in frame.horizontal_from_latlon(lat, lon))
        context = AssessmentContext(
            benchmark="lpv", airport=code, runway=ident, threshold_lat=lat, threshold_lon=lon, runway_course_deg=course,
            runway_width_m=45.0, runway_source="test", runway_source_cycle="test", procedure_source="test",
            procedure_source_cycle="test", threshold_elevation_hae_m=ELEVATION_M - 33.0,
            threshold_elevation_msl_m=ELEVATION_M, threshold_crossing_height_m=TCH_M, lpv_course_width_m=106.68)
        candidates.append(RunwayCandidate(ident, e, n, course, ELEVATION_M, LENGTH_M, VerticalPath(TCH_M, 3.0, 60.0, ELEVATION_M + 700.0),
                                          context))
        ends.append(RunwayEnd(ident, e, n, course))
    return AirportGeometry(code, frame, tuple(candidates), tuple(ends))


def finals(geometry: AirportGeometry, faf_m: float) -> tuple[Final, ...]:
    """Every candidate's final with its FAF ``faf_m`` before the threshold (a synthetic procedure, no legs)."""
    return tuple(Final(geometry, k, faf_m, fas_course_geometry(c.length_m), (), MISSED_M)
                 for k, c in enumerate(geometry.candidates))
