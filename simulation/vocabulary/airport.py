"""The airport frame, the candidate runways (the runway vectors' runways), and where an aircraft is relative to each.

The airport frame is the package's airport-anchored chart (`aerodynamic_model.coordinate_frames.AirportENUFrame`,
origin at the airport reference point) — the one projection the data plane already uses.
A candidate runway is one landing threshold, described by geometry only: the model points at a
candidate, it never learns an identifier.

The candidates are the airport's runway ends with a published vertical path in the FAA CIFP (the LPV line, or the
LNAV/VNAV line where no LPV line is published), decided by no flight; their threshold position, course and elevation
are the harvest's runway geometry (`trajectory_data_process.harvest.airports.load_airport`), the same that the arrival
manifest's ``runway_targets`` — the modeling plane's own target — is written from, so the line a sentence joins is the
line the models are judged against (`labeller.signals.signals_from_series` checks a flight's target against it).
The runway length comes from the CIFP Runway records (`harvest.airports.runway_lengths_m`). Each candidate also carries
its published vertical path (`VerticalPath`: the threshold crossing height, the glidepath angle and the decision
altitude), read once from the harvest's runway data when the geometry is built: the landing judge's decision-altitude
check reads it, the executor's laws never do. Each candidate carries the evaluation package's assessment context of its
runway end too (`trajectory_data_process.harvest.assessment_context.assessment_for_runway`, built from the same harvest runway), which the judge's
landing verdict reads (`judge.landing.landing_verdict`): there is one landing judgement, the evaluation's. Beside the
candidates the geometry keeps every runway end the harvest builds
(`trajectory_data_process.harvest.airports.load_airport`), the set its landing rule measures parallel runways against
(`landing_cross_limit_m`).

Design: vocabulary.md §3.2, §5.8 (D9, D58, D61, D78, D196).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from judge.thresholds import AssessmentContext
from final_approach.crossing import parallel_cross_limit_m
from geokit import wgs84_curvature_radii
from traffic_scene.final import relative_to_threshold
from aerodynamic_model.coordinate_frames import AirportENUFrame, AirportReference


@dataclass(frozen=True)
class VerticalPath:
    """One runway end's published vertical path and decision altitude: the FAA CIFP's vertical path and the
    plate's minima as the harvest reads them (`trajectory_data_process.harvest.airports.load_airport`). The decision
    altitude is the harvest's `Runway.decision_height_above_threshold_m`: the LPV line's, or the LNAV/VNAV line's where
    the runway publishes no LPV (KRDU 32, KSMF 35R: for these two candidates the LNAV/VNAV DA stands for the LPV DA)."""

    crossing_height_m: float        # the TCH, m above the threshold
    glidepath_deg: float            # the glidepath angle, deg
    decision_height_m: float        # the DA, m above the threshold


@dataclass(frozen=True)
class RunwayCandidate:
    """One landing threshold in the airport frame (metres, compass degrees true) and its published vertical path."""

    ident: str
    threshold_e_m: float
    threshold_n_m: float
    course_deg: float
    elevation_m: float
    length_m: float
    vertical_path: VerticalPath
    #: the evaluation's assessment context of this runway end (`trajectory_data_process.harvest.assessment_context.assessment_for_runway`): the judge's
    #: landing verdict reads it
    evaluation: AssessmentContext

    def to_dict(self) -> dict[str, Any]:
        return {"ident": self.ident, "threshold_e_m": self.threshold_e_m, "threshold_n_m": self.threshold_n_m,
                "course_deg": self.course_deg, "elevation_m": self.elevation_m, "length_m": self.length_m,
                "vertical_path": asdict(self.vertical_path), "evaluation": asdict(self.evaluation)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RunwayCandidate:
        return cls(**{**data, "vertical_path": VerticalPath(**data["vertical_path"]),
                      "evaluation": AssessmentContext(**data["evaluation"])})


@dataclass(frozen=True)
class RunwayEnd:
    """One runway end as the harvest builds it: threshold position in the airport frame (metres)
    and true course (compass degrees)."""

    ident: str
    threshold_e_m: float
    threshold_n_m: float
    course_deg: float

    def to_dict(self) -> dict[str, Any]:
        return {"ident": self.ident, "threshold_e_m": self.threshold_e_m, "threshold_n_m": self.threshold_n_m,
                "course_deg": self.course_deg}


@dataclass(frozen=True)
class AirportGeometry:
    code: str
    frame: AirportENUFrame
    candidates: tuple[RunwayCandidate, ...]
    #: Every runway end of the airport as the harvest builds it — a superset of the candidates.
    runway_ends: tuple[RunwayEnd, ...]

    @property
    def elevation_m(self) -> float:
        """E, the airport's published field elevation (MSL m; ``reference.elevation_m`` of ``candidates.json``): the
        altitude words are heights above it."""
        return float(self.frame.alt0)

    def candidate_index(self, ident: str) -> int:
        for index, candidate in enumerate(self.candidates):
            if candidate.ident == ident.upper():
                return index
        raise KeyError(f"{self.code} has no runway {ident!r}; candidates {[c.ident for c in self.candidates]}")

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code,
                "reference": {"lat": self.frame.lat0, "lon": self.frame.lon0, "elevation_m": self.frame.alt0},
                "candidates": [candidate.to_dict() for candidate in self.candidates],
                "runway_ends": [end.to_dict() for end in self.runway_ends]}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AirportGeometry:
        reference = data["reference"]
        frame = AirportENUFrame.for_airport(AirportReference(
            code=data["code"], lat=reference["lat"], lon=reference["lon"], elevation_msl_m=reference["elevation_m"]))
        return cls(code=data["code"], frame=frame,
                   candidates=tuple(RunwayCandidate.from_dict(item) for item in data["candidates"]),
                   runway_ends=tuple(RunwayEnd(**item) for item in data["runway_ends"]))


def landing_cross_limit_m(geometry: AirportGeometry, index: int, limit_m: float, parallel_delta_deg: float) -> float:
    """How far off candidate ``index``'s centreline a threshold crossing may lie and still be a
    landing on it: ``limit_m``, and no more than half the across-course spacing to any runway end of
    the airport (`AirportGeometry.runway_ends`, the harvest's set) whose course is within
    ``parallel_delta_deg`` (a parallel runway).

    The harvest's rule (`final_approach.parallel_cross_limit_m`, which the harvest's brackets and so the evaluator's
    observed crossings read), the other ends projected in the airport frame (the harvest projects them in its runway's
    HAE frame: `tests/test_instruction_vocabulary.py` checks the two agree on every candidate of every airport)."""
    runway = geometry.candidates[index]
    others = [(other.course_deg, float(relative_to_runway(np.array([other.threshold_e_m]), np.array([other.threshold_n_m]),
                                                          np.array([other.course_deg]), np.array([0.0]),
                                                          runway).right_of_course_m[0]))
              for other in geometry.runway_ends if other.ident != runway.ident]
    return parallel_cross_limit_m(runway.course_deg, others, limit_m, parallel_delta_deg)


@dataclass(frozen=True)
class RunwayRelative:
    """Where the aircraft is relative to one candidate, row by row (all arrays)."""

    #: Along the course, metres before the threshold (positive on the approach side).
    before_threshold_m: np.ndarray
    #: Across the course, metres right of the extended centreline (looking along the course).
    right_of_course_m: np.ndarray
    #: Track minus course, degrees in [-180, 180).
    track_minus_course_deg: np.ndarray
    #: Height above the threshold elevation, metres.
    height_above_threshold_m: np.ndarray


def relative_to_runway(e_m, n_m, track_deg, altitude_m, candidate: RunwayCandidate) -> RunwayRelative:
    before, right, off = relative_to_threshold(e_m, n_m, track_deg, candidate.threshold_e_m, candidate.threshold_n_m,
                                               candidate.course_deg)
    return RunwayRelative(before_threshold_m=before, right_of_course_m=right, track_minus_course_deg=off,
                          height_above_threshold_m=np.asarray(altitude_m) - candidate.elevation_m)


def curvature_radius_m(lat_deg: float, course_deg: float) -> float:
    """The earth's radius of curvature along a compass course at a latitude: Euler's formula on the WGS84 meridional
    and prime-vertical radii."""
    meridional, prime_vertical = wgs84_curvature_radii(lat_deg)
    course = math.radians(course_deg)
    return 1.0 / (math.cos(course) ** 2 / meridional + math.sin(course) ** 2 / prime_vertical)


def published_glidepath_height_m(geometry: AirportGeometry, index: int, before_threshold_m):
    """The height above its threshold of candidate ``index``'s published glidepath at each distance before the
    threshold: its vertical path's TCH and angle on the straight-line reference with the
    earth's radius of curvature along its course at the airport (`glidepath_height_m`). The judge's decision-altitude
    check reads it, and so will the prior's input."""
    candidate = geometry.candidates[index]
    path = candidate.vertical_path
    return glidepath_height_m(before_threshold_m, path.crossing_height_m, path.glidepath_deg,
                              curvature_radius_m(geometry.frame.lat0, candidate.course_deg))


def glidepath_height_m(before_threshold_m, crossing_height_m: float, glidepath_deg: float, radius_m: float):
    """The published glidepath's height above the threshold at each distance before it, as a straight line in space
    (the "straight line" reference): ``TCH + d · tan(angle) + d² / (2 R)``, R the earth's radius of
    curvature along the course (`curvature_radius_m`) — the flat formula without the last term is up to 31 m low at
    20 km. `published_glidepath_height_m` reads it with a candidate's vertical path."""
    d = np.asarray(before_threshold_m, dtype=np.float64)
    return crossing_height_m + d * math.tan(math.radians(glidepath_deg)) + d ** 2 / (2.0 * radius_m)
