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
landing verdict reads (`landing_judge.landing_verdict`): there is one landing judgement, the evaluation's. Beside the
candidates the geometry keeps every runway end the harvest builds
(`trajectory_data_process.harvest.airports.load_airport`), the set its landing rule measures parallel runways against
(`landing_cross_limit_m`).

Design: vocabulary.md §3.2, §5.8 (D9, D58, D61, D78, D196).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from typing import Any

import numpy as np

from judge.thresholds import AssessmentContext
from final_approach.crossing import parallel_cross_limit_m
from final_approach.glidepath import curvature_radius_m, glidepath_height_m
from traffic_scene.final import relative_to_threshold
from aerodynamic_model.coordinate_frames import AirportENUFrame, AirportReference
from vocabulary.terrain import LookaheadTable, TerrainGrid


@dataclass(frozen=True)
class VerticalPath:
    """One runway end's published vertical path and decision altitude: the FAA CIFP's vertical path and the
    plate's minima as the harvest reads them (`trajectory_data_process.harvest.airports.load_airport`). The decision
    altitude is the harvest's `Runway.decision_height_above_threshold_m`: the LPV line's, or the LNAV/VNAV line's where
    the runway publishes no LPV (KRDU 32, KSMF 35R: for these two candidates the LNAV/VNAV DA stands for the LPV DA).
    The missed approach altitude M ends a go-around's climb (the executor's go-around bank limit, procedure mask rule
    13): the CIFP's at-or-above altitude of the RNAV (GPS) approach's missed approach holding leg
    (`flight_scenarios.procedure_final.ProcedureSkeleton.missed_altitude_m`)."""

    crossing_height_m: float        # the TCH, m above the threshold
    glidepath_deg: float            # the glidepath angle, deg
    decision_height_m: float        # the DA, m above the threshold
    missed_altitude_m: float        # M, the missed approach altitude, MSL m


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
    #: The airport's terrain grid (`vocabulary.terrain`): the ground of the executor's and the judge's terrain contact
    #: and the floor of procedure mask rule 15. `labeller.artefact.load_candidates` reads it beside the static airport
    #: data (`with_terrain`); None in a geometry built by hand, whose readers refuse it by name (`require_terrain`).
    terrain: TerrainGrid | None = field(default=None, compare=False, repr=False)
    #: Procedure mask rule 16's look-ahead table of the terrain grid (`vocabulary.masks.terrain.lookahead_table`):
    #: built when first read (`require_lookahead`) and kept, so that every mask of the airport shares one; a loop whose
    #: workers are forked builds it before (`vocabulary.masks.terrain.with_lookahead`), so that they share it too.
    lookahead: LookaheadTable | None = field(default=None, compare=False, repr=False)

    def require_terrain(self) -> TerrainGrid:
        """The terrain grid; refused by name where the geometry holds none."""
        if self.terrain is None:
            raise ValueError(f"{self.code}: the airport's geometry holds no terrain grid (`labeller.artefact."
                             f"load_candidates` reads it from ``data/airports/<ICAO>/terrain-floor/``)")
        return self.terrain

    def require_lookahead(self) -> LookaheadTable:
        """Rule 16's look-ahead table of the terrain grid (`require_terrain`), built on the first read and kept."""
        if self.lookahead is None:
            from vocabulary.masks.terrain import lookahead_table

            object.__setattr__(self, "lookahead", lookahead_table(self))
        return self.lookahead

    def with_terrain(self, grid: TerrainGrid) -> AirportGeometry:
        """This geometry with ``grid``; refused by name unless the grid's reference is this airport's."""
        if (grid.code, grid.lat0, grid.lon0) != (self.code, self.frame.lat0, self.frame.lon0):
            raise ValueError(f"{self.code}: the terrain grid's reference {grid.code} ({grid.lat0}, {grid.lon0}) is "
                             f"not the airport's ({self.frame.lat0}, {self.frame.lon0})")
        return replace(self, terrain=grid)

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


def departure_place(candidate: RunwayCandidate, e_m, n_m) -> tuple[np.ndarray, np.ndarray]:
    """Where departures off ``candidate`` at ``(e_m, n_m)`` (any shape, broadcast) are (3-10-3 a2, 3-10-4 a): each
    one's distance along the runway's course past the threshold, and its straight distance from the threshold (m)."""
    before = relative_to_runway(e_m, n_m, 0.0, 0.0, candidate).before_threshold_m
    return -before, np.hypot(np.asarray(e_m) - candidate.threshold_e_m, np.asarray(n_m) - candidate.threshold_n_m)


def published_glidepath_height_m(geometry: AirportGeometry, index: int, before_threshold_m):
    """The height above its threshold of candidate ``index``'s published glidepath at each distance before the
    threshold: its vertical path's TCH and angle on the straight-line reference with the
    earth's radius of curvature along its course at the airport (`final_approach.glidepath`). The judge's decision-altitude
    check reads it, and so will the prior's input."""
    candidate = geometry.candidates[index]
    path = candidate.vertical_path
    return glidepath_height_m(np.asarray(before_threshold_m, dtype=np.float64), path.crossing_height_m,
                              path.glidepath_deg, curvature_radius_m(geometry.frame.lat0, candidate.course_deg))
