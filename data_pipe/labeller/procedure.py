"""The procedure finals of an airport, read from the FAA CIFP (`airport_finals`) with the legs of each final's RNAV
(GPS) approach before its FAF (`final_legs`), and the sha256 of the procedure documents a prior's masks were made from
(`procedure_digests`).

The finals themselves and the masks computed on them are `vocabulary.masks.procedure` (the shared environment); this module
only reads the procedure documents they are made of.
"""

from __future__ import annotations
import math
from pathlib import Path
from typing import Mapping
from final_approach.fas_geometry import fas_course_geometry
from flight_scenarios.procedure_final import (DEFAULT_PROCEDURE_ROOT, ProcedureFix, ProcedureSkeleton,
                                              procedure_skeleton, rnav_gps_procedure_path)
from vocabulary.airport import AirportGeometry, relative_to_runway
from io_utils import file_sha256
from vocabulary.masks.procedure import THRESHOLD_TOLERANCE_M, Final, Leg, ProcedurePoint, build_legs


def final_legs(geometry: AirportGeometry, skeleton: ProcedureSkeleton, faf_m: float) -> tuple[Leg, ...]:
    """The legs of a candidate's RNAV (GPS) approach before its FAF (`vocabulary.masks.procedure.build_legs`): the final
    branch from its IF to the FAF and every drawn transition, each fix in the airport frame with its lowest coded
    altitude above E. The missed approach gives no leg, nor does a transition the skeleton reads as one fix: a hold in
    lieu of a procedure turn (KRDU 32's NOSIC), and a transition from a VOR whose position the procedure document does
    not hold (2026-11-14: KMSY 11's RQR and TBD, KMSY 29's HRV, KSTL 06's and 12R's FTZ, KSTL 24's TOY — their
    first fix is ``position: null``; an aircraft on one is on no leg until the leg it merges on)."""

    def point(fix: ProcedureFix) -> ProcedurePoint:
        e, n = geometry.frame.horizontal_from_latlon(fix.lat_deg, fix.lon_deg)
        floor = None if fix.altitude_min_m is None else fix.altitude_min_m - geometry.elevation_m
        return ProcedurePoint(fix.ident, float(e), float(n), floor)

    fixes = skeleton.final.fixes
    to_faf = fixes[:next(i for i, fix in enumerate(fixes) if fix.role == "FAF") + 1]
    return build_legs([point(f) for f in to_faf], [[point(f) for f in t.fixes] for t in skeleton.transitions], faf_m)


def airport_finals(geometry: AirportGeometry, *, root: Path = DEFAULT_PROCEDURE_ROOT) -> tuple[Final, ...]:
    """Every candidate's final, in the candidates' order; refused where the CIFP document's threshold is farther than
    `THRESHOLD_TOLERANCE_M` from the candidate's. The FAF and the legs are read from the procedure documents under
    ``root``; the missed approach altitude M from the candidate (`VerticalPath.missed_altitude_m`, candidates v6),
    the one value the executor reads too — `procedure_digests` does not cover it, the candidates' schema does."""
    finals = []
    for index, candidate in enumerate(geometry.candidates):
        skeleton = procedure_skeleton(geometry.code, candidate.ident, root=root)
        e0, n0 = geometry.frame.horizontal_from_latlon(skeleton.threshold_lat_deg, skeleton.threshold_lon_deg)
        offset = math.hypot(float(e0) - candidate.threshold_e_m, float(n0) - candidate.threshold_n_m)
        if offset > THRESHOLD_TOLERANCE_M:
            raise ValueError(f"{geometry.code} {candidate.ident}: {skeleton.procedure_uid}'s threshold is {offset:.0f} m "
                             f"from the candidate's")
        faf_e, faf_n = geometry.frame.horizontal_from_latlon(skeleton.faf.lat_deg, skeleton.faf.lon_deg)
        faf = float(relative_to_runway(faf_e, faf_n, 0.0, 0.0, candidate).before_threshold_m)
        finals.append(Final(geometry, index, faf, fas_course_geometry(candidate.length_m),
                            final_legs(geometry, skeleton, faf),
                            candidate.vertical_path.missed_altitude_m - geometry.elevation_m))
    return tuple(finals)


def procedure_digests(geometries: Mapping[str, AirportGeometry], *, root: Path = DEFAULT_PROCEDURE_ROOT
                      ) -> dict[str, dict[str, str]]:
    """The sha256 of each candidate's CIFP procedure document: the data of the masks."""
    return {code: {c.ident: file_sha256(rnav_gps_procedure_path(code, c.ident, root=root)) for c in geometry.candidates}
            for code, geometry in sorted(geometries.items())}
