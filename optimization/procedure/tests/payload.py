"""A procedure constraint from a JSON payload: how the tests write one by hand (the wire parser of the interactive
optimizer had no other reader and was deleted, architecture review §5, 2026-11-20)."""

from __future__ import annotations

from typing import Any

from optimization.procedure.constraint import (
    UNKNOWN, AltitudeWindow, Glidepath, ProcedureConstraint, ProcedureConstraintWaypoint,
)


def _altitude(value: dict[str, Any] | None) -> AltitudeWindow | None:
    return None if value is None else AltitudeWindow(kind=value.get("kind", UNKNOWN), min_ft_msl=value.get("minFtMsl"),
                                                     max_ft_msl=value.get("maxFtMsl"), source_text=value.get("sourceText"))


def constraint_from_payload(payload: dict[str, Any]) -> ProcedureConstraint:
    """The constraint a payload of the old wire shape (camelCase keys) describes."""
    glidepath = payload.get("glidepath")
    return ProcedureConstraint(
        procedure_uid=payload.get("procedureUid", ""),
        airport_icao=payload.get("airportIcao", ""),
        runway_ident=payload.get("runwayIdent"),
        branch_id=payload.get("branchId", ""),
        approach_course_deg=payload.get("approachCourseDeg"),
        glidepath=None if glidepath is None else Glidepath(glidepath["angleDeg"], glidepath.get("tchFt")),
        nominal_speed_kt=float(payload.get("nominalSpeedKt", 0.0)),
        waypoints=tuple(ProcedureConstraintWaypoint(
            fix_id=w.get("fixId", ""), ident=w.get("ident", ""), role=w.get("role", ""), leg_type=w.get("legType", ""),
            lon_deg=float(w["lonDeg"]), lat_deg=float(w["latDeg"]), altitude=_altitude(w.get("altitude")),
            altitude_ref_ft=w.get("altitudeRefFt"), geometry_alt_ft=w.get("geometryAltFt"),
            speed_max_kt=w.get("speedMaxKt"), distance_from_start_m=float(w.get("distanceFromStartM", 0.0)),
        ) for w in payload["waypoints"]),
    )
