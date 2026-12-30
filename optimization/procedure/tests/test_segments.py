"""ProcedureConstraint -> constraints.SegmentSpec translation."""

import math

import numpy as np
import pytest
from final_approach.fas_geometry import fas_course_geometry
from final_approach.glidepath import curvature_radius_m

from optimization.procedure.constraint import ProcedureConstraint
from optimization.procedure.tests.payload import constraint_from_payload
from flight_scenarios import procedure_final
from optimization.procedure.segments import build_constraint_segments, runway_length_m

import optimization.approach_constraints as ac
from geokit import DEG2RAD, FT_M, WGS84_A

TARGET_LAT, TARGET_LON, TARGET_ALT = 35.0, -78.0, 120.0


def _lat_n_metres_north(n_m: float) -> float:
    """Latitude that is ``n_m`` metres north of the target."""
    return TARGET_LAT + n_m / (DEG2RAD * WGS84_A)


def _payload():
    # IF (11 km north) -> FAF (5 km north) -> threshold (at target); cumulative dist from the IF.
    return {
        "procedureUid": "P", "airportIcao": "KRDU", "runwayIdent": "RW05L", "branchId": "B",
        "approachCourseDeg": 180.0, "nominalSpeedKt": 180.0,
        "glidepath": {"angleDeg": 3.0, "tchFt": 55.0},
        "waypoints": [
            {"ident": "SCHOO", "role": "IF", "legType": "IF",
             "latDeg": _lat_n_metres_north(11000.0), "lonDeg": TARGET_LON,
             "altitude": {"kind": "atOrAbove", "minFtMsl": 3000.0}, "distanceFromStartM": 0.0},
            {"ident": "WEPAS", "role": "FAF", "legType": "TF",
             "latDeg": _lat_n_metres_north(5000.0), "lonDeg": TARGET_LON,
             "altitude": {"kind": "at", "minFtMsl": 1253.0, "maxFtMsl": 1253.0},
             "distanceFromStartM": 6000.0},
            {"ident": "RW05L", "role": "MAPt", "legType": "TF",
             "latDeg": TARGET_LAT, "lonDeg": TARGET_LON,
             "altitude": None, "distanceFromStartM": 11000.0},
        ],
    }


def _build():
    pc = constraint_from_payload(_payload())
    return build_constraint_segments(pc, TARGET_LAT, TARGET_LON, TARGET_ALT)


def test_segment_kinds():
    segments = _build()
    assert [s.kind for s in segments] == [ac.SegmentKind.INTERMEDIATE, ac.SegmentKind.FINAL_LPV]


def test_intermediate_box_and_floor():
    segments = _build()
    inter = segments[0]
    assert inter.halfwidth_m == pytest.approx(1852.0)            # 1 x RNP
    assert inter.start_ident == "SCHOO" and inter.end_ident == "WEPAS"
    # floor = the FAF's at-or-above altitude (1253 ft -> metres), held over the leg's coded length
    assert len(inter.step_downs) == 1
    assert inter.step_downs[0].min_alt_m == pytest.approx(1253.0 * FT_M)
    assert inter.step_downs[0].s_from_start_m == pytest.approx(6000.0)
    assert inter.max_descent_deg == pytest.approx(3.0)


def test_final_lpv_geometry():
    segments = _build()
    final = segments[1]
    assert final.kind is ac.SegmentKind.FINAL_LPV
    lpv = final.lpv
    assert np.allclose(lpv.ltp_ne, [0.0, 0.0])
    # LPV course width = max(350 ft, tan(1.5deg)*dGARP); dGARP = (9023+1000) ft -> floor wins
    assert lpv.course_width_m == pytest.approx(350.0 * FT_M, rel=1e-3)
    assert lpv.gpa_deg == pytest.approx(3.0)
    # glidepath passes through the target altitude at the threshold: tdze + tch == target_alt
    assert lpv.tdze_m + lpv.tch_m == pytest.approx(TARGET_ALT)
    # GARP/FPAP are past the LTP on the inbound axis (north side here -> negative n)
    assert lpv.garp_ne[0] < 0.0 and lpv.fpap_ne[0] < 0.0
    # the cone of the runway's length (KRDU 05L's CIFP record, longer than the 9023 ft floor), as the judge's finals
    length = runway_length_m(constraint_from_payload(_payload()))
    assert length > 9023.0 * FT_M
    assert float(np.hypot(*lpv.fpap_ne)) == pytest.approx(fas_course_geometry(length).d_fpap_m)
    # the glidepath over the curved earth: the radius along the inbound course (north to south here) at the target
    assert lpv.radius_m == pytest.approx(curvature_radius_m(TARGET_LAT, 180.0))
    # flexible-join vertical gate: FAF at 5 km on the course; the pre-FAF floor is the FAF's
    # own at-or-above altitude (1253 ft)
    assert lpv.d_faf_m == pytest.approx(5000.0, rel=1e-3)
    assert lpv.prefaf_floor_m == pytest.approx(1253.0 * FT_M)


def test_threshold_waypoint_maps_to_origin():
    pc = constraint_from_payload(_payload())
    frame = ac.TargetFrame(TARGET_LAT, TARGET_LON)
    assert np.allclose(frame.to_ne(pc.waypoints[-1].lat_deg, pc.waypoints[-1].lon_deg), [0.0, 0.0])


def _lon_e_metres_east(e_m: float) -> float:
    return TARGET_LON + e_m / (DEG2RAD * WGS84_A * math.cos(math.radians(TARGET_LAT)))


def test_a_procedure_without_a_leg_is_refused():
    payload = _payload()
    payload["waypoints"] = payload["waypoints"][:1]
    with pytest.raises(ValueError, match="no leg to constrain"):
        build_constraint_segments(constraint_from_payload(payload), TARGET_LAT, TARGET_LON, TARGET_ALT)


def test_warns_on_excessive_pfaf_intercept():
    # IF offset far east so the IF->FAF track meets the (due-south) final course at ~45°.
    payload = _payload()
    payload["waypoints"][0]["lonDeg"] = _lon_e_metres_east(6000.0)
    pc = constraint_from_payload(payload)
    with pytest.warns(UserWarning, match="intercept angle"):
        build_constraint_segments(pc, TARGET_LAT, TARGET_LON, TARGET_ALT)


@pytest.mark.skipif(
    not (procedure_final.DEFAULT_PROCEDURE_ROOT / "KRDU" / "procedure-details" / "index.json").is_file(),
    reason="local procedure documents (git-ignored apps/frontend/public/data) not present",
)
def test_the_seam_faf_read_agrees_with_this_parser_on_the_local_documents():
    """``flight_scenarios.procedure_final`` reads the FAF distance from the vertical
    profile; this parser recomputes waypoint distances geodetically from the legs. Two
    readings of one document: they must agree to coding precision on every KRDU/KSJC
    runway, or the learned model's FAF gate and the optimizer's FAF are different fixes."""
    import json

    checked = 0
    for airport in ("KRDU", "KSJC"):
        root = procedure_final.DEFAULT_PROCEDURE_ROOT / airport / "procedure-details"
        for entry in json.loads((root / "index.json").read_text())["runways"]:
            runway = entry["runwayIdent"][2:]
            fix = procedure_final.final_approach_fix(airport, runway)
            document = json.loads(
                procedure_final.rnav_gps_procedure_path(airport, runway).read_text()
            )
            waypoints = ProcedureConstraint.from_detail_document(document).waypoints
            faf = next(wp for wp in waypoints if "FAF" in wp.role.upper())
            parser_distance = waypoints[-1].distance_from_start_m - faf.distance_from_start_m
            assert faf.ident == fix.ident, (airport, runway)
            assert fix.distance_to_threshold_m == pytest.approx(parser_distance, abs=30.0), (
                airport, runway, fix.distance_to_threshold_m, parser_distance
            )
            checked += 1
    assert checked >= 8


def test_a_procedure_without_a_faf_a_glidepath_or_a_tch_is_refused():
    from dataclasses import replace
    from optimization.procedure.constraint import Glidepath, ProcedureConstraintWaypoint

    def wp(ident, lat, lon, role):
        return ProcedureConstraintWaypoint(
            fix_id=ident, ident=ident, role=role, leg_type="TF", lon_deg=lon, lat_deg=lat, altitude=None,
            altitude_ref_ft=None, geometry_alt_ft=None, speed_max_kt=None, distance_from_start_m=0.0)
    pc = ProcedureConstraint(
        procedure_uid="UID", airport_icao="KRDU", runway_ident="RW05L", branch_id="branch:X",
        approach_course_deg=45.0, glidepath=Glidepath(3.0, 52.0), nominal_speed_kt=140.0,
        waypoints=(wp("IF1", 35.80, -78.85, "IF"), wp("FAF1", 35.84, -78.82, "FAF"), wp("RW05L", 35.88, -78.78, "MAPt")))
    final = build_constraint_segments(pc, 35.88, -78.78, 130.0)[-1]
    assert final.lpv.tch_m == pytest.approx(52.0 * FT_M)
    no_faf = replace(pc, waypoints=tuple(replace(w, role="IF") for w in pc.waypoints))
    with pytest.raises(ValueError, match="no FAF"):
        build_constraint_segments(no_faf, 35.88, -78.78, 130.0)
    with pytest.raises(ValueError, match="no coded glidepath"):
        build_constraint_segments(replace(pc, glidepath=None), 35.88, -78.78, 130.0)
    with pytest.raises(ValueError, match="no coded threshold crossing height"):     # KRDU RW32, KSMF RW35R
        build_constraint_segments(replace(pc, glidepath=Glidepath(3.0, None)), 35.88, -78.78, 130.0)


@pytest.mark.parametrize("ident", ["05L", None])
def test_a_procedure_without_a_runway_ident_is_refused(ident):
    """The cone is the runway's length (O16): a procedure that names no ``RW…`` runway has none, and is refused by
    name rather than looked up under a wrong key."""
    pc = constraint_from_payload({**_payload(), "runwayIdent": ident})
    with pytest.raises(ValueError, match="no runway ident"):
        build_constraint_segments(pc, TARGET_LAT, TARGET_LON, TARGET_ALT)
