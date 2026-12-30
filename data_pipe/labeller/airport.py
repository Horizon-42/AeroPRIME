"""The airport geometry built from the data: the candidates' published vertical paths (`vertical_path`,
`publishes_vertical_path`) and the whole `AirportGeometry` of an airport (`airport_geometry`), from the harvest's runway
records, the CIFP runway lengths and the evaluation's assessment context of each runway end.

The geometry itself, and everything computed on it, is `vocabulary.airport` (the shared environment); this module only
reads the data it is made of.
"""

from __future__ import annotations
from typing import Any, Sequence
from trajectory_data_process.harvest.assessment_context import assessment_for_runway
from data_roots import CIFP_FILE
from flight_scenarios.procedure_final import procedure_skeleton
from flight_scenarios.runway_target import airport_reference_point
from trajectory_data_process.harvest.airports import runway_lengths_m
from aerodynamic_model.coordinate_frames import AirportENUFrame, AirportReference
from vocabulary.airport import AirportGeometry, RunwayCandidate, RunwayEnd, VerticalPath


def vertical_path(code: str, runway: Any) -> VerticalPath:
    """A candidate's published vertical path from the harvest's `Runway` ``runway`` and its missed approach altitude
    from the CIFP's RNAV (GPS) approach (`procedure_skeleton`, which refuses a final branch without one); a runway
    without a TCH, a glidepath or vertically guided minima is refused: the judge cannot check its decision altitude."""
    if runway.threshold_crossing_height_m is None or runway.published_glidepath_deg is None:
        raise ValueError(f"{code} {runway.ident} publishes no threshold crossing height or glidepath")
    if not runway.published_minima.vertically_guided:
        raise ValueError(f"{code} {runway.ident} publishes no decision altitude ({runway.published_minima.note})")
    return VerticalPath(crossing_height_m=float(runway.threshold_crossing_height_m),
                        glidepath_deg=float(runway.published_glidepath_deg),
                        decision_height_m=float(runway.decision_height_above_threshold_m),
                        missed_altitude_m=float(procedure_skeleton(code, str(runway.ident).upper()).missed_altitude_m))


def publishes_vertical_path(runway: Any) -> bool:
    """Whether a harvest `Runway` publishes a vertical path a candidate needs: a threshold crossing height, a
    glidepath and vertically guided minima (`vertical_path`)."""
    return (runway.threshold_crossing_height_m is not None and runway.published_glidepath_deg is not None
            and bool(runway.published_minima.vertically_guided))


def airport_geometry(code: str, harvest_runways: Sequence[Any]) -> AirportGeometry:
    """The airport frame; its candidates — every runway end of ``harvest_runways`` (the harvest's `Runway` objects) that
    publishes a vertical path (`publishes_vertical_path`), with it (`vertical_path`) and the evaluation's
    assessment context (`trajectory_data_process.harvest.assessment_context.assessment_for_runway`), sorted by ident; and every
    runway end of ``harvest_runways`` (sorted by ident)."""
    code = code.upper()
    point = airport_reference_point(code)
    frame = AirportENUFrame.for_airport(AirportReference(code=code, lat=point["lat"], lon=point["lon"],
                                                         elevation_msl_m=point["elevation_m"]))
    lengths = runway_lengths_m(code, cifp_file=CIFP_FILE)
    candidates = []
    for runway in harvest_runways:
        if not publishes_vertical_path(runway):
            continue
        ident = str(runway.ident).upper()
        if ident not in lengths:
            raise KeyError(f"{code} runway {ident} publishes a vertical path but the CIFP gives it no runway length")
        e, n = frame.horizontal_from_latlon(float(runway.lat), float(runway.lon))
        candidates.append(RunwayCandidate(
            ident=ident, threshold_e_m=float(e), threshold_n_m=float(n), course_deg=float(runway.course_deg) % 360.0,
            elevation_m=float(runway.elevation_msl_m), length_m=lengths[ident], vertical_path=vertical_path(code, runway),
            evaluation=assessment_for_runway(runway)))
    candidates.sort(key=lambda item: item.ident)
    ends = []
    for runway in harvest_runways:
        e, n = frame.horizontal_from_latlon(float(runway.lat), float(runway.lon))
        ends.append(RunwayEnd(ident=str(runway.ident).upper(), threshold_e_m=float(e), threshold_n_m=float(n),
                              course_deg=float(runway.course_deg) % 360.0))
    ends.sort(key=lambda item: item.ident)
    return AirportGeometry(code=code, frame=frame, candidates=tuple(candidates), runway_ends=tuple(ends))
