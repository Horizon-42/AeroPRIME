"""The observed baseline's crossing airspeed in the airport's wind field (design `docs/wind_air_referenced_words.md`
W7, the user 2026-11-20: the observed baseline reads the field's wind, no longer the METAR's).

An observed crossing carries its GROUND speed (`crossing_ground_speed_m_s`, the harvest's threshold event) and no
track. On the final it flies the runway course, so its ground velocity is that speed along the course; less the
field's wind (`wind.WindField`, the aircraft reports' estimate, the vector the air moves to) at the record's landing
time and the threshold's MSL height it is the air velocity; its length is the true airspeed, converted at that height
to the indicated airspeed (`aerodynamic_model.isa.ias_from_tas_mps`), the quantity the published approach speed is and
the computed side judges (`landing.flown_airspeed_mps`, EV27). Stated, not modelled: the track is the course (a crab
angle of a few degrees is not read), the time is the record's landing time (the field's grid is 300 s), the height is
the threshold's elevation (its grid is 100 m), the vertical speed is left out of the true airspeed (the record has
none at the crossing; on a 3° path about 0.1 m/s). A point the field does not know is no estimate: the row says so and
is judged on the ground-speed proxy.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from aerodynamic_model.isa import ias_from_tas_mps
from traffic_scene.grid import parse_utc
from wind.field import SCHEMA as FIELD_SOURCE, WindField, course_components, path_for


def observed_field_airspeed(field: WindField, ground_speed_ms: float, landing_time_utc: str,
                            runway_course_deg: float, height_msl_m: float) -> tuple[float | None, dict[str, Any]]:
    """``(indicated airspeed or None, the row's wind block)`` of an observed crossing (module docstring); the block says
    what was used, or why no estimate exists."""
    t_s = parse_utc(landing_time_utc).timestamp()
    block: dict[str, Any] = {"source": FIELD_SOURCE, "airport": field.airport, "time_utc": landing_time_utc,
                             "height_msl_m": height_msl_m}
    if not bool(np.all(field.known(np.array([t_s]), np.array([height_msl_m])))):
        return None, {**block, "status": "unavailable",
                      "reason": "the wind field knows no wind at the landing time and the threshold's height"}
    east, north = (float(np.asarray(v).reshape(-1)[0]) for v in field.at(np.array([t_s]), np.array([height_msl_m])))
    course = math.radians(runway_course_deg)                 # compass: east = sin, north = cos
    along_e, along_n = math.sin(course), math.cos(course)
    # `wind.field.air_velocity` in scalar math (one crossing, its digits kept as before)
    true_airspeed = math.hypot(ground_speed_ms * along_e - east, ground_speed_ms * along_n - north)
    indicated = float(ias_from_tas_mps(true_airspeed, height_msl_m))
    headwind, crosswind_to_right = (float(v) for v in course_components(east, north, runway_course_deg))
    return indicated, {**block, "status": "estimated", "wind_east_mps": east, "wind_north_mps": north,
                       "headwind_ms": headwind, "crosswind_from_right_ms": -crosswind_to_right,
                       "true_airspeed_ms": true_airspeed}


def load_wind_fields(root: Path, airports: Iterable[str]) -> dict[str, WindField]:
    """``{ICAO: WindField}`` of ``airports`` from ``<root>/<ICAO>.npz`` (`madis.build_wind_field`); an airport without a
    file has no field and its observed rows are judged on the proxy, each row saying so."""
    paths = {code: path_for(root, code) for code in sorted(set(airports))}
    return {code: WindField.load(path) for code, path in paths.items() if path.is_file()}
