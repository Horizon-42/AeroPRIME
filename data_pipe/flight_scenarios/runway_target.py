"""Build a target :class:`GeodeticState` from a published runway threshold.

An alternative to deriving the target from the end of the observed track (which, near the
ground, is noisy / at touchdown / sometimes corrupt): the **runway threshold** is a clean,
well-defined approach endpoint — the threshold position at the threshold-crossing height, on
the runway heading, at the aircraft's reference approach speed and glidepath descent.

Threshold geometry is the harvest's (``trajectory_data_process.harvest.airports.load_airport``:
the CIFP); the airport reference point is ``airports[CODE]`` of
``data_pipe/trajectory_data_process/config/runway_thresholds.json``.
"""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

from aerodynamic_model.common import GeodeticState
from aircraft.aircraft_sets import Aircraft
from geokit import compass_bearing_to_math_enu_rad

_THRESHOLDS_PATH = (
    Path(__file__).resolve().parents[1]
    / "trajectory_data_process" / "config" / "runway_thresholds.json"
)


@lru_cache(maxsize=None)
def _load_airports(path: Path = _THRESHOLDS_PATH) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))["airports"]


@lru_cache(maxsize=None)
def _harvest_runways(code: str) -> tuple[Any, ...]:
    """``code``'s runways as the harvest builds them (the default configuration and CIFP)."""
    # Imported here: the harvest imports flight_scenarios (flight identity), so a
    # module-level import would make the two packages import each other.
    from evaluation.cli import DEFAULT_CIFP
    from trajectory_data_process.harvest.airports import load_airport

    return load_airport(code, config_file=_THRESHOLDS_PATH, cifp_file=DEFAULT_CIFP).runways


def find_threshold(airport: str | None, runway: str | None) -> Any | None:
    """The harvest's ``Runway`` of ``(airport, runway)`` (CIFP threshold, MSL elevation,
    centreline course), or ``None`` if the airport or the runway end is not configured."""
    code = (airport or "").upper()
    if code not in _load_airports(_THRESHOLDS_PATH):
        return None
    want = (runway or "").upper()
    return next((r for r in _harvest_runways(code) if r.ident.upper() == want), None)


def published_runway_target(airport: str, runway: str) -> dict[str, Any]:
    """``runway`` of ``airport`` as a flight's ``runway_target``: its CIFP position and vertical contract
    (`trajectory_data_process.harvest.arrivals.runway_target` of the harvest's `Runway`, `find_threshold`), the dict the
    arrival manifest writes for every flight landing on it. For a flight the modeling plane holds without its manifest
    row (the shared window layer's record). Refused by name for a runway end the harvest does not build."""
    # Imported here: the harvest imports flight_scenarios (see `_harvest_runways`).
    from trajectory_data_process.harvest.arrivals import runway_target

    found = find_threshold(airport, runway)
    if found is None:
        raise KeyError(f"{airport} has no runway end {runway!r} in the harvest's runway data")
    return runway_target(found)


def airport_reference_point(
    airport: str, *, path: Path = _THRESHOLDS_PATH
) -> dict[str, float]:
    """``{lat, lon, elevation_m}`` of ``airport``'s reference point, MSL metres.

    The same ``airports[CODE]`` entry ``trajectory_data_process.harvest.airports.load_airport``
    reads into ``Airport.lat/lon/elevation_msl_m`` — one source for the harvest, the
    evaluator and the airport-anchored chart (the frontend's ``airport.json`` is a copy).
    Raises for an unknown airport or an incomplete entry: an airport-anchored chart with a
    guessed anchor would be silently wrong everywhere.
    """
    record = _load_airports(path).get(airport.upper())
    if record is None:
        raise KeyError(f"no airport {airport!r} in {path}")
    try:
        return {
            "lat": float(record["lat"]),
            "lon": float(record["lon"]),
            "elevation_m": float(record["elevation_m"]),
        }
    except KeyError as exc:
        raise ValueError(
            f"{airport}: airport entry lacks {exc.args[0]!r}; the reference point needs "
            "lat, lon and elevation_m"
        ) from exc


def threshold_target_state(
    airport: str | None,
    runway: str | None,
    aircraft: Aircraft | None,
    *,
    mass_kg: float,
    published_target: dict[str, Any] | None = None,
) -> GeodeticState | None:
    """A target state at the runway threshold, or ``None`` if the threshold is unknown.

    Position = threshold lat/lon at ``elevation + threshold_crossing_height``; ``V`` = the
    aircraft's reference approach speed (Vref) at ``mass_kg``; ``psi`` = the runway heading (in
    the model's math-ENU convention); ``gamma`` = the coded glidepath descent (negative).
    Without an aircraft (a scenario without dynamics) ``V`` is unknown (NaN) and only the
    published target can be used -- the synthetic fallback below needs the aircraft's envelope.
    """
    if published_target is not None:
        tch = published_target.get("threshold_crossing_height_m")
        glidepath = published_target.get("published_glidepath_deg")
        if tch is None or glidepath is None:
            return None
        lat = float(published_target["lat"])
        lon = float(published_target["lon"])
        altitude = float(published_target["elevation_msl_m"]) + float(tch)
        course_deg = float(published_target["course_deg"])
        glidepath_deg = float(glidepath)
    else:
        if aircraft is None:
            raise ValueError("a target without an aircraft needs the published runway target")
        # Kept for synthetic/in-memory scenarios. Canonical harvested arrivals always
        # carry ``runway_target`` decoded from the CIFP.
        threshold = find_threshold(airport, runway)
        if threshold is None:
            return None
        lat = float(threshold.lat)
        lon = float(threshold.lon)
        altitude = (
            float(threshold.elevation_msl_m)
            + aircraft.approach.threshold_crossing_height_m
        )
        course_deg = float(threshold.course_deg)
        glidepath_deg = aircraft.approach.glide_angle_deg
    # ``course_deg`` is a compass bearing (0 = N, clockwise); the modeling layer's psi is the
    # math-ENU heading (0 = E, CCW toward N), so psi = 90deg - bearing (then wrap to [-pi, pi]).
    psi = compass_bearing_to_math_enu_rad(math.radians(course_deg))
    return GeodeticState(
        latitude=lat,
        longitude=lon,
        altitude=altitude,
        V=aircraft.approach.reference_speed_ms(mass_kg) if aircraft is not None else math.nan,
        psi=psi,
        gamma=math.radians(-glidepath_deg),
        m=mass_kg,
    )
