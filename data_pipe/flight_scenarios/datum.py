"""Vertical datum at the data -> modeling seam: observed ADS-B altitude is NOT MSL.

WHAT RUNS: ``flight_to_msl`` subtracts the flight's runway's CIFP offset,
``runway_target["hae_minus_msl_m"]`` (the runway record's HAE minus MSL elevation: KRDU
05L -32.0 m), from every altitude of the track -- one runway-local constant per flight, not
a per-point geoid model (EGM96 would give -33.53 m there). Records carry the offset as
``source.hae_minus_msl_m``, and the comparison CZML adds exactly that back on the way out; so
does the Training view (``ts_transformer.campaign.training_sets.candidate_hae_minus_msl_m``).
Nothing here models the geoid.

OpenSky's ``geoaltitude`` -- the only altitude the harvest keeps (``altitude_source:
"opensky_history_geoaltitude_m"``) -- is GNSS geometric altitude, i.e. height above the
WGS84 **ellipsoid** (HAE). Everything the modeling plane measures it against is **mean sea
level** (orthometric): runway threshold elevations, CIFP procedure altitudes, and the
8260.58D gates in ``simulation/judge/thresholds.py``. The two differ by the geoid undulation N::

    h_HAE = H_MSL + N          =>          H_MSL = h_HAE - N

N is roughly -25 to -33 m over the continental US, so an uncorrected observed track sits
about 30 m BELOW its own approach (the history below was measured with EGM96's N; the
runway offset that replaced it differs by ~1.5 m). Measured on 996 KRDU arrivals whose fitted glidepath is
a textbook 3.08 deg: the extrapolated threshold crossing came out 29.2 m low and the
vertical gate passed 0.5 % of real, completed airline landings. KRDU's lowest observed
sample confirms the mechanism independently -- 99.1 m, against a field elevation of
132.59 m and N = -33.53 m, i.e. 99.06 m predicted.

WHY HERE AND NOT IN THE HARVEST
-------------------------------
The harvest feeds two consumers with opposite requirements:

    harvest arrivals/manifest.json records (HAE, as the sensor reported)
       |
       +-- CZML -> Cesium      wants HAE  (``apps/frontend/src/types/czml.d.ts``: "altitude in
       |                       METERS above WGS84 ellipsoid") -- correct as recorded
       +-- flight_scenarios    wants MSL  (thresholds / CIFP / gates are MSL)

Converting at the harvest would fix the modeling plane and break the visualisation by the
same ~33 m. So the harvest stays a faithful record of what the sensor said, and the datum
choice is made once, here, on the way into the modeling plane.

The conversion is keyed on the flight's declared ``altitude_source``, so a file can be
loaded twice without being converted twice, and an unrecognised source fails loudly rather
than being silently assumed to be one datum or the other.
"""

from __future__ import annotations

from typing import Any, Iterable

# The tag the harvest writes on its (ellipsoidal) altitudes (imported since architecture review 2.5: the harvest no
# longer imports this package).
from trajectory_data_process.harvest.store import ALTITUDE_SOURCE as HAE_ALTITUDE_SOURCE
from trajectory_data_process.identity import DEPARTURE, OTHER

# What this module rewrites it to, so the conversion is visible and non-repeatable.
MSL_ALTITUDE_SOURCE = "opensky_history_geoaltitude_m_to_local_msl_cifp_threshold"
LEGACY_EGM96_ALTITUDE_SOURCE = "opensky_history_geoaltitude_m_to_msl_egm96"
# Sources that are ALREADY MSL and must not be converted:
#   "synthetic" -- ``ts_transformer/tests/support_synthetic.py`` builds waypoints as
#                  ``threshold["elevation_m"] + height``, and threshold elevations are MSL.
MSL_ALTITUDE_SOURCES = frozenset({MSL_ALTITUDE_SOURCE, "synthetic"})


def _runway_offset(flight: dict[str, Any]) -> float:
    target = flight.get("runway_target") or {}
    required = ("elevation_hae_m", "elevation_msl_m", "hae_minus_msl_m",
                "position_source", "vertical_source")
    missing = [key for key in required if target.get(key) is None]
    if missing:
        raise ValueError(
            f"flight {flight.get('id')!r} runway_target lacks CIFP vertical contract: "
            + ", ".join(missing)
        )
    offset = float(target["hae_minus_msl_m"])
    if abs(float(target["elevation_hae_m"]) - float(target["elevation_msl_m"]) - offset) > 1e-6:
        raise ValueError(f"flight {flight.get('id')!r} has inconsistent runway_target datum")
    return offset


def flight_to_msl(flight: dict[str, Any]) -> dict[str, Any]:
    """One CZML-input flight with its track converted HAE -> MSL.

    Already-converted flights pass through untouched; an unknown ``altitude_source``
    raises, because guessing a datum is how a 30 m error survives review.
    """
    source = flight.get("altitude_source")
    if source == LEGACY_EGM96_ALTITUDE_SOURCE:
        raise ValueError("legacy EGM96 altitude artifact; re-harvest/regenerate from CIFP")
    if source in MSL_ALTITUDE_SOURCES:
        return flight
    if source != HAE_ALTITUDE_SOURCE:
        raise ValueError(
            f"flight {flight.get('id')!r} declares altitude_source {source!r}; the modeling "
            f"plane only knows how to convert {HAE_ALTITUDE_SOURCE!r} (ellipsoidal) to MSL"
        )
    converted = dict(flight)
    offset = _runway_offset(flight)
    converted["waypoints"] = [
        [row[0], row[1], row[2], float(row[3]) - offset]
        for row in (flight.get("waypoints") or [])
    ]
    converted["altitude_source"] = MSL_ALTITUDE_SOURCE
    converted["hae_minus_msl_m"] = offset
    return converted


def flights_to_msl(flights: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Every flight's track converted HAE -> MSL."""
    return [flight_to_msl(f) for f in flights]


def recorded_to_msl(flight: dict[str, Any]) -> dict[str, Any]:
    """A recorded-kind slice (``trajectory_data_process.harvest.recorded_kinds.load_recorded_flights``) converted
    HAE -> MSL, once: a departure by its runway's CIFP offset (``runway_target``, as an arrival), an ``other`` track by
    the airport's (``airport_hae_minus_msl_m``: N at the reference point from the nearest CIFP Path Point,
    ``harvest.airports.airport_hae_minus_msl_m``). The kinds' names are ``trajectory_data_process.identity``'s."""
    if flight["altitude_source"] != HAE_ALTITUDE_SOURCE:
        raise ValueError(f"recorded slice {flight['track_key']!r} declares altitude_source "
                         f"{flight['altitude_source']!r}; a slice is read as the harvest stores it, "
                         f"{HAE_ALTITUDE_SOURCE!r}, and converted once")
    if flight["kind"] == DEPARTURE:
        offset = _runway_offset(flight)
    elif flight["kind"] == OTHER:
        offset = float(flight["airport_hae_minus_msl_m"])
    else:
        raise ValueError(f"a recorded slice is a departure or an other track, not {flight['kind']!r}")
    converted = dict(flight)
    converted["waypoints"] = [[row[0], row[1], row[2], float(row[3]) - offset] for row in flight["waypoints"]]
    converted["altitude_source"] = MSL_ALTITUDE_SOURCE
    converted["hae_minus_msl_m"] = offset
    return converted
