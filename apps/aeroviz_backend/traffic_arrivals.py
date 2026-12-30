"""The arrivals of a UTC day at an airport, read from its arrivals roster alone (no track is opened).

`GET /traffic/arrivals?airport=&date=` serves it: the scene time readout of a published M1/M2 category asks it for a
flight's entry (`apps/frontend/src/utils/sceneTime.ts`, `entryUtcOf`).
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any

from aeroviz_backend import paths  # noqa: F401  (puts optimization on sys.path, for traffic_roster)
from aeroviz_backend.http_errors import NotFound, Refused
from aeroviz_backend.observed_trajectories import DEFAULT_HARVEST_ROOT, _require_airport
from traffic_roster import landing_in, read_roster, utc_day_bounds_s
from trajectory_data_process.harvest.arrivals import arrival_manifest_path
from trajectory_data_process.harvest.store import HarvestPaths
from trajectory_data_process.harvest.utc import iso_utc, iso_utc_ms


def _typecode_of_icao24(icao24: str) -> str | None:
    """The ICAO type of an aircraft by the identity resolver the scenarios use (the roster rows carry no type)."""
    from aircraft.identity import get_default_identity_resolver

    return get_default_identity_resolver().resolve(declared_type=None, icao24=icao24).typecode


class TrafficArrivals:
    """The rosters under ``harvest_root``; ``typecode_of`` types an aircraft by its ICAO 24-bit address."""

    def __init__(self, harvest_root: Path = DEFAULT_HARVEST_ROOT,
                 typecode_of: Callable[[str], str | None] = _typecode_of_icao24) -> None:
        self.harvest_root = Path(harvest_root)
        self._typecode_of = typecode_of

    def arrivals(self, airport: str, day: str) -> dict[str, Any]:
        """The arrivals that land on the UTC ``day`` (``YYYY-MM-DD``), by landing time. A bad date or airport is a
        `Refused`, an airport without a roster `NotFound`."""
        try:
            parsed = date.fromisoformat(day)
        except ValueError as exc:
            raise Refused(f"date must be YYYY-MM-DD, got {day!r}") from exc
        code = _require_airport(airport)
        manifest = arrival_manifest_path(HarvestPaths(self.harvest_root, code))
        if not manifest.is_file():
            raise NotFound(f"no arrivals roster for {code} at {manifest}")
        rows = landing_in(read_roster(manifest), *utc_day_bounds_s(parsed))
        return {"airport": code, "date": parsed.isoformat(), "arrivals": [
            {"flightKey": r.flight_key, "callsign": r.callsign, "runway": r.runway,
             "type": self._typecode_of(r.icao24), "entryUtc": iso_utc_ms(r.entry_utc_s),
             "landingUtc": iso_utc(r.landing_utc_s)} for r in rows]}
