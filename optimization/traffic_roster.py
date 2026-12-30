"""The arrivals roster read as rows only, never a track (multi-aircraft design IM5).

The backend lists an airport's arrivals of one UTC day from it (``traffic_arrivals.py``). Import-light on purpose (the
backend imports it): the standard library and the harvest's time parser. (The Solve view's optimizer job read its traffic
from the roster until architecture plan step 4.5e; it reads the shared window layer now.)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

from trajectory_data_process.harvest.utc import parse_iso_utc_s

@dataclass(frozen=True)
class RosterRow:
    """One arrival of ``arrivals/manifest.json``, as far as selecting it needs."""

    flight_key: str
    callsign: str | None          # None: the roster has none for this flight
    icao24: str
    runway: str
    entry_utc_s: float
    landing_utc_s: float
    duration_s: float


def read_roster(manifest_path: str | Path) -> list[RosterRow]:
    """Every row of an ``arrivals/manifest.json``, in roster order. Reads the manifest only."""
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    return [
        RosterRow(
            flight_key=row["flight_key"], callsign=row["callsign"], icao24=row["icao24"], runway=row["runway"],
            entry_utc_s=parse_iso_utc_s(row["entry_time_utc"]), landing_utc_s=parse_iso_utc_s(row["landing_time_utc"]),
            duration_s=float(row["arrival_duration_s"]))
        for row in manifest["records"]
    ]


def utc_day_bounds_s(day: date) -> tuple[float, float]:
    """``[start, end)`` of a UTC day in epoch seconds."""
    start = datetime.combine(day, time.min, tzinfo=timezone.utc)
    return start.timestamp(), (start + timedelta(days=1)).timestamp()


def landing_in(rows: list[RosterRow], start_utc_s: float, end_utc_s: float) -> list[RosterRow]:
    """The rows whose recorded landing is in ``[start, end)``, by landing time then flight key."""
    return sorted((r for r in rows if start_utc_s <= r.landing_utc_s < end_utc_s),
                  key=lambda r: (r.landing_utc_s, r.flight_key))

