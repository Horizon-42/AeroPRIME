"""The lead landing of each arrival: the previous landing on its runway, read from the harvest's tracks roster.

The lead is looked up in the tracks roster (every ``assigned`` landing on the runway, including arrivals the
model-ready roster excludes: a landing the arrival filter dropped still occupied the runway), by the roster and never
by globbing. `series.load_flight_dicts` attaches it to each flight (`FlightSeries.lead_landing`).
"""

from __future__ import annotations

import functools
import json
from bisect import bisect_left
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from trajectory_data_process.harvest.store import OUTCOME_ASSIGNED
from trajectory_data_process.harvest.utc import parse_iso_utc_s


@dataclass(frozen=True)
class LeadLanding:
    """The previous landing on the flight's runway, as the tracks roster records it.

    ``landing_time_utc`` is ``None`` when the roster has no earlier landing on that runway
    (the first of the harvest). Distinct from the roster never having been consulted —
    ``FlightSeries.lead_landing is None``, a series built outside
    ``series.load_flight_dicts`` — which the lead channel refuses rather than reading as
    a clear runway.
    """

    landing_time_utc: str | None


def lead_landings(
    manifest: dict[str, Any], *, manifest_path: str | Path, flight_keys: Iterable[str]
) -> dict[str, LeadLanding]:
    """``flight_key -> LeadLanding`` for the requested arrivals of one parsed manifest.

    Read from the manifest's source tracks roster: every ``assigned`` track's landing, on
    every runway, whether or not it is a model-ready arrival. The lead is the latest
    landing strictly before the flight's own on the same runway.
    """
    # Mirror of load_arrival_flights' resolution of the tracks roster (relative to the
    # arrival manifest's directory); the loader does not expose the path it resolved.
    source_path = (Path(manifest_path).parent / manifest["source_manifest"]).resolve()
    stat = source_path.stat()
    landings, seconds_by_runway = _runway_landings(source_path, stat.st_mtime_ns, stat.st_size)
    wanted = set(flight_keys)
    leads: dict[str, LeadLanding] = {}
    for row in manifest["records"]:
        key = row["flight_key"]
        if key not in wanted:
            continue
        runway = row["runway"]
        before = bisect_left(
            seconds_by_runway.get(runway, []), parse_iso_utc_s(row["landing_time_utc"])
        )
        leads[key] = LeadLanding(landings[runway][before - 1][1] if before else None)
    return leads


@functools.lru_cache(maxsize=8)
def _runway_landings(
    source_path: Path, _mtime_ns: int, _size: int
) -> tuple[dict[str, list[tuple[float, str]]], dict[str, list[float]]]:
    """Per runway, the tracks roster ``source_path``'s ``assigned`` landings sorted once as
    (seconds, text) pairs, and their seconds (the bisect runs on the seconds and the same
    index reads the text). Kept per process by the roster's path, modification time and size: a
    caller that rebuilds flights batch after batch parses the roster once (code review
    §8.1), and a roster written again is read again. Read only by `lead_landings`."""
    source = json.loads(source_path.read_text(encoding="utf-8"))
    landings: dict[str, list[tuple[float, str]]] = {}
    for row in source["records"]:
        if row["outcome"] != OUTCOME_ASSIGNED:
            continue
        landings.setdefault(row["runway"], []).append(
            (parse_iso_utc_s(row["landing_time_utc"]), row["landing_time_utc"])
        )
    for rows in landings.values():
        rows.sort()
    seconds_by_runway = {
        runway: [seconds for seconds, _text in rows] for runway, rows in landings.items()
    }
    return landings, seconds_by_runway
