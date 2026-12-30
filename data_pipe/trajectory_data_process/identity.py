"""The flight identity used for record filenames and dataset split keys.

One flight = ``id_runway_icao24_landingTime``. ``id`` alone is NOT unique — it is the
callsign, the same callsign flies the same route daily, and in a multi-runway harvest the
same flight dict shape repeats per runway file. Keying anything on ``id`` alone silently
merges distinct flights: a train/val/test split leaks (three copies of "AAL1" land in
different splits), and ``predict --split test`` pulls every namesake.

Both record writers (``optimization``'s batch and ``learning/
ts_transformer``'s export) and the ts train/val/test split key derive from THIS function,
so a record filename and a split key for the same flight cannot drift apart.

The observed-layer CZML entity ids (``apps/publishing/generate_czml.py``) and the
comparison builder's reference lookup are this same identity: `apps/publishing` imports this
module (the frontend tooling's mirror was deleted, architecture review 2.8).
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any


def summary_row_key(row: dict[str, Any]) -> str:
    """The readout JOIN key of one scored summary row: the raw ``id_runway_icao24_landing``.

    Every readout that matches rows across arms keys on this — the compact
    :func:`flight_key` is the filename-safe rendering of the same identity, not a second
    identity. A present-but-null field reads as absent (``or ""``), never as ``"None"``.
    """
    return "_".join(
        str(row.get(name) or "") for name in ("id", "runway", "icao24", "landing_time_utc")
    )


def flight_key(source: dict[str, Any], index: int) -> str:
    """Unique, filename-safe identity for one flight's source dict.

    Missing fields are skipped; ``index`` (the flight's position in its input list) is the
    final fallback when there is no ``id`` at all.
    """
    parts = [
        str(source.get("id") or f"flight{index}"),
        str(source.get("runway") or ""),
        str(source.get("icao24") or ""),
        # ``2026-06-18T21:37:36Z`` -> ``20260618T213736Z`` (a filename-safe stamp).
        re.sub(r"[^0-9TZ]", "", str(source.get("landing_time_utc") or "")),
    ]
    return re.sub(r"[^A-Za-z0-9._-]+", "_", "_".join(p for p in parts if p))


def key_fields(key: str) -> dict[str, str]:
    """The ``id`` (callsign), ``runway``, ``icao24`` and landing stamp of ``key``, a `flight_key` built from all four
    fields (every harvested arrival's): the exact inverse, for a flight a layer holds by its key alone (the shared
    window layer's record). The three fields after the callsign hold no ``_``, so the key splits from the right; a key
    that `flight_key` of its parts does not build again is refused by name."""
    parts = key.rsplit("_", 3)
    if len(parts) == 4:
        fields = dict(zip(("id", "runway", "icao24", "landing_stamp"), parts))
        if all(parts) and flight_key({**fields, "landing_time_utc": fields["landing_stamp"]}, 0) == key:
            return fields
    raise ValueError(f"{key!r} is no flight_key of a callsign, a runway, an icao24 and a landing time")


#: The landing stamp's format in a `flight_key` (``20260618T213736Z``, `flight_key` strips the ISO text to it).
LANDING_STAMP_FORMAT = "%Y%m%dT%H%M%SZ"


def landing_time(key: str) -> datetime:
    """The landing time (UTC) of ``key``, a `flight_key` of all four fields (`key_fields`): the one reader of its stamp."""
    return datetime.strptime(key_fields(key)["landing_stamp"], LANDING_STAMP_FORMAT).replace(tzinfo=timezone.utc)


# ---- the recorded kinds (design docs/data_pipe/traffic_windows/recorded_traffic_kinds.md, S3): a departure and an
# ``other`` track are keyed in this namespace too, by a runway field no runway ident can take (an ident begins with a
# digit), so neither ever collides with an arrival's `flight_key`.

#: The kinds of recorded traffic and of their keys. MIRROR of ``trajectory_data_process.harvest.recorded_kinds.KINDS``
#: (+ the arrival): the harvest imports this module, so it cannot be imported back.
ARRIVAL, DEPARTURE, OTHER = "arrival", "departure", "other"
#: A departure key's runway field: this mark and its departure runway (``D05L``); an ``other`` key's runway field.
DEPARTURE_MARK, OTHER_MARK = "D", "X"


def track_id(callsign: str | None, icao24: str) -> str:
    """The ``id`` field of a harvested track's key: its callsign without spaces, its icao24 without one, at most 16
    characters (the harvest's `classify.Classified.flight_key` reads it here)."""
    return (callsign or icao24).replace(" ", "")[:16]


def _second_stamp(time_utc: str) -> str:
    """A UTC time to its whole second (``2026-05-01T12:00:03.481Z`` → ``2026-05-01T12:00:03Z``), as a landing time is."""
    if len(time_utc) < 20 or time_utc[19] not in ".Z" or not time_utc.endswith("Z"):
        raise ValueError(f"{time_utc!r} is no ISO UTC time of the harvest")
    return time_utc[:19] + "Z"


def departure_key(callsign: str | None, icao24: str, runway: str, liftoff_time_utc: str) -> str:
    """A departure's identity: ``id_D<runway>_icao24_liftoffTime`` (its lift-off: its first sample, to the second)."""
    return flight_key({"id": track_id(callsign, icao24), "runway": DEPARTURE_MARK + runway, "icao24": icao24,
                       "landing_time_utc": _second_stamp(liftoff_time_utc)}, 0)


def other_key(callsign: str | None, icao24: str, entry_time_utc: str) -> str:
    """An ``other`` track's identity (one run inside the ring): ``id_X_icao24_entryTime`` (its first sample in the
    ring, to the second)."""
    return flight_key({"id": track_id(callsign, icao24), "runway": OTHER_MARK, "icao24": icao24,
                       "landing_time_utc": _second_stamp(entry_time_utc)}, 0)


def key_kind(key: str) -> str:
    """The kind of a key of `key_fields`' form: `DEPARTURE` by its runway field's mark, `OTHER` by its mark,
    else `ARRIVAL`."""
    runway = key_fields(key)["runway"]
    if runway == OTHER_MARK:
        return OTHER
    return DEPARTURE if runway.startswith(DEPARTURE_MARK) else ARRIVAL


def recorded_key(flight: dict[str, Any]) -> str:
    """The key of a recorded-kind slice (``trajectory_data_process.harvest.recorded_kinds.load_recorded_flights``)."""
    if flight["kind"] == DEPARTURE:
        return departure_key(flight["callsign"], flight["icao24"], flight["runway"], flight["first_time_utc"])
    if flight["kind"] == OTHER:
        return other_key(flight["callsign"], flight["icao24"], flight["first_time_utc"])
    raise ValueError(f"a recorded slice is a {DEPARTURE} or an {OTHER} track, not {flight['kind']!r}")
