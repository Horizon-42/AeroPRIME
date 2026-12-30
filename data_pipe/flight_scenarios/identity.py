"""The flight identity used for record filenames and dataset split keys.

One flight = ``id_runway_icao24_landingTime``. ``id`` alone is NOT unique — it is the
callsign, the same callsign flies the same route daily, and in a multi-runway harvest the
same flight dict shape repeats per runway file. Keying anything on ``id`` alone silently
merges distinct flights: a train/val/test split leaks (three copies of "AAL1" land in
different splits), and ``predict --split test`` pulls every namesake.

Both record writers (``optimization``'s batch and ``learning/
ts_transformer``'s export) and the ts train/val/test split key derive from THIS function,
so a record filename and a split key for the same flight cannot drift apart.

The observed-layer CZML entity ids (``apps/frontend/python/generate_czml.py``) and the
comparison builder's reference lookup are this same identity, via the MIRROR
``apps/frontend/python/flight_identity.py`` (that package is standalone frontend tooling and
must not import the modeling tree this package's ``__init__`` pulls in). Both copies are
pinned to the same canonical vector — ``EJA969_05R_ad7f04_20260618T213736Z`` — by their
respective test suites, so drift fails loudly. Change the two files together.
"""

from __future__ import annotations

import re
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
