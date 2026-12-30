"""The recorded wind the viewer draws and the Fly view flies in: each airport's wind field (`wind.field.WindField`,
`data/wind_field_v2/<ICAO>.npz`, `data_roots.WIND_FIELD_ROOT`, design `docs/wind_air_referenced_words.md` §1), read
once and kept.

Two answers for the page:

* ``GET /wind/days?airport=`` — the UTC days on which the field knows a wind at some height (the report days; the
  days between two harvests are unknown). Fly's time picker offers these.
* ``GET /wind/profile?airport=&utcS=`` — the wind at that time at every height of the field's grid (−100 to 5,000 m MSL
  every 100 m), each as east/north (m/s, the vector the air moves TO) and as direction FROM and speed; a height the
  field does not know is ``null``. The viewer draws these; it reads the field in no other way.

An airport without a field is answered 404 by name.
"""

from __future__ import annotations

from functools import lru_cache
import math
from typing import Any

import numpy as np

from aeroviz_backend import paths
from aeroviz_backend.http_errors import NotFound, Refused
from data_roots import WIND_FIELD_ROOT
from wind.field import WindField, path_for, wind_from

DAY_S = 86_400


def read_airport(value: str | None) -> str:
    """An airport code as the page sends it (`paths.AIRPORT_CODE`); anything else is refused."""
    if value is None or not paths.AIRPORT_CODE.fullmatch(value):
        raise Refused(f"airport must be an ICAO code, got {value!r}")
    return value


@lru_cache(maxsize=None)
def airport_field(airport: str) -> WindField:
    """``airport``'s field, read once; an airport without one is `NotFound`."""
    path = path_for(WIND_FIELD_ROOT, read_airport(airport))
    if not path.is_file():
        raise NotFound(f"no recorded wind for {airport}")
    return WindField.load(path)


def wind_days(airport: str) -> dict[str, Any]:
    """``GET /wind/days``: the start (UTC s) of every day with a known node."""
    field = airport_field(airport)
    known = ~np.isnan(field.east_mps).all(axis=1)
    days = np.unique(field.times_s[known] // DAY_S * DAY_S)
    return {"ok": True, "airport": airport, "days": [int(d) for d in days]}


def wind_profile(airport: str, utc_s: float) -> dict[str, Any]:
    """``GET /wind/profile``: the wind at ``utc_s`` at every grid height (`WindField.at`), null where unknown."""
    field = airport_field(airport)
    heights = field.heights_m
    times = np.full(len(heights), float(utc_s))
    known = field.known(times, heights)
    layers: list[dict[str, Any]] = [{"heightM": float(h), "wind": None} for h in heights]
    if known.any():
        east, north = field.at(times[known], heights[known])
        from_deg, speed = wind_from(east, north)
        for k, j in enumerate(np.flatnonzero(known)):
            layers[j]["wind"] = {"eastMps": float(east[k]), "northMps": float(north[k]),
                                 "fromDeg": float(from_deg[k]), "speedMps": float(speed[k])}
    return {"ok": True, "airport": airport, "utcS": float(utc_s), "layers": layers}


def read_utc_s(value: str | None) -> float:
    """A UTC time in seconds as the page sends it; anything else is refused."""
    try:
        utc_s = float(value) if value is not None else math.nan
    except ValueError:
        utc_s = math.nan
    if not math.isfinite(utc_s):
        raise Refused(f"utcS must be a finite number of seconds, got {value!r}")
    return utc_s
