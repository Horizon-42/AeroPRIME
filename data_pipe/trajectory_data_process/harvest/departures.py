"""The departure runway of a stored track: `final_approach.assign_departure_runway` on the harvest's own view.

The stored track (``tracks/``) is read through the altitude filter's view (`altitude_filter.filtered_track`, as every
model consumer reads it) and projected into every runway's HAE frame (the track is HAE; `airports.Runway.frame`). The
assignment is derived at read time, never written into ``tracks/`` (TD10): the rosters of the recorded kinds
(`recorded_kinds`) carry it.
"""

from __future__ import annotations

from typing import Any

from final_approach import DepartureAssignment, TrackPoint, assign_departure_runway

from trajectory_data_process.harvest.airports import Airport


def track_points(track: dict[str, Any]) -> list[TrackPoint]:
    """A stored track's samples ``[t, lon, lat, alt HAE]`` as `TrackPoint`s, in time order."""
    return [TrackPoint(lat=float(s[2]), lon=float(s[1]), alt_m=float(s[3])) for s in track["samples"]]


def classify_departure(track: dict[str, Any], airport: Airport) -> DepartureAssignment:
    """The departure assignment of ``track`` (its filtered view) against every threshold of ``airport``, HAE."""
    return assign_departure_runway(track_points(track), airport.frames("hae"))
