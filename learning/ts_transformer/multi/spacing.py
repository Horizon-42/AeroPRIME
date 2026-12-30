"""Spacing waste of a commanded aircraft's landing (multi-aircraft control, D277): the runway time, in s, that the
aircraft leaves unused behind its leader beyond the minimum spacing.

The campaign setting `MultiSettings.waste_reference` picks what the waste is measured against:

    RECORD (D277):  waste = max(0, min(t − t_rec, (a − a_l) − (1 + k)·g))    no leader: max(0, t − t_rec)
    LEADER (D298):  waste = max(0, (a − a_l) − (1 + k)·g)                    no leader: 0

With a cap c (D298), the gap term (a − a_l) − (1 + k)·g becomes min((a − a_l) − (1 + k)·g, c·g) in both.

Symbols:
- t: the aircraft's landing time in the closed loop (`multi.timing.starts_s` plus its crossing row); t_rec: its
  recorded landing time (shifted when the window is compressed).
- a, a_l: the landing times of the aircraft and of its leader on the approach clock (below).
- g: the pair's minimum landing interval, s: `Separation.distance_nm` (the larger of the radar minimum and the CWT wake
  minimum; the radar minimum alone if a category is unknown) divided by v.
- k: the margin above g that is not penalised, as a share of g (D282, `MultiSettings.waste_margin`; 0: none). Without
  it a tied group learns to land exactly on the minimum, and the scatter of the flown times turns that into losses of
  separation in other runs.
- c: the cap of the gap term, as a share of g (D298, `MultiSettings.waste_cap`; None: no cap). A gap far above the
  minimum is an idle runway, not a queue: beyond the cap every run of a group wastes the same, so the term teaches
  nothing there.

Approach clock: to compare landings on different thresholds, each landing time is shifted by its threshold's
along-course position: clock = time − `Separation.threshold_clock_m(runway)` / v. v is the aircraft's own
threshold-crossing speed (the landing verdict's ``speed_mps``). Every distance is converted at this v; the
separation's own ``speed_mps`` is not used.

Leader: the landing with the latest clock time before the aircraft's own, on a runway that counts as the same runway
for separation (`Separation.one_runway`: the same runway, or a parallel less than 2,500 ft away). A commanded aircraft
counts at its landing in the loop, a recorded aircraft at its recorded landing (`multi.timing.recorded_flights`).

What each reference teaches:
- RECORD: land no later than the record. A landing at or before the record wastes nothing, and so does a landing that
  its leader holds back to within (1 + k)·g. It never pushes a gap closer than the record's.
- LEADER: close the gap behind the leader. The record is ignored, so a landing before the record still wastes the time
  it leaves open, and an aircraft with no leader in the window wastes nothing.

An aircraft that did not land has no waste (None). The waste is a readout and a reward term of tied groups only
(`post.branches.Group.waste_advantages`); it never enters a group whose rewards differ.

Design: multi_control.md §2.3 (D277, D282, D298).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from geokit import NM_M
from traffic_scene.runway_schedule import Separation
from vocabulary.airport import AirportGeometry
from ts_transformer.multi.timing import recorded_flights, starts_s

#: What a waste is measured against (module docstring): `RECORD`, the aircraft's record and its leader (D277), or
#: `LEADER`, its leader alone (D298).
RECORD = "record"
LEADER = "leader"
WASTE_REFERENCES = (RECORD, LEADER)


@dataclass(frozen=True)
class Landing:
    """A landing of a window: its runway (ident), its time at the threshold (UTC epoch s) and its CWT category."""

    runway: str
    time_s: float
    category: str | None


@dataclass(frozen=True)
class CommandedLanding:
    """A commanded aircraft's landing in the loop (`Landing`), its recorded landing (s) and its crossing speed (m/s)."""

    landing: Landing
    record_s: float
    speed_mps: float


def wastes(commanded: Sequence[CommandedLanding | None], recorded: Sequence[Landing], separation: Separation, *,
           margin: float, reference: str, cap: float | None) -> list[float | None]:
    """Each commanded aircraft's waste in s (module docstring), in the order of ``commanded``; None for an aircraft
    that did not land.

    ``recorded``: the recorded aircraft's landings at their recorded times. ``margin``: k and ``cap``: c (above 0, or
    None for no cap), both as shares of g. ``reference``: one of `WASTE_REFERENCES`. Thesis: with the reference
    `LEADER` (D298) the waste is −r_cap (design symbols.md)."""
    if reference not in WASTE_REFERENCES:
        raise ValueError(f"waste reference {reference!r} is none of {WASTE_REFERENCES}")
    if cap is not None and not cap > 0.0:
        raise ValueError(f"waste cap {cap:g}: above 0, or None")
    every = [c.landing for c in commanded if c is not None] + list(recorded)
    out: list[float | None] = []
    for item in commanded:
        if item is None:
            out.append(None)
            continue
        own, speed = item.landing, item.speed_mps

        def clock(x: Landing) -> float:  # the landing's time on the approach clock, at this aircraft's speed
            return x.time_s - separation.threshold_clock_m(x.runway) / speed

        a = clock(own)
        open_s = [own.time_s - item.record_s] if reference == RECORD else []
        # the leader: the latest landing before this one on a runway separated as the same runway
        ahead = [(clock(x), x) for x in every if separation.one_runway(x.runway, own.runway) and clock(x) < a]
        if ahead:
            a_l, leader = max(ahead, key=lambda pair: pair[0])
            g = separation.distance_nm(leader.runway, leader.category, own.runway, own.category) * NM_M / speed
            gap = a - a_l - (1.0 + margin) * g
            open_s.append(gap if cap is None else min(gap, cap * g))
        out.append(max(0.0, min(open_s, default=0.0)))
    return out


def window_wastes(window: Any, crossings: Sequence[Mapping[str, Any] | None], separation: Separation,
                  geometry: AirportGeometry, cycle_s: float, *, margin: float, reference: str,
                  cap: float | None) -> list[float | None]:
    """`wastes` of a window's commanded aircraft in one draw.

    ``crossings``: each commanded aircraft's threshold crossing, in the window's order; None if it did not land (the
    crossing of a silenced aircraft is no landing). The recorded aircraft taken into account are those that land up to
    the window's last landing, in the loop or on record (`multi.timing.recorded_flights`). ``margin``, ``reference``,
    ``cap``: as in `wastes`."""
    commanded = [None if crossing is None else CommandedLanding(
        Landing(geometry.candidates[int(crossing["runway_index"])].ident, start + crossing["at_row"] * cycle_s,
                record.category),
        record.landing_s, float(crossing["evaluation"]["speed_mps"]))
        for record, start, crossing in zip(window.commanded_all, starts_s(window), crossings, strict=True)]
    last_s = max([record.landing_s for record in window.commanded_all]
                 + [c.landing.time_s for c in commanded if c is not None])
    recorded = [Landing(geometry.candidates[flight.runway_index].ident, flight.landing_s, flight.category)
                for flight in recorded_flights(window, last_s)]
    return wastes(commanded, recorded, separation, margin=margin, reference=reference, cap=cap)
