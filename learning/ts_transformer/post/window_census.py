"""The census of a set of traffic windows: the windows by kind and airport, the aircraft in them, and the windows near
the cut between two operating days, where a scene can lack the next day's aircraft (`near_day_cut`).

Design: post_training.md §8.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Mapping, Sequence

import numpy as np

from scenes.day_split import DaySplit, landing_day, operating_day_span_s
from traffic_scene.runway_schedule import Separation
from traffic_scene.grid import OBSERVATION_S
from traffic_windows.kind_names import REAL
from traffic_windows.scene import Window
from traffic_windows.kinds import next_ahead


def near_day_cut(window: Window, days: DaySplit, longest_s: float) -> bool:
    """Whether ``window``'s scene can lack aircraft at a cut between two operating days (module docstring), on either
    side of the commanded flight's own day, where the day beside it is not of its split: at the end of its day, when
    its recorded landing is less than ``longest_s`` (the longest record of the scene) before the cut, so that a flight
    of the next day can be in the air during the window; at the start of its day, when its row 0 is before the cut, so
    that the flights of the day before that land after its row 0 are in the air and missing. (A loop that flies longer
    than the record can reach the end cut too: a stated limit.)"""
    start, end = operating_day_span_s(landing_day_s(window.commanded.landing_s))

    def other_split(day: str) -> bool:
        return day not in days.listed or days.split_of(day) != window.scene.split

    return ((other_split(landing_day_s(end)) and window.commanded.landing_s >= end - longest_s)
            or (other_split(landing_day_s(start - 1.0)) and window.row0_s < start))


def landing_day_s(time_s: float) -> str:
    """The operating day of a UTC epoch (`data.day_split.landing_day`)."""
    return landing_day(datetime.fromtimestamp(time_s, tz=timezone.utc).isoformat())


def census(windows: Sequence[Window], separation: Mapping[str, Separation], days: DaySplit) -> dict:
    """The census of the traffic windows for each airport of ``windows`` (one split): the windows, the other aircraft in
    the air at the first predicted step (their count's mean, quantiles and the share with none), the share with a
    leader in the air on the same runway or a runway separated as one (`next_ahead`: the windows that admit a window D,
    the aircraft next ahead moved), and the windows near the cut between two operating days (`near_day_cut`)."""
    out: dict[str, dict] = {}
    by_airport: dict[str, list[Window]] = {}
    for window in windows:
        by_airport.setdefault(window.scene.geometry.code, []).append(window)
    for code, items in sorted(by_airport.items()):
        scene = items[0].scene
        if any(w.kind != REAL for w in items):
            raise ValueError("a census counts real windows")
        longest = float(np.max(scene.end_s - scene.start_s))
        counts = np.array([len(w.others_at(int(round(OBSERVATION_S / scene.interval_s)))) for w in items])
        leaders = sum(next_ahead(w, separation[code]) is not None for w in items)
        near = sum(near_day_cut(w, days, longest) for w in items)
        out[code] = {
            "windows": len(items),
            "others_at_first_step": {"mean": float(counts.mean()), "p10": float(np.percentile(counts, 10)),
                                     "p50": float(np.percentile(counts, 50)), "p90": float(np.percentile(counts, 90)),
                                     "max": int(counts.max()), "share_none": float((counts == 0).mean())},
            "share_with_leader_in_air": leaders / len(items),
            "windows_admitting_D": leaders,
            "near_day_cut": near,
            "longest_record_s": longest,
        }
    return out
