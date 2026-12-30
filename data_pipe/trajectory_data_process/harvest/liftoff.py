"""The lift-off of a departure: when it left the runway, estimated from its stored samples (recorded-traffic design
`docs/data_pipe/traffic_windows/recorded_traffic_kinds.md`, S10; the user 2026-11-22).

WHY AN ESTIMATE. `tracks` starts a departure where OpenSky's ``onground`` flag turns false. That flag is not the
lift-off: at four of the five airports most stored tracks start on the runway, mid-roll (KSJC: median 0.6 m above the
runway at 48 m/s), and lift off a median 9–18 s later; at KRDU 99 % of the tracks start in the air (median 56 m above
the runway: the receivers do not see the runway there). The samples before the flag turned are not stored (audit
`liftoff_audit`, 2026-11-22).

TWO WAYS, decided by the track's first samples (heights above the departure threshold's elevation, HAE both):

* ``ground_run`` — the track starts with a GROUND RUN: from the first sample, every sample within `LEVEL_M` of the
  run's lowest height, at least `RUN_MIN_SAMPLES` samples over at least `RUN_MIN_S`, its lowest height within
  `NEAR_RUNWAY_M` of the runway. The lift-off is the run's last sample. The stored heights come in 25 ft steps
  (7.6 m) and jump between two steps on the ground, so `LEVEL_M` holds one step and the jitter; the samples in the air
  until the climb reads two steps up (some 11–15 m) are taken in too. NOT MEASURED, a stated bias: late, by up to the
  time a climb takes to rise that far after rotation (about 3 s), plus up to one sample interval (1–2 s). The stored
  tracks carry no vertical rate to measure it with.
* ``climb_back`` — no ground run: a straight line fitted to the heights of the first `CLIMB_WINDOW_S` (at least
  `CLIMB_MIN_SAMPLES` samples over at least `CLIMB_MIN_SPAN_S`, climbing at least `CLIMB_MIN_MPS`), and the lift-off
  is where that line meets the runway's elevation. A line climbing slower is no take-off climb (Claude's reading, no
  primary source: a light aircraft climbs several m/s); traced back it met the runway hours to centuries before the track (18 KRDU tracks, the first
  build of 2026-11-22). Measured on the ground-run tracks cut at their first sample above 60 m (audit
  `liftoff_audit`), this lands a median 1.2 s after their ground run's lift-off (10–90 %: −0.6 to +3.3 s): the first
  seconds of a climb are slower than the line. Measured against the ground run, it adds to that method's late bias.

A track for which neither holds has no estimate (`NoLiftoff`): the caller counts it out by name (1 % of the
departures, mostly a reception gap of some 10 s after the first sample).

THE RESULT is a sample index and an offset: the departure's slice starts at ``first_index`` (the run's last sample;
for ``climb_back`` the first sample at or after the lift-off), and the lift-off is ``offset_s`` (≤ 0) from that
sample's time. A departure thus enters a scene at its lift-off, or at its first sample after it, never on the runway.

Not estimated: the take-off roll. The roll's first half is not in the stored samples, and a roll extrapolated from its
second half at a constant acceleration was a third too long (median × 1.32) on the 26 complete rolls the audit found;
the judge uses one roll time for every departure.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

GROUND_RUN, CLIMB_BACK = "ground_run", "climb_back"
#: A ground run: the heights' spread (m), its least samples and length (s), and how near the runway it lies (m).
LEVEL_M = 12.0
RUN_MIN_SAMPLES = 3
RUN_MIN_S = 3.0
NEAR_RUNWAY_M = 20.0
#: The climb line of ``climb_back``: the window from the first sample (s), its least samples and span (s).
CLIMB_WINDOW_S = 10.0
CLIMB_MIN_SAMPLES = 3
CLIMB_MIN_SPAN_S = 4.0
#: The least climb rate of a take-off climb, m/s (about 200 ft/min).
CLIMB_MIN_MPS = 1.0


class NoLiftoff(ValueError):
    """Neither way estimates the lift-off of a track (module docstring)."""


@dataclass(frozen=True)
class Liftoff:
    """A departure's estimated lift-off (module docstring): the sample its slice starts at, the lift-off's offset from
    that sample's time (s, at most 0) and the way it was found."""

    first_index: int
    offset_s: float
    method: str

    def __post_init__(self) -> None:
        if self.first_index < 0 or not self.offset_s <= 0.0 or self.method not in (GROUND_RUN, CLIMB_BACK):
            raise ValueError(f"a lift-off starts at a sample, at or before its time, by a known way: {self}")


def ground_run_end(time_s: np.ndarray, height_m: np.ndarray) -> int | None:
    """The last sample of the ground run the samples start with (module docstring), or None where they start with none."""
    low = high = height_m[0]
    end = 0
    for k in range(1, len(height_m)):
        low, high = min(low, height_m[k]), max(high, height_m[k])
        if high - low > LEVEL_M:
            break
        end = k
    if end + 1 < RUN_MIN_SAMPLES or time_s[end] - time_s[0] < RUN_MIN_S:
        return None
    if abs(float(np.min(height_m[:end + 1]))) > NEAR_RUNWAY_M:
        return None
    return end


def climb_line(time_s: np.ndarray, height_m: np.ndarray) -> tuple[float, float] | None:
    """The straight line (climb rate m/s, height at the first sample m) through the heights of the first
    `CLIMB_WINDOW_S`, or None where too few samples lie there or it climbs slower than `CLIMB_MIN_MPS`."""
    window = time_s <= time_s[0] + CLIMB_WINDOW_S
    if window.sum() < CLIMB_MIN_SAMPLES or time_s[window][-1] - time_s[0] < CLIMB_MIN_SPAN_S:
        return None
    rate, at_first = np.polyfit(time_s[window] - time_s[0], height_m[window], 1)
    return (float(rate), float(at_first)) if rate >= CLIMB_MIN_MPS else None


def estimate_liftoff(time_s: Sequence[float], height_m: Sequence[float]) -> Liftoff:
    """The lift-off of a departure whose samples, from the flag's turn, have times ``time_s`` (s, rising) and heights
    ``height_m`` above its departure threshold (m, HAE both) (module docstring); `NoLiftoff` where neither way holds."""
    time = np.asarray(time_s, dtype=np.float64)
    height = np.asarray(height_m, dtype=np.float64)
    end = ground_run_end(time, height)
    if end is not None:
        return Liftoff(first_index=end, offset_s=0.0, method=GROUND_RUN)
    line = climb_line(time, height)
    if line is None:
        raise NoLiftoff("no ground run, and no climb line through the first samples")
    rate, at_first = line
    liftoff_s = time[0] - at_first / rate
    first = int(np.searchsorted(time, liftoff_s, side="left"))
    if first == len(time):
        raise NoLiftoff("the climb line meets the runway after the last sample")
    return Liftoff(first_index=first, offset_s=float(liftoff_s - time[first]), method=CLIMB_BACK)
