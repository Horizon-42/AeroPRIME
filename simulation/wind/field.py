"""The wind field of an airport: the wind vector at a time and a height, from the aircraft reports near it.

**The reports** (`Reports`): the MADIS ACARS/AMDAR reports of `trajectory_data_process.madis` (within 60 km of the
airport), those with good QC (`GOOD_QC` for both the direction and the speed), as a vector in the airport's east and
north (m/s, the direction the air moves TO). A report's height is its pressure altitude: read as the height above mean
sea level of the tracks, an approximation (stated). They differ by the sea level pressure's departure from 1013.25 hPa
(about 8 m a hPa) and by the temperature's from the standard atmosphere's (15 °C warmer: about 50 m at 1,000 m, 160 m at
3,000 m; in warm air the aircraft is higher than its report says): computed, not measured, up to about the first
window's ± height. A height read 100 m off moves the wind by 0.7–1.0 m/s RMS, 200 m off by 1.0–1.7 m/s (the six fields, 2026-11-22).

**The estimate** (`estimate`): at a time t and a height h, the vector mean of the reports within the first window of
`WINDOWS` (± time, ± height) that holds at least `MIN_REPORTS`; none: unknown. The first window is the one measured
in `docs/literature/wind_aloft/README.md` §3.y (leave-out RMS 2.4–2.5 m/s); the second widens it for the hours with few
reports.

**The field** (`WindField`): the estimate on a grid (every `TIME_STEP_S` from the first report day's 00:00 UTC to the
end of the last, every `HEIGHT_STEP_M` from `HEIGHT_BOTTOM_M` to `HEIGHT_TOP_M`), read bilinearly in time and height.

**The fill** (`fill`, the user 2026-11-20: a gap is filled from nearby): a node with no estimate, at the same height,
linear in time between the nearest estimated nodes before and after (the one present at an edge), when one lies within
`FILL_MAX_S`; its level is `FILLED`, its ``gap_s`` the time to the nearest estimated node. Measured on the harvest
days (`docs/wind_air_referenced_words.md` W2): a node taken from 1 h away differs by 1.5–2.0 m/s RMS, from 3 h away by
2.5–3.7 m/s.

**The height fill** (`fill_height`, the user 2026-11-25: a node still unknown is filled along height, never set to
0): after the fill along time, a node still unknown takes the wind of the nearest known node (estimated or filled
along time) at its own time, the lower one at a tie; its level is `FILLED_HEIGHT`, its distance to that node
`height_gaps`. It acts where few reports reach, mostly above 5,000 m: on the report days 0–0.4 % of the nodes, taken
from at most 900 m away; two nodes 500 m apart differ by 2.2–3.0 m/s RMS, 1,000 m apart by 3.4–4.8 m/s (W2). A time
with no known node at any height (the days between two harvest days) stays unknown. A point whose four nodes are not all known is unknown
(`WindField.known`); `WindField.at` refuses one by name (`NoWindKnown`).
"""

from __future__ import annotations

import dataclasses
import hashlib
import io
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SCHEMA = "wind-field-v2"
#: The QC flags of a usable report (MADIS: V verified, S screened, C coarse pass).
GOOD_QC = ("V", "S", "C")
#: The windows of the estimate, tried in order: (± seconds, ± metres).
WINDOWS = ((1800.0, 250.0), (3600.0, 500.0))
#: The reports a window needs for an estimate.
MIN_REPORTS = 3
#: The grid.
TIME_STEP_S = 300
HEIGHT_STEP_M = 100.0
#: The lowest node, below every airport: KMSY's runways lie about at mean sea level, and a flight flown to its
#: threshold passes below 0 m MSL (the user 2026-11-20). Its estimate reads the reports of its window as every node's.
HEIGHT_BOTTOM_M = -100.0
#: The highest node: above every level a word can say (the vocabulary's top level, 5,400 m above the airport, and its
#: band, 235 m, over the highest airport, KSTL at 188 m: 5,823 m; `executor.in_wind.require_winds` refuses a flight its
#: field does not cover). The reports are fetched up to this height (`fetch_madis_acars.CEILING_M` mirrors it), so
#: a node within a window's height of the top reads reports from below it only.
HEIGHT_TOP_M = 6000.0
#: An unknown node's window level.
UNKNOWN = -1
#: A node filled along time (after the windows of `WINDOWS`).
FILLED = len(WINDOWS)
#: A node filled along height (after the fill along time).
FILLED_HEIGHT = FILLED + 1
#: The fill reaches this far in time from an estimated node (the longest gap met on the tracks is about 4 h; the days
#: between two harvest days stay unknown).
FILL_MAX_S = 6 * 3600


class NoWindKnown(ValueError):
    """A point where the field knows no wind (no window held enough reports)."""


def course_components(east: np.ndarray | float, north: np.ndarray | float,
                      course_deg: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
    """``(headwind, crosswind)`` of the wind ``(east, north)`` (m/s, the direction the air moves TO) on the compass
    course ``course_deg``, m/s: the headwind positive against the course; the crosswind positive when the air moves to
    the right of the course (the wind comes from the left). The one definition of both components."""
    course = np.radians(course_deg)
    along_e, along_n = np.sin(course), np.cos(course)
    return -(east * along_e + north * along_n), east * along_n - north * along_e


def wind_vector(from_deg: np.ndarray | float, speed_mps: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
    """``(east, north)`` of a wind given as the compass direction it blows FROM (deg) and its speed (m/s): the vector
    the air moves TO. The one conversion of a reported wind; `wind_from` inverts it."""
    rad = np.radians(from_deg)
    return -speed_mps * np.sin(rad), -speed_mps * np.cos(rad)


def wind_from(east: np.ndarray | float, north: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
    """``(from_deg, speed_mps)`` of the wind ``(east, north)``: the compass direction it blows FROM, in [0, 360), and its
    speed. The inverse of `wind_vector`."""
    return np.degrees(np.arctan2(-east, -north)) % 360.0, np.hypot(east, north)


def air_velocity(ground_speed_mps: np.ndarray, track_rad: np.ndarray, east: np.ndarray, north: np.ndarray
                 ) -> tuple[np.ndarray, np.ndarray]:
    """``(east, north)`` of the horizontal air velocity, m/s, element-wise: the ground velocity along the compass track
    ``track_rad`` (0 = North, clockwise) less the wind ``(east, north)`` (the direction the air moves TO). The numpy
    form every array reader uses; the observed crossing's scalar form (`judge.field_wind`) and the executor's state
    form on the math heading ψ (`landing_judge.flown_airspeed_mps`, mirror of its C++) restate it."""
    return ground_speed_mps * np.sin(track_rad) - east, ground_speed_mps * np.cos(track_rad) - north


@dataclass(frozen=True)
class Reports:
    """The good reports of one airport, sorted by time: ``t_s`` (UTC seconds), ``h_m``, ``east_mps``, ``north_mps``."""

    t_s: np.ndarray
    h_m: np.ndarray
    east_mps: np.ndarray
    north_mps: np.ndarray

    @classmethod
    def of_columns(cls, t_s, h_m, direction_deg, speed_mps, direction_qc, speed_qc) -> Reports:
        """From the archive's columns: a report with good QC on both, its direction (deg true, FROM) and speed made a
        vector (TO)."""
        good = np.isin(np.asarray(direction_qc), GOOD_QC) & np.isin(np.asarray(speed_qc), GOOD_QC)
        order = np.argsort(np.asarray(t_s)[good], kind="stable")
        east, north = wind_vector(np.asarray(direction_deg, dtype=float)[good][order],
                                  np.asarray(speed_mps, dtype=float)[good][order])
        return cls(np.asarray(t_s, dtype=np.int64)[good][order], np.asarray(h_m, dtype=float)[good][order], east, north)


def fill(east: np.ndarray, north: np.ndarray, level: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray,
                                                                         np.ndarray]:
    """The unknown nodes of a [T, H] grid filled along time (the module text): (east, north, level, gap_s)."""
    east, north, level = east.copy(), north.copy(), level.copy()
    gap = np.zeros(level.shape, dtype=np.int32)
    steps = np.arange(level.shape[0])
    for j in range(level.shape[1]):
        have = np.flatnonzero(level[:, j] != UNKNOWN)
        if not have.size:
            continue
        holes = np.flatnonzero(level[:, j] == UNKNOWN)
        k = np.searchsorted(have, holes)
        nearest = np.minimum(np.abs(holes - have[np.clip(k - 1, 0, len(have) - 1)]),
                             np.abs(have[np.clip(k, 0, len(have) - 1)] - holes)) * TIME_STEP_S
        take = holes[nearest <= FILL_MAX_S]
        east[take, j] = np.interp(steps[take], have, east[have, j])
        north[take, j] = np.interp(steps[take], have, north[have, j])
        level[take, j], gap[take, j] = FILLED, nearest[nearest <= FILL_MAX_S]
    return east, north, level, gap


def height_sources(level: np.ndarray) -> np.ndarray:
    """``[T, H]`` the height index each node takes its wind from (`fill_height`): its own where it is known before the
    height fill (estimated or filled along time), else the nearest such node at its time (the lower one at a tie); -1
    where its time has none. It reads ``level`` before or after the height fill alike."""
    sources = np.full(level.shape, -1, dtype=np.int64)
    known = (level != UNKNOWN) & (level != FILLED_HEIGHT)
    heights = np.arange(level.shape[1])
    for i in np.flatnonzero(known.any(axis=1)):
        have = np.flatnonzero(known[i])
        k = np.searchsorted(have, heights)
        below, above = have[np.clip(k - 1, 0, len(have) - 1)], have[np.clip(k, 0, len(have) - 1)]
        sources[i] = np.where(np.abs(heights - below) <= np.abs(above - heights), below, above)
    return sources


def height_gaps(level: np.ndarray) -> np.ndarray:
    """``[T, H]`` each node's distance to the node it takes its wind from (`height_sources`), m: 0 for a node known
    before the height fill, and for one still unknown."""
    sources = height_sources(level)
    return np.where(sources < 0, 0.0, np.abs(sources - np.arange(level.shape[1])) * HEIGHT_STEP_M)


def fill_height(east: np.ndarray, north: np.ndarray, level: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The nodes of a [T, H] grid still unknown after `fill`, filled along height (the module text): (east, north,
    level)."""
    sources = height_sources(level)
    take = (level == UNKNOWN) & (sources >= 0)
    rows = np.nonzero(take)[0]
    east, north, level = east.copy(), north.copy(), level.copy()
    east[take], north[take] = east[rows, sources[take]], north[rows, sources[take]]
    level[take] = FILLED_HEIGHT
    return east, north, level


def estimate(reports: Reports, t_s: float, heights_m: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray,
                                                                           np.ndarray]:
    """At time ``t_s`` and each of ``heights_m``: (east, north, reports used, window level), the first window of
    `WINDOWS` with at least `MIN_REPORTS`; an unknown height has NaN, 0 and `UNKNOWN`."""
    heights = np.asarray(heights_m, dtype=float)
    east, north = np.full(len(heights), np.nan), np.full(len(heights), np.nan)
    count, level = np.zeros(len(heights), dtype=np.int32), np.full(len(heights), UNKNOWN, dtype=np.int8)
    for k, (dt, dh) in enumerate(WINDOWS):
        lo, hi = np.searchsorted(reports.t_s, t_s - dt, "left"), np.searchsorted(reports.t_s, t_s + dt, "right")
        h = reports.h_m[lo:hi]
        inside = np.abs(h[None, :] - heights[:, None]) <= dh            # [heights, reports in the time window]
        n = inside.sum(axis=1)
        take = (level == UNKNOWN) & (n >= MIN_REPORTS)
        if take.any():
            east[take] = (inside[take] @ reports.east_mps[lo:hi]) / n[take]
            north[take] = (inside[take] @ reports.north_mps[lo:hi]) / n[take]
            count[take], level[take] = n[take], k
    return east, north, count, level


def path_for(root: Path, airport: str) -> Path:
    """The file of ``airport``'s field under a field root (``<ICAO>.npz``): the one name the builder writes and every
    reader opens (architecture review 3.9)."""
    return Path(root) / f"{airport}.npz"


@dataclass(frozen=True)
class WindField:
    """The field of one airport on its grid: ``times_s`` [T] (UTC seconds), ``heights_m`` [H], ``east_mps``,
    ``north_mps`` [T, H] (NaN unknown), ``count``, ``level`` and ``gap_s`` [T, H] (the reports and the window of each
    node; a node filled along time: `FILLED` and the time to its nearest estimated node; one filled along height:
    `FILLED_HEIGHT` and 0, its distance in `height_gaps`); ``sha256`` the SHA-256 of the file it
    was read from (`load`: what a reader records as the field's identity), None for a field built in memory."""

    airport: str
    times_s: np.ndarray
    heights_m: np.ndarray
    east_mps: np.ndarray
    north_mps: np.ndarray
    count: np.ndarray
    level: np.ndarray
    gap_s: np.ndarray
    sha256: str | None = None

    @classmethod
    def build(cls, airport: str, reports: Reports) -> WindField:
        """The estimate on every node of the grid that covers the report days, then the fill along time, then along
        height."""
        day = 86_400
        first, last = int(reports.t_s[0]) // day * day, (int(reports.t_s[-1]) // day + 1) * day
        times = np.arange(first, last, TIME_STEP_S, dtype=np.int64)
        heights = np.arange(HEIGHT_BOTTOM_M, HEIGHT_TOP_M + HEIGHT_STEP_M / 2, HEIGHT_STEP_M)
        shape = (len(times), len(heights))
        east, north = np.empty(shape), np.empty(shape)
        count, level = np.empty(shape, dtype=np.int32), np.empty(shape, dtype=np.int8)
        for i, t in enumerate(times):
            east[i], north[i], count[i], level[i] = estimate(reports, float(t), heights)
        east, north, level, gap = fill(east, north, level)
        east, north, level = fill_height(east, north, level)
        return cls(airport, times, heights, east, north, count, level, gap)

    def save(self, path: Path) -> None:
        np.savez_compressed(path, schema=np.array(SCHEMA), airport=np.array(self.airport), times_s=self.times_s,
                            heights_m=self.heights_m, east_mps=self.east_mps, north_mps=self.north_mps,
                            count=self.count, level=self.level, gap_s=self.gap_s)

    @classmethod
    def load(cls, path: Path) -> WindField:
        """The field written to ``path`` (`save`), with the SHA-256 of the bytes read."""
        data = Path(path).read_bytes()
        with np.load(io.BytesIO(data)) as z:
            if str(z["schema"]) != SCHEMA:
                raise ValueError(f"{path}: a {z['schema']} file, this reader reads {SCHEMA}")
            return cls(str(z["airport"]), z["times_s"], z["heights_m"], z["east_mps"], z["north_mps"], z["count"],
                       z["level"], z["gap_s"], hashlib.sha256(data).hexdigest())

    def calm(self) -> WindField:
        """The field with the wind switched off (the Training and Solve views' wind switch, the user 2026-11-21): the
        same airport and grid, every node known and 0 m/s. A flight flown in it flies with no wind input; a point
        outside the grid is still refused (`at`). Built in memory: no file, no ``sha256``."""
        zero = np.zeros_like(self.east_mps)
        return dataclasses.replace(self, east_mps=zero, north_mps=zero.copy(), sha256=None)

    def _corners(self, t_s, h_m):
        t, h = np.asarray(t_s, dtype=float), np.asarray(h_m, dtype=float)
        x = (t - self.times_s[0]) / TIME_STEP_S
        y = (h - self.heights_m[0]) / HEIGHT_STEP_M
        inside = (x >= 0) & (x <= len(self.times_s) - 1) & (y >= 0) & (y <= len(self.heights_m) - 1)
        i = np.clip(np.floor(x).astype(np.int64), 0, len(self.times_s) - 2)
        j = np.clip(np.floor(y).astype(np.int64), 0, len(self.heights_m) - 2)
        return inside, i, j, x - i, y - j

    def known(self, t_s, h_m) -> np.ndarray:
        """Whether the field knows the wind at each point (inside the grid, its four nodes known)."""
        inside, i, j, _, _ = self._corners(t_s, h_m)
        e = self.east_mps
        return inside & ~(np.isnan(e[i, j]) | np.isnan(e[i + 1, j]) | np.isnan(e[i, j + 1]) | np.isnan(e[i + 1, j + 1]))

    def at(self, t_s, h_m) -> tuple[np.ndarray, np.ndarray]:
        """The wind (east, north, m/s) at each point, bilinear in time and height; an unknown point is refused."""
        known = self.known(t_s, h_m)
        if not known.all():
            bad = np.flatnonzero(~np.atleast_1d(known))
            raise NoWindKnown(f"{self.airport}: no wind known at {len(bad)} point(s), the first at t = "
                              f"{np.atleast_1d(t_s)[bad[0]]} s, h = {np.atleast_1d(h_m)[bad[0]]} m")
        _, i, j, a, b = self._corners(t_s, h_m)

        def blend(f):
            return ((1 - a) * (1 - b) * f[i, j] + a * (1 - b) * f[i + 1, j] + (1 - a) * b * f[i, j + 1]
                    + a * b * f[i + 1, j + 1])

        return blend(self.east_mps), blend(self.north_mps)
